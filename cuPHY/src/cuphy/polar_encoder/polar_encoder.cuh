/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#if !defined(CUPHY_POLAR_ENCODER_CUH_INCLUDED_)
#define CUPHY_POLAR_ENCODER_CUH_INCLUDED_

#if defined(__HIPCC__)
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif

using namespace cooperative_groups;

namespace polar_encoder
{

enum class SortDir_t : uint8_t
{
    ASCENDING  = 0,
    DESCENDING = 1
};

template <typename T_VAL>
__device__ __forceinline__ void sortComparator(SortDir_t dir, T_VAL& valA, T_VAL& valB)
{
    if(static_cast<SortDir_t>(valA > valB) == dir)
    {
        return;
    }

    // swap(valA, valB)
    T_VAL val = valA;
    valA      = valB;
    valB      = val;
}

// Reference: CUDA sample bitonicSortShared
// sortDir      - sort direction (ascending vs descending)
// nSortEntries - number of elements to be sorted, needs to be a power of 2. Also need blockDim.x*blockDim.y >= nItems/2
// pShEntries     - Pointer to entries to be sorted inplace in shared memory
template <typename Tentry=int16_t>
__device__ inline void bitonicSort(SortDir_t sortDir, uint32_t nSortEntries, Tentry* pShEntries) {

    thread_block const& thisThrdBlk = this_thread_block();
    uint32_t            tIdx        = thisThrdBlk.thread_rank();

    // Each thread implements a comparator which compares 2 elements in the input sequence. Thus a max of
    // (nSortEntries/2) threads are needed in the thread block. All comparisons occur in parllel.
    // Multiple such parallel comparisons are composed to form a comparator stage and multiple comparator stages
    // form the comparator network.
    // There are log2(nSortEntries) comparator stages with stage-n perfomring n*(nSortEntries/2) parallel comparisons
    // Consequently nSortEntries is constrained to be a power of 2

#if defined(__gfx936__)
    if(nSortEntries <= 128)
    {
        // The same bitonic network, with up to two entries per Wave64 lane.
        // Shuffle exchanges replace shared-memory exchanges at every stage.
        thisThrdBlk.sync();
        if(tIdx < 64)
        {
            Tentry a = tIdx < nSortEntries ? pShEntries[tIdx] : Tentry{};
            Tentry b = tIdx + 64 < nSortEntries ? pShEntries[tIdx + 64] : Tentry{};
            for(unsigned size = 2; size <= nSortEntries; size <<= 1)
            {
                for(unsigned stride = size >> 1; stride; stride >>= 1)
                {
                    Tentry pa, pb;
                    if(stride == 64) { pa = b; pb = a; }
                    else {
                        pa = static_cast<Tentry>(__shfl_xor(a, stride, 64));
                        pb = static_cast<Tentry>(__shfl_xor(b, stride, 64));
                    }
                    const bool ascendingA = size == nSortEntries ? sortDir == SortDir_t::ASCENDING : (tIdx & size) == 0;
                    const bool ascendingB = size == nSortEntries ? sortDir == SortDir_t::ASCENDING : ((tIdx + 64) & size) == 0;
                    const bool minA = ((tIdx & stride) == 0) == ascendingA;
                    const bool minB = (((tIdx + 64) & stride) == 0) == ascendingB;
                    a = minA ? (a < pa ? a : pa) : (a > pa ? a : pa);
                    b = minB ? (b < pb ? b : pb) : (b > pb ? b : pb);
                }
            }
            if(tIdx < nSortEntries) pShEntries[tIdx] = a;
            if(tIdx + 64 < nSortEntries) pShEntries[tIdx + 64] = b;
        }
        thisThrdBlk.sync();
        return;
    }
#endif
    bool thrdEnable = (tIdx < nSortEntries / 2);

    // Within each comparator stage, the first parallel comparison set starts with the widest possible stride
    // for that stage (i.e. stride = size/2) with subsequent stages narrowing strides down to stride = 1

    //---------------------------------------------------------------------------
    // Push the data through the sorting network
    // for loop below implements a comparator network potentially made of several comparator stages
    for(uint32_t size = 2; size < nSortEntries; size <<= 1)
    {
        // Bitonic sort divides input sequence into 2 halves: threads sorting the Lower half sort in
        // non-increasing order and those sorting the Upper half sort in non-decreasing order

        // Based on the value of size, the sort direction is held steady for the first (size/2) elements after
        // which the direction is flipped.

        // Bitonic merge
        SortDir_t dir = static_cast<SortDir_t>(((tIdx & (size / 2)) != 0));

        //---------------------------------------------------------------------------
        // for loop below implements a single comparator stage where (nSortEntries/2) parallel comparisons are
        // performed. Stride specifies the distance between the two elements in the sequence being compared
        for(uint32_t stride = size / 2; stride > 0; stride >>= 1)
        {
            if(thrdEnable)
            {
                // Since stride is a power of 2, (stride - 1) acts as a bitmask to modulo the thread index to range [0, stride-1]
                // Effectively 2 * tIdx - (tIdx & (stride - 1)) generates indices so that the input indices skip by stride for contiguous thread indices

                // idx + stride generates indices of the second input to the comparator
                uint32_t idx       = 2 * tIdx - (tIdx & (stride - 1));
                uint32_t entry1Idx = idx + 0;
                uint32_t entry2Idx = idx + stride;

                sortComparator<Tentry>(dir,
                                       pShEntries[entry1Idx],
                                       pShEntries[entry2Idx]);
            }
#if defined(__gfx936__)
            // Up to 128 entries use at most 64 comparators: one physical wave.
            // Other waves have no shared-memory accesses inside the network.
            if(nSortEntries <= 128) __syncwarp();
            else thisThrdBlk.sync();
#else
            thisThrdBlk.sync();
#endif
        }
    }

    // The sort direction for the last comparator stage is the same as the sort direction
    {
        for(uint32_t stride = nSortEntries / 2; stride > 0; stride >>= 1)
        {
            if(thrdEnable)
            {
                uint32_t idx       = 2 * tIdx - (tIdx & (stride - 1));
                uint32_t entry1Idx = idx + 0;
                uint32_t entry2Idx = idx + stride;

                sortComparator<Tentry>(sortDir,
                                       pShEntries[entry1Idx],
                                       pShEntries[entry2Idx]);
            }
#if defined(__gfx936__)
            // Up to 128 entries use at most 64 comparators: one physical wave.
            // Other waves have no shared-memory accesses inside the network.
            if(nSortEntries <= 128) __syncwarp();
            else thisThrdBlk.sync();
#else
            thisThrdBlk.sync();
#endif
        }
    }
#if defined(__gfx936__)
    if(nSortEntries <= 128) thisThrdBlk.sync();
#endif
}

} // namespace polar_encoder

#endif // !defined(CUPHY_POLAR_ENCODER_CUH_INCLUDED_)
