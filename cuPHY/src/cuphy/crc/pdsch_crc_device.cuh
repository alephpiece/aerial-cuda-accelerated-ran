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

#pragma once

#include "crc.cuh"
#include "crc.hpp"
#include "crc_encode.hpp"
#include "CRC_256_LUTS.h"
#include "G_CRC_16_P_LUT.h"
#include "G_CRC_24_A_P_LUT.h"
#include "G_CRC_24_B_P_LUT.h"
#include <cooperative_groups.h>
#if (__CUDACC_VER_MAJOR__ >= 12) || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 1)
#include <cooperative_groups/memcpy_async.h>
#endif

namespace crc
{
// Space for aligned code block data, the original words, and head/tail fragments.
constexpr unsigned PDSCH_CB_CRC_REDUCTION_OFFSET = 2 * MAX_WORDS_PER_CODE_BLOCK + 2;

constexpr unsigned pdschCodeBlockCrcSharedBytes(unsigned threads)
{
    return (PDSCH_CB_CRC_REDUCTION_OFFSET + threads / WARP_SIZE) * sizeof(uint32_t);
}

__device__ inline uint32_t pdschInputWord(const uint32_t* data, uint32_t word, uint32_t bytes)
{
    const uint32_t offset = word * 4;
    if (offset + 4 <= bytes)
        return data[word];
    uint32_t padded = 0;
    const auto* source = reinterpret_cast<const uint8_t*>(data);
    for (unsigned i = 0; i < 4 && offset + i < bytes; ++i)
        padded |= static_cast<uint32_t>(source[offset + i]) << (8 * i);
    return padded;
}

template<bool RawInput>
__device__ inline uint32_t pdschTbCrcWord(const uint32_t* input, unsigned bytes, unsigned word,
                                          unsigned words, unsigned shift_bytes, bool reverse_bytes,
                                          uint32_t polynomial)
{
    const auto load = [&](unsigned i) {
        if constexpr (RawInput)
            return pdschInputWord(input, i, bytes);
        return input[i];
    };
    const uint32_t previous = word && shift_bytes ? load(word - 1) : 0;
    const uint64_t pair = (static_cast<uint64_t>(load(word)) << 32) | previous;
    uint32_t value = pair >> (32 - shift_bytes * 8);
    if (!RawInput && reverse_bytes)
        value = swap<32>(__brev(value));
    const bool last = word + 1 == words;
    const uint32_t factor = last ? 1 : G_CRC_24_A_P_LUT[G_CRC_24_A_P_LUT_SIZE - words + word + 1];
    return mulModCRCPolyLUT<uint32_t, 24>(last ? value << 24 : value, factor, G_CRC_24_A_256_LUT, polynomial);
}

template<bool RawSingleTb = false, bool Replicated = false>
__device__ __forceinline__ void buildPdschCodeBlock(const crcEncodeDescr_t& desc, uint32_t* shmemBuf, unsigned cb)
{
    const PdschPerTbParams* tbPrmsArray  = desc.d_tbPrmsArray;
    bool               reverseBytes = desc.reverseBytes;
    uint32_t*          tbCRCs       = desc.d_tbCRCs;

    const unsigned TB_id = RawSingleTb ? 0 : blockIdx.y;
    const auto& tb = tbPrmsArray[TB_id];
    // Skip unused CB slots in the grid and TBs generated in test mode.
    if (cb >= tb.num_CBs || tb.testModel != 0)
        return;

    const uint8_t* __restrict__ d_inputTransportBlocks = reinterpret_cast<const uint8_t*>(desc.d_inputTransportBlocks);
    const uint32_t total_src_tb_offset = TB_id == 0 ? 0 : tbPrmsArray[TB_id - 1].cumulativeTbSizePadding;
    uint32_t dst_tb_offset = 0;
    uint32_t crc_index = cb + tb.firstCodeBlockIndex;
    if (TB_id != 0)
    {
        __shared__ uint32_t preceding_bytes, preceding_cbs;
        if (threadIdx.x == 0)
        {
            preceding_bytes = 0;
            preceding_cbs = 0;
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < TB_id; i += blockDim.x)
        {
            const auto& previous = tbPrmsArray[i];
            const unsigned bytes_per_cb = ((previous.K + 31) / 32) * sizeof(uint32_t);
            atomicAdd(&preceding_bytes, bytes_per_cb * previous.num_CBs);
            atomicAdd(&preceding_cbs, previous.num_CBs);
        }
        __syncthreads();
        dst_tb_offset = preceding_bytes;
        crc_index += preceding_cbs;
    }

    uint32_t per_CB_CRC_byte_size    = (tb.num_CBs == 1) ? 0 : 3;
    //total_CB_data_byte_size has to by divisible by 4, as LDPC encode expects each CB to be 32-bit aligned.
    uint32_t total_CB_data_byte_size = sizeof(uint32_t) * ((tb.K + 31) >> 5); // round up if K (in bits) not evenly divisible by 32, thus +31, i.e., 32-1
    // CB_data_byte_size is K - F but rounded up to nearest byte. It's valid data + padding copied from the input.
    uint32_t CB_data_byte_size       = ((tb.K - tb.F + 7) >> 3) - per_CB_CRC_byte_size; // + 7 is to round up if not evenly divisible by 8
    uint32_t CB_data_word_size       = (CB_data_byte_size - (cb == tb.num_CBs - 1) * per_CB_CRC_byte_size + 4 - 1) / 4 + (cb > 0) * (((cb * CB_data_byte_size) % 4) > 0);
    uint32_t extra_padding           = total_CB_data_byte_size - CB_data_byte_size - per_CB_CRC_byte_size;

    /*if ((threadIdx.x == 0) && (blockIdx.x == 0))
        printf("TB %d, K %d, F %d, CB_data_byte_size %d, CB_data_word_size %d,  total_CB_data_byte_size %d, extra_padding %d\n",
                TB_id, tb.K, tb.F, CB_data_byte_size, CB_data_word_size, total_CB_data_byte_size, extra_padding);*/

    const uint8_t*  shmem_CB_input_bytes = (uint8_t*)(shmemBuf + crc::MAX_WORDS_PER_CODE_BLOCK) + ((cb * CB_data_byte_size) % 4);
    const uint32_t* CB_input_words       = (((uint32_t*)(d_inputTransportBlocks)) + (total_src_tb_offset + cb * CB_data_byte_size) / 4);
    uint8_t* CB_output_bytes = desc.d_codeBlocks + dst_tb_offset + cb * total_CB_data_byte_size;
    // Replicated tiles encode in private LDS; only tile zero publishes the shared outputs.
    const bool publish_cb = !Replicated || blockIdx.z == 0;

    uint32_t crcPolyBitSize        = (tb.K - tb.F) > (MAX_SMALL_A_BITS + SMALL_L_BITS) || tb.num_CBs > 1 ? LARGE_L_BITS : SMALL_L_BITS;
    uint32_t codeBlockDataByteSize = (tb.K - tb.F - crcPolyBitSize + 8 - 1) >> 3;
    int      tid                   = threadIdx.x;
    uint32_t size                  = tb.K - tb.F; // pad to 32-bit boundary
    uint32_t cbShiftBits           = (32 - (size % 32)) % 32;
    uint32_t totalSize             = (tb.K + 32 - 1) / 32; // padded size including filler bits
    size                           = (size + cbShiftBits) >> 5;
    uint32_t cbShiftBytes          = cbShiftBits >> 3;

    uint8_t* dataBytes = reinterpret_cast<uint8_t*>(shmemBuf);

    // 1) Compute CRCs of code blocks; assume size of code block data + crc +
    // right zero padding (in bytes) bytes is divisible by 4. Also Assemble
    // Transport Block
    uint32_t inVal = 0;
    uint32_t crc   = 0;

    uint8_t* tbCRCBytes = reinterpret_cast<uint8_t*>(tbCRCs);

    if constexpr (RawSingleTb)
    {
        const uint32_t start_byte = total_src_tb_offset + cb * codeBlockDataByteSize;
        const bool tail_cb = per_CB_CRC_byte_size && cb + 1 == tb.num_CBs;
        const uint32_t source_bytes = codeBlockDataByteSize - (tail_cb ? 3 : 0);
        const auto* source = desc.d_inputTransportBlocks;
        const uint32_t tb_bytes = tb.tbSize;
        for (uint32_t w = threadIdx.x; w < totalSize; w += blockDim.x)
        {
            const unsigned cb_byte = 4 * w;
            uint32_t packed = 0;
            if (cb_byte + 4 <= source_bytes)
            {
                const uint32_t index = (start_byte + cb_byte) / 4;
                const unsigned shift = (start_byte % 4) * 8;
                packed = pdschInputWord(source, index, tb_bytes) >> shift;
                if (shift)
                    packed |= pdschInputWord(source, index + 1, tb_bytes) << (32 - shift);
                packed = swap<32>(__brev(packed));
            }
            else
            {
                for (unsigned j = 0; j < 4 && cb_byte + j < codeBlockDataByteSize; ++j)
                {
                    const uint32_t i = cb_byte + j;
                    uint32_t value;
                    if (i < source_bytes)
                    {
                        value = __brev(d_inputTransportBlocks[start_byte + i]) >> 24;
                    }
                    else
                    {
                        value = tbCRCBytes[TB_id * sizeof(uint32_t) + i - source_bytes];
                    }
                    packed |= value << (j * 8);
                }
            }
            shmemBuf[w] = packed;
            if (publish_cb)
                reinterpret_cast<uint32_t*>(CB_output_bytes)[w] = packed;
        }
    }
    else
    {
#if((__CUDACC_VER_MAJOR__ >= 12) || (__CUDACC_VER_MAJOR__ == 11 && (__CUDACC_VER_MINOR__ >= 1)))
    auto group = cooperative_groups::this_thread_block();
    cooperative_groups::memcpy_async(group, shmemBuf + MAX_WORDS_PER_CODE_BLOCK, CB_input_words, sizeof(uint32_t) * CB_data_word_size);
    cooperative_groups::wait(group);
#else
    for(int i = threadIdx.x; i < CB_data_word_size; i += blockDim.x)
    {
        shmemBuf[MAX_WORDS_PER_CODE_BLOCK + i] = CB_input_words[i];
    }
    __syncthreads();
#endif

    for(int i = threadIdx.x; i < CB_data_byte_size; i += blockDim.x)
    {
        uint8_t byte;

        if((cb == (tb.num_CBs - 1)) && tb.num_CBs > 1 && i >= CB_data_byte_size - per_CB_CRC_byte_size) // last CB, read TB CRC
        {
            byte = tbCRCBytes[TB_id * sizeof(uint32_t) + (i - (CB_data_byte_size - per_CB_CRC_byte_size))];
        }
        else
            byte = shmem_CB_input_bytes[i];
        CB_output_bytes[i]          = byte;
        dataBytes[i + cbShiftBytes] = byte;
        if(i < extra_padding)  // number of filler bits may not be evenly divisible by 8; round up
            CB_output_bytes[CB_data_byte_size + per_CB_CRC_byte_size + i] = 0x0;
        if(i < (per_CB_CRC_byte_size))
            dataBytes[i + cbShiftBytes + CB_data_byte_size] = 0x0;
        /*if ((threadIdx.x == 0) && (blockIdx.x == 0)) {
            printf("TB %d, CB_data_byte_size %d (copying input), per_CB_CRC_byte_size %d, filler bits in bytes [%d, %d)\n",
                   TB_id, CB_data_byte_size, per_CB_CRC_byte_size, CB_data_byte_size + per_CB_CRC_byte_size, CB_data_byte_size + per_CB_CRC_byte_size+ min(extra_padding, CB_data_byte_size));
          }*/
    }

    /* It is possible that CB_data_byte_size < extra_padding, so not all padding was added above
       In the for-loop above, the max value of i can be CB_data_byte_size -1. When CB_data_byte_size < extra_padding, then
       at most CB_data_byte_size bytes out of the extra_padding bytes added in that loop.
       Padding in the loop is added up to and just before this position
       CB_output_bytes[CB_data_byte_size + per_CB_CRC_byte_size + (extra_padding > CB_data_byte_size) ?  CB_data_byte_size : extra_padding]

       The if-statement below is only executed if extra_padding > CB_data_byte_size and adds the leftover padding starting at the  index mentioned above.
       The extra CB_data_byte_size (2 multiplier below) is to account for the fact that CB_data_byte_size of padding was already added in the for loop.

       PDSCH TV 3303 is an example of a case where this is relevant. TB 0 has K=70, F=30, CB_data_byte_size = function of K - F is 5B;
       total_CB_data_byte_size 12 (K rounded up so it's divisible by 32 is 96bits = 12B). extra padding=7B which is greater than CB_data_byte_size.
       The first 5B of extra_padding from [5 to 10) will be added in the for loop. The remaining 2B at [10, 12) will be added via the following if statement.
    */
    int leftover_padding = extra_padding - CB_data_byte_size;
    if((leftover_padding > 0) && (threadIdx.x < leftover_padding)) {
        CB_output_bytes[2*CB_data_byte_size + per_CB_CRC_byte_size + threadIdx.x] = 0x0; // the extra CB_data_byte_size is the padding covered in the prev. for-loop
    /*  if ((threadIdx.x == 0) && (blockIdx.x == 0))
           printf("TB %d, leftover_padding %d writing to bytes [%d, %d)\n",
                 TB_id, leftover_padding, 2*CB_data_byte_size + per_CB_CRC_byte_size,
                 2*CB_data_byte_size + per_CB_CRC_byte_size+ leftover_padding);*/
    }
    if(threadIdx.x < cbShiftBytes)
    {
        dataBytes[threadIdx.x] = 0x0;
    }
    }
    __syncthreads();

    const auto word = [&](uint32_t i) {
        uint32_t value = shmemBuf[i];
        if constexpr (RawSingleTb)
        {
            const unsigned shift = cbShiftBytes * 8;
            if (shift)
            {
                value <<= shift;
                if (i)
                    value |= shmemBuf[i - 1] >> (32 - shift);
            }
        }
        return reverseBytes ? swap<32>(__brev(value)) : value;
    };
    while(tid < size)
    {
        // CRC "map"
        inVal = word(tid);

        // If transport block is small (single code block) compute CRC using TB polynomial and skip TB CRC computation in next kernel
        if(tb.num_CBs <= 1)
        {
            // for TBs of size less than 3824 bits use 16-bit CRC
            if(codeBlockDataByteSize <= MAX_SMALL_A_BYTES)
            {
                int offset = G_CRC_16_P_LUT_SIZE - size + tid;

                uint32_t tabVal;
                if(tid == size - 1)
                {
                    inVal <<= 16;
                    tabVal = 1;
                }
                else
                    tabVal = G_CRC_16_P_LUT[offset + 1];
                crc ^= mulModCRCPolyLUT<uint16_t, 16>(inVal,
                                                      tabVal,
                                                      G_CRC_16_256_LUT,
                                                      static_cast<uint16_t>(G_CRC_16));
            }
            else
            {
                int offset = (G_CRC_24_A_P_LUT_SIZE)-size + tid;

                uint32_t tabVal;
                if(tid == size - 1)
                {
                    inVal <<= 24;
                    tabVal = 1;
                }
                else
                    tabVal = G_CRC_24_A_P_LUT[offset + 1];

                crc ^= mulModCRCPolyLUT<uint32_t, 24>(inVal,
                                                      tabVal,
                                                      G_CRC_24_A_256_LUT,
                                                      G_CRC_24_A);
            }
        }
        else
        {
            int offset = G_CRC_24_B_P_LUT_SIZE - size + tid;

            uint32_t tabVal;
            if(tid == size - 1)
            {
                inVal <<= 24;
                tabVal = 1;
            }
            else
                tabVal = G_CRC_24_B_P_LUT[offset + 1];

            crc ^= mulModCRCPolyLUT<uint32_t, 24>(inVal,
                                                  tabVal,
                                                  G_CRC_24_B_256_LUT,
                                                  G_CRC_24_B);
        }

        tid += blockDim.x;
    }

    crc = xorReductionWarpShared<uint32_t>(crc, shmemBuf + PDSCH_CB_CRC_REDUCTION_OFFSET);

    // zero pad TB up to bytesize divsible by 4
    if(threadIdx.x == 0)
    {
        if(reverseBytes)
        { // FIXME might not be related to reverseBytes
            crc = __brev(crc) >> (32 - crcPolyBitSize);
        }

        if (publish_cb && desc.d_cbCRCs != nullptr)
            desc.d_cbCRCs[crc_index] = crc;
        for (unsigned byte = 0; byte < crcPolyBitSize / 8; ++byte)
        {
            const auto value = static_cast<uint8_t>(crc >> (8 * byte));
            if (publish_cb)
                CB_output_bytes[codeBlockDataByteSize + byte] = value;
            if constexpr (RawSingleTb)
                dataBytes[codeBlockDataByteSize + byte] = value;
        }
    }
}
} // namespace crc
