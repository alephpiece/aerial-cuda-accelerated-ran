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

//#define CUPHY_DEBUG 1

#include "ldpc.hpp"
#include "ldpc_load_store.cuh"
#include <cooperative_groups.h>
#if defined(__HIP_PLATFORM_AMD__)
#include "../crc/pdsch_crc_device.cuh"
#include "../dl_rate_matching/pdsch_qam.cuh"
#include "../pdsch_dmrs/pdsch_dmrs_tile.cuh"
#endif

namespace cg = cooperative_groups;

////////////////////////////////////////////////////////////////////////
// ldpc
namespace ldpc
{
#if defined(__HIP_PLATFORM_AMD__)
// Give each padded shared word a single writer. The CUDA remainder-specific
// loaders mix plain stores with atomic scatter into overlapping words (e.g.
// Z=36), which is not a portable ordering guarantee on Wave64.
template<unsigned Z>
__device__ void load_encode_words(LDPC_output_t input, uint32_t* shared,
                                  int cb, int kb, int input_words)
{
    constexpr unsigned words = (Z + 31) / 32;
    auto read = [&](unsigned bit) {
        unsigned w = bit / 32, shift = bit % 32;
        uint32_t lo = input({int(w), cb});
        uint32_t hi = w + 1 < input_words ? input({int(w + 1), cb}) : 0;
        return __funnelshift_r(lo, hi, shift);
    };
    for(unsigned i = threadIdx.x; i < kb * words; i += blockDim.x)
    {
        unsigned node = i / words, word = i % words;
        uint32_t value = read(node * Z + word * 32);
        if constexpr(Z < 32)
            value &= (1u << Z) - 1;
        else if constexpr(Z % 32)
            if(word == words - 1)
                value = (value & ((1u << (Z % 32)) - 1)) | (read(node * Z) << (Z % 32));
        shared[i] = value;
    }
    __syncthreads();
}

template<unsigned Z>
__device__ void store_encode_words(LDPC_output_t output, const uint32_t* shared,
                                   int cb, int nodes, bool puncture)
{
    constexpr unsigned words = (Z + 31) / 32;
    unsigned skip = puncture ? 2 * Z : 0;
    unsigned size = nodes * Z - skip;
    for(unsigned i = threadIdx.x; i < (size + 31) / 32; i += blockDim.x)
    {
        uint32_t value = 0;
        if constexpr(Z % 32 == 0)
            value = shared[(i * 32 + skip) / 32];
        else
        {
            unsigned written = 0;
            while(written < 32 && i * 32 + written < size)
            {
                unsigned bit = i * 32 + written + skip;
                unsigned node = bit / Z, pos = bit % Z;
                unsigned count = min(32u - written, Z - pos);
                const uint32_t* src = shared + node * words;
                uint32_t part = __funnelshift_r(src[pos/32], src[(pos/32 + 1) % words], pos%32);
                if(count < 32) part &= (1u << count) - 1;
                value |= part << written;
                written += count;
            }
        }
        output({int(i), cb}) = value;
    }
    __syncthreads();
}
#endif

template <uint32_t num_tdbv>
inline __device__ uint32_t funnel_shifted_bits(const uint32_t       shift,
                                               const uint32_t       tdbv_id,
                                               const uint32_t*      in,
                                               const uint32_t       remainder)
{
    bool      compense  = (tdbv_id * 32 + shift) >= (num_tdbv * 32);
    const uint32_t new_shift = shift + compense * (32 - remainder);
    uint32_t       lid       = (tdbv_id + new_shift / 32) % num_tdbv;
    uint32_t       hid       = (lid + 1) % num_tdbv;
    uint32_t remaining_shift = new_shift % 32;
    if(hid % num_tdbv == 0)
    {
        return __funnelshift_r(in[lid], ((in[hid] >> (32 - remainder))) | (in[hid + 1] << (remainder)), remaining_shift);
    }
    else
    {
        return __funnelshift_r(in[lid], in[hid], remaining_shift);
    }
}

template <uint32_t num_tdbv>
inline __device__ uint32_t funnel_shifted_bits(const uint32_t  shift,
                                               const uint32_t  tdbv_id,
                                               const uint32_t* in)
{
    uint32_t lid = (tdbv_id + shift / 32) % num_tdbv;
    uint32_t hid = (lid + 1) % num_tdbv;
    uint32_t remaining_shift = shift % 32;
    return __funnelshift_r(in[lid], in[hid], remaining_shift);
}

#if 0
// Commenting out the following specialization as recent measurements
// did not show perf. benefits.
template <>
inline __device__ uint32_t funnel_shifted_bits<12>(const uint32_t  shift,
                                                   const uint32_t  tdbv_id,
                                                   const uint32_t* in)
{
    // For the special case of num_tdbv == 12, which corresponds only to Z=384,
    // lid prior to the mod is at most 2*(num_tdbv-1). This is because tdbv_id is
    // at most num_tdbv-1 and the maximum shift value is at most 383, so
    // shift / 32 is at most num_tdbv-1. Thus, in place of the mod from the generic
    // implementation, we need at most a single subtraction to shift lid into
    // the range [0, num_tdbv).
    uint32_t lid = (tdbv_id + shift / 32);
    if (lid >= 12) {
        lid -= 12;
    }
    // Alternate implementation to (lid + 1) % 12. It is known from above that
    // lid is in the range [0, 11], so lid == 11 will wrap to hid = 0 and all
    // other values of lid will map to hid = lid + 1.
    const uint32_t hid = (lid == 11) ? 0 : lid+1;
    uint32_t remaining_shift = shift % 32;
    return __funnelshift_r(in[lid], in[hid], remaining_shift);
}
#endif

inline __device__ uint32_t circular_shifted_bits(const uint32_t  shift,
                                                 const uint32_t  tdbv_id,
                                                 const uint32_t* in,
                                                 const uint32_t  Z)
{
    uint32_t id   = tdbv_id;
    uint32_t bits = in[id];

    uint32_t l_mask = (1 << (Z - shift)) - 1;
    uint32_t h_mask = ((1 << Z) - 1) ^ l_mask;

    uint32_t lsb = (bits >> shift) & l_mask;
    uint32_t msb = bits << (Z - shift) & h_mask;
    return msb | lsb;
}

template <typename DType, uint32_t Z>
inline __device__ DType rotated_bits(const uint32_t       shift,
                                     const uint32_t       tdbv_id,
                                     const uint32_t       in_offset,
                                     const uint32_t* in)
{
    constexpr int    remainder = (Z >= 32) ? (Z % 32) : (-Z);
    constexpr size_t elem_size = sizeof(DType) * 8;
    constexpr int    num_tdbv = (Z / elem_size + int(Z % elem_size != 0));

    in += in_offset;

    if constexpr(remainder > 0)
        return funnel_shifted_bits<num_tdbv>(shift, tdbv_id, in, remainder);
    else if constexpr(remainder == 0)
        return funnel_shifted_bits<num_tdbv>(shift, tdbv_id, in);
    else {
        // remainder < 0, so z_circ > 0
        const uint32_t z_circ = static_cast<uint32_t>(-remainder);
        return circular_shifted_bits(shift, tdbv_id, in, z_circ);
    }
}

template <typename DType, int row_base, bool accumulated, uint32_t Z, typename Block>
inline __device__ void block_multiply_in_bit(const int       BG,
                                             const uint32_t  col_base,
                                             const uint32_t  col_end,
                                             const uint32_t* in,
                                             uint32_t*       out,
                                             Block&          block,
                                             const uint32_t  num_rows)
{
    constexpr uint32_t tile_size = (Z % 32 == 0 && Z > 256) ? 16 : 8;
    constexpr size_t   elem_size = sizeof(DType) * 8;
    constexpr uint32_t num_tdbv = (Z / elem_size + int(Z % elem_size != 0));

    cg::thread_block_tile<tile_size> tile      = cg::tiled_partition<tile_size>(block);
    const uint32_t                        lane_id   = tile.thread_rank();
    const uint32_t                        tile_id   = block.thread_rank() / tile_size;
    const uint32_t                        num_tiles = block.size() / tile_size;

    for(uint32_t row = tile_id + row_base; row < num_rows; row += num_tiles)
    {
        // Each warp is in charge of different Z-sized data
        bg_CN_row_shift_info_t CNShift(row, Z, BG);

        for(uint32_t tdbv_id = lane_id; tdbv_id < num_tdbv; tdbv_id += tile_size)
        {
            const uint32_t deg = CNShift.row_degree;
            const uint32_t deg_max_even = 2 * (deg / 2);
            uint32_t val[2] = { 0, 0 };
            // Manually unroll by a factor of 2. Higher unrolling factors
            // increase the register count enough to reduce occupancy and
            // may not help helpful for rows with smal row_degree.
            for (uint32_t cid = 0; cid < deg_max_even; cid += 2) {
                const uint32_t col0 = CNShift.column_values[cid+0];
                const uint32_t col1 = CNShift.column_values[cid+1];

                if(col0 >= col_base && col0 < col_end)
                {
                    const uint32_t shift_value = CNShift.shift_values[cid+0];
                    val[0] ^= rotated_bits<DType, Z>(shift_value,
                                                  tdbv_id,
                                                  (col0 - col_base) * num_tdbv,
                                                  in);
                }
                if(col1 >= col_base && col1 < col_end)
                {
                    const uint32_t shift_value = CNShift.shift_values[cid+1];
                    val[1] ^= rotated_bits<DType, Z>(shift_value,
                                                  tdbv_id,
                                                  (col1 - col_base) * num_tdbv,
                                                  in);
                }
            }

            val[0] ^= val[1];

            // Handle the epilogue of up to one element
            if (deg_max_even < deg)
            {
                const uint32_t col = CNShift.column_values[deg_max_even];
                if(col >= col_base && col < col_end)
                {
                    const uint32_t shift_value = CNShift.shift_values[deg_max_even];
                    val[0] ^= rotated_bits<DType, Z>(shift_value,
                                                  tdbv_id,
                                                  (col - col_base) * num_tdbv,
                                                  in);
                }
            }

            uint32_t d_idx  = tdbv_id + row * num_tdbv;
            out[d_idx] = accumulated ? out[d_idx] ^ val[0] : val[0];
        }
    }
    __syncthreads();
}

////////////////////////////////////////////////////////////////////////
#if defined(__HIP_PLATFORM_AMD__)
// Large lifting sizes use one subgroup per a few row edges. Reduce partial
// words within the native wave before publishing the row to shared memory.
template<uint32_t Z>
__device__ void multiply_info_parallel_edges(int bg, uint32_t kb, const uint32_t* input,
                                               uint32_t* output, uint32_t rows)
{
    static_assert(Z % 32 == 0, "Parallel edge encoding requires whole 32-bit words");
    constexpr unsigned word_count = Z / 32;
    constexpr unsigned word_group = Z > 256 ? 16 : 8;
    const unsigned wave_size = warpSize;
    const unsigned groups = wave_size / word_group;
    const unsigned lane = threadIdx.x % wave_size;
    const unsigned word = lane % word_group;
    const unsigned edge_group = lane / word_group;

    for (unsigned row = threadIdx.x / wave_size; row < rows; row += blockDim.x / wave_size)
    {
        uint32_t partial = 0;
        if (word < word_count)
        {
            bg_CN_row_shift_info_t shifts(row, Z, bg);
            for (unsigned i = edge_group; i < shifts.row_degree; i += groups)
            {
                const unsigned col = shifts.column_values[i];
                if (col < kb)
                    partial ^= rotated_bits<uint32_t, Z>(shifts.shift_values[i], word, col * word_count, input);
            }
        }
        for (unsigned mask = word_group; mask < wave_size; mask *= 2)
            partial ^= __shfl_xor(partial, mask, wave_size);
        if (lane < word_count)
            output[row * word_count + word] = partial;
    }
    __syncthreads();
}
#endif

// ldpc_encode_in_bit_kernel()
template <typename DType, uint32_t Z, bool ParallelEdges, bool Prefilled = false, bool Replicated = false>
__device__ __forceinline__ void encodePdschCodeBlock(const ldpcEncodeDescr_t& desc, DType* sbuf, unsigned cb)
{
    if (blockIdx.y >= desc.num_TBs) return;

    const int                BG       = desc.BG;
    const int                Kb       = desc.Kb;
    const char               Htype    = desc.H_type;
    const bool               puncture = desc.puncture;
    const int                num_rows = desc.num_rows;

    constexpr int    remainder = (Z >= 32) ? (Z % 32) : (-Z);
    constexpr size_t elem_size = sizeof(DType) * 8;
    constexpr int    num_tdbv = (Z / elem_size + int(Z % elem_size != 0));

    DType*                  info_vec = sbuf;
    DType*                  d_or_m   = sbuf + num_tdbv * Kb;

    cg::thread_block block = cg::this_thread_block();

    int K_in_word = desc.input[blockIdx.y].layout().dimensions[0];
    int C_in_word = desc.input[blockIdx.y].layout().dimensions[1];

    // Each thread block processes different code blocks
    for(int c = cb; c < C_in_word; c += gridDim.x)
    {
        if constexpr (!Prefilled)
        {
            // Step 1. Load a code block segment into the on-chip SMEM
#if defined(__HIP_PLATFORM_AMD__)
            load_encode_words<Z>(desc.input[blockIdx.y], info_vec, c, Kb, K_in_word);
#else
            load_from_gmem_to_smem<DType, remainder>(Z,
                                                     desc.input[blockIdx.y],
                                                     info_vec,
                                                     c,
                                                     K_in_word,
                                                     block);
#endif
        }

#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (ParallelEdges)
            multiply_info_parallel_edges<Z>(BG, Kb, info_vec, d_or_m, num_rows);
        else
#endif
            block_multiply_in_bit<DType, 0, false, Z>(BG, 0, Kb, info_vec, d_or_m, block, num_rows);

        // Step 3. solve equations for main parity bits
        // Note that max value for Z is CUPHY_LDPC_MAX_LIFTING_SIZE=384 and so
        // with DType uint32_t, num_tdbv can be at most 12. So only part of a warp will execute
        // the if-clause below.
        if(threadIdx.x < num_tdbv)
        {
            auto mask = __activemask(); // Preserve all lanes on a 64-lane HIP wave.

            DType d_temp[3];
            int   tdbv_id = threadIdx.x;
            for(int i = 0; i < 3; i++)
            {
                d_temp[i] = d_or_m[tdbv_id + i * num_tdbv];
            }
            d_or_m[tdbv_id] ^= d_temp[1];
            d_or_m[tdbv_id] ^= d_temp[2];
            d_or_m[tdbv_id] ^= d_or_m[tdbv_id + 3 * num_tdbv]; // m1

            __syncwarp(mask); // Needed to avoid a potential RAW (read after write) hazard that can manifest
                              // when a different thread reads the same d_or_m shared memory location as part
                              // of the rotated_bits code than the thread that modified it above.
                              // For example, for Z = 384, thread 0 is the one modifying location &d_or_m[0],
                              // but both threads 0 and 11 can read from it below (BG=1, Htype == 3).

            if(Htype == 1)
            {
                DType m_shifted                = rotated_bits<DType, Z>(1,
                                                                 tdbv_id,
                                                                 0,
                                                                 d_or_m);

                __syncwarp(mask); // No hazard possible with current implementation, as any d_or_m shared memory location
                                  // read in rotated_bits will only be modified below by the same thread.
                                  // But adding to make code future-proof.
                d_or_m[tdbv_id + 1 * num_tdbv] = d_temp[0] ^ m_shifted;                                        // m2
                d_or_m[tdbv_id + 2 * num_tdbv] = d_temp[1] ^ d_or_m[tdbv_id + 1 * num_tdbv];                   // m3
                d_or_m[tdbv_id + 3 * num_tdbv] = d_temp[2] ^ d_or_m[tdbv_id] ^ d_or_m[tdbv_id + 2 * num_tdbv]; // m4
            }
            else if(Htype == 2)
            {
                constexpr int shift = 105 % Z;
                if constexpr(shift > 0)
                {
                    DType m_shifted = rotated_bits<DType, Z>(Z - shift,
                                                                     tdbv_id,
                                                                     0,
                                                                     d_or_m);
                    __syncwarp(mask); // Needed to avoid potential WAR (write after read) hazard for lifting sizes 52, 104, 208
                                      // which can occur when the same d_or_m shared memory location read in rotated_bits by one thread
                                      // is written to below by another thread.
                                      // For example, for Z = 52, threads 0 and 1 in the warp both read from location &d_or_m[0],
                                      // which will also be modified by thread 0. The __syncwarp ensures thread 1 reads the value before the write.
                    d_or_m[tdbv_id] = m_shifted; // m1
                }
                d_or_m[tdbv_id + 1 * num_tdbv] = d_temp[0] ^ d_or_m[tdbv_id];                      // m2
                d_or_m[tdbv_id + 3 * num_tdbv] = d_or_m[tdbv_id + 3 * num_tdbv] ^ d_or_m[tdbv_id]; // m4
                d_or_m[tdbv_id + 2 * num_tdbv] = d_temp[2] ^ d_or_m[tdbv_id + 3 * num_tdbv];       // m3
            }
            else if(Htype == 3)
            {
                DType m_shifted                = rotated_bits<DType, Z>(1,
                                                                 tdbv_id,
                                                                 0,
                                                                 d_or_m);

                __syncwarp(mask); // No hazard is possible with current implementation, but adding to make code future-proof.
                                  // Currently any d_or_m shared memory location read in rotated_bits will only be modified below by the same thread.
                d_or_m[tdbv_id + 1 * num_tdbv] = d_temp[0] ^ m_shifted;                                        // m2
                d_or_m[tdbv_id + 2 * num_tdbv] = d_temp[1] ^ d_or_m[tdbv_id] ^ d_or_m[tdbv_id + 1 * num_tdbv]; // m3
                d_or_m[tdbv_id + 3 * num_tdbv] = d_temp[2] ^ d_or_m[tdbv_id + 2 * num_tdbv];                   // m4
            }
            else
            {
                DType m_shifted                = rotated_bits<DType, Z>(Z - 1,
                                                                 tdbv_id,
                                                                 0,
                                                                 d_or_m);
                __syncwarp(mask); // Needed to avoid a potential WAR (write after read) hazard
                                  // which can occur when the same d_or_m shared memory location read in rotated_bits by one thread
                                  // is written to below by another thread.
                                  // For example, for Z = 352, threads 2 and 3 in the warp both read from location &d_or_m[2],
                                  // which will also be modified by thread 2. The __syncwarp ensures thread 3 reads the value before the write.
                d_or_m[tdbv_id]                = m_shifted;                                        // m1
                d_or_m[tdbv_id + 1 * num_tdbv] = d_temp[0] ^ d_or_m[tdbv_id];                      // m2
                d_or_m[tdbv_id + 2 * num_tdbv] = d_temp[1] ^ d_or_m[tdbv_id + 1 * num_tdbv];       // m3
                d_or_m[tdbv_id + 3 * num_tdbv] = d_or_m[tdbv_id + 3 * num_tdbv] ^ d_or_m[tdbv_id]; // m4
            }
        }

        __syncthreads();

        // Step 4. block multiply to get other parity bits
        block_multiply_in_bit<DType, 4, true, Z>(BG,
                                                 Kb,
                                                 Kb + 4,
                                                 d_or_m,
                                                 d_or_m,
                                                 block,
                                                 num_rows);

        int punctured_nodes = puncture ? CUPHY_LDPC_NUM_PUNCTURED_NODES : 0;
        int N_in_word       = div_round_up(((Kb + num_rows - punctured_nodes) * Z), 32u); // LDPC's per CB size in uint32_t elements

        // Step 5. Store the resulting code block segment from the on-chip SMEM to GMEM
#if defined(__HIP_PLATFORM_AMD__)
        if (!Replicated || blockIdx.z == 0)
            store_encode_words<Z>(desc.output[blockIdx.y], sbuf, c, Kb + num_rows, puncture);
#else
        store_from_smem_to_gmem<DType, remainder>(Z,
                                                  num_tdbv,
                                                  desc.output[blockIdx.y],
                                                  sbuf,
                                                  c,
                                                  N_in_word,
                                                  puncture,
                                                  block);
#endif
    }
}

template<typename DType, uint32_t Z, bool ParallelEdges = false>
__global__ void ldpc_encode_in_bit_kernel(const __grid_constant__ ldpcEncodeDescr_t desc)
{
    extern __shared__ DType sbuf[];
    encodePdschCodeBlock<DType, Z, ParallelEdges>(desc, sbuf, blockIdx.x);
}

#if defined(__HIP_PLATFORM_AMD__)
// Single CB, RV0, no circular-buffer wrap, contiguous PRBs, full data symbols.
// Each QPSK tile rebuilds the CB in LDS and writes its own resource elements.
template<uint32_t Z>
__global__ void pdsch_single_cb_qpsk_kernel(const __grid_constant__ crcEncodeDescr_t crc_desc,
                                           const __grid_constant__ ldpcEncodeDescr_t ldpc_desc,
                                           const pdschDmrsDescr_t* dmrs_desc)
{
    constexpr unsigned threads = PDSCH_FUSED_ENCODE_THREADS;
    const auto& tb = crc_desc.d_tbPrmsArray[0];
    const unsigned qam_tiles = (tb.max_REs + threads - 1) / threads;
    if (blockIdx.z >= qam_tiles)
    {
        pdsch_device::pdschDmrsTile<false, __half2>(dmrs_desc, 0, blockIdx.z - qam_tiles);
        return;
    }

    extern __shared__ uint32_t sbuf[];
    crc::buildPdschCodeBlock<true, true>(crc_desc, sbuf, blockIdx.x);
    __syncthreads();
    encodePdschCodeBlock<uint32_t, Z, true, true, true>(ldpc_desc, sbuf, blockIdx.x);
    __syncthreads();

    constexpr unsigned qams_per_gold_word = 16;
    __shared__ uint32_t gold[threads / qams_per_gold_word];
    if (threadIdx.x < threads / qams_per_gold_word)
    {
        const unsigned word = blockIdx.z * (threads / qams_per_gold_word) + threadIdx.x;
        gold[threadIdx.x] = tb.cinit == 0 ? GOLD_1_SEQ_LUT[word] : descrambling::gold32(tb.cinit, word * 32);
    }
    __syncthreads();
    const unsigned qam = blockIdx.z * threads + threadIdx.x;
    if (qam >= tb.max_REs)
        return;

    // RV0 starts at the first unpunctured word. Skip the filler interval in each interleaved bit plane.
    const uint32_t* encoded = sbuf + CUPHY_LDPC_NUM_PUNCTURED_NODES * (Z / 32);
    const unsigned filler_start = tb.K - CUPHY_LDPC_NUM_PUNCTURED_NODES * Z - tb.F;
    const auto bit = [&](unsigned index) {
        const unsigned position = index < filler_start ? index : index + tb.F;
        return (encoded[position >> 5] >> (position & 31)) & 1u;
    };
    const unsigned bits = (bit(qam) | (bit(tb.max_REs + qam) << 1)) ^
                          (gold[threadIdx.x / qams_per_gold_word] >> (2 * (threadIdx.x % qams_per_gold_word)));
    const auto& dmrs = dmrs_desc->dmrs_params[0];
    const unsigned re_per_symbol = dmrs.num_Rbs * CUPHY_N_TONES_PER_PRB;
    const unsigned symbol = (dmrs.data_sym_loc >> (4 * (qam / re_per_symbol))) & 15;
    const unsigned layer = calculate_layer_id(dmrs.port_ids[0], dmrs.n_scid, dmrs.nlAbove16);
    const unsigned destination = (layer * OFDM_SYMBOLS_PER_SLOT + symbol) * dmrs.num_BWP_PRBs * CUPHY_N_TONES_PER_PRB +
                                 dmrs.start_Rb * CUPHY_N_TONES_PER_PRB + qam % re_per_symbol;
    const float scale = 0.707106781186547f * dmrs.beta_qam;
    reinterpret_cast<__half2*>(dmrs.cell_output_tensor_addr)[destination] =
        make_complex<__half2>::create((bits & 1) ? -scale : scale, (bits & 2) ? -scale : scale);
}

struct PdschCodeBlockREs
{
    unsigned first;
    unsigned count;
};

__device__ __forceinline__ PdschCodeBlockREs pdschCodeBlockREs(const PdschPerTbParams& tb, unsigned cb)
{
    const unsigned quotient = tb.max_REs / tb.num_CBs;
    const unsigned split = tb.num_CBs - tb.max_REs % tb.num_CBs;
    const unsigned count = quotient + (cb >= split);
    const unsigned first = cb * count - (cb >= split ? split : 0);
    return {first, count};
}

// RV0, one lane per 64-QAM symbol. A code block contributes an integral number
// of three-layer resource elements; the six interleaver columns are in LDS.
template<unsigned Z>
__device__ void mapThreeLayerQam64(const PdschPerTbParams& tb, const PdschDmrsParams& dmrs,
                                  const uint32_t* encoded, unsigned cb)
{
    const auto range = pdschCodeBlockREs(tb, cb);
    const unsigned symbols = 3 * range.count;
    const unsigned filler_start = tb.K - CUPHY_LDPC_NUM_PUNCTURED_NODES * Z - tb.F;
    const unsigned tones = dmrs.num_Rbs * CUPHY_N_TONES_PER_PRB;
    const unsigned pitch = dmrs.num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
    auto* output = reinterpret_cast<__half2*>(dmrs.cell_output_tensor_addr);
    // A six-bit label can straddle a word boundary. Cache each aligned word the
    // CB needs when the scrambling seed is nonzero.
    constexpr unsigned max_gold_words = (2 * PDSCH_QAM64_THREADS * 6) / 32 + 1;
    __shared__ uint32_t gold_cache[max_gold_words];
    const unsigned first_word = 18 * range.first / 32;
    if (tb.cinit != 0)
    {
        const unsigned end_word = (18 * range.first + 6 * symbols + 31) / 32;
        for (unsigned word = first_word + threadIdx.x; word < end_word; word += blockDim.x)
            gold_cache[word - first_word] = descrambling::gold32(tb.cinit, word * 32);
    }
    // Publish both the encoded LDS words and the aligned scrambling words.
    __syncthreads();
    // Only the winning CRC CTA encodes the last CB, including all its symbols.
    const unsigned tiles = cb + 1 == tb.num_CBs ? 1 : gridDim.z;
    for (unsigned symbol = blockIdx.z * blockDim.x + threadIdx.x; symbol < symbols; symbol += blockDim.x * tiles)
    {
        unsigned label = 0;
#pragma unroll
        for (unsigned column = 0; column < 6; ++column)
        {
            unsigned bit = column * symbols + symbol;
            bit += bit >= filler_start ? tb.F : 0;
            label |= ((encoded[bit / 32] >> (bit % 32)) & 1u) << column;
        }
        const unsigned index = 3 * range.first + symbol;
        const unsigned offset = 6 * index;
        // gold32 starts at the containing word even when its bit offset is unaligned.
        const auto gold_word = [&](unsigned word) {
            return tb.cinit == 0 ? GOLD_1_SEQ_LUT[word] : gold_cache[word - first_word];
        };
        const unsigned shift = offset % 32;
        unsigned gold = gold_word(offset / 32) >> shift;
        if (shift > 32 - 6)
            gold |= gold_word(offset / 32 + 1) << (32 - shift);

        label = (label ^ gold) & 63u;
        const unsigned re = index / 3;
        const unsigned sym = (dmrs.data_sym_loc >> (4 * (re / tones))) & 15;
        const unsigned layer = calculate_layer_id(dmrs.port_ids[index % 3], dmrs.n_scid, dmrs.nlAbove16);
        const unsigned dst = (sym + layer * OFDM_SYMBOLS_PER_SLOT) * pitch +
                             dmrs.start_Rb * CUPHY_N_TONES_PER_PRB + re % tones;
        output[dst] = make_complex<__half2>::create(
            pdsch_qam::rev_qam_64[pdsch_qam::map_index_6bits(label)] * dmrs.beta_qam,
            pdsch_qam::rev_qam_64[pdsch_qam::map_index_6bits(label >> 1)] * dmrs.beta_qam);
    }
}

// Each thread maps one resource element on four layers. The interleaver takes
// four adjacent bits from each column, and scrambling uses one word per RE.
template<unsigned Z>
__device__ void mapFourLayerQam256(const PdschPerTbParams& tb, const PdschDmrsParams& dmrs,
                                   const uint32_t* encoded, unsigned cb)
{
    const auto range = pdschCodeBlockREs(tb, cb);
    const unsigned count = range.count;
    const unsigned first = range.first;
    const unsigned fillerStart = tb.K - CUPHY_LDPC_NUM_PUNCTURED_NODES * Z - tb.F;
    const unsigned tones = dmrs.num_Rbs * CUPHY_N_TONES_PER_PRB;
    const unsigned pitch = dmrs.num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
    auto* output = reinterpret_cast<__half2*>(dmrs.cell_output_tensor_addr);
    for (unsigned re = threadIdx.x; re < count; re += blockDim.x)
    {
        unsigned groups[8];
#pragma unroll
        for (unsigned column = 0; column < 8; ++column)
        {
            unsigned bit = (column * count + re) * 4;
            if (bit >= fillerStart)
                bit += tb.F;
            groups[column] = encoded[bit >> 5] >> (bit & 31);
        }
        const unsigned spatial = first + re;
        const unsigned gold = tb.cinit == 0 ? GOLD_1_SEQ_LUT[spatial] : descrambling::gold32(tb.cinit, spatial * 32);
        const unsigned symbol = (dmrs.data_sym_loc >> (4 * (spatial / tones))) & 15;
        const unsigned destination = symbol * pitch + dmrs.start_Rb * CUPHY_N_TONES_PER_PRB + spatial % tones;
#pragma unroll
        for (unsigned layer = 0; layer < 4; ++layer)
        {
            unsigned bits = 0;
#pragma unroll
            for (unsigned column = 0; column < 8; ++column)
                bits |= ((groups[column] >> layer) & 1u) << column;
            bits ^= (gold >> (8 * layer)) & 255u;
            const unsigned physical = calculate_layer_id(dmrs.port_ids[layer], dmrs.n_scid, dmrs.nlAbove16);
            output[destination + physical * OFDM_SYMBOLS_PER_SLOT * pitch] = make_complex<__half2>::create(
                pdsch_qam::rev_qam_256[pdsch_qam::map_index_8bits(bits)] * dmrs.beta_qam,
                pdsch_qam::rev_qam_256[pdsch_qam::map_index_8bits(bits >> 1)] * dmrs.beta_qam);
        }
    }
}

// Every participant publishes its partial CRC before incrementing the count.
// The last block acquires all contributions and continues with the final CB.
__device__ bool reducePdschTbCrc(const crcEncodeDescr_t& desc, unsigned bytes, unsigned blocks,
                                uint32_t* scratch)
{
    const unsigned words = (bytes + 6) / 4;
    const unsigned shift = 4 * words - (bytes + 3);
    uint32_t part = 0;
    for (unsigned word = blockIdx.x * blockDim.x + threadIdx.x; word < words; word += blocks * blockDim.x)
        part ^= crc::pdschTbCrcWord<true>(desc.d_inputTransportBlocks, bytes, word, words, shift,
                                          desc.reverseBytes, crc::G_CRC_24_A);
    part = crc::xorReductionWarpShared<uint32_t>(part, scratch);
    __shared__ bool last;
    if (threadIdx.x == 0)
    {
        uint32_t* state = desc.d_tbCRCs;
        __hip_atomic_fetch_xor(state, desc.reverseBytes ? __brev(part) >> 8 : part,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned prior = __hip_atomic_fetch_add(state, 1u << 24, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last = (prior >> 24) + 1 == blocks;
        if (last)
            __hip_atomic_fetch_and(state, 0xffffffu, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    return last;
}

template<uint32_t Z, bool FoldTbCrc, unsigned MappedLayers = 0>
__global__ void pdsch_crc_ldpc_kernel(const __grid_constant__ crcEncodeDescr_t crc_desc,
                                      const __grid_constant__ ldpcEncodeDescr_t ldpc_desc,
                                      const pdschDmrsDescr_t* dmrs_desc)
{
    const auto code_blocks = crc_desc.d_tbPrmsArray[0].num_CBs;
    extern __shared__ uint32_t sbuf[];
    unsigned cb = blockIdx.x;
    if constexpr (MappedLayers != 0)
    {
        const unsigned bytes = crc_desc.d_tbPrmsArray[0].tbSize;
        const unsigned blocks = pdschTbCrcBlocks(bytes, blockDim.x);
        if (blockIdx.x < blocks)
        {
            if ((MappedLayers == 3 && blockIdx.z != 0) || !reducePdschTbCrc(crc_desc, bytes, blocks, sbuf))
                return;
            cb = code_blocks - 1;
        }
        else
        {
            cb = blockIdx.x - blocks;
            if (cb >= code_blocks - 1)
            {
                if (MappedLayers != 3 || blockIdx.z == 0)
                    pdsch_device::pdschDmrsTile<false, __half2>(dmrs_desc, 0, cb - (code_blocks - 1));
                return;
            }
        }
    }
    else if (cb >= code_blocks)
    {
        pdsch_device::pdschDmrsTile<false, __half2>(dmrs_desc, 0, blockIdx.x - code_blocks);
        return;
    }

    // Only the last code block consumes the TB CRC. For short, segmented
    // TBs this CTA can reduce all words while the other CTAs encode.
    if constexpr (FoldTbCrc)
    {
        if (blockIdx.x + 1 == code_blocks)
        {
            const unsigned bytes = crc_desc.d_tbPrmsArray[0].tbSize;
            const unsigned padded_bytes = bytes + 3; // reserved TB CRC field
            const unsigned words = (padded_bytes + 3) / 4;
            const unsigned shift_bytes = words * 4 - padded_bytes;
            uint32_t part = 0;
            for (unsigned word = threadIdx.x; word < words; word += blockDim.x)
                part ^= crc::pdschTbCrcWord<true>(crc_desc.d_inputTransportBlocks, bytes, word,
                                                  words, shift_bytes, crc_desc.reverseBytes, crc::G_CRC_24_A);
            part = crc::xorReductionWarpShared<uint32_t>(part, sbuf);
            if (threadIdx.x == 0)
                atomicXor(crc_desc.d_tbCRCs, crc_desc.reverseBytes ? __brev(part) >> 8 : part);
            __syncthreads();
        }
    }
    crc::buildPdschCodeBlock<true, MappedLayers == 3>(crc_desc, sbuf, cb);
    __syncthreads();
    encodePdschCodeBlock<uint32_t, Z, true, true, MappedLayers == 3>(ldpc_desc, sbuf, cb);
    if constexpr (MappedLayers != 0)
    {
        const auto* encoded = sbuf + CUPHY_LDPC_NUM_PUNCTURED_NODES * (Z / 32);
        if constexpr (MappedLayers == 3)
            mapThreeLayerQam64<Z>(crc_desc.d_tbPrmsArray[0], dmrs_desc->dmrs_params[0], encoded, cb);
        else
        {
            __syncthreads();
            mapFourLayerQam256<Z>(crc_desc.d_tbPrmsArray[0], dmrs_desc->dmrs_params[0], encoded, cb);
        }
    }
}
#endif

char get_H_type(int BG, int iLS)
{
    char H_type[2][8] =
        {
            {3, 3, 3, 3, 3, 3, 2, 3},
            {4, 4, 4, 1, 4, 4, 4, 1}};
    return H_type[BG - 1][iLS];
}

////////////////////////////////////////////////////////////////////////
// get_encode_cta_size()
int get_encode_cta_size(int Z, int num_rows)
{
    // Parity nodes / rows are divided among tiles where tiles are groups of
    // either 8 or 16 threads.
    const int tile_size = (Z % 32 == 0 && Z > 256) ? 16 : 8;
    const int min_num_threads = num_rows * tile_size;
    if (min_num_threads <= 64) {
        return 64;
    } else if (min_num_threads <= 128) {
        return 128;
    } else {
        return 256;
    }
}

} // namespace ldpc

#if defined(__HIP_PLATFORM_AMD__)
template<unsigned Z>
static void* fusedPdschKernel(bool fold_tb_crc, unsigned qpsk_tiles, unsigned mapped_layers)
{
    if (qpsk_tiles)
        return reinterpret_cast<void*>(ldpc::pdsch_single_cb_qpsk_kernel<Z>);
    if (mapped_layers == 3)
        return reinterpret_cast<void*>(ldpc::pdsch_crc_ldpc_kernel<Z, false, 3>);
    if (mapped_layers == 4)
        return reinterpret_cast<void*>(ldpc::pdsch_crc_ldpc_kernel<Z, false, 4>);
    return fold_tb_crc ? reinterpret_cast<void*>(ldpc::pdsch_crc_ldpc_kernel<Z, true>)
                       : reinterpret_cast<void*>(ldpc::pdsch_crc_ldpc_kernel<Z, false>);
}

bool setupPdschFusedEncode(CUDA_KERNEL_NODE_PARAMS& node, void** args,
                           crcEncodeDescr_t& raw_crc,
                           const cuphyCrcEncodeLaunchConfig& crc,
                           const cuphyLDPCEncodeLaunchConfig& enc, const PdschPerTbParams& tb,
                           const cuphyPdschDmrsLaunchConfig& dmrs, bool fold_tb_crc, unsigned qpsk_tiles, unsigned work_per_cb)
{
    const auto& cb = crc.m_kernelNodeParams[1];
    const auto& ld = enc.m_kernelNodeParams;
    const auto& dmrs_node = dmrs.m_kernelNodeParams;
    if (cb.gridDimX != ld.gridDimX || cb.gridDimY != 1 || ld.gridDimY != 1 || dmrs_node.gridDimY != 1)
        return false;

    cudaFunction_t kernel{};
    cudaError_t status;
    MemtraceDisableScope md;
    const unsigned mapped_layers = work_per_cb ? tb.Nl : 0;
#define PDSCH_FUSED_Z(Z) \
    case Z: \
        status = cudaGetFuncBySymbol(&kernel, fusedPdschKernel<Z>(fold_tb_crc, qpsk_tiles, mapped_layers)); \
        break;
    switch (tb.Zc)
    {
        PDSCH_FUSED_Z(256)
        PDSCH_FUSED_Z(320)
        PDSCH_FUSED_Z(352)
        PDSCH_FUSED_Z(384)
        default: return false;
    }
#undef PDSCH_FUSED_Z
    if (status != cudaSuccess)
        return false;

    static_assert(PDSCH_FUSED_ENCODE_THREADS >= pdsch_device::DMRS_TILE_THREADS);
    constexpr unsigned wave = 64;
    const unsigned encode_threads = fold_tb_crc ? PDSCH_FOLDED_TB_THREADS : PDSCH_FUSED_ENCODE_THREADS;
    unsigned threads = encode_threads;
    if (mapped_layers == 3)
        threads = PDSCH_QAM64_THREADS;
    else if (mapped_layers == 4)
        threads = ((std::max<unsigned>(work_per_cb, pdsch_device::DMRS_TILE_THREADS) + wave - 1) / wave) * wave;
    args[0] = &raw_crc;
    args[1] = ld.kernelParams[0];
    args[2] = dmrs_node.kernelParams[0];
    node = ld;
    node.func = kernel;
    if (qpsk_tiles)
        node.gridDimZ = qpsk_tiles + dmrs_node.gridDimX;
    else
        node.gridDimX += dmrs_node.gridDimX;
    if (mapped_layers == 3)
        node.gridDimZ = (work_per_cb + threads - 1) / threads;
    if (work_per_cb)
        node.gridDimX += pdschTbCrcBlocks(tb.tbSize, threads) - 1;
    node.blockDimX = threads;
    node.sharedMemBytes = std::max(crc::pdschCodeBlockCrcSharedBytes(threads), ld.sharedMemBytes);
    node.kernelParams = args;
    return true;
}
#endif

cuphyStatus_t CUPHYWINAPI cuphySetupLDPCEncode(cuphyLDPCEncodeLaunchConfig_t ldpcEncodeLaunchConfig,
                                               cuphyTensorDescriptor_t       inDesc,
                                               void*                         inAddr,
                                               cuphyTensorDescriptor_t       outDesc,
                                               void*                         outAddr,
                                               int                           BG,
                                               int                           Z,
                                               uint8_t                       puncture,
                                               int                           max_parity_nodes,
                                               int                           max_rv,
                                               uint8_t                       batching,
                                               int                           batched_TBs,
                                               void**                        inBatchedAddr,
                                               void**                        outBatchedAddr,
                                               void*                         h_workspace,
                                               void*                         d_workspace,
                                               void*                         cpu_desc,
                                               void*                         gpu_desc,
                                               uint8_t                       enable_desc_async_copy,
                                               cudaStream_t                  strm)
{
    if((max_rv < 0) || (max_rv > 3))
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if(batching && ((batched_TBs < 1) || (batched_TBs > PDSCH_MAX_UES_PER_CELL_GROUP)))
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if(batching && ((inBatchedAddr == nullptr) || (outBatchedAddr == nullptr)))
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if ((h_workspace == nullptr) || (d_workspace == nullptr))
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    tensor_pair in_pair(static_cast<const tensor_desc&>(*inDesc), (batching == 0) ? inAddr : inBatchedAddr[0]);
    tensor_pair out_pair(static_cast<const tensor_desc&>(*outDesc), (batching == 0) ? outAddr: outBatchedAddr[0]);

    const tensor_desc& in_desc  = in_pair.first.get();
    const tensor_desc& out_desc = out_pair.first.get();

    if(out_desc.layout().rank() > 2 || in_desc.layout().rank() > 2)
    {
        return CUPHY_STATUS_UNSUPPORTED_RANK;
    }

    if(in_desc.type() != CUPHY_BIT || out_desc.type() != CUPHY_BIT)
    {
        return CUPHY_STATUS_UNSUPPORTED_TYPE;
    }

    if(BG < 1 || BG > 2)
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    int iLS = set_from_Z(Z);

    if(iLS == -1)
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }

    char H_type = ldpc::get_H_type(BG, iLS);

    /* If the optimize_nrows flag is set, the LDPC encoder will compute a subset of parity nodes (max_parity_nodes).
       This optimization is only valid for redundancy version 0.
       Setting max_parity_nodes to 0, when calling the encode function, will compute all parity nodes.
    */
    int  orig_num_rows  = (BG == 1) ? CUPHY_LDPC_MAX_BG1_PARITY_NODES : CUPHY_LDPC_MAX_BG2_PARITY_NODES;
    bool optimize_nrows = ((max_rv == 0) && (max_parity_nodes != 0) && (max_parity_nodes < orig_num_rows));

    const int num_rows      = (optimize_nrows) ? max_parity_nodes : orig_num_rows;
    /* smem_num_rows should take into consideration the punctured nodes too, if puncturing is enabled,
       to avoid illegal shared memory read in the store_from_smem_to_gmem() function in ldpc_load_store.cuh.
       Furthermore, the d_or_m shared mem array in the LDPC encoder has a minimum size of 4 * num_tdbv where
       the num_tdbv multipler is (Z / 32 + int(Z % 32 != 0). smem_num_rows covers this memory segment,
       so enforce, with a check, that it has a minimum value of 4 (CUPHY_LDPC_MIN_PARITY_NODES). It may otherwise have a value less than 4 in cases where
       max_parity_nodes is less than four without puncturing or less than two with puncturing.
       The check also protects against the user passing a negative max_parity_nodes value.
    */
    const int smem_num_rows = num_rows + (puncture ? CUPHY_LDPC_NUM_PUNCTURED_NODES : 0);
    if (smem_num_rows < CUPHY_LDPC_MIN_PARITY_NODES)
    {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }


    tensor_layout_any inWordLayout = word_layout_from_bit_layout(in_desc.layout());
#if 0
    LDPC_output_t     input(in_pair.second,
                        LDPC_output_t::layout_t(inWordLayout.dimensions.begin(),
                                                inWordLayout.strides.begin() + 1));
#endif
    tensor_layout_any  outWordLayout = word_layout_from_bit_layout(out_desc.layout());
#if 0
    LDPC_output_t      output(out_pair.second,
                         LDPC_output_t::layout_t(outWordLayout.dimensions.begin(),
                                                 outWordLayout.strides.begin() + 1));
#endif
    ldpcEncodeDescr_t& desc = *(static_cast<ldpcEncodeDescr_t*>(cpu_desc));
    desc.BG                 = BG;
    // FIXME: should KB be renamed to something else? The way it is used in the code is not spec compliant
    desc.Kb                 = BG == 1 ? CUPHY_LDPC_BG1_INFO_NODES : CUPHY_LDPC_MAX_BG2_INFO_NODES;
    desc.Z                  = Z;
    desc.puncture           = puncture;
    desc.H_type             = H_type;
    desc.num_rows           = num_rows;
    desc.num_TBs            = (batching == 0) ? 1 : batched_TBs;
    LDPC_output_t* h_input  = (LDPC_output_t*)h_workspace;
    LDPC_output_t* h_output = (LDPC_output_t*)h_workspace + desc.num_TBs;
    if (batching == 0) {
        h_input[0]          = LDPC_output_t(inAddr,
                                            LDPC_output_t::layout_t(inWordLayout.dimensions.begin(),
                                                                    inWordLayout.strides.begin() + 1));
        h_output[0]         = LDPC_output_t(outAddr,
                                            LDPC_output_t::layout_t(outWordLayout.dimensions.begin(),
                                                                    outWordLayout.strides.begin() + 1));
    } else {
        for (int cnt = 0; cnt < batched_TBs; cnt++)
        {
            h_input[cnt]   = LDPC_output_t(inBatchedAddr[cnt],
                                           LDPC_output_t::layout_t(inWordLayout.dimensions.begin(),
                                                                   inWordLayout.strides.begin() + 1));
            h_output[cnt]  = LDPC_output_t(outBatchedAddr[cnt],
                                           LDPC_output_t::layout_t(outWordLayout.dimensions.begin(),
                                                                   outWordLayout.strides.begin() + 1));
        }
    }
    desc.input  = (LDPC_output_t*)d_workspace;
    desc.output = (LDPC_output_t*)d_workspace +  desc.num_TBs;

    // Optional descriptor copy to GPU memory
    // When running as part of a pipeline, it's better to do a single copy of all descriptors in the pipeline.
    if(enable_desc_async_copy)
    {
        // Copy part of the workspace at a time
        CUDA_CHECK(cudaMemcpyAsync(d_workspace, h_workspace, 2 * desc.num_TBs * sizeof(LDPC_output_t), cudaMemcpyHostToDevice, strm));
        CUDA_CHECK(cudaMemcpyAsync(gpu_desc, cpu_desc, sizeof(ldpcEncodeDescr_t), cudaMemcpyHostToDevice, strm));
    }

    ldpcEncodeLaunchConfig->m_desc = static_cast<ldpcEncodeDescr_t*>(gpu_desc);

    int  C_in_word = h_input[0].layout().dimensions[1];
    dim3 blocks(C_in_word, desc.num_TBs, 1);
    dim3 block_size(ldpc::get_encode_cta_size(Z, num_rows), 1, 1);
#if defined(__HIP_PLATFORM_AMD__)
    // BW100 (gfx936) measurements across both base graphs, Z=2..384 and
    // code-block batches of 1..256. The smallest lifting factor needs fewer
    // threads when a large batch is resident; large Z benefits from 1024
    // threads until the batch reaches 256 code blocks.
    block_size.x = C_in_word >= 256 ? (Z == 2 ? 256 : 512) :
                   (Z >= 288 ? 1024 : 512);
#endif
    // We use a __grid_constant__ kernel parameter, so we pass the CPU descriptor and
    // its fields will be copied to constant memory.
    ldpcEncodeLaunchConfig->m_kernelArgs[0]                 = cpu_desc;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.extra        = nullptr;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.kernelParams = &(ldpcEncodeLaunchConfig->m_kernelArgs[0]);

    ldpcEncodeLaunchConfig->m_kernelNodeParams.blockDimX = block_size.x;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.blockDimY = block_size.y;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.blockDimZ = block_size.z;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.gridDimX  = blocks.x;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.gridDimY  = blocks.y;
    ldpcEncodeLaunchConfig->m_kernelNodeParams.gridDimZ  = blocks.z;
    //printf("grid {%d, %d, %d}\n", blocks.x, blocks.y, blocks.z);

    cudaFunction_t ldpc_device_function = nullptr;

    if (Z >= 32)
    {
        constexpr size_t elem_size = sizeof(uint32_t) * 8;
        ldpcEncodeLaunchConfig->m_kernelNodeParams.sharedMemBytes = ((Z / 32 + int(Z % 32 != 0)) * (desc.Kb + smem_num_rows) * sizeof(int)) +
            (Z / elem_size + int(Z % elem_size != 0));
    }
    else
    {
        // The original shared memory size was:
        //   (desc.Kb + smem_num_rows + 1) * sizeof(int)
        // but there were cases (e.g. with Z=7) where more words than that would be read from shared
        // memory. These additional reads were to extract bits needed to fill out the last bits of the
        // last 32 bit word, but these bits are not ultimately used if they are not valid bits. To avoid
        // out-of-bounds reads, we compute the number of input words that will be read to generate the
        // expected number of output bits. We then set the shared memory allocation to the maximum of
        // this value and the original shared memory allocation value. It would likely be cleaner to
        // terminate the loop that generates the output words once the expected number of bits have been
        // read, but that would involve a bigger change to small_store_from_smem_to_gmem that will
        // require validation. We currently do not zero-initialize all of shared memory, so some of the
        // final reads may be from unitialized memory. These bits are ultimately unused, but if necessary
        // we can pass the shared memory allocation to the kernel and zero-initialize at least the epilouge
        // portion at the beginning of the kernel.
        const int output_bits = 32 * (((desc.Kb + num_rows - puncture) * Z + 31) / 32);
        const int input_words = (puncture ? CUPHY_LDPC_NUM_PUNCTURED_NODES : 0) + ((output_bits + Z - 1) / Z);
        ldpcEncodeLaunchConfig->m_kernelNodeParams.sharedMemBytes = std::max(
            input_words * sizeof(int), (desc.Kb + smem_num_rows + 1) * sizeof(int));
    }
    #define LDPC_Z_CASE(_Z) \
        case _Z: \
            { \
                MemtraceDisableScope md; \
                CUDA_CHECK(cudaGetFuncBySymbol(&ldpc_device_function, reinterpret_cast<void*>(ldpc::ldpc_encode_in_bit_kernel<uint32_t, _Z>))); \
            } \
            break;
    switch (Z)
    {
        LDPC_Z_CASE(2)
        LDPC_Z_CASE(3)
        LDPC_Z_CASE(4)
        LDPC_Z_CASE(5)
        LDPC_Z_CASE(6)
        LDPC_Z_CASE(7)
        LDPC_Z_CASE(8)
        LDPC_Z_CASE(9)
        LDPC_Z_CASE(10)
        LDPC_Z_CASE(11)
        LDPC_Z_CASE(12)
        LDPC_Z_CASE(13)
        LDPC_Z_CASE(14)
        LDPC_Z_CASE(15)
        LDPC_Z_CASE(16)
        LDPC_Z_CASE(18)
        LDPC_Z_CASE(20)
        LDPC_Z_CASE(22)
        LDPC_Z_CASE(24)
        LDPC_Z_CASE(26)
        LDPC_Z_CASE(28)
        LDPC_Z_CASE(30)
        LDPC_Z_CASE(32)
        LDPC_Z_CASE(36)
        LDPC_Z_CASE(40)
        LDPC_Z_CASE(44)
        LDPC_Z_CASE(48)
        LDPC_Z_CASE(52)
        LDPC_Z_CASE(56)
        LDPC_Z_CASE(60)
        LDPC_Z_CASE(64)
        LDPC_Z_CASE(72)
        LDPC_Z_CASE(80)
        LDPC_Z_CASE(88)
        LDPC_Z_CASE(96)
        LDPC_Z_CASE(104)
        LDPC_Z_CASE(112)
        LDPC_Z_CASE(120)
        LDPC_Z_CASE(128)
        LDPC_Z_CASE(144)
        LDPC_Z_CASE(160)
        LDPC_Z_CASE(176)
        LDPC_Z_CASE(192)
        LDPC_Z_CASE(208)
        LDPC_Z_CASE(224)
        LDPC_Z_CASE(240)
        LDPC_Z_CASE(256)
        LDPC_Z_CASE(288)
        LDPC_Z_CASE(320)
        LDPC_Z_CASE(352)
        LDPC_Z_CASE(384)
        default:
            return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    #undef LDPC_Z_CASE

    ldpcEncodeLaunchConfig->m_kernelNodeParams.func = ldpc_device_function;
    return CUPHY_STATUS_SUCCESS;
}
