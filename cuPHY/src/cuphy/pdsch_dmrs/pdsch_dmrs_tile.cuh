/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "cuphy.h"
#include "cuphy_api.h"
#include "cuphy_internal.h"
#include "descrambling.hpp"
#include "descrambling.cuh"
#include "math_utils.cuh"
#include "csirs.cuh"
#include "pdsch_dmrs.hpp"

namespace pdsch_device
{
using namespace cuphy_i;

template<bool enablePrecoding, typename Tcomplex, typename Tscalar=typename scalar_from_complex<Tcomplex>::type>
__device__ __forceinline__ void pdschDmrsTile(const pdschDmrsDescr_t* p_desc, int TB_id, int tile)
{

    const pdschDmrsDescr_t& desc = *p_desc;
    const PdschDmrsParams* params = desc.dmrs_params;
    //const int num_TBs = desc.num_TBs; // The grid's y dim is num_TBs * MAX_DL_LAYERS_PER_TB. Reading from desc. not currently needed.

    // Let each blockIdx.y be: TB_id * num_layers + layer_id;

    Tcomplex* dmrs_output = (Tcomplex*)params[TB_id].cell_output_tensor_addr;

    const int slot_number = params[TB_id].slot_number;
    const int num_dmrs_symbols = params[TB_id].num_dmrs_symbols;
    __builtin_assume((num_dmrs_symbols > 0) && (num_dmrs_symbols <= 4));

    Tscalar positive_scramble_seq = 0.707106781186547f * params[TB_id].beta_dmrs;
    __shared__ uint32_t shmem_gold_seqs[64];  // overprovisioned. Should be > (blockDim.x * 2 / 32) * 4; // Last * 4 is due to max four DMRS symbols (might be superfluous)

    // Compute (blockDim.x / 32) gold_seq. elements per block; each gold32 call computes 32 bits
    __builtin_assume(blockDim.x >= 256);
    const int gold_elements_one_dmrs = 256 >> 4; //blockDim.x >> 4; // blockDim.x * 2 / 32; Multiplied by 2 because each thread will read 2 bits

    // Reminder: according to the spec (Table 7.4.1.1.2-4 in 38.211) only addln DMRS positions 0 or 1 exist for double symbol DMRS, so
    // max 4 DMRS symbols are possible.

    // Currently using a host-computed dmrs_sym_loc, an uint16_t to keep track of the max 4 possible symbols
    const uint16_t bitmask = params[TB_id].dmrs_sym_loc;
    const uint8_t symbol_loc[4] = {(uint8_t)(bitmask & 0xfu),
                                   (uint8_t)((bitmask >> 4)& 0xfu),
                                   (uint8_t)((bitmask >> 8) & 0xfu),
                                   (uint8_t)((bitmask >> 12) & 0xfu)};

    for (int i = threadIdx.x; i < num_dmrs_symbols * gold_elements_one_dmrs; i += blockDim.x) {

        int dmrs_symbol = i >> 4; // As gold_elements_one_dmrs is 16 for block size of 256.
        int offset = i - dmrs_symbol * gold_elements_one_dmrs;
        uint32_t gold_index = tile * gold_elements_one_dmrs + offset; // Indexing not affected by # dmrs symbols, just the seed is.

        uint32_t double_nid = (params[TB_id].dmrs_scid << 1);
        // Reminder the seed init. value uses DRMS symbol location (0-based indexing) + 1.
        uint32_t c_init = ((1 << 17) * (slot_number * OFDM_SYMBOLS_PER_SLOT + symbol_loc[dmrs_symbol] + 1) * (double_nid + 1) + double_nid + params[TB_id].n_scid) & 0x7FFFFFFFU;
        shmem_gold_seqs[i] = descrambling::gold32(c_init, gold_index << 5); // gold_index mult. by 32, the # of bits
    }
    __syncthreads();

    // Build scrambling sequence
    if (threadIdx.x >= 256) return;
    int tid_x = threadIdx.x + tile * 256;
    uint16_t start_Rb = params[TB_id].start_Rb;

    //Every thread will read the value from dmrs_addr
    const int scrambling_seq_start_tone = ((params[TB_id].ref_point == 1) ? (start_Rb - params[TB_id].BWP_start_PRB) : start_Rb) * (CUPHY_N_TONES_PER_PRB >> 1);
    const int new_tidx = tid_x - scrambling_seq_start_tone;
    const int BWP_PRBs = params[TB_id].num_BWP_PRBs;
    // Only use threads that cover used RBs
    bool tid_enable = (new_tidx < (params[TB_id].num_Rbs * (CUPHY_N_TONES_PER_PRB >> 1))) && (new_tidx >= 0); // Resource Allocation Type 1
    if(params[TB_id].resourceAlloc == 0){
        //const int tid_rb = ((params[TB_id].ref_point == 1) ? params[TB_id].BWP_start_PRB : 0) + tid_x/(CUPHY_N_TONES_PER_PRB >> 1);
        const int tid_rb = ((params[TB_id].ref_point == 1) ? 0 : -params[TB_id].BWP_start_PRB) + tid_x/(CUPHY_N_TONES_PER_PRB >> 1);
        if((tid_rb < (MAX_RBMASK_BYTE_SIZE*8))&&(0<=tid_rb)) {
            tid_enable = (0!=(params[TB_id].rbBitmap[tid_rb>>5] & (1L << (tid_rb & 0x1F))));
        }
    }
    if(tid_enable){

        for (int symbol_id = 0; symbol_id < num_dmrs_symbols; symbol_id++) {
            int base_shmem_index = symbol_id * gold_elements_one_dmrs;
            int shmem_index = base_shmem_index + (threadIdx.x >> 4);

            /*if (shmem_index >= num_dmrs_symbols * gold_elements_one_dmrs) {
                printf("threadIdx %d, blockIdx.x %d, blockIdx.y %d, shmem_index %d, gold_elements %d\n",
                        threadIdx.x, blockIdx.x, blockIdx.y, shmem_index, num_dmrs_symbols * gold_elements_one_dmrs);
            }*/

            int shmem_bit_offset = ((threadIdx.x & 0xFU) << 1); // Shift by 1 because each thread reads two bits
            uint32_t gold_value = ((shmem_gold_seqs[shmem_index] >> shmem_bit_offset) & 0x3U);
            //uint32_t gold_value = (shmem_gold_seqs[shmem_index] >> shmem_bit_offset);

#if 1
            Tcomplex scrambled_val;
            if (gold_value == 0) {
                scrambled_val = make_complex<Tcomplex>::create(positive_scramble_seq, positive_scramble_seq);
            } else if (gold_value == 1) {
                scrambled_val = make_complex<Tcomplex>::create(-positive_scramble_seq, positive_scramble_seq);
            } else if (gold_value == 2) {
                scrambled_val = make_complex<Tcomplex>::create(positive_scramble_seq, -positive_scramble_seq);
            } else if (gold_value == 3) {
                scrambled_val = make_complex<Tcomplex>::create(-positive_scramble_seq, -positive_scramble_seq);
            }
            Tcomplex dmrs_temp_out1[MAX_DL_PORTS] = {{0, 0}};
            Tcomplex dmrs_temp_out2[MAX_DL_PORTS] = {{0, 0}};

            bool cdm_grps_no_data_1 = params[TB_id].dmrsCdmGrpsNoData1;

            for (int layer_id = 0; layer_id < params[TB_id].num_layers; ++layer_id) {
                Tcomplex symbol_to_read = scrambled_val;
    #else
                int mult_0 = (gold_value & 0x2) ? -1 : 1;
                int mult_1 = (gold_value & 0x1) ? -1 : 1;
                Tcomplex symbol_to_read = make_complex<Tcomplex>::create(mult_1 * positive_scramble_seq, mult_0 * positive_scramble_seq);
    #endif

                // Do remap dmrs part
                const int port_idx = params[TB_id].port_ids[layer_id];
                const int delta =  (port_idx >> 1) & 0x1U; // DRMS config. type 1 only; valid options 0 or 1
                const int fOCC_flag = (port_idx & 0x1U); // even port_idx, i.e., fOCC_flag == 0, means Wf(k') is all +1; odd port means Wf(k') is +1, -1, alternating
                const int tOCC_flag = (port_idx >> 2) & 0x1U; // port_idx < 4, i.e., tOCC_flag == 0, means Wt(l') is all +1; port_idx >= 4 means Wt(l') is +1, -1

                if ((fOCC_flag == 1) && ((tid_x & 0x1U) == 0x1U)){
                    symbol_to_read =  make_complex<Tcomplex>::create(-symbol_to_read.x, -symbol_to_read.y);
                }
                if (((symbol_id & 0x1) == 1) && (tOCC_flag == 1)) {
                    symbol_to_read =  make_complex<Tcomplex>::create(-symbol_to_read.x, -symbol_to_read.y);
                }

                //Each thread writes 2 consecutive symbols, one zero-ed out, if cdm_grps_no_data != 1
                Tcomplex symbol_to_write_0, symbol_to_write_1;
                if (delta == 0) {  // {symbol_read, 0}
                    symbol_to_write_0 = symbol_to_read;
                    symbol_to_write_1 = make_complex<Tcomplex>::create(0, 0);
                } else { // (delta == 1) {0, symbol_read}
                    symbol_to_write_0 = make_complex<Tcomplex>::create(0, 0);
                    symbol_to_write_1 = symbol_to_read;
                }
                if(!enablePrecoding)
                {
                    const int layer = calculate_layer_id(port_idx, params[TB_id].n_scid, params[TB_id].nlAbove16);
                    uint32_t output_index = (CUPHY_N_TONES_PER_PRB * BWP_PRBs * (OFDM_SYMBOLS_PER_SLOT * layer + symbol_loc[symbol_id])) +
                                            (CUPHY_N_TONES_PER_PRB * start_Rb) + (new_tidx << 1);
                    if (!cdm_grps_no_data_1)
                    {
                        dmrs_output[output_index] =  symbol_to_write_0;
                        dmrs_output[output_index + 1] = symbol_to_write_1;
                    }
                    else
                    {
                        // The other RE will be written by the fused rate-matching and modulation kernel
                        dmrs_output[output_index + delta] =  symbol_to_read;
                    }
                }
                else
                {
                    if(!params[TB_id].enablePrcdBf)
                    {
                        const int layer = calculate_layer_id(port_idx, params[TB_id].n_scid, params[TB_id].nlAbove16);
                        uint32_t output_index = (CUPHY_N_TONES_PER_PRB * BWP_PRBs * (OFDM_SYMBOLS_PER_SLOT * layer + symbol_loc[symbol_id])) +
                                                (CUPHY_N_TONES_PER_PRB * start_Rb) + (new_tidx << 1);
                        // No need to perform atomicAdd with 0 for the alternate RE
                        atomicAdd(&dmrs_output[output_index + delta], symbol_to_read);
                    }
                    else
                    {
                        #pragma loop unroll
                        for(int out_port = 0; out_port < params[TB_id].Np; ++out_port) {
                            __half2 matCoeff = params[TB_id].pmW[layer_id *  params[TB_id].Np + out_port];
                            dmrs_temp_out1[out_port] = __hcmadd(symbol_to_write_0, matCoeff, dmrs_temp_out1[out_port]);
                            dmrs_temp_out2[out_port] = __hcmadd(symbol_to_write_1, matCoeff, dmrs_temp_out2[out_port]);
                        }
                    }
                }
            }

            if(enablePrecoding && params[TB_id].enablePrcdBf)
            {
                #pragma loop unroll
                for(int out_port = 0; out_port < params[TB_id].Np; ++out_port) {
                    uint32_t output_index = (CUPHY_N_TONES_PER_PRB * BWP_PRBs * (OFDM_SYMBOLS_PER_SLOT * out_port + symbol_loc[symbol_id])) +
                                            (CUPHY_N_TONES_PER_PRB * start_Rb) + (new_tidx << 1);
                    atomicAdd(&dmrs_output[output_index], dmrs_temp_out1[out_port]);
                    atomicAdd(&dmrs_output[output_index + 1], dmrs_temp_out2[out_port]);
                }
            }
        }
    }
}
} // namespace pdsch_device
