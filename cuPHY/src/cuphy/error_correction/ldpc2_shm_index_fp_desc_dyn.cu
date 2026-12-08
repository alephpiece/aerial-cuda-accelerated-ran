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

#include <assert.h>
#include <cstring>
#include "ldpc2_desc.cuh"
#include "ldpc2_c2v.cuh"
#include "ldpc2_app_address_fp_desc.cuh"
#include "ldpc2_app_address_fp_dp_desc.cuh"
#include "ldpc2_min_sum_update_half_0.cuh"
#include "ldpc2_shm_index_fp_desc_dyn.hpp"
#include "ldpc2_schedule_dynamic_desc.cuh"
#include "ldpc2_c2v_cache_shared.cuh"

using namespace ldpc2;

#define USE_APP_ADDR_FP_DP 1

namespace
{
    // Single set of values for all kernels in this module, for now...
    const int MAX_THREADS_PER_CTA = 384;
    const int MIN_CTA_PER_SM      = 1;
    const int NUM_STORAGE_WORDS   = 2;
    const int MIN_PARITY_ROWS     = 4;

    // Base graph-dependent maximum number of parity nodes. Limited by
    // the amount of shared memory...
    template <int BG> struct shm_max_parity_nodes;
    template <>
    struct shm_max_parity_nodes<1>
    {
        static const int value = 46;
    };
    template <>
    struct shm_max_parity_nodes<2>
    {
        static const int value = 42;
    };

    //------------------------------------------------------------------
    // Sign manager policies (for compressed C2V row processors)
    typedef ldpc2::sign_store_policy_split_dst<__half, ldpc2::split_sign_update_fp,      false> sign_dst_fp_t;
    typedef ldpc2::sign_store_policy_split_dst<__half, ldpc2::split_sign_update_bit_ops, false> sign_dst_bit_t;
    typedef ldpc2::sign_store_policy_split_src<__half, ldpc2::split_sign_update_fp,      false> sign_src_fp_t;
    typedef ldpc2::sign_store_policy_split_src<__half, ldpc2::split_sign_update_bit_ops, false> sign_src_bit_t;
    
    // Sign updates with FP unit A couple of microseconds faster on V100...
    typedef sign_dst_fp_t                                                                       sign_mgr_t;

    // APP address calculation
    // Using floating point instruction APP address calculation
    // sequence
#if USE_APP_ADDR_FP_DP
    template <int BG> using app_loc_t = app_loc_address_fp_dp_desc<__half, BG>;
#else
    template <int BG> using app_loc_t = app_loc_address_fp_desc<__half, BG>;
#endif

    // C2V per-row storage. Larger storage allows faster row
    // processing, but increases register pressure (and may incur
    // register spills).
    typedef ldpc2::C2V_storage_t<__half, NUM_STORAGE_WORDS>                                     c2v_storage_t;

    //------------------------------------------------------------------
    // Alias template for compressed C2V row processors, with a template
    // parameter for the C2V row storage. The sign processor and min
    // sum updater have been chosen to be the "fastest" for some
    // architecture and lifting size combinations.
    typedef ldpc2::cC2V_row_proc<__half,
                                 ldpc2::cC2V_row_context<__half,
                                                         sign_dst_fp_t,
                                                         ldpc2::min_sum_update_half_0,
                                                         c2v_storage_t>
                                > cC2V_row_proc;
    //------------------------------------------------------------------
    // cC2V_all_row_map_t
    // The C2V_row_proc template requires a row map template with template
    // arguments BG (int), CHECK_IDX (int), TStorage (per-row storage
    // structure.
    template <int   BG,
              int   CHECK_IDX,
              class TC2VStorage> using cC2V_all_row_map_t = simple_row_map<BG,
                                                                           CHECK_IDX,
                                                                           TC2VStorage,
                                                                           cC2V_row_proc>;
    //------------------------------------------------------------------
    // Kernel configuration structure, with typedefs for kernel execution
    // BG_: base graph (1 or 2)
    // TKernelParams: Class/struct used for kernel parameters
    // TLLR: Source LLR data type (__half or float)
    // TLoader: LLR loader template struct (e.g. llr_loader_batch)
    template <int                                                                BG_,
              class                                                              TKernelParams,
              typename                                                           TLLR,
              template <typename, int, template<typename, typename> class> class TLoader>
    struct ldpc2_shm_index_fp_desc_dyn_kernel_config
    {
        static constexpr int BG              = BG_;
        static constexpr int MAX_PARITY_ROWS = shm_max_parity_nodes<BG>::value;

        typedef TKernelParams                   kernel_params_t;
        
        typedef C2V_row_proc<__half,
                             BG,
                             cC2V_all_row_map_t,
                             app_loader,
                             app_writer>                                  C2V_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // C2V message cache (TODO: use shared memory here)
        typedef ldpc2::c2v_cache_shared<BG,
                                        C2V_t,
                                        c2v_storage_t,
                                        kernel_params_t>                        c2v_cache_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // LLR loader, used to load LLR data from global to shared memory
        typedef TLoader<TLLR, 4, llr_op_clamp>                                  llr_loader_t;
        // Data type in APP shared memory buffer (__half or __half2)
        typedef typename llr_loader_t::app_buf_t                                app_buf_t;
        //- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        // "Dynamic" schedule, with the number of parity rows not known until runtime.
        typedef ldpc2::ldpc_schedule_dynamic_desc<BG,
                                                  app_loc_t<BG>,
                                                  c2v_cache_t,
                                                  kernel_params_t,
                                                  typename app_loc_t<BG>::bg_desc_t,
                                                  MIN_PARITY_ROWS,
                                                  MAX_PARITY_ROWS> sched_t;
    };

    //------------------------------------------------------------------
    // get_shmem_required()
    // For the shared memory kernel, this is the sum of the APP storage
    // and the C2V data storage.
    int get_shmem_required(int BG,
                           int num_parity_nodes,
                           int Z)
    {
        const uint32_t NUM_VAR_NODES = ((1 == BG) ? ldpc2::max_info_nodes<1>::value : ldpc2::max_info_nodes<2>::value) +
                                       num_parity_nodes;
        const int APP_SIZE = static_cast<int>(shmem_llr_buffer_size(NUM_VAR_NODES,    // num shared memory nodes
                                                                    Z,                // lifting size
                                                                    sizeof(__half))); // element size
        const int C2V_SIZE = (num_parity_nodes * Z * sizeof(c2v_storage_t));
        // We need to pad the APP portion of shared memory to make sure
        // that C2V storage is aligned with the C2V type.
        const int SHMEM_SIZE = round_up_to_next(APP_SIZE, static_cast<int>(alignof(c2v_storage_t))) +
                                                C2V_SIZE;
        return SHMEM_SIZE;
    }

} // namespace


////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_shm_index_fp_desc_dyn()
// Base graph 1 kernel, "legacy" tensor interface
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_shm_index_fp_desc_dyn(LDPC_kernel_params params, app_loc_t<1>::bg_desc_t bgdesc)
{
    // Shared memory is allocated dynamically
    extern __shared__ char smem[];

    //------------------------------------------------------------------
    // Kernel configuration template
    typedef ldpc2_shm_index_fp_desc_dyn_kernel_config<1,
                                                      ldpc2::LDPC_kernel_params,
                                                      __half,
                                                      ldpc2::llr_loader_variable_batch> kernel_config_t;

    //------------------------------------------------------------------
    // Load LLR data from global to shared memory
    kernel_config_t::llr_loader_t::load_sync(smem, params, blockIdx.x);

    //------------------------------------------------------------------
    // Perform iterations
    kernel_config_t::sched_t sched(smem,
                                   params,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem)),
                                   threadIdx.x);
    for(int iter = 0; iter < params.max_iterations; ++iter)
    {
        sched.do_iteration();
    }

    //------------------------------------------------------------------
    // Write hard output based on APP values
    //ldpc_dec_output_variable(params, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    ldpc_dec_output_variable_loop(params, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    //------------------------------------------------------------------
    // Write soft outputs if the caller provided a buffer
    if(params.soft_out != nullptr)
    {
        ldpc_dec_soft_output(params, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    }
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG2_shm_index_fp_desc_dyn()
// Base graph 2 kernel, "legacy" tensor interface
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG2_shm_index_fp_desc_dyn(LDPC_kernel_params params, app_loc_t<2>::bg_desc_t bgdesc)
{
    // Shared memory is allocated dynamically
    extern __shared__ char smem[];
    
    //------------------------------------------------------------------
    // Kernel configuration template
    typedef ldpc2_shm_index_fp_desc_dyn_kernel_config<2, // BG
                                                      ldpc2::LDPC_kernel_params,
                                                      __half,
                                                      ldpc2::llr_loader_variable_batch> kernel_config_t;

    //------------------------------------------------------------------
    // Load LLR data from global to shared memory
    kernel_config_t::llr_loader_t::load_sync(smem, params, blockIdx.x);

    //------------------------------------------------------------------
    // Perform iterations
    kernel_config_t::sched_t sched(smem,
                                   params,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem)),
                                   threadIdx.x);
    for(int iter = 0; iter < params.max_iterations; ++iter)
    {
        sched.do_iteration();
    }

    //------------------------------------------------------------------
    // Write hard output based on APP values
    ldpc_dec_output_variable(params, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    // No loop needed for BG2 with Z>= 32
    //ldpc_dec_output_variable_loop(params, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    //------------------------------------------------------------------
    // Write soft outputs if the caller provided a buffer
    if(params.soft_out != nullptr)
    {
        ldpc_dec_soft_output(params, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    }
}

////////////////////////////////////////////////////////////////////////
// ldpc2_BG1_shm_index_fp_desc_dyn_tb()
// Base graph 1 kernel, transport block interface
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG1_shm_index_fp_desc_dyn_tb(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<1>::bg_desc_t bgdesc)
{
    // Shared memory is allocated dynamically
    extern __shared__ char smem[];

    //------------------------------------------------------------------
    // Kernel configuration template
    typedef ldpc2_shm_index_fp_desc_dyn_kernel_config<1,
                                                      cuphyLDPCDecodeConfigDesc_t,
                                                      __half,
                                                      ldpc2::llr_loader_variable_batch> kernel_config_t;

    //------------------------------------------------------------------
    // Load LLR data from global to shared memory
    kernel_config_t::llr_loader_t::load_sync(smem, decodeDesc, blockIdx.x);

    //------------------------------------------------------------------
    // Perform iterations
    kernel_config_t::sched_t sched(smem,
                                   decodeDesc.config,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem)),
                                   threadIdx.x);
    for(int iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
    {
        sched.do_iteration();
    }

    //------------------------------------------------------------------
    // Write hard output based on APP values
    //ldpc_dec_output_variable(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    ldpc_dec_output_variable_loop(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    //------------------------------------------------------------------
    // Write soft outputs if the caller requested
    if(0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))
    {
        ldpc_dec_soft_output(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    }
}

#if defined(__gfx936__)
namespace
{
struct Bg2Row
{
    uint8_t degree;
    bool synchronize;
};

template<int Row>
constexpr Bg2Row bg2_row()
{
    return {row_degree<2, Row>::value, row_seq_sync<2, Row>::value};
}

__device__ __constant__ Bg2Row bg2Rows[] = {
    bg2_row<0>(), bg2_row<1>(), bg2_row<2>(), bg2_row<3>(), bg2_row<4>(), bg2_row<5>(),
    bg2_row<6>(), bg2_row<7>(), bg2_row<8>(), bg2_row<9>(), bg2_row<10>(), bg2_row<11>(),
    bg2_row<12>(), bg2_row<13>(), bg2_row<14>(), bg2_row<15>(), bg2_row<16>(), bg2_row<17>(),
    bg2_row<18>(), bg2_row<19>(), bg2_row<20>(), bg2_row<21>(), bg2_row<22>(), bg2_row<23>(),
    bg2_row<24>(), bg2_row<25>(), bg2_row<26>(), bg2_row<27>(), bg2_row<28>(), bg2_row<29>(),
    bg2_row<30>(), bg2_row<31>(), bg2_row<32>(), bg2_row<33>(), bg2_row<34>(), bg2_row<35>(),
    bg2_row<36>(), bg2_row<37>(), bg2_row<38>(), bg2_row<39>(), bg2_row<40>(), bg2_row<41>(),
};

template<int LikeRow>
__device__ __forceinline__ void bg2_process_row(
    const cuphyLDPCDecodeConfigDesc_t& cfg, const app_loc_t<2>::bg_desc_t& graph,
    c2v_storage_t* state, int pair, int sharedOffset, bool initialize)
{
    constexpr int Degree = row_degree<2, LikeRow>::value;
    int addresses[Degree];
    word_t values[app_num_words<__half, 2, LikeRow>::value];
    const int lane = threadIdx.x;
#pragma unroll
    for (int edge = 0; edge < Degree; ++edge)
    {
        const auto& node = graph.nodes[pair + edge / 2];
        const unsigned wrap = (node.wrap_index >> (16 * (edge & 1))) & 0xffffu;
        const int base = (edge & 1) ? node.col_Z_shift_high : node.col_Z_shift_low;
        addresses[edge] = base + 2 * (lane + (lane >= wrap ? 0 : cfg.Z));
    }

    c2v_storage_t message;
    if (initialize)
        message.init();
    else
        message = c2v_storage_t(state);

    using Processor = C2V_row_proc<__half, 2, cC2V_all_row_map_t, app_loader, app_writer>;
    Processor processor;
    processor.template process_row<LikeRow>(cfg, values, addresses, message, sharedOffset);
    message.store(state);
}

// Register-resident previous edge messages for the short, fixed BG2 schedules.
// The same Z-lane workgroup and shared APP layout serve the loader and both output paths.
template<int Row, int Rows>
struct Bg2Messages
{
    static constexpr int Updated = update_row_degree<2, Row>::value;
    word_t values[(Updated + 1) / 2];
    Bg2Messages<Row + 1, Rows> next;
};

template<int Rows>
struct Bg2Messages<Rows, Rows> {};

// Bound every binary16 operation on this fixed schedule. APP equals the input plus the
// current messages on that variable, up to accumulated subtraction/addition roundoff.
// For magnitude x below 65504, 1 + floor(x/2048) bounds an individual rounding error,
// including subnormal results. All bounds are conservative integers in unscaled LLR units.
template<int Rows>
struct Bg2BoundGraph
{
    int degree[Rows]{};
    int updated[Rows]{};
    int column[Rows][10]{};
};

template<int Row, int Edge, int Rows>
constexpr void bg2_bound_graph(Bg2BoundGraph<Rows>& graph)
{
    if constexpr (Row < Rows)
    {
        constexpr int Degree = row_degree<2, Row>::value;
        static_assert(Degree <= 10);
        if constexpr (Edge < Degree)
        {
            graph.column[Row][Edge] = vnode_index<2, Row, Edge>::value;
            bg2_bound_graph<Row, Edge + 1>(graph);
        }
        else
        {
            graph.degree[Row] = Degree;
            graph.updated[Row] = update_row_degree<2, Row>::value;
            bg2_bound_graph<Row + 1, 0>(graph);
        }
    }
}

template<int Rows, int InputLimit, int Iterations>
constexpr int bg2_app_bound()
{
    Bg2BoundGraph<Rows> graph{};
    bg2_bound_graph<0, 0>(graph);
    int messages[Rows][10]{};
    int sum[10 + Rows]{}, drift[10 + Rows]{};
    int peak = InputLimit;
    auto roundoff = [](int value) { return 1 + value / 2048; };
    for (int iter = 0; iter < Iterations; ++iter)
        for (int row = 0; row < Rows; ++row)
        {
            int extrinsic[10]{};
            for (int edge = 0; edge < graph.degree[row]; ++edge)
            {
                const int col = graph.column[row][edge];
                int bound = InputLimit + sum[col] - messages[row][edge] + drift[col];
                if (edge < graph.updated[row])
                {
                    drift[col] += roundoff(bound);
                    bound += roundoff(bound);
                }
                if (bound >= 65504) return 65504;
                extrinsic[edge] = bound;
                if (peak < bound) peak = bound;
            }
            for (int edge = 0; edge < graph.updated[row]; ++edge)
            {
                int other = 65504;
                for (int i = 0; i < graph.degree[row]; ++i)
                    if (i != edge && other > extrinsic[i]) other = extrinsic[i];
                // The nonnegative normalized message has magnitude <= other before rounding.
                const int next = other + roundoff(other);
                const int col = graph.column[row][edge];
                sum[col] += next - messages[row][edge];
                messages[row][edge] = next;
                const int bound = extrinsic[edge] + next;
                drift[col] += roundoff(bound);
                const int rounded = bound + roundoff(bound);
                if (rounded >= 65504) return 65504;
                if (peak < rounded) peak = rounded;
            }
        }
    return peak;
}

template<int Edge, int Count, typename Fn>
__device__ __forceinline__ void bg2_each_edge(Fn fn)
{
    if constexpr (Edge < Count)
    {
        fn(std::integral_constant<int, Edge>{});
        bg2_each_edge<Edge + 1, Count>(fn);
    }
}

template<int First, int End, int Skip, int Degree>
__device__ __forceinline__ unsigned bg2_other_minimum(const unsigned (&magnitude)[Degree])
{
    if constexpr (End == First + 1)
        return First == Skip ? 0x7fffu : magnitude[First];
    else
    {
        constexpr int Middle = (First + End) / 2;
        return min(bg2_other_minimum<First, Middle, Skip>(magnitude),
                   bg2_other_minimum<Middle, End, Skip>(magnitude));
    }
}

template<int Degree, int Updated, bool Bounded>
__device__ __forceinline__ void bg2_update_edges(word_t (&app)[(Degree + 1) / 2],
                                                word_t (&messages)[(Updated + 1) / 2],
                                                const __half2& normalization)
{
    constexpr int Pairs = (Updated + 1) / 2;
#pragma unroll
    for (int i = 0; i < Pairs; ++i)
        app[i].f16x2 = __hsub2(app[i].f16x2, messages[i].f16x2);

    if constexpr (Bounded)
    {
        unsigned magnitude[Degree], sign[Degree];
        unsigned parity = 0;
#pragma unroll
        for (int edge = 0; edge < Degree; ++edge)
        {
            const unsigned bits = (app[edge / 2].u32 >> (16 * (edge & 1))) & 0xffffu;
            magnitude[edge] = bits & 0x7fffu;
            // The platform counts both positive and negative zero as nonpositive.
            sign[edge] = (bits == 0) ? 0x8000u : (bits & 0x8000u);
            parity ^= sign[edge];
        }
        bg2_each_edge<0, Updated>([&](auto edge) {
            constexpr int i = decltype(edge)::value;
            const unsigned value = bg2_other_minimum<0, Degree, i>(magnitude) | (parity ^ sign[i]);
            if constexpr (i & 1) messages[i / 2].u16x2.y = value;
            else                 messages[i / 2].u16x2.x = value;
        });
        word_t norm;
        norm.f16x2 = normalization;
#pragma unroll
        for (int i = 0; i < Pairs; ++i)
        {
            // Each message rounds to binary16 before the APP addition. Keeping the packed
            // multiply explicit prevents contraction of the value used by that addition.
            asm("v_pk_mul_f16 %0, %1, %2" : "=v"(messages[i].u32) : "v"(messages[i].u32), "v"(norm.u32));
        }
    }
    else
    {
        using Context = cC2V_row_context<__half, sign_dst_fp_t, min_sum_update_half_0, c2v_storage_t>;
        Context context(normalization, app, std::integral_constant<int, Degree>{});
        context.template extract<Degree, Updated, false>(messages);
    }
#pragma unroll
    for (int i = 0; i < Pairs; ++i)
        app[i].f16x2 = __hadd2(app[i].f16x2, messages[i].f16x2);
    // An isolated extension stays in APP. No previous message is subtracted on that edge.
    if constexpr (Degree != Updated && (Updated & 1))
        messages[Pairs - 1] = set_high_zero(messages[Pairs - 1]);
}

template<int Z, int Row, int Edge>
__device__ __forceinline__ unsigned bg2_app_index(unsigned lane)
{
    return vnode_base_offset<2, Z, Row, Edge>::value +
           ((lane + vnode_shift_mod<2, Z, Row, Edge>::value) & (Z - 1));
}

template<int Z, int Row, int Rows, bool Bounded>
__device__ __forceinline__ void bg2_fixed_rows(uint16_t* shared, Bg2Messages<Row, Rows>& state, const __half2& norm)
{
    if constexpr (Row < Rows)
    {
        constexpr int Degree = row_degree<2, Row>::value;
        constexpr int Updated = update_row_degree<2, Row>::value;
        const unsigned lane = threadIdx.x;
        word_t app[(Degree + 1) / 2]{};
        bg2_each_edge<0, Degree>([&](auto edge) {
            constexpr int i = decltype(edge)::value;
            const uint16_t v = shared[bg2_app_index<Z, Row, i>(lane)];
            if constexpr (i & 1) app[i / 2].u16x2.y = v;
            else                 app[i / 2].u16x2.x = v;
        });
        bg2_update_edges<Degree, Updated, Bounded>(app, state.values, norm);
        bg2_each_edge<0, Updated>([&](auto edge) {
            constexpr int i = decltype(edge)::value;
            shared[bg2_app_index<Z, Row, i>(lane)] = (i & 1) ? app[i / 2].u16x2.y : app[i / 2].u16x2.x;
        });
        __syncthreads();
        bg2_fixed_rows<Z, Row + 1, Rows, Bounded>(shared, state.next, norm);
    }
}

template<int Z, int Rows, bool Bounded>
__device__ __forceinline__ void bg2_fixed_decode(char* shared, const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    static_assert((Z & (Z - 1)) == 0);
    Bg2Messages<0, Rows> state{};
#pragma unroll 1
    for (int iteration = 0; iteration < cfg.max_iterations; ++iteration)
        bg2_fixed_rows<Z, 0, Rows, Bounded>(reinterpret_cast<uint16_t*>(shared), state, cfg.norm.f16x2);
}

__device__ void bg2_decode_rows(char* shared, const cuphyLDPCDecodeConfigDesc_t& cfg,
                                const app_loc_t<2>::bg_desc_t& graph)
{
    const int sharedOffset = static_cast<int>(__cvta_generic_to_shared(shared));
    const int appBytes = cfg.Z * (10 + cfg.num_parity_nodes) * sizeof(__half);
    const int appPadded = round_up_to_next(appBytes, static_cast<int>(alignof(c2v_storage_t)));
    auto* stateBase = reinterpret_cast<c2v_storage_t*>(shared + appPadded) + threadIdx.x;

#pragma unroll 1
    for (int iteration = 0; iteration < cfg.max_iterations; ++iteration)
    {
        int pair = 0;
#pragma unroll 1
        for (int row = 0; row < cfg.num_parity_nodes; ++row)
        {
            const Bg2Row layout = bg2Rows[row];
            auto* state = stateBase + row * cfg.Z;
            const bool initialize = iteration == 0;
            // Rows 0–3 update every edge. Later rows have an isolated edge.
            switch (layout.degree + (row >= 4 ? 16 : 0))
            {
            case 8:  bg2_process_row<0>(cfg, graph, state, pair, sharedOffset, initialize); break;
            case 10: bg2_process_row<1>(cfg, graph, state, pair, sharedOffset, initialize); break;
            case 19: bg2_process_row<22>(cfg, graph, state, pair, sharedOffset, initialize); break;
            case 20: bg2_process_row<4>(cfg, graph, state, pair, sharedOffset, initialize); break;
            case 21: bg2_process_row<9>(cfg, graph, state, pair, sharedOffset, initialize); break;
            case 22: bg2_process_row<5>(cfg, graph, state, pair, sharedOffset, initialize); break;
            }
            pair += (layout.degree + 1) / 2;
            if (layout.synchronize || row + 1 == cfg.num_parity_nodes)
                __syncthreads();
        }
    }
}
} // namespace
#endif

////////////////////////////////////////////////////////////////////////
// ldpc2_BG2_shm_index_fp_desc_dyn_tb()
// Base graph 2 kernel, transport block interface
extern "C"
__global__ __launch_bounds__(MAX_THREADS_PER_CTA, MIN_CTA_PER_SM)
void ldpc2_BG2_shm_index_fp_desc_dyn_tb(cuphyLDPCDecodeDesc_t decodeDesc, app_loc_t<2>::bg_desc_t bgdesc)
{
    // Shared memory is allocated dynamically
    extern __shared__ char smem[];
    
    //------------------------------------------------------------------
    // Kernel configuration template
    typedef ldpc2_shm_index_fp_desc_dyn_kernel_config<2, // BG
                                                      cuphyLDPCDecodeConfigDesc_t,
                                                      __half,
                                                      ldpc2::llr_loader_variable_batch> kernel_config_t;

    //------------------------------------------------------------------
    // Load LLR data from global to shared memory
    kernel_config_t::llr_loader_t::load_sync(smem, decodeDesc, blockIdx.x);

    //------------------------------------------------------------------
    // Perform iterations
#if defined(__gfx936__)
    bg2_decode_rows(smem, decodeDesc.config, bgdesc);
#else
    kernel_config_t::sched_t sched(smem,
                                   decodeDesc.config,
                                   bgdesc,
                                   static_cast<int>(__cvta_generic_to_shared(smem)),
                                   threadIdx.x);
    for(int iter = 0; iter < decodeDesc.config.max_iterations; ++iter)
    {
        sched.do_iteration();
    }
#endif

    //------------------------------------------------------------------
    // Write hard output based on APP values
    ldpc_dec_output_variable(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    // No loop needed for BG2 with Z>= 32
    //ldpc_dec_output_variable_loop(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    //------------------------------------------------------------------
    // Write soft outputs if the caller requested
    if(0 != (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS))
    {
        ldpc_dec_soft_output(decodeDesc, reinterpret_cast<const kernel_config_t::app_buf_t*>(smem));
    }
}

#if defined(__HIP_PLATFORM_AMD__)
template<int Z, int Rows>
__global__ __launch_bounds__(Z, 1) void ldpc2_bg2_fixed_tb(cuphyLDPCDecodeDesc_t desc)
{
#if defined(__gfx936__)
    constexpr int MaxIterations = 10;
    constexpr int MaxInput = 256;
    static_assert(bg2_app_bound<Rows, MaxInput, MaxIterations>() < 65504);
    extern __shared__ char shared[];
    using Config = ldpc2_shm_index_fp_desc_dyn_kernel_config<2, cuphyLDPCDecodeConfigDesc_t,
                                                             __half, ldpc2::llr_loader_variable_batch>;
    Config::llr_loader_t::load_sync(shared, desc, blockIdx.x);
    auto* values = reinterpret_cast<const uint16_t*>(shared);
    unsigned largest = 0;
#pragma unroll
    for (int col = 0; col < 10 + Rows; ++col)
        largest = max(largest, unsigned(values[col * Z + threadIdx.x]) & 0x7fffu);
    word_t norm;
    norm.f16x2 = desc.config.norm.f16x2;
    // 0x5c00 is binary16 256. All lanes, including both waves at Z=128, must qualify.
    if (__syncthreads_and(largest <= 0x5c00u) && desc.config.max_iterations <= MaxIterations &&
        norm.u16x2.x == norm.u16x2.y && norm.u16x2.x <= 0x3c00u)
        bg2_fixed_decode<Z, Rows, true>(shared, desc.config);
    else
        bg2_fixed_decode<Z, Rows, false>(shared, desc.config);

    const auto* app = reinterpret_cast<const __half*>(shared);
    const ldpc_dec_output_params<__half> output(desc, blockIdx.x);
    for (int group = 0; group < (output.num_cw_bits + Z - 1) / Z; ++group)
    {
        const int bit = group * Z + threadIdx.x;
        const unsigned long long votes = __ballot(bit < output.num_cw_bits && llr_hard_decision(app[bit]));
        if ((threadIdx.x & 31) == 0 && bit < output.num_cw_bits)
            output.dst_gmem[bit / 32] = static_cast<uint32_t>(votes >> ((threadIdx.x % warpSize) & 32));
    }
    if (desc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS)
        ldpc_dec_soft_output(desc, app);
#endif
}
#endif

namespace
{
const void* bg2_fixed_function(const ldpc::decoder& decoder, const cuphyLDPCDecodeConfigDesc_t& cfg)
{
#if defined(__HIP_PLATFORM_AMD__)
    if (cfg.BG != 2 || cfg.llr_type != CUPHY_R_16F) return nullptr;
    const void* entry = nullptr;
    if (cfg.Z == 32 && cfg.num_parity_nodes == 5) entry = reinterpret_cast<const void*>(ldpc2_bg2_fixed_tb<32, 5>);
    if (cfg.Z == 64 && cfg.num_parity_nodes == 7) entry = reinterpret_cast<const void*>(ldpc2_bg2_fixed_tb<64, 7>);
    if (cfg.Z == 128 && cfg.num_parity_nodes == 12) entry = reinterpret_cast<const void*>(ldpc2_bg2_fixed_tb<128, 12>);
    if (!entry) return nullptr;

    static thread_local int device = -1;
    static thread_local bool gfx936 = false;
    if (device != decoder.index())
    {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, decoder.index()) != cudaSuccess) return nullptr;
        gfx936 = std::strncmp(properties.gcnArchName, "gfx936", 6) == 0 &&
                 (properties.gcnArchName[6] == '\0' || properties.gcnArchName[6] == ':');
        device = decoder.index();
    }
    return gfx936 ? entry : nullptr;
#else
    return nullptr;
#endif
}
}

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// shm_index_fp_desc_dyn::decode()
cuphyStatus_t shm_index_fp_desc_dyn::decode(ldpc::decoder&                     dec,
                                            LDPC_output_t&                     tDst,
                                            const_tensor_pair&                 tLLR,
                                            const cuphy_optional<tensor_pair>& optSoftOutputs,
                                            const cuphyLDPCDecodeConfigDesc_t& config,
                                            cudaStream_t                       strm)
{
    DEBUG_PRINTF("ldpc2::shm_index_fp_desc_dyn::decode()\n");
    //------------------------------------------------------------------
    cuphyDataType_t llrType = tLLR.first.get().type();
    const int       NUM_CW  = tLLR.first.get().layout().dimensions[1];
    //------------------------------------------------------------------
    dim3 grdDim(NUM_CW);
    dim3 blkDim(config.Z);

    //------------------------------------------------------------------
    // Initialize the kernel params struct
    LDPC_kernel_params params(config, tLLR, tDst, optSoftOutputs);

    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;
    
    //------------------------------------------------------------------
    // Determine the dynamic amount of shared memory
    const uint32_t SHMEM_SIZE = get_shmem_required(config.BG,
                                                   config.num_parity_nodes,
                                                   config.Z);
    if(llrType == CUPHY_R_16F)
    {
        switch(config.BG)
        {
        case 1:
            {
                //-  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
                // Retrieve the base graph descriptor
                const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(params.Z);
                if(!bgdesc) break;
                
                DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_shm_index_fp_desc_dyn, blkDim, SHMEM_SIZE);
                
                //-  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
                // Launch the kernel
                ldpc2_BG1_shm_index_fp_desc_dyn<<<grdDim, blkDim, SHMEM_SIZE, strm>>>(params, *bgdesc);
                s = CUPHY_STATUS_SUCCESS;

            }
            break;
        case 2:
            {
                //-  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
                // Retrieve the base graph descriptor
                const app_loc_t<2>::bg_desc_t* bgdesc = app_loc_t<2>::get_bg_desc(params.Z);
                if(!bgdesc) break;

                DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG2_shm_index_fp_desc_dyn, blkDim, SHMEM_SIZE);
                
                //-  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
                // Launch the kernel
                ldpc2_BG2_shm_index_fp_desc_dyn<<<grdDim, blkDim, SHMEM_SIZE, strm>>>(params, *bgdesc);
                s = CUPHY_STATUS_SUCCESS;
            }
            break;
        default:
            break;
        }
    }
    
    if(CUPHY_STATUS_SUCCESS != s)
    {
        return s;
    }

#if CUPHY_DEBUG
    cudaDeviceSynchronize();
#endif
    cudaError_t e = cudaGetLastError();
    DEBUG_PRINTF("CUDA STATUS (%s:%i): %s\n", __FILE__, __LINE__, cudaGetErrorString(e));
    return (e == cudaSuccess) ? CUPHY_STATUS_SUCCESS : CUPHY_STATUS_INTERNAL_ERROR;
}

////////////////////////////////////////////////////////////////////////
// shm_index_fp_desc_dyn::decode_tb()
cuphyStatus_t shm_index_fp_desc_dyn::decode_tb(ldpc::decoder&               dec,
                                               const cuphyLDPCDecodeDesc_t& decodeDesc,
                                               cudaStream_t                 strm)
{
    DEBUG_PRINTF("ldpc2::shm_index_fp_desc_dyn::decode_tb()\n");    
    cuphyStatus_t s = CUPHY_STATUS_NOT_SUPPORTED;
    //------------------------------------------------------------------
    // Make sure that at least the first output pointer is non-NULL if
    // writing soft outputs is requested.
    assert((0 == (decodeDesc.config.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS)) ||
           (decodeDesc.llr_output[0].addr));
    //------------------------------------------------------------------
    dim3 grdDim(ldpc::decoder::get_total_num_codewords(decodeDesc));
    dim3 blkDim(decodeDesc.config.Z);

    //------------------------------------------------------------------
    // Determine the dynamic amount of shared memory
    const uint32_t SHMEM_SIZE = get_shmem_required(decodeDesc.config.BG,
                                                   decodeDesc.config.num_parity_nodes,
                                                   decodeDesc.config.Z);
    if(decodeDesc.config.llr_type == CUPHY_R_16F)
    {
        switch(decodeDesc.config.BG)
        {
        case 1:
            {
                //------------------------------------------------------------------
                // Retrieve the base graph descriptor
                const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(decodeDesc.config.Z);
                if(!bgdesc) break;
                
                DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG1_shm_index_fp_desc_dyn_tb, blkDim, SHMEM_SIZE);

                //------------------------------------------------------------------
                // Launch the kernel
                ldpc2_BG1_shm_index_fp_desc_dyn_tb<<<grdDim, blkDim, SHMEM_SIZE, strm>>>(decodeDesc, *bgdesc);
                s = CUPHY_STATUS_SUCCESS;
            }
            break;
        case 2:
            {
                //------------------------------------------------------------------
                if (const void* fixed = bg2_fixed_function(dec, decodeDesc.config))
                {
                    // The specialized entry takes only the descriptor and stores only APP in LDS.
                    const size_t bytes = size_t(decodeDesc.config.Z) * (10 + decodeDesc.config.num_parity_nodes) * sizeof(__half);
                    void* args[] = {const_cast<cuphyLDPCDecodeDesc_t*>(&decodeDesc)};
                    const auto error = cudaLaunchKernel(fixed, grdDim, blkDim, args, bytes, strm);
                    if (error != cudaSuccess) return CUPHY_STATUS_INTERNAL_ERROR;
                    s = CUPHY_STATUS_SUCCESS;
                    break;
                }
                // Retrieve the base graph descriptor
                const app_loc_t<2>::bg_desc_t* bgdesc = app_loc_t<2>::get_bg_desc(decodeDesc.config.Z);
                if(!bgdesc) break;
                
                DEBUG_PRINT_FUNC_MAX_BLOCKS(ldpc2_BG2_shm_index_fp_desc_dyn_tb, blkDim, SHMEM_SIZE);
                
                //------------------------------------------------------------------
                // Launch the kernel
                ldpc2_BG2_shm_index_fp_desc_dyn_tb<<<grdDim, blkDim, SHMEM_SIZE, strm>>>(decodeDesc, *bgdesc);
                s = CUPHY_STATUS_SUCCESS;
            }
            break;
        default:
            break;
        }
    }
    if(CUPHY_STATUS_SUCCESS != s)
    {
        return s;
    }

#if CUPHY_DEBUG
    cudaDeviceSynchronize();
#endif
    cudaError_t e = cudaGetLastError();
    DEBUG_PRINTF("CUDA STATUS (%s:%i): %s\n", __FILE__, __LINE__, cudaGetErrorString(e));
    return (e == cudaSuccess) ? CUPHY_STATUS_SUCCESS : CUPHY_STATUS_INTERNAL_ERROR;
}

////////////////////////////////////////////////////////////////////////
// shm_index_fp_desc_dyn::get_workspace_size()
std::pair<bool, size_t> shm_index_fp_desc_dyn::get_workspace_size(const ldpc::decoder&               dec,
                                                                  const cuphyLDPCDecodeConfigDesc_t& config,
                                                                  int                                num_cw)
{
    return std::pair<bool, size_t>(true, 0);
}

////////////////////////////////////////////////////////////////////////
// shm_index_fp_x2_desc_dyn::can_decode_config()
bool shm_index_fp_desc_dyn::can_decode_config(const ldpc::decoder&               dec,
                                              const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    // Compare shared memory requirements to device maximum
    return (get_shmem_required(cfg.BG, cfg.num_parity_nodes, cfg.Z) <= dec.max_shmem_per_block_optin());
}

////////////////////////////////////////////////////////////////////////
// shm_index_fp_desc_dyn::shm_index_fp_desc_dyn()
shm_index_fp_desc_dyn::shm_index_fp_desc_dyn(ldpc::decoder& dec)
{
    //------------------------------------------------------------------
    // Determine the maximum shared memory size that a launch might
    // require, and set the kernel attribute accordingly.
    const int MAX_BG1_SHMEM_SIZE = std::min(get_shmem_required(1,
                                                               shm_max_parity_nodes<1>::value,
                                                               CUPHY_LDPC_MAX_LIFTING_SIZE),
                                            dec.max_shmem_per_block_optin());
    const int MAX_BG2_SHMEM_SIZE = std::min(get_shmem_required(2,
                                                               shm_max_parity_nodes<2>::value,
                                                               CUPHY_LDPC_MAX_LIFTING_SIZE),
                                            dec.max_shmem_per_block_optin());
    //------------------------------------------------------------------
    // For each kernel, set the maximum dynamic shared memory size
    typedef std::pair<const void*, int> func_attr_t;
    std::array<func_attr_t, 4> func_attrs =
    {
        func_attr_t((const void*)ldpc2_BG1_shm_index_fp_desc_dyn,    MAX_BG1_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG2_shm_index_fp_desc_dyn,    MAX_BG2_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG1_shm_index_fp_desc_dyn_tb, MAX_BG1_SHMEM_SIZE),
        func_attr_t((const void*)ldpc2_BG2_shm_index_fp_desc_dyn_tb, MAX_BG2_SHMEM_SIZE)
    };
    for(func_attr_t f_a : func_attrs)
    {
        cudaError_t e = cudaFuncSetAttribute(f_a.first,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             f_a.second);
        if(cudaSuccess != e)
        {
            throw cuphy_i::cuda_exception(e);
        }
    }
    //------------------------------------------------------------------
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_shm_index_fp_desc_dyn);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_shm_index_fp_desc_dyn);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG1_shm_index_fp_desc_dyn_tb);
    DEBUG_PRINT_FUNC_ATTRIBUTES(ldpc2_BG2_shm_index_fp_desc_dyn_tb);
}

////////////////////////////////////////////////////////////////////////
// shm_index_fp_desc_dyn::get_launch_config()
cuphyStatus_t shm_index_fp_desc_dyn::get_launch_config(const ldpc::decoder&           dec,
                                                       cuphyLDPCDecodeLaunchConfig_t& launchConfig)
{
    const int Z                = launchConfig.decode_desc.config.Z;
    const int BG               = launchConfig.decode_desc.config.BG;
    const int NUM_PARITY_NODES = launchConfig.decode_desc.config.num_parity_nodes;
    const int MAX_PARITY_NODES = (1 == BG)                  ?
                                 max_parity_nodes<1>::value :
                                 max_parity_nodes<2>::value;
    const int NUM_VAR_NODES    = ldpc::decoder::get_num_variable_nodes(BG,
                                                                       NUM_PARITY_NODES);
    //------------------------------------------------------------------
    // Validate input arguments
    if((Z < 2)                              ||
       (Z > CUPHY_LDPC_MAX_LIFTING_SIZE)    ||
       (NUM_PARITY_NODES < 4)               ||
       (NUM_PARITY_NODES > MAX_PARITY_NODES))
    {
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    }
    
    const uint32_t SHMEM_SIZE = get_shmem_required(launchConfig.decode_desc.config.BG,
                                                   launchConfig.decode_desc.config.num_parity_nodes,
                                                   launchConfig.decode_desc.config.Z);

    //------------------------------------------------------------------
    // Set up launch geometry and the kernel function (driver)
    #if CUDART_VERSION >= 11000 || defined(__HIP_PLATFORM_AMD__)
    launchConfig.kernel_node_params_driver.blockDimX = Z;
    launchConfig.kernel_node_params_driver.blockDimY = 1;
    launchConfig.kernel_node_params_driver.blockDimZ = 1;

    launchConfig.kernel_node_params_driver.gridDimX = ldpc::decoder::get_total_num_codewords(launchConfig.decode_desc);
    launchConfig.kernel_node_params_driver.gridDimY = 1;
    launchConfig.kernel_node_params_driver.gridDimZ = 1;

    launchConfig.kernel_node_params_driver.extra          = nullptr;
    launchConfig.kernel_node_params_driver.kernelParams   = launchConfig.kernel_args;
    const void* fixed = bg2_fixed_function(dec, launchConfig.decode_desc.config);
    launchConfig.kernel_node_params_driver.sharedMemBytes = fixed ? size_t(Z) * (10 + NUM_PARITY_NODES) * sizeof(__half) : SHMEM_SIZE;

    cudaFunction_t deviceFunction;
    MemtraceDisableScope md;
    const void* entry = fixed ? fixed : (BG == 1 ? reinterpret_cast<const void*>(ldpc2_BG1_shm_index_fp_desc_dyn_tb)
                                                 : reinterpret_cast<const void*>(ldpc2_BG2_shm_index_fp_desc_dyn_tb));
    cudaError_t e = cudaGetFuncBySymbol(&deviceFunction, entry);
    if (e != cudaSuccess) 
    {
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    launchConfig.kernel_node_params_driver.func = static_cast<CUfunction>(deviceFunction);
    #endif
    //------------------------------------------------------------------
    // Set kernel arguments:
    // arg 0: decode descriptor
    launchConfig.kernel_args[0] = &launchConfig.decode_desc;
    // arg 1: base graph descriptor
    if(1 == BG)
    {
        const app_loc_t<1>::bg_desc_t* bgdesc = app_loc_t<1>::get_bg_desc(Z);
        launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
    }
    else
    {
        const app_loc_t<2>::bg_desc_t* bgdesc = app_loc_t<2>::get_bg_desc(Z);
        launchConfig.kernel_args[1] = const_cast<void*>(reinterpret_cast<const void*>(bgdesc));
    }
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ldpc2
