// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "nrLDPC_templates.cuh"
#include <utility>

namespace ldpc2::bg2_hard_check
{
// Power-of-two lifting sizes use shift set zero. The original BG2 tables
// supply the same column indices and shifts used by the min-sum decoder.
template <int Row, int Edge>
__device__ unsigned index(unsigned z)
{
    constexpr unsigned column = vnode_index<2, Row, Edge>::value;
    constexpr unsigned shift = vnode_shift<2, 0, Row, Edge>::value;
    return column * z + ((threadIdx.x + shift) & (z - 1));
}

template <int Row, int Edge>
__device__ unsigned sign(const uint16_t* llr, const uint8_t* punctured, unsigned z)
{
    const unsigned i = index<Row, Edge>(z);
    if constexpr (vnode_index<2, Row, Edge>::value < 2)
        return punctured[i];
    return llr[i] >> 15;
}

template <int Row, int First, size_t... Edge>
__device__ unsigned parity(const uint16_t* llr, const uint8_t* punctured, unsigned z,
                           std::index_sequence<Edge...>)
{
    return (sign<Row, First + Edge>(llr, punctured, z) ^ ...);
}

// Zero LLRs carry no sign constraint. Reject NaNs and conflicting evidence.
__device__ bool conflicts(uint16_t observation, unsigned predicted)
{
    const unsigned magnitude = observation & 0x7fff;
    return magnitude > 0x7c00 || (magnitude && (observation >> 15) != predicted);
}

template <int Row>
__device__ bool recover(const uint16_t* llr, uint8_t* punctured, unsigned z)
{
    // Rows 1 and 3 each contain just one of the two punctured columns.
    static_assert(vnode_index<2, Row, 0>::value == (Row == 1 ? 0 : 1));
    const unsigned bit = parity<Row, 1>(llr, punctured, z,
                                std::make_index_sequence<row_degree<2, Row>::value - 1>{});
    const unsigned dst = index<Row, 0>(z);
    punctured[dst] = bit;
    return conflicts(llr[dst], bit);
}

template <int Row>
__device__ bool rowConflicts(const uint16_t* llr, const uint8_t* punctured, unsigned z)
{
    if constexpr (Row == 1 || Row == 3) return false;
    constexpr int last = row_degree<2, Row>::value - 1;
    // Beyond the four core checks, the final edge fixes a unique parity
    // bit even when rate matching omitted its observation.
    static_assert(Row < 4 || vnode_index<2, Row, last>::value == 10 + Row);
    const unsigned bit = parity<Row, 0>(llr, punctured, z, std::make_index_sequence<last>{});
    return conflicts(llr[index<Row, last>(z)], bit);
}

// Stop at the last active check. Inactive extension rows do no work, and
// a lane that already found a contradiction can go straight to the CTA vote.
template <int Row = 0>
__device__ __forceinline__ bool anyConflict(const uint16_t* llr, const uint8_t* punctured,
                                            unsigned z, int rows)
{
    if constexpr (Row < max_parity_nodes<2>::value)
    {
        if (Row >= rows) return false;
        return rowConflicts<Row>(llr, punctured, z) || anyConflict<Row + 1>(llr, punctured, z, rows);
    }
    return false;
}

__device__ inline bool recoverCodeword(uint16_t* llr, const cuphyLDPCDecodeConfigDesc_t& cfg)
{
    const unsigned z = cfg.Z;
    if ((cfg.flags & CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS) || !cfg.max_iterations ||
        z < 8 || z > 128 || (z & (z - 1)) || blockDim.x != z || cfg.num_parity_nodes < 4 ||
        cfg.num_parity_nodes > max_parity_nodes<2>::value)
        return false;

    __shared__ uint8_t punctured[2 * 128];
    bool bad = false;
    for (unsigned column = 2; column < 14; ++column)
    {
        const unsigned magnitude = llr[column * z + threadIdx.x] & 0x7fff;
        bad |= magnitude == 0 || magnitude > 0x7c00;
    }
    bad |= recover<1>(llr, punctured, z);
    bad |= recover<3>(llr, punctured, z);
    __syncthreads();
    bad |= anyConflict(llr, punctured, z, cfg.num_parity_nodes);
    if (__syncthreads_or(bad)) return false;

    // Only the systematic hard bits are consumed. Keep all observations
    // intact until every thread agrees, so fallback sees the original LLRs.
    for (unsigned column = 0; column < 2; ++column)
    {
        const unsigned i = column * z + threadIdx.x;
        llr[i] = punctured[i] ? 0xbc00 : 0x3c00;
    }
    __syncthreads();
    return true;
}
} // namespace ldpc2::bg2_hard_check
