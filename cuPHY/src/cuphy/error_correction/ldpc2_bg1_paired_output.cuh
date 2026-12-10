// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>

// One CTA owns a subset of 264 packed output words. Each CTA reconstructs
// the same decoder state locally so that rows have no inter-CTA dependency.
namespace bg1_paired_output
{
constexpr int lifting            = 384;
constexpr int informationColumns = 22;
constexpr int rows               = 8;
constexpr int maxEdges           = informationColumns; // Includes the final readout of the systematic columns.

struct Edge
{
    int column, shift;
};
struct PairIndex
{
    int row, edge;
};
struct Schedule
{
    Edge                          graph[rows + 1][maxEdges]{};
    int                           degree[rows + 1]{};
    std::array<int, maxEdges / 2> slot[rows + 1]{};
    PairIndex                     next[rows][maxEdges]{};
    bool                          fromChannel[rows + 1][maxEdges]{};
    int                           slots{};
};

template <int Row, int E = 0>
constexpr void readGraph(Schedule& s)
{
    constexpr int degree = row_degree<1, Row>::value;
    s.degree[Row]        = degree;
    s.graph[Row][E]      = {vnode_index<1, Row, E>::value,
                            vnode_shift<1, set_index<lifting>::value, Row, E>::value % lifting};
    if constexpr(E + 1 < degree)
        readGraph<Row, E + 1>(s);
    else if constexpr(Row + 1 < rows)
        readGraph<Row + 1>(s);
}

constexpr Schedule makeSchedule()
{
    Schedule s{};
    readGraph<0>(s);
    s.degree[rows] = informationColumns;
    for(int c = 0; c < informationColumns; ++c) s.graph[rows][c] = {c, 0};
    PairIndex producer[informationColumns + rows]{};
    for(auto& p : producer) p.row = -1;
    // A pair needs its slot from the first write to either half (-1 for a
    // channel input) through the end of its consumer row, inclusive.
    int firstWriteRow[rows + 1][maxEdges / 2]{};
    for(int r = 0; r <= rows; ++r)
        for(int e = 0; e < s.degree[r]; ++e)
        {
            const int  column   = s.graph[r][e].column;
            const auto previous = producer[column];
            if(previous.row < 0)
                s.fromChannel[r][e] = true;
            else
                s.next[previous.row][previous.edge] = {r, e};
            int& firstWrite = firstWriteRow[r][e / 2];
            if(e % 2 == 0 || previous.row < firstWrite) firstWrite = previous.row;
            producer[column] = {r, e};
        }
    // Reads and writes within a row can overlap. Reuse a slot only if its
    // previous consumer row finished before the new pair's first write.
    int lastReadRow[(rows + 1) * (maxEdges / 2)]{};
    for(int start = -1; start < rows; ++start)
        for(int r = 0; r <= rows; ++r)
            for(int pair = 0; 2 * pair < s.degree[r]; ++pair)
                if(firstWriteRow[r][pair] == start)
                {
                    int slot = 0;
                    while(slot < s.slots && lastReadRow[slot] >= start) ++slot;
                    if(slot == s.slots) ++s.slots;
                    lastReadRow[slot] = r;
                    s.slot[r][pair]   = slot;
                }
    return s;
}
constexpr auto schedule = makeSchedule();
static_assert(schedule.slots == 31, "Unexpected LDS requirement");

struct alignas(4) Pair
{
    uint16_t                            half[2];
    __device__ __forceinline__ unsigned load() const
    {
        unsigned v;
        __builtin_memcpy(&v, this, 4);
        return v;
    }
    __device__ __forceinline__ void set(unsigned v) { __builtin_memcpy(this, &v, 4); }
};
constexpr unsigned sharedBytes = schedule.slots * lifting * sizeof(Pair);

template <int Shift>
__device__ __forceinline__ int rotate(int z)
{
    constexpr int shift = (Shift + lifting) % lifting;
    const int     t     = z + shift;
    return t >= lifting ? t - lifting : t;
}

template <int R, int E>
__device__ __forceinline__ float channel(const float* input, int z)
{
    if constexpr(E < schedule.degree[R] && schedule.fromChannel[R][E])
    {
        constexpr Edge e = schedule.graph[R][E];
        return input[e.column * lifting + rotate<e.shift>(z)];
    }
    return 0.0f;
}

template <int R = 0, int J = 0>
__device__ __forceinline__ void loadChannel(Pair* shared, const float* input, __half2 limit, int z)
{
    constexpr int even = 2 * J, odd = even + 1;
    if constexpr(schedule.fromChannel[R][even] || (odd < schedule.degree[R] && schedule.fromChannel[R][odd]))
    {
        word_t w;
        w.f16x2 = clamp_signed(__floats2half2_rn(channel<R, even>(input, z), channel<R, odd>(input, z)), limit);
        if constexpr(odd == schedule.degree[R]) w.u32 = (w.u32 & 0xffffu) | 0x7c000000u;
        shared[schedule.slot[R][J] * lifting + z].set(w.u32);
    }
    if constexpr(odd + 1 < schedule.degree[R])
        loadChannel<R, J + 1>(shared, input, limit, z);
    else if constexpr(R < rows)
        loadChannel<R + 1, 0>(shared, input, limit, z);
}

#if defined(__gfx936__)
__device__ __forceinline__ unsigned minPair(unsigned a, unsigned b)
{
    unsigned r;
    asm("v_pk_min_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
__device__ __forceinline__ unsigned maxPair(unsigned a, unsigned b)
{
    unsigned r;
    asm("v_pk_max_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
__device__ __forceinline__ unsigned signPair(unsigned x)
{
    // Signed saturating subtraction maps both FP16 zeros to a set sign bit.
    unsigned r;
    asm("v_pk_sub_i16 %0, %1, %2 clamp" : "=v"(r) : "v"(x), "v"(0x10001u));
    return r & 0x80008000u;
}
template <int N>
__device__ __forceinline__ void update(unsigned (&words)[N], unsigned norm)
{
    unsigned first = 0x7c007c00u, second = first, parity = 0;
#pragma unroll
    for(int j = 0; j < N; ++j)
    {
        const unsigned a = words[j] & 0x7fff7fffu;
        second           = minPair(second, maxPair(first, a));
        first            = minPair(first, a);
        parity ^= signPair(words[j]);
    }
    const unsigned a = first & 65535u, b = first >> 16;
    const unsigned lo    = min(a, b) * 0x10001u;
    const unsigned hi    = min(max(a, b), min(second & 65535u, second >> 16)) * 0x10001u;
    const unsigned signs = ((parity ^ (parity >> 16)) & 0x8000u) * 0x10001u;
#pragma unroll
    for(int j = 0; j < N; ++j)
    {
        // Each edge equals the first minimum or is at least the second.
        // Saturating subtraction therefore selects the excluded-edge minimum.
        unsigned distance, excluded, magnitude, sum;
        asm("v_pk_sub_u16 %0, %1, %2 clamp" : "=v"(distance) : "v"(hi), "v"(words[j] & 0x7fff7fffu));
        asm("v_pk_add_u16 %0, %1, %2" : "=v"(excluded) : "v"(lo), "v"(distance));
        asm("v_pk_mul_f16 %0, %1, %2" : "=v"(magnitude) : "v"(excluded), "v"(norm));
        const unsigned message = magnitude | (signs ^ signPair(words[j]));
        asm("v_pk_add_f16 %0, %1, %2" : "=v"(sum) : "v"(words[j]), "v"(message));
        words[j] = sum;
    }
}

template <int R, int E = 0>
__device__ __forceinline__ void publish(Pair* shared, const unsigned* words, int z)
{
    constexpr PairIndex dest = schedule.next[R][E];
    if constexpr(dest.row > R)
    {
        constexpr int  delta = schedule.graph[R][E].shift - schedule.graph[dest.row][dest.edge].shift;
        Pair&          p     = shared[schedule.slot[dest.row][dest.edge / 2] * lifting + rotate<delta>(z)];
        const uint16_t v     = words[E / 2] >> (16 * (E & 1));
        if constexpr(!(dest.edge & 1) && dest.edge + 1 == schedule.degree[dest.row])
            p.set(v | 0x7c000000u);
        else
            p.half[dest.edge & 1] = v;
    }
    if constexpr(E + 1 < schedule.degree[R]) publish<R, E + 1>(shared, words, z);
}

template <int R = 0>
__device__ __forceinline__ void decodeRows(Pair* shared, unsigned norm, int z)
{
    constexpr int pairs = (schedule.degree[R] + 1) / 2;
    unsigned      words[pairs];
#pragma unroll
    for(int j = 0; j < pairs; ++j) words[j] = shared[schedule.slot[R][j] * lifting + z].load();
    update(words, norm);
    publish<R>(shared, words, z);
    __syncthreads();
    if constexpr(R + 1 < rows) decodeRows<R + 1>(shared, norm, z);
}
#endif

template <unsigned Blocks>
__global__ __launch_bounds__(384, 1) void decode(LDPC_kernel_params p)
{
#if defined(__gfx936__)
    extern __shared__ Pair shared[];
    const int              z     = threadIdx.x;
    const float*           input = static_cast<const float*>(input_codeword_addr<float>::get(p, 0));
    loadChannel(shared, input, __float2half2_rn(p.clamp_value), z);
    __syncthreads();
    decodeRows(shared, p.norm.u32, z);

    constexpr unsigned wavefrontSize  = 64;
    constexpr unsigned bitsPerWord    = 32;
    constexpr unsigned wordsPerColumn = lifting / bitsPerWord;
    constexpr auto     outputSlots    = schedule.slot[rows];

    // Each wavefront packs one word. Both halves vote on the same bits;
    // the lower half packs adjacent soft outputs into 32-bit stores.
    constexpr unsigned wavesPerBlock = lifting / wavefrontSize;
    constexpr unsigned totalWords    = informationColumns * wordsPerColumn;
    constexpr unsigned wordsPerPass  = wavesPerBlock * Blocks;
    const unsigned     lane          = z % wavefrontSize;
    const unsigned     bit           = lane % bitsPerWord;
    const unsigned     wave          = z / wavefrontSize;
#pragma unroll
    for(unsigned base = 0; base < totalWords; base += wordsPerPass)
    {
        const unsigned word = base + blockIdx.x + wave * Blocks;
        if(word >= totalWords) return;
        const unsigned column = word / wordsPerColumn;
        const unsigned pos    = (word % wordsPerColumn) * bitsPerWord + bit;
        const auto     v      = __ushort_as_half(shared[outputSlots[column / 2] * lifting + pos].half[column % 2]);
        const auto     votes  = __ballot(llr_hard_decision(v));
        if(lane == 0) output_codeword_addr::get(p, 0)[word] = unsigned(votes);
        if(p.soft_out && lane < bitsPerWord)
        {
            const unsigned value = __half_as_ushort(v);
            const unsigned peer  = __shfl_xor(value, 1, bitsPerWord);
            if(bit % 2 == 0)
                static_cast<uint32_t*>(p.soft_out)[(word * bitsPerWord + bit) / 2] = value | (peer << 16);
        }
    }
#endif
}
// Keep the launch grid and the compile-time output stride identical.
template <unsigned Blocks>
void launch(const LDPC_kernel_params& params, cudaStream_t stream)
{
    decode<Blocks><<<Blocks, lifting, sharedBytes, stream>>>(params);
}
} // namespace bg1_paired_output
