// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "soft_demapper_tables.h"

// gfx936's DTK image device library returns zero for tex1DLod. Preserve
// cuPHY's original half-valued tables, normalized coordinates, clamp mode,
// mip levels and linear filtering in ordinary read-only device memory.
// CUDA texture interpolation uses an 8-bit fractional weight:
// https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#linear-filtering
namespace soft_demapper
{
template <int N> struct alignas(8) qam_lut_storage
{
    uint16_t data[N];
};
template <int N>
constexpr qam_lut_storage<N> make_qam_lut(const uint16_t (&src)[N])
{
    qam_lut_storage<N> out{};
    for(int i = 0; i < N; ++i) out.data[i] = src[i];
    return out;
}
static __device__ __constant__ auto qam_lut_256 = make_qam_lut(QAM_256_table);
static __device__ __constant__ auto qam_lut_64  = make_qam_lut(QAM_64_table);
static __device__ __constant__ auto qam_lut_16  = make_qam_lut(QAM_16_table);
static __device__ __constant__ auto qam_lut_4   = make_qam_lut(QAM_4_table);

template <int N>
__device__ __forceinline__ float4 sample_qam_lut(const qam_lut_storage<N>& table, float u)
{
    constexpr int width = N / 4;
    const float x = fminf(fmaxf(u * width - 0.5f, 0.0f), float(width - 1));
    const int left = int(x);
    const int right = min(left + 1, width - 1);
    const float alpha = nearbyintf((x - left) * 256.0f) * (1.0f / 256.0f);
    float4 out;
    float* dst = &out.x;
    #pragma unroll
    for(int c = 0; c < 4; ++c)
    {
        const float a = __half2float(__ushort_as_half(table.data[left * 4 + c]));
        const float b = __half2float(__ushort_as_half(table.data[right * 4 + c]));
        dst[c] = (1.0f - alpha) * a + alpha * b;
    }
    return out;
}
__device__ __forceinline__ float4 sample_qam_lod(float u, float level)
{
    if(level == 0.0f) return sample_qam_lut(qam_lut_256, u);
    if(level == 1.0f) return sample_qam_lut(qam_lut_64, u);
    if(level == 2.0f) return sample_qam_lut(qam_lut_16, u);
    return sample_qam_lut(qam_lut_4, u);
}
}
