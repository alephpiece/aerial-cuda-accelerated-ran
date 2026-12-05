#pragma once
#include <hip/hip_runtime.h>
#include <type_traits>
#include "fft_twiddles.hpp"

// cuFFTDx descriptor and in-place block C2C FFT compatibility for HIP.
namespace cufftdx {
enum class fft_type { c2c };
enum class fft_direction { forward, inverse };
template<unsigned N> struct Size {};
template<class T> struct Precision {};
template<fft_type V> struct Type {};
template<fft_direction V> struct Direction {};
template<unsigned N> struct FFTsPerBlock {};
template<unsigned N> struct ElementsPerThread {};
template<unsigned N> struct SM {};
struct Block {};
template<class L, class R> struct expression;

template<class T> struct option_traits {
    static constexpr unsigned size = 0, ept = 0, fpb = 0;
    static constexpr fft_direction direction = fft_direction::forward;
    static constexpr bool has_direction = false;
    using precision = void;
};
template<unsigned N> struct option_traits<Size<N>> : option_traits<void> { static constexpr unsigned size = N; };
template<class T> struct option_traits<Precision<T>> : option_traits<void> { using precision = T; };
template<unsigned N> struct option_traits<ElementsPerThread<N>> : option_traits<void> { static constexpr unsigned ept = N; };
template<unsigned N> struct option_traits<FFTsPerBlock<N>> : option_traits<void> { static constexpr unsigned fpb = N; };
template<fft_direction V> struct option_traits<Direction<V>> : option_traits<void> {
    static constexpr fft_direction direction = V;
    static constexpr bool has_direction = true;
};
template<class L, class R> struct option_traits<expression<L, R>> {
    static constexpr unsigned size = option_traits<R>::size ? option_traits<R>::size : option_traits<L>::size;
    static constexpr unsigned ept = option_traits<R>::ept ? option_traits<R>::ept : option_traits<L>::ept;
    static constexpr unsigned fpb = option_traits<R>::fpb ? option_traits<R>::fpb : option_traits<L>::fpb;
    static constexpr bool has_direction = option_traits<R>::has_direction || option_traits<L>::has_direction;
    static constexpr fft_direction direction = option_traits<R>::has_direction ? option_traits<R>::direction : option_traits<L>::direction;
    using precision = std::conditional_t<!std::is_void_v<typename option_traits<R>::precision>,
                                         typename option_traits<R>::precision,
                                         typename option_traits<L>::precision>;
};

template<class T> struct complex {
    T x, y;
    template<class U> __host__ __device__ complex& operator*=(const U& rhs) {
        const T real = x * T(rhs.x) - y * T(rhs.y);
        y = x * T(rhs.y) + y * T(rhs.x);
        x = real;
        return *this;
    }
};
__host__ __device__ inline unsigned reverse_bits(unsigned value, unsigned bits) {
#if defined(__HIP_DEVICE_COMPILE__)
    return bits ? __brev(value) >> (32 - bits) : 0;
#else
    unsigned out = 0;
    for(unsigned i = 0; i < bits; ++i) { out = (out << 1) | (value & 1u); value >>= 1; }
    return out;
#endif
}

template<class Config> struct block_fft {
    using traits = option_traits<Config>;
    using scalar_type = std::conditional_t<std::is_void_v<typename traits::precision>, float, typename traits::precision>;
    using value_type = complex<scalar_type>;
    static constexpr unsigned fft_size = traits::size;
    static constexpr unsigned elements_per_thread = traits::ept ? traits::ept : 1;
    static constexpr unsigned ffts_per_block = traits::fpb ? traits::fpb : 1;
    static constexpr unsigned threads_per_fft = fft_size / elements_per_thread;
    static constexpr unsigned storage_size = elements_per_thread;
    static constexpr unsigned max_threads_per_block = threads_per_fft * ffts_per_block;
    static constexpr unsigned shared_memory_size = fft_size * ffts_per_block * sizeof(value_type);
    static constexpr bool requires_workspace = false;
    inline static const dim3 block_dim = dim3(threads_per_fft, ffts_per_block, 1);

    __device__ void execute(value_type (&data)[storage_size], void* shared) const {
        auto* base = reinterpret_cast<value_type*>(shared) + threadIdx.y * fft_size;
        unsigned log2n = 0;
        for(unsigned n = fft_size; n > 1; n >>= 1) ++log2n;
        #pragma unroll
        for(unsigned i = 0; i < storage_size; ++i)
            base[reverse_bits(threadIdx.x + i * threads_per_fft, log2n)] = data[i];
        __syncthreads();
        for(unsigned len = 2; len <= fft_size; len <<= 1) {
            const unsigned half = len >> 1;
            for(unsigned work = threadIdx.x; work < fft_size / 2; work += threads_per_fft) {
                const unsigned group = work / half;
                const unsigned k = work - group * half;
                const unsigned aidx = group * len + k;
                const unsigned bidx = aidx + half;
                const float sign = traits::direction == fft_direction::inverse ? 1.0f : -1.0f;
                const float angle = sign * 6.2831853071795864769f * float(k) / float(len);
                float sine, cosine;
                if constexpr (fft_size <= 1024 && std::is_same_v<scalar_type, float>) {
                    const float2 twiddle = cuphy_fft_twiddles[k * (1024 / len)];
                    cosine = twiddle.x;
                    sine = sign * twiddle.y;
                } else sincosf(angle, &sine, &cosine);
                const value_type a = base[aidx];
                const value_type b = base[bidx];
                const scalar_type br = b.x * scalar_type(cosine) - b.y * scalar_type(sine);
                const scalar_type bi = b.x * scalar_type(sine) + b.y * scalar_type(cosine);
                base[aidx] = {a.x + br, a.y + bi};
                base[bidx] = {a.x - br, a.y - bi};
            }
            __syncthreads();
        }
        #pragma unroll
        for(unsigned i = 0; i < storage_size; ++i) data[i] = base[threadIdx.x + i * threads_per_fft];
        __syncthreads();
    }
};
template<class L, class R> struct expression : block_fft<expression<L, R>> {};
template<class L, class R> constexpr expression<L, R> operator+(L, R) { return {}; }
template<class FFT> struct size_of { static constexpr unsigned value = FFT::fft_size; };
} // namespace cufftdx
