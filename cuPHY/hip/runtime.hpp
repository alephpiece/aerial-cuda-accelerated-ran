#pragma once
#define HIP_ENABLE_WARP_SYNC_BUILTINS
// DTK otherwise gives float2/hipComplex component-wise multiplication. cuPHY
// uses CUDA complex arithmetic operators throughout its templated kernels.
#define HIP_COMPLEX_MUL_DIV
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// CUDA driver module-loading query names used by the multi-cell examples.
using CUmoduleLoadingMode = hipModuleLoadingMode;
#define cuModuleGetLoadingMode hipModuleGetLoadingMode
#define CU_MODULE_EAGER_LOADING HIP_MODULE_EAGER_LOADING
#define CU_MODULE_LAZY_LOADING HIP_MODULE_LAZY_LOADING
#include <hip/hip_complex.h>
#if defined(CUPHY_HIP_NATIVE_CG_SYNC) && defined(__gfx936__) && defined(__HIP_DEVICE_COMPILE__)
// Wave64 executes each active tile in lockstep. Keep DTK's native wave
// release/barrier/acquire ordering, avoiding its masked-sync validation loop.
// Limit this substitution to cooperative_groups and explicitly tested sources.
#define __syncwarp(...) __syncwarp()
#include <hip/hip_cooperative_groups.h>
#undef __syncwarp
#else
#include <hip/hip_cooperative_groups.h>
#endif
#include <climits>
#include <cstddef>
#include <cstdint>

// DTK's GCC host fallback in hip_fp16_gcc.h constructs both float2 lanes
// from the low half.  Device compilation uses the correct clang intrinsic.
#if defined(__HIP_PLATFORM_AMD__) && defined(__GNUC__) && !defined(__clang__)
inline float2 cuphyHipHalf22Float2(__half2 value) {
    return make_float2(__half2float(value.x), __half2float(value.y));
}
#define __half22float2 cuphyHipHalf22Float2
#endif


// The DTK build intentionally keeps fmtlog header-only integration disabled;
// retain the level type used by cuPHY's templated logging helpers.
#ifndef NVIPC_FMTLOG_ENABLE
namespace fmtlog { enum LogLevel { VEB, DBG, INF, WRN, CON, ERR, FAT }; }
#ifndef NVLOG_FMT
#define NVLOG_FMT(...) do {} while(0)
#endif
#endif

// Identifiers hipify misses after complex macro/string constructs in several
// large translation units.
using cuComplex = hipComplex;
using cuDoubleComplex = hipDoubleComplex;
using cudaStream_t = hipStream_t;
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaGetFuncBySymbol hipGetFuncBySymbol
#define cuConjf hipConjf
#define cuCmulf hipCmulf
#define cuCaddf hipCaddf
#define cuCsubf hipCsubf

// Preserve CUDA's logical 32-lane groups inside each physical Wave64. Mask
// bits must be moved to the correct half, including in multidimensional CTAs.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
__device__ __forceinline__ unsigned cuphyHipWarpHalf() {
    return ((threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 63u) & 32u;
}
__device__ __forceinline__ unsigned long long cuphyHipWarpMask(uint32_t mask) {
    return static_cast<unsigned long long>(mask) << cuphyHipWarpHalf();
}
__device__ __forceinline__ uint32_t cuphyHipActiveMask32() {
    return static_cast<uint32_t>(__activemask() >> cuphyHipWarpHalf());
}
__device__ __forceinline__ void cuphyHipSyncWarp32(uint32_t mask = 0xffffffffu) {
#if defined(__gfx936__) && !defined(CUPHY_HIP_REFERENCE_WARP32)
    // gfx936 executes each active Wave64 in lockstep. DTK's masked operation
    // serializes the two logical warp masks in a waterfall loop. The native
    // wave barrier supplies the same memory ordering without that loop.
    __syncwarp();
#else
    __syncwarp(cuphyHipWarpMask(mask));
#endif
    return;
}
__device__ __forceinline__ uint32_t cuphyHipBallot32(uint32_t mask, int pred) {
#if defined(__gfx936__) && !defined(CUPHY_HIP_REFERENCE_WARP32)
    return static_cast<uint32_t>(__ballot(pred) >> cuphyHipWarpHalf()) & mask;
#else
    return static_cast<uint32_t>(__ballot_sync(cuphyHipWarpMask(mask), pred) >> cuphyHipWarpHalf());
#endif
}
__device__ __forceinline__ int cuphyHipAny32(uint32_t mask, int pred) {
    return (cuphyHipBallot32(mask, pred) & mask) != 0;
}
__device__ __forceinline__ int cuphyHipAll32(uint32_t mask, int pred) {
    return (cuphyHipBallot32(mask, pred) & mask) == mask;
}
template<class T> __device__ __forceinline__ T cuphyHipShuffle32(uint32_t m, T v, int lane, int width=32) {
#if defined(__gfx936__) && !defined(CUPHY_HIP_REFERENCE_WARP32)
    return __shfl(v, lane, width);
#else
    return __shfl_sync(cuphyHipWarpMask(m), v, lane, width);
#endif
}
template<class T> __device__ __forceinline__ T cuphyHipShuffleDown32(uint32_t m, T v, unsigned delta, int width=32) {
#if defined(__gfx936__) && !defined(CUPHY_HIP_REFERENCE_WARP32)
    return __shfl_down(v, delta, width);
#else
    return __shfl_down_sync(cuphyHipWarpMask(m), v, delta, width);
#endif
}
template<class T> __device__ __forceinline__ T cuphyHipShuffleUp32(uint32_t m, T v, unsigned delta, int width=32) {
#if defined(__gfx936__) && !defined(CUPHY_HIP_REFERENCE_WARP32)
    return __shfl_up(v, delta, width);
#else
    return __shfl_up_sync(cuphyHipWarpMask(m), v, delta, width);
#endif
}
template<class T> __device__ __forceinline__ T cuphyHipShuffleXor32(uint32_t m, T v, int lane, int width=32) {
#if defined(__gfx936__) && !defined(CUPHY_HIP_REFERENCE_WARP32)
    return __shfl_xor(v, lane, width);
#else
    return __shfl_xor_sync(cuphyHipWarpMask(m), v, lane, width);
#endif
}
template<class T> __device__ __forceinline__ uint32_t cuphyHipMatchAny32(uint32_t mask, T value) {
    const unsigned linear = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const uint32_t own_lane = 1u << (linear & 31u);
    uint32_t remaining = mask;
    uint32_t match = 0;
    // Every participating lane follows the same sequence of broadcasts and
    // ballots. Removing a whole equivalence class avoids 32 broadcasts when
    // repeated values are common.
    while(remaining) {
        const int leader = __ffs(static_cast<int>(remaining)) - 1;
        const T peer = cuphyHipShuffle32(mask, value, leader);
        const uint32_t group = cuphyHipBallot32(mask, value == peer) & remaining;
        if(group & own_lane) match = group;
        remaining &= ~group;
    }
    return match;
}
template<class T, class Pred> __device__ __forceinline__ uint32_t
cuphyHipMatchAll32(uint32_t mask, T value, Pred* pred) {
    const uint32_t matches = cuphyHipMatchAny32(mask, value);
    *pred = (matches == mask);
    return *pred ? mask : 0u;
}

__device__ __forceinline__ __half2 cuphyHipComplexFma(__half2 a, __half2 b, __half2 c) {
    // Two half FMAs per component, matching CUDA __hcmadd rounding order.
    const __half real = __hfma(__hneg(a.y), b.y, __hfma(a.x, b.x, c.x));
    const __half imag = __hfma(a.y, b.x, __hfma(a.x, b.y, c.y));
    return __halves2half2(real, imag);
}
__device__ __forceinline__ __half2 cuphyHipHalf2Min(__half2 a, __half2 b) {
    return __halves2half2(__hlt(a.x, b.x) ? a.x : b.x,
                          __hlt(a.y, b.y) ? a.y : b.y);
}
__device__ __forceinline__ __half2 cuphyHipHalf2Max(__half2 a, __half2 b) {
    return __halves2half2(__hgt(a.x, b.x) ? a.x : b.x,
                          __hgt(a.y, b.y) ? a.y : b.y);
}
#endif

// cuPHY uses the CUDA driver node descriptor throughout its public API.
// HIP runtime nodes have dim3 fields and a host function pointer instead.
// This project-owned descriptor preserves cuPHY's field semantics, and must
// be launched with hipModuleLaunchKernel, not cast to hipKernelNodeParams.
struct cuphyHipKernelNodeParams {
    hipFunction_t func{};
    unsigned gridDimX{}, gridDimY{}, gridDimZ{};
    unsigned blockDimX{}, blockDimY{}, blockDimZ{};
    unsigned sharedMemBytes{};
    void** kernelParams{};
    void** extra{};
    // CUDA's driver descriptor exposes these reserved implementation fields.
    // Keep storage for source compatibility; the HIP launcher ignores them.
    void* kern{};
    void* ctx{};
};
using CUDA_KERNEL_NODE_PARAMS = cuphyHipKernelNodeParams;

// CUDA's driver API has a three-argument graph instantiation entry point,
// while HIP separates the flags form from the legacy five-argument form.
inline hipError_t cuphyHipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                           unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t cuphyHipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                           hipGraphNode_t* errorNode,
                                           char* logBuffer, size_t bufferSize) {
    return hipGraphInstantiate(exec, graph, errorNode, logBuffer, bufferSize);
}

// cuPHY stores CUDA-driver-style descriptors, while HIP graph APIs accept
// runtime descriptors. Convert the fields at the boundary for host callers.
inline hipError_t cuphyHipGraphExecKernelNodeSetParams(
    hipGraphExec_t graph, hipGraphNode_t node, const cuphyHipKernelNodeParams* src) {
    hipKernelNodeParams dst{};
    dst.func = reinterpret_cast<void*>(src->func);
    dst.gridDim = dim3(src->gridDimX, src->gridDimY, src->gridDimZ);
    dst.blockDim = dim3(src->blockDimX, src->blockDimY, src->blockDimZ);
    dst.sharedMemBytes = src->sharedMemBytes;
    dst.kernelParams = src->kernelParams;
    dst.extra = src->extra;
    return hipGraphExecKernelNodeSetParams(graph, node, &dst);
}
inline hipError_t cuphyHipGraphExecKernelNodeSetParams(
    hipGraphExec_t graph, hipGraphNode_t node, const hipKernelNodeParams* src) {
    return hipGraphExecKernelNodeSetParams(graph, node, src);
}
#define hipGraphExecKernelNodeSetParams cuphyHipGraphExecKernelNodeSetParams
inline hipError_t cuphyHipGraphAddKernelNode(
    hipGraphNode_t* node, hipGraph_t graph, const hipGraphNode_t* deps,
    size_t numDeps, const cuphyHipKernelNodeParams* src) {
    hipKernelNodeParams dst{};
    dst.func = reinterpret_cast<void*>(src->func);
    dst.gridDim = dim3(src->gridDimX, src->gridDimY, src->gridDimZ);
    dst.blockDim = dim3(src->blockDimX, src->blockDimY, src->blockDimZ);
    dst.sharedMemBytes = src->sharedMemBytes;
    dst.kernelParams = src->kernelParams;
    dst.extra = src->extra;
    return hipGraphAddKernelNode(node, graph, deps, numDeps, &dst);
}
inline hipError_t cuphyHipGraphAddKernelNode(
    hipGraphNode_t* node, hipGraph_t graph, const hipGraphNode_t* deps,
    size_t numDeps, const hipKernelNodeParams* src) {
    return hipGraphAddKernelNode(node, graph, deps, numDeps, src);
}
#define hipGraphAddKernelNode cuphyHipGraphAddKernelNode

template<class Function>
inline hipError_t cuphyHipFuncSetAttribute(Function function, hipFuncAttribute attribute, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(function), attribute, value);
}

// gfx936 exposes 32- and 64-bit integer compare-and-swap. Preserve CUDA's
// 16-bit atomicCAS semantics by updating the containing aligned word.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
__device__ __forceinline__ uint16_t
cuphyHipAtomicCAS16(uint16_t* address, uint16_t compare, uint16_t value) {
    const uintptr_t byte_address = reinterpret_cast<uintptr_t>(address);
    auto* word_address = reinterpret_cast<unsigned int*>(byte_address & ~uintptr_t{3});
    const unsigned int shift = static_cast<unsigned int>((byte_address & 2u) * 8u);
    const unsigned int field_mask = 0xffffu << shift;
    unsigned int observed = atomicCAS(word_address, 0u, 0u);
    while(static_cast<uint16_t>(observed >> shift) == compare) {
        const unsigned int desired = (observed & ~field_mask) |
                                     (static_cast<unsigned int>(value) << shift);
        const unsigned int previous = atomicCAS(word_address, observed, desired);
        if(previous == observed) break;
        observed = previous;
    }
    return static_cast<uint16_t>(observed >> shift);
}

// Synchronous implementation of libcudacxx block pipelines.  It preserves
// ordering and correctness on gfx936; consumer_wait supplies the CTA barrier.
namespace cuda {
enum class thread_scope { thread_scope_block };
template<thread_scope, unsigned Stages> struct pipeline_shared_state {};

template<class Group> class cuphy_pipeline {
public:
    __device__ explicit cuphy_pipeline(Group group) : group_(group) {}
    __device__ __forceinline__ void producer_acquire() { return; }
    __device__ __forceinline__ void producer_commit() { return; }
    __device__ __forceinline__ void consumer_wait() { group_.sync(); return; }
    __device__ __forceinline__ void consumer_release() { group_.sync(); return; }
private:
    Group group_;
};

template<class Group, thread_scope Scope, unsigned Stages>
__device__ __forceinline__ cuphy_pipeline<Group>
make_pipeline(Group group, pipeline_shared_state<Scope, Stages>*) {
    return cuphy_pipeline<Group>(group);
}

template<class Group, class Dst, class Src, class Pipeline>
__device__ __forceinline__ void memcpy_async(
    Group group, Dst* dst, const Src* src, std::size_t bytes, Pipeline&) {
    auto* out = reinterpret_cast<unsigned char*>(dst);
    const auto* in = reinterpret_cast<const unsigned char*>(src);
    for(std::size_t i = group.thread_rank(); i < bytes; i += group.size()) out[i] = in[i];
    return;
}
} // namespace cuda

__device__ __forceinline__ void cuphyHipPipelineMemcpyAsync(
    void* dst, const void* src, std::size_t bytes) {
    auto* out = static_cast<unsigned char*>(dst);
    const auto* in = static_cast<const unsigned char*>(src);
    for(std::size_t i = 0; i < bytes; ++i) out[i] = in[i];
    return;
}
__device__ __forceinline__ void cuphyHipPipelineCommit() { return; }
__device__ __forceinline__ void cuphyHipPipelineWaitPrior(unsigned) { __syncthreads(); return; }
#define __pipeline_memcpy_async cuphyHipPipelineMemcpyAsync
#define __pipeline_commit cuphyHipPipelineCommit
#define __pipeline_wait_prior cuphyHipPipelineWaitPrior

template<class T> __device__ __forceinline__ int cuphyHipSharedOffset(T*) {
    // ldpc2 uses CUDA shared-memory byte addresses. Its HIP load/store helpers
    // address the kernel's dynamic LDS base directly, so that base is offset 0.
    return 0;
}
#endif

// CUDA's const kernel-parameter optimization has no corresponding annotation.
#ifndef __grid_constant__
#define __grid_constant__
#endif
