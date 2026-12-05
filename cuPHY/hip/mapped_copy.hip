#include "mapped_copy.hpp"
#include "mapped_upload.hpp"
#include <array>
#include <mutex>
#include <cstdint>

namespace {
constexpr unsigned max_copies = 32;
struct Copy { unsigned char* dst; const unsigned char* src; size_t size; };
struct Batch { Copy copies[max_copies]; unsigned count; };

// A single copy dispatch replaces many tiny SDMA submissions. Every byte is
// copied unchanged; overlapping batches use the ordered runtime fallback.
template<unsigned FixedCount, bool Parallel = false> __global__ void copy_mapped_batch(Batch batch) {
    const unsigned count = FixedCount ? FixedCount : batch.count;
    const unsigned linear = Parallel ? threadIdx.x + blockIdx.x * blockDim.x : threadIdx.x;
    const unsigned entry = linear % count;
    const unsigned worker = linear / count;
    const unsigned workers = (blockDim.x * (Parallel ? gridDim.x : 1) + count - 1 - entry) / count;
    const Copy copy = batch.copies[entry];
    if (copy.size >= 16 && ((reinterpret_cast<uintptr_t>(copy.dst) |
                            reinterpret_cast<uintptr_t>(copy.src)) & 15u) == 0) {
        const size_t vector_end = copy.size & ~size_t(15);
        for (size_t offset = worker * 16; offset < vector_end; offset += workers * 16)
            *reinterpret_cast<uint4*>(copy.dst + offset) =
                *reinterpret_cast<const uint4*>(copy.src + offset);
        for (size_t offset = vector_end + worker * 4;
             offset + 4 <= copy.size; offset += workers * 4)
            *reinterpret_cast<uint32_t*>(copy.dst + offset) =
                *reinterpret_cast<const uint32_t*>(copy.src + offset);
        for (size_t offset = (copy.size & ~size_t(3)) + worker;
             offset < copy.size; offset += workers)
            copy.dst[offset] = copy.src[offset];
    } else if (((reinterpret_cast<uintptr_t>(copy.dst) |
          reinterpret_cast<uintptr_t>(copy.src)) & 3u) == 0) {
        for (size_t offset = worker * 4; offset + 4 <= copy.size; offset += workers * 4)
            *reinterpret_cast<uint32_t*>(copy.dst + offset) =
                *reinterpret_cast<const uint32_t*>(copy.src + offset);
        for (size_t offset = (copy.size & ~size_t(3)) + worker;
             offset < copy.size; offset += workers)
            copy.dst[offset] = copy.src[offset];
    } else {
        for (size_t offset = worker; offset < copy.size; offset += workers)
            copy.dst[offset] = copy.src[offset];
    }
    return;
}

std::mutex function_mutex;
std::array<std::array<hipFunction_t, 18>, 64> functions{};

hipError_t get_function(hipFunction_t& function, unsigned count = 0, int* current_device = nullptr, bool parallel = false) {
    int device;
    hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess) return status;
    if (device < 0 || device >= static_cast<int>(functions.size()))
        return hipErrorInvalidDevice;
    if (current_device) *current_device = device;
    std::lock_guard<std::mutex> lock(function_mutex);
    const unsigned variant = parallel ? 17 : (count <= 16 ? count : 0);
    if (!functions[device][variant]) {
        const void* symbol = nullptr;
        switch (variant) {
        case 17: symbol = reinterpret_cast<const void*>(copy_mapped_batch<0, true>); break;
        case 0: symbol = reinterpret_cast<const void*>(copy_mapped_batch<0>); break;
        case 1: symbol = reinterpret_cast<const void*>(copy_mapped_batch<1>); break;
        case 2: symbol = reinterpret_cast<const void*>(copy_mapped_batch<2>); break;
        case 3: symbol = reinterpret_cast<const void*>(copy_mapped_batch<3>); break;
        case 4: symbol = reinterpret_cast<const void*>(copy_mapped_batch<4>); break;
        case 5: symbol = reinterpret_cast<const void*>(copy_mapped_batch<5>); break;
        case 6: symbol = reinterpret_cast<const void*>(copy_mapped_batch<6>); break;
        case 7: symbol = reinterpret_cast<const void*>(copy_mapped_batch<7>); break;
        case 8: symbol = reinterpret_cast<const void*>(copy_mapped_batch<8>); break;
        case 9: symbol = reinterpret_cast<const void*>(copy_mapped_batch<9>); break;
        case 10: symbol = reinterpret_cast<const void*>(copy_mapped_batch<10>); break;
        case 11: symbol = reinterpret_cast<const void*>(copy_mapped_batch<11>); break;
        case 12: symbol = reinterpret_cast<const void*>(copy_mapped_batch<12>); break;
        case 13: symbol = reinterpret_cast<const void*>(copy_mapped_batch<13>); break;
        case 14: symbol = reinterpret_cast<const void*>(copy_mapped_batch<14>); break;
        case 15: symbol = reinterpret_cast<const void*>(copy_mapped_batch<15>); break;
        case 16: symbol = reinterpret_cast<const void*>(copy_mapped_batch<16>); break;
        }
        status = hipGetFuncBySymbol(&functions[device][variant], symbol);
        if (status != hipSuccess) return status;
    }
    function = functions[device][variant];
    return hipSuccess;
}

hipError_t fallback(void* const* dst, const void* const* src,
                    const size_t* sizes, size_t count, hipStream_t stream) {
    for (size_t i = 0; i < count; ++i) {
        hipError_t status = hipMemcpyAsync(dst[i], src[i], sizes[i],
                                          hipMemcpyDeviceToHost, stream);
        if (status != hipSuccess) return status;
    }
    return hipSuccess;
}
}

hipError_t cuphyHipPreloadMappedCopy() {
    hipFunction_t function;
    for (unsigned count = 0; count <= 16; ++count) {
        hipError_t status = get_function(function, count);
        if (status != hipSuccess) return status;
    }
    return get_function(function,0,nullptr,true);
}

hipError_t cuphyHipPrepareMappedCopy(cuphyHipMappedCopyCache& cache,
                                    void* const* destinations, size_t count) {
    cache.count = 0;
    hipError_t status = hipGetDevice(&cache.device);
    if (status != hipSuccess) return status;
    for (size_t i = 0; i < count && cache.count < 32; ++i) {
        if (!destinations[i]) continue;
        void* mapped = nullptr;
        // Pageable outputs retain the ordered runtime fallback.
        if (hipHostGetDevicePointer(&mapped, destinations[i], 0) != hipSuccess)
            mapped = nullptr;
        cache.host[cache.count] = destinations[i];
        cache.mapped[cache.count++] = mapped;
    }
    return hipSuccess;
}

hipError_t cuphyHipMappedCopyBatch(void* const* dst, const void* const* src,
                                  const size_t* sizes, size_t count,
                                  hipStream_t stream,
                                  const cuphyHipMappedCopyCache* cache) {
    if (!count) return hipSuccess;
    if (count > max_copies) return fallback(dst, src, sizes, count, stream);
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] && (!dst[i] || !src[i])) return hipErrorInvalidValue;
        if (sizes[i] > 1048576 || total > 1048576 - sizes[i])
            return fallback(dst, src, sizes, count, stream);
        total += sizes[i];
        for (size_t j = 0; j < i; ++j) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(dst[i]);
            const uintptr_t b = reinterpret_cast<uintptr_t>(dst[j]);
            if (a < b + sizes[j] && b < a + sizes[i])
                return fallback(dst, src, sizes, count, stream);
        }
    }
    hipFunction_t function;
    int device;
    hipError_t status = get_function(function, static_cast<unsigned>(count), &device, total > 32768);
    if (status != hipSuccess) return status;
    Batch batch{};
    batch.count = static_cast<unsigned>(count);
    for (size_t i = 0; i < count; ++i) {
        if (!sizes[i]) continue;
        void* mapped = nullptr;
        bool prepared = false;
        if (cache && cache->device == device) {
            for (size_t j = 0; j < cache->count; ++j) {
                if (cache->host[j] == dst[i]) {
                    mapped = cache->mapped[j]; prepared = true; break;
                }
            }
        }
        if ((!prepared && hipHostGetDevicePointer(&mapped, dst[i], 0) != hipSuccess) || !mapped)
            return fallback(dst, src, sizes, count, stream);
        batch.copies[i] = {static_cast<unsigned char*>(mapped),
                          static_cast<const unsigned char*>(src[i]), sizes[i]};
    }
    void* arguments[] = {&batch};
    return hipModuleLaunchKernel(function, total > 32768 ? 64 : 1, 1, 1, 64, 1, 1, 0,
                                 stream, arguments, nullptr);
}

hipError_t cuphyHipPrepareMappedUpload() { hipFunction_t f;return get_function(f,1); }
hipError_t cuphyHipMappedUpload(void* dst,const void* src,size_t size,hipStream_t stream) {
    if(!size)return hipSuccess;
    if(!dst||!src)return hipErrorInvalidValue;
    void* mapped=nullptr;
    if(size>32768||hipHostGetDevicePointer(&mapped,const_cast<void*>(src),0)!=hipSuccess||!mapped)
        return hipMemcpyAsync(dst,src,size,hipMemcpyHostToDevice,stream);
    hipFunction_t function;auto status=get_function(function,1);
    if(status!=hipSuccess)return status;
    Batch batch{};batch.count=1;batch.copies[0]={static_cast<unsigned char*>(dst),static_cast<const unsigned char*>(mapped),size};
    void* arguments[]={&batch};
    return hipModuleLaunchKernel(function,1,1,1,64,1,1,0,stream,arguments,nullptr);
}

namespace
{
__global__ void upload_ranges(unsigned char* dst, const unsigned char* src, CuphyHipUploadRanges batch)
{
    CuphyHipUploadRanges::Range range;
    if (blockIdx.x == batch.count)
    {
        range = {0, static_cast<uint32_t>(batch.inputSize)};
        dst = static_cast<unsigned char*>(batch.inputDst);
        src = static_cast<const unsigned char*>(batch.inputSrc);
    }
    else
    {
        range = batch.ranges[blockIdx.x];
        dst += range.offset;
        src += range.offset;
    }
    const size_t thread = threadIdx.x + blockDim.x * blockIdx.y;
    const size_t threads = blockDim.x * gridDim.y;
    if ((range.offset & 15u) == 0)
    {
        const size_t aligned = range.size & ~size_t{15};
        for (size_t offset = thread * 16; offset < aligned; offset += threads * 16)
            *reinterpret_cast<uint4*>(dst + offset) = *reinterpret_cast<const uint4*>(src + offset);
        for (size_t offset = aligned + thread; offset < range.size; offset += threads)
            dst[offset] = src[offset];
    }
    else
    {
        for (size_t offset = thread; offset < range.size; offset += threads)
            dst[offset] = src[offset];
    }
}
}

hipError_t cuphyHipMappedUploadRanges(void* dst, const void* src,
                                     const CuphyHipUploadRanges& batch, hipStream_t stream)
{
    if (!batch.count)
        return hipSuccess;
    if (!dst || !src || batch.count > CuphyHipUploadRanges::capacity)
        return hipErrorInvalidValue;
    void* mapped = nullptr;
    const bool aligned = ((reinterpret_cast<uintptr_t>(dst) |
                           reinterpret_cast<uintptr_t>(src)) & 15u) == 0;
    void* inputMapped = nullptr;
    const bool inputAligned = ((reinterpret_cast<uintptr_t>(batch.inputDst) |
                                reinterpret_cast<uintptr_t>(batch.inputSrc)) & 15u) == 0;
    if (aligned && inputAligned && hipHostGetDevicePointer(&mapped, const_cast<void*>(src), 0) == hipSuccess && mapped &&
        (!batch.inputSize ||
         (hipHostGetDevicePointer(&inputMapped, const_cast<void*>(batch.inputSrc), 0) == hipSuccess && inputMapped)))
    {
        auto mappedBatch = batch;
        mappedBatch.inputSrc = inputMapped;
        hipLaunchKernelGGL(upload_ranges, dim3(batch.count + (batch.inputSize != 0), 8), dim3(128), 0, stream,
                           static_cast<unsigned char*>(dst), static_cast<const unsigned char*>(mapped), mappedBatch);
        return hipGetLastError();
    }
    if (batch.inputSize)
    {
        auto status = hipMemcpyAsync(batch.inputDst, batch.inputSrc, batch.inputSize, hipMemcpyHostToDevice, stream);
        if (status != hipSuccess)
            return status;
    }
    for (unsigned i = 0; i < batch.count; ++i)
    {
        const auto range = batch.ranges[i];
        auto status = hipMemcpyAsync(static_cast<unsigned char*>(dst) + range.offset,
                                     static_cast<const unsigned char*>(src) + range.offset,
                                     range.size, hipMemcpyHostToDevice, stream);
        if (status != hipSuccess)
            return status;
    }
    return hipSuccess;
}
