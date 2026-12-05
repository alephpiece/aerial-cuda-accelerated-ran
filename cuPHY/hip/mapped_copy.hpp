#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>

// Byte-copy implementation only. All PHY kernels and their CTA sizes stay intact.
// DTK API declarations: /opt/dtk/include/hip/hip_runtime_api.h.
hipError_t cuphyHipPreloadMappedCopy();
struct cuphyHipMappedCopyCache {
    void* host[32]{};
    void* mapped[32]{};
    size_t count = 0;
    int device = -1;
};
hipError_t cuphyHipPrepareMappedCopy(cuphyHipMappedCopyCache& cache,
                                    void* const* destinations, size_t count);
hipError_t cuphyHipMappedCopyBatch(void* const* destinations,
                                  const void* const* sources,
                                  const size_t* sizes,
                                  size_t count, hipStream_t stream,
                                  const cuphyHipMappedCopyCache* cache = nullptr);
