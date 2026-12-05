#pragma once
#include <hip/hip_runtime.h>
hipError_t cuphyHipPrepareMappedUpload();
hipError_t cuphyHipMappedUpload(void*,const void*,size_t,hipStream_t);

// Ranges are non-overlapping, with identical offsets into the source and
// destination. The caller keeps the pinned source alive until the copy ends.
struct CuphyHipUploadRanges
{
    struct Range { uint32_t offset; uint32_t size; };
    static constexpr unsigned capacity = 132;
    Range ranges[capacity];
    unsigned count;
    void* inputDst;
    const void* inputSrc;
    size_t inputSize;
};
hipError_t cuphyHipMappedUploadRanges(void* dst, const void* src,
                                     const CuphyHipUploadRanges& batch, hipStream_t stream);
