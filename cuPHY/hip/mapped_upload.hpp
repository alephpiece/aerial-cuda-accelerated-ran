#pragma once
#include <hip/hip_runtime.h>
hipError_t cuphyHipPrepareMappedUpload();
hipError_t cuphyHipMappedUpload(void*,const void*,size_t,hipStream_t);
