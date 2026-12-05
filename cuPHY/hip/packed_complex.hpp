#pragma once
#include <hip/hip_fp16.h>
__device__ __forceinline__ __half2 cuphyHipPackedComplexFma(__half2 a,__half2 b,__half2 c) {
    const __half2 inner=__hfma2(__halves2half2(a.x,a.x),b,c);
    return __hfma2(__halves2half2(__hneg(a.y),a.y),__halves2half2(b.y,b.x),inner);
}
