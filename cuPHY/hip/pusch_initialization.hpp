// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

struct CuphyHipPuschInitialization
{
    struct Region
    {
        void* address;
        size_t size;
        uint8_t value;
    };
    Region regions[4];
};

hipError_t cuphyHipInitializePusch(CuphyHipPuschInitialization batch, hipStream_t stream);

hipError_t cuphyHipPreparePuschStream(hipStream_t stream);
