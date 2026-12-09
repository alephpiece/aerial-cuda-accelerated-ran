// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cuphy.h"

namespace channel_eq
{
// Per-slot kernel arguments for a short, collision-free HARQ write from the demapper.
struct ShortPuschHarq
{
    static constexpr unsigned maxGoldWords = 128;
    __half* output{};
    const __half* llrBase{};
    unsigned punctured{}, systematic{}, filler{}, encoded{}, circular{}, qm{}, symbols{};
    uint32_t gold[maxGoldWords]{};
};

void prepareShortPuschHarq(ShortPuschHarq& params, const CUDA_KERNEL_NODE_PARAMS& soft,
                           const PerTbParams& tb, void* harq, const void* llrBase, bool descramble);
void launchShortPuschHarq(const CUDA_KERNEL_NODE_PARAMS& soft, const ShortPuschHarq& params,
                          cudaStream_t stream);
}
