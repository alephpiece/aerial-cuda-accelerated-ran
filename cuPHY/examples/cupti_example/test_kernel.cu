/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stdio.h>

#include "test_kernel.h"

__device__ __forceinline__ unsigned long long __globaltimer()
{
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<unsigned long long>(wall_clock64());
#else
    unsigned long long globaltimer;
    asm volatile ( "mov.u64 %0, %globaltimer;"   : "=l"( globaltimer ) );
    return globaltimer;
#endif
}

__device__ __forceinline__ uint64_t timer_ticks_to_ns(uint64_t ticks, uint32_t rate_khz)
{
    return (ticks / rate_khz) * 1000000ULL +
           (ticks % rate_khz) * 1000000ULL / rate_khz;
}

__global__ void test_kernel(uint64_t id, int delay_ns, uint64_t t_host_launch, uint32_t rate_khz)
{
    uint64_t t_now_ticks = __globaltimer();
    uint64_t t_stop = t_now_ticks + uint64_t(delay_ns) * rate_khz / 1000000ULL;

    printf("[GPUNow:%lu HostLaunch:%lu]: Inside test_kernel %lu with delay %d ns\n",
           timer_ticks_to_ns(t_now_ticks,rate_khz),t_host_launch,id,delay_ns);
    while (__globaltimer() < t_stop);
    printf("[GPUNow:%lu HostLaunch:%lu]: Exiting test_kernel %lu with delay %d ns\n",
           timer_ticks_to_ns(__globaltimer(),rate_khz),t_host_launch,id,delay_ns);
}

void launch_test_kernel(cudaStream_t& stream, uint64_t id, int delay_ns, uint64_t t_host_launch)
{
    uint32_t rate_khz = 1000000; // NVIDIA globaltimer is already in nanoseconds.
#if defined(__HIP_PLATFORM_AMD__)
    int device = 0, clock_rate_khz = 0;
    if(cudaGetDevice(&device) != cudaSuccess ||
       cudaDeviceGetAttribute(&clock_rate_khz, hipDeviceAttributeWallClockRate, device) != cudaSuccess ||
       clock_rate_khz <= 0) {
        fprintf(stderr, "Could not query the BW100 wall-clock rate\n");
        return;
    }
    rate_khz = uint32_t(clock_rate_khz);
#endif
    test_kernel<<<1,1,0,stream>>>(id, delay_ns, t_host_launch, rate_khz);
}
