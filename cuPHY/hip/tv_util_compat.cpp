#include "util.hpp"
#include <stdexcept>

// Multi-cell correctness runs use zero artificial delay.  Keep that path
// explicit; CUDA's %globaltimer and %smid inline assembly have no source-level
// equivalent with the same units/semantics on gfx936.
void gpu_us_delay(uint32_t delay_us, int, hipStream_t, bool)
{
    if(delay_us != 0)
        throw std::runtime_error("artificial GPU delay is not supported by the BW100 TV runner");
}

void gpu_ms_delay(uint32_t delay_ms, int gpuId, hipStream_t stream)
{
    gpu_us_delay(delay_ms * 1000, gpuId, stream, false);
}

void gpu_ms_sleep(uint32_t sleep_ms, int gpuId, hipStream_t stream)
{
    gpu_ms_delay(sleep_ms, gpuId, stream);
}

void gpu_empty_kernel(hipStream_t) {}

