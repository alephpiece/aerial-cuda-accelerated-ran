#pragma once

// Benchmark entry points only. Keep the existing device libraries and PHY
// kernels untouched while exposing reference failures and timing messages
// suppressed by the minimal no-fmtlog build.
#include "runtime.hpp"
#include "nvlog.hpp"
#include "fmt/format.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__)
namespace cuphy_hip_benchmark {
template <typename T> decltype(auto) printable(const T& value)
{
    if constexpr(std::is_enum_v<T>)
        return static_cast<std::underlying_type_t<T>>(value);
    else if constexpr(std::is_pointer_v<T> && !std::is_convertible_v<T, const char*>)
        return static_cast<const void*>(value);
    else if constexpr(fmt::is_formattable<T>::value)
        return (value);
    else
        return "<unformattable>";
}

template <typename... Args>
void log(const char* level, const char* format, const Args&... args)
{
    static const bool enabled = std::getenv("CUPHY_HIP_BENCHMARK_LOG") != nullptr;
    if(!enabled) return;
    try
    {
        const auto message = fmt::format(fmt::runtime(format), printable(args)...);
        std::fprintf(stdout, "[%s] %s\n", level, message.c_str());
    }
    catch(const std::exception& error)
    {
        std::fprintf(stdout, "[LOG_FORMAT_ERROR] %s: %s\n", format, error.what());
    }
}
} // namespace cuphy_hip_benchmark

#undef NVLOGI_FMT
#undef NVLOGW_FMT
#undef NVLOGC_FMT
#undef NVLOGE_FMT
#undef NVLOGE_NO_FMT
#undef NVLOGI_FMT_EVT
#define NVLOGI_FMT(component, format, ...) cuphy_hip_benchmark::log("INF", format, ##__VA_ARGS__)
#define NVLOGW_FMT(component, format, ...) cuphy_hip_benchmark::log("WRN", format, ##__VA_ARGS__)
#define NVLOGC_FMT(component, format, ...) cuphy_hip_benchmark::log("CON", format, ##__VA_ARGS__)
#define NVLOGE_FMT(component, event, format, ...) cuphy_hip_benchmark::log("ERR", format, ##__VA_ARGS__)
#define NVLOGE_NO_FMT(component, event, format, ...) cuphy_hip_benchmark::log("ERR", format, ##__VA_ARGS__)
#define NVLOGI_FMT_EVT(component, event, format, ...) cuphy_hip_benchmark::log("INF", format, ##__VA_ARGS__)
#endif
