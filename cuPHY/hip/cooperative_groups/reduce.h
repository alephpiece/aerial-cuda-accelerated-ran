#pragma once

#include <hip/hip_cooperative_groups.h>

// DTK 25.10's packaged cooperative_groups/reduce.h references an absent
// internal header.  These CUDA-compatible operations use the group shuffle
// interface and work for both 32-lane tiles and full Wave64 groups.
namespace cooperative_groups {

template<class T>
struct plus {
    __device__ __forceinline__ T operator()(const T& lhs, const T& rhs) const
    {
        return lhs + rhs;
    }
};

template<class T>
struct greater {
    __device__ __forceinline__ T operator()(const T& lhs, const T& rhs) const
    {
        return lhs > rhs ? lhs : rhs;
    }
};

template<class Group, class T, class Op>
__device__ __forceinline__ T reduce(const Group& group, T value, Op op)
{
    for(unsigned int offset = group.size() / 2; offset != 0; offset >>= 1)
    {
        const T other = group.shfl_down(value, offset);
        if(group.thread_rank() < offset)
        {
            value = op(value, other);
        }
    }
    return group.shfl(value, 0);
}

} // namespace cooperative_groups
