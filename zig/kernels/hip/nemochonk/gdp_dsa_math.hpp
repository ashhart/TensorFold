#pragma once

// The CPU contract exercises the same scalar operations, without an installed HIP SDK.
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#include "../common/arch.hpp"
#include "../ops/common.hpp"
#define NC_INLINE __device__ __forceinline__
#else
#define NC_INLINE inline
#endif

namespace tf::nc {
using bf = uint16_t;

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
NC_INLINE float unpack(bf x) { return bf16_to_float(x); }
NC_INLINE bf pack(float x) { return float_to_bf16(x); }
NC_INLINE float inv_sqrt(float x) { return rsqrtf(x); }

NC_INLINE float wave_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return x;
}

NC_INLINE float wave_max(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x = fmaxf(x, __shfl_xor(x, mask, 32));
    return x;
}
#else
NC_INLINE float unpack(bf x) { return __builtin_bit_cast(float, uint32_t(x) << 16); }
NC_INLINE bf pack(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    return x != x ? bf(0x7fc0) : bf((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
NC_INLINE float inv_sqrt(float x) { return 1.f / sqrtf(x); }
#endif

NC_INLINE float round_bf(float x) { return unpack(pack(x)); }
NC_INLINE float logistic(float x) { return 1.f / (1.f + expf(-x)); }
NC_INLINE float activate(float x) { return x * logistic(x); }
}  // namespace tf::nc
