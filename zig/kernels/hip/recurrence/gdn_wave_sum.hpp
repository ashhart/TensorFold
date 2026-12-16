#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace tf {
namespace rocm {

// Interleaved 2-way wave sum in exact 16->8->4->2->1 xor-butterfly order (0-ULP bit-exact to gca_wave_sum).
__device__ __forceinline__ void gca_wave_sum2(float& a, float& b) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) {
        const float oa = __uint_as_float(xchg(__float_as_uint(a)));
        const float ob = __uint_as_float(xchg(__float_as_uint(b)));
        a += oa;
        b += ob;
    };
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        a += __shfl_xor(a, mask, 32);
        b += __shfl_xor(b, mask, 32);
    }
    a = __shfl(a, 0, 32);
    b = __shfl(b, 0, 32);
#endif
}

// Interleaved 4-way wave sum in exact 16->8->4->2->1 xor-butterfly order (0-ULP bit-exact to gca_wave_sum).
__device__ __forceinline__ void gca_wave_sum4(float& a, float& b, float& c, float& d) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) {
        const float oa = __uint_as_float(xchg(__float_as_uint(a)));
        const float ob = __uint_as_float(xchg(__float_as_uint(b)));
        const float oc = __uint_as_float(xchg(__float_as_uint(c)));
        const float od = __uint_as_float(xchg(__float_as_uint(d)));
        a += oa;
        b += ob;
        c += oc;
        d += od;
    };
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
#else
    gca_wave_sum2(a, b);
    gca_wave_sum2(c, d);
#endif
}

template <int RPW>
__device__ __forceinline__ void gca_wave_sum_arr(float (&v)[RPW]) {
    if constexpr (RPW == 2) {
        gca_wave_sum2(v[0], v[1]);
    } else if constexpr (RPW == 4) {
        gca_wave_sum4(v[0], v[1], v[2], v[3]);
    } else {
        gca_wave_sum4(v[0], v[1], v[2], v[3]);
        gca_wave_sum4(v[4], v[5], v[6], v[7]);
    }
}

}  // namespace rocm
}  // namespace tf
