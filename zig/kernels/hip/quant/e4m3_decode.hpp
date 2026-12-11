#pragma once

// Branchless, FTZ-immune exact OCP E4M3FN decode for HIP (gfx11 / RDNA3) and host verification.

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define TF_E4M3_DECL __device__ __forceinline__
#else
#include <cstring>
#define TF_E4M3_DECL static inline
#endif

namespace tf {
namespace rocm {

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ float e4m3_u32_to_f32(uint32_t u) { return __uint_as_float(u); }

__device__ __forceinline__ uint32_t e4m3_f32_to_u32(float f) { return __float_as_uint(f); }
#else
static inline float e4m3_u32_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t e4m3_f32_to_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
#endif

// Branchless FTZ-immune exact OCP E4M3FN -> FP32; 0x7f and 0xff map to canonical qNaN 0x7fc00000.
TF_E4M3_DECL float e4m3_to_f32_branchless(uint32_t c) {
    const uint32_t s = (c & 0x80u) << 24;
    const uint32_t mag = c & 0x7fu;
    const uint32_t norm_bits = (mag + (120u << 3)) << 20;
    // 0x46800000 is 16384.0f (2^14, 1 ULP = 2^-9): subnormal m * 2^-9 forms zero denormals under FTZ.
    const float sub_f = e4m3_u32_to_f32(0x46800000u | mag) - 16384.0f;
    const uint32_t sub_bits = e4m3_f32_to_u32(sub_f);
    const uint32_t mag_bits = (mag < 8u) ? sub_bits : norm_bits;
    const uint32_t bits = (mag == 0x7fu) ? 0x7fc00000u : (s | mag_bits);
    return e4m3_u32_to_f32(bits);
}

// Branchless FTZ-immune exact OCP E4M3FN -> IEEE-754 FP16 bits; 0x7f and 0xff map to canonical qNaN 0x7e00.
TF_E4M3_DECL uint16_t e4m3_to_f16_bits_branchless(uint32_t c) {
    const uint32_t s = (c & 0x80u) << 8;
    const uint32_t mag = c & 0x7fu;
    const uint32_t norm_bits = (mag + (8u << 3)) << 7;
    // Packed high bytes of exact normal FP16 encodings for E4M3 subnormals m = 0..7 (zero denormals).
    const uint32_t sub_hi = static_cast<uint32_t>((0x232221201e1c1800ull >> ((mag & 7u) * 8u)) & 0xffu);
    const uint32_t sub_bits = sub_hi << 8;
    const uint32_t mag_bits = (mag < 8u) ? sub_bits : norm_bits;
    const uint32_t bits = (mag == 0x7fu) ? 0x7e00u : (s | mag_bits);
    return static_cast<uint16_t>(bits);
}

// Packed 2-way gfx11 E4M3 -> FP16x2 raw bits: low byte -> bits [15:0], second byte -> bits [31:16].
TF_E4M3_DECL uint32_t e4m3x2_to_f16x2_branchless(uint32_t packed) {
    const uint32_t lo = e4m3_to_f16_bits_branchless(packed & 0xffu);
    const uint32_t hi = e4m3_to_f16_bits_branchless((packed >> 8) & 0xffu);
    return lo | (hi << 16);
}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
// Packed 2-way gfx11 E4M3 -> __half2 preserving exact subnormals, signed zero and canonical qNaN.
__device__ __forceinline__ __half2 e4m3x2_to_half2_branchless(uint32_t packed) {
    return __builtin_bit_cast(__half2, e4m3x2_to_f16x2_branchless(packed));
}
#endif

}  // namespace rocm
}  // namespace tf
