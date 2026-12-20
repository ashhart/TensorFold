// SPDX-License-Identifier: Apache-2.0 | Mistral 5 (NemoChonk-Nano/Flash) gfx1201 HIP numeric helpers.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

constexpr float kHadScale = 0.08838834764831845f;

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    if (f != f) return 0x7fc0u;
    const uint32_t u = __float_as_uint(f);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ float bf16r(float f) {
    return bf16_to_f32(f32_to_bf16_rn(f));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Non-gated tanh-clamped squared ReLU with the BF16 rounding points of Mistral's reference.
__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (clamp_scale > 0.0f) v = clamp_scale * tanhf(x * inv_clamp_scale);
    v = bf16r(v);
    const float r = v > 0.0f ? v : 0.0f;
    return bf16r(r * r);
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ int wave_reduce_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// OCP MXFP4 E2M1 nibble (4-bit signed magnitude) to FP32, branchless.
__device__ __forceinline__ float fp4_e2m1(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t e = (nib >> 1) & 3u;
    const uint32_t m = nib & 1u;
    const uint32_t norm = ((e + 126u) << 23) | (m << 22);
    const uint32_t sub = m ? 0x3f000000u : 0u;
    const uint32_t mag = e ? norm : sub;
    return __uint_as_float(s | mag);
}

// E8M0 unsigned exponent byte to power-of-two FP32 scale.
__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    const uint32_t bits = (s == 0) ? 0x00400000u : (static_cast<uint32_t>(s) << 23);
    return __uint_as_float(bits);
}

// Branchless FTZ-immune OCP FP8 E4M3FN encode (finite values saturate to 448, NaN to 0x7f).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7fffffffu;
    const uint32_t nan = mag > 0x7f800000u;
    const uint32_t qn = (mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20;
    const int32_t en = static_cast<int32_t>(qn >> 3) - 120;
    uint32_t cn = (en >= 0) ? ((static_cast<uint32_t>(en) << 3) | (qn & 7u)) : 0u;
    cn = cn > 0x7eu ? 0x7eu : cn;
    const float a = __uint_as_float(mag);
    const int32_t rsub = __float2int_rn(a * 512.0f);
    const uint32_t cb = static_cast<uint32_t>(rsub) > 8u ? 8u : static_cast<uint32_t>(rsub);
    const uint32_t code = (mag < 0x3c800000u) ? cb : cn;
    return static_cast<uint8_t>(nan ? 0x7fu : (sign | code));
}

// Branchless FTZ-immune exact OCP FP8 E4M3FN decode (0x7f/0xff map to canonical qNaN).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t c) {
    const uint32_t ci = c;
    const uint32_t s = (ci & 0x80u) << 24;
    const uint32_t mag = ci & 0x7fu;
    const uint32_t norm_bits = (mag + (120u << 3)) << 20;
    const float sub_f = __uint_as_float(0x46800000u | mag) - 16384.0f;
    const uint32_t sub_bits = __float_as_uint(sub_f);
    const uint32_t mag_bits = (mag < 8u) ? sub_bits : norm_bits;
    const uint32_t bits = (mag == 0x7fu) ? 0x7fc00000u : (s | mag_bits);
    return __uint_as_float(bits);
}

// Unscaled 128-point Walsh-Hadamard transform in register, 4 values a lane (4 * lane + j).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}
