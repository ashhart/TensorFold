// Block-64 Random Hadamard Transform (RHT) + NVFP4 (E2M1 + E4M3 gs=16 + per-row FP32 global scale) device primitives.
// Matches zig/src/families/flashnext/cuda_bf16_rht4.zig bit-for-bit on rht_sign_mask32 and B=64 Walsh-Hadamard.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "fp_pairs.cuh"

namespace tf_rht4 {

// Deterministic 32-bit Rademacher sign mask for a 32-element half-block index (matches Zig rhtSignMask32).
__device__ __host__ __forceinline__ uint32_t sign_mask32(uint32_t blk) {
    uint32_t z = blk * 0x9e3779b9u + 0x85ebca6bu;
    z ^= z >> 16;
    z *= 0x85ebca6bu;
    z ^= z >> 13;
    return z;
}

// Convert two E4M3 scale bytes to FP32 in one sm_110a hardware instruction (every finite E4M3 is exact in BF16).
__device__ __forceinline__ void e4m3_pair_f32(uint32_t b0, uint32_t b1, float& s0, float& s1) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1100
    uint32_t bf2;
    const uint16_t h = static_cast<uint16_t>((b0 & 0xFFu) | ((b1 & 0xFFu) << 8));
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(h));
    s0 = __uint_as_float(bf2 << 16);
    s1 = __uint_as_float(bf2 & 0xFFFF0000u);
#else
    s0 = tf_common::e4m3f(b0 & 0xFFu);
    s1 = tf_common::e4m3f(b1 & 0xFFu);
#endif
}

// Convert four packed E4M3 bytes (a uint32) to 4 FP32 scales in two sm_110a instructions.
__device__ __forceinline__ void e4m3_quad_f32(uint32_t packed4, float (&s)[4]) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1100
    uint32_t bf0, bf1;
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}"
        : "=r"(bf0), "=r"(bf1)
        : "r"(packed4));
    s[0] = __uint_as_float(bf0 << 16);
    s[1] = __uint_as_float(bf0 & 0xFFFF0000u);
    s[2] = __uint_as_float(bf1 << 16);
    s[3] = __uint_as_float(bf1 & 0xFFFF0000u);
#else
    s[0] = tf_common::e4m3f(packed4 & 0xFFu);
    s[1] = tf_common::e4m3f((packed4 >> 8) & 0xFFu);
    s[2] = tf_common::e4m3f((packed4 >> 16) & 0xFFu);
    s[3] = tf_common::e4m3f((packed4 >> 24) & 0xFFu);
#endif
}

// Decode one E2M1 nibble (bits 0..3) to float via exact branchless formula (values 0, 0.5, 1, 1.5, 2, 3, 4, 6).
__device__ __forceinline__ float e2m1_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t t = (mag << 6) | ((nib & 8u) << 12);
    uint32_t bf2;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(bf2) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
    return __uint_as_float(bf2 << 16);
}

// 32-lane warp online forward RHT-64 on one row's 64 BF16 inputs: T(x) = (1/8) * H_64 * (x * s).
// Lane L loads (x[2*L], x[2*L+1]) and returns bf16x2 of (T(x)[2*L], T(x)[2*L+1]).
__device__ __forceinline__ uint32_t fwht64_warp32_bf16x2(uint32_t raw2, uint32_t flip0, uint32_t flip1, int lane) {
    float v0 = __uint_as_float((raw2 << 16) ^ flip0);
    float v1 = __uint_as_float((raw2 & 0xFFFF0000u) ^ flip1);
    // Stage 0 (stride 1, in-register)
    {
        const float a = v0 + v1;
        const float b = v0 - v1;
        v0 = a;
        v1 = b;
    }
    // Stages 1..5 (strides 2, 4, 8, 16, 32 via warp shuffle)
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, d);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, d);
        const bool hi = (lane & d) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.125f;
    v1 *= 0.125f;
    uint32_t out2;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out2) : "f"(v0), "f"(v1));
    return out2;
}

// 4-lane (c = lane & 3) unpack of nvfp4.packWords + 64-pt inverse RHT -> two halves (h=0: k=0..31, h=1: k=32..63),
// each transposed so lane c holds 8 contiguous floats [h*32 + c*8 .. h*32 + c*8 + 7] in exact ascending order!
__device__ __forceinline__ void unpack_inv_rht64_4lane(uint2 words, uint32_t sc4, float row_scale, int g, int c,
                                                       float (&h0)[8], float (&h1)[8]) {
    float sc[4];
    e4m3_quad_f32(sc4, sc);
    const float g0 = sc[0] * row_scale;
    const float g1 = sc[1] * row_scale;
    const float g2 = sc[2] * row_scale;
    const float g3 = sc[3] * row_scale;
    // Unpack 16 E2M1 nibbles via 4x fp4pair (8 instructions total!) into f[idx], idx=(b5<<3)|(b4<<2)|(b3<<1)|b0.
    // In nvfp4.packWords, word v has nibble p at bits 4*p..4*p+3:
    //   p=0 -> idx=(v<<3)|0 (scale v*2+0), p=4 -> idx=(v<<3)|1 (scale v*2+0)
    //   p=1 -> idx=(v<<3)|2 (scale v*2+0), p=5 -> idx=(v<<3)|3 (scale v*2+0)
    //   p=2 -> idx=(v<<3)|4 (scale v*2+1), p=6 -> idx=(v<<3)|5 (scale v*2+1)
    //   p=3 -> idx=(v<<3)|6 (scale v*2+1), p=7 -> idx=(v<<3)|7 (scale v*2+1)
    // Notice fp4pair(w, 4*q) extracts nibble q (low half) and nibble q+4 (high half)!!
    float f[16];
    const uint32_t w0_0 = tf_common::fp4pair(words.x, 0);
    const uint32_t w0_1 = tf_common::fp4pair(words.x, 4);
    const uint32_t w0_2 = tf_common::fp4pair(words.x, 8);
    const uint32_t w0_3 = tf_common::fp4pair(words.x, 12);
    f[0] = __uint_as_float(w0_0 << 16) * g0;
    f[1] = __uint_as_float(w0_0 & 0xFFFF0000u) * g0;
    f[2] = __uint_as_float(w0_1 << 16) * g0;
    f[3] = __uint_as_float(w0_1 & 0xFFFF0000u) * g0;
    f[4] = __uint_as_float(w0_2 << 16) * g1;
    f[5] = __uint_as_float(w0_2 & 0xFFFF0000u) * g1;
    f[6] = __uint_as_float(w0_3 << 16) * g1;
    f[7] = __uint_as_float(w0_3 & 0xFFFF0000u) * g1;

    const uint32_t w1_0 = tf_common::fp4pair(words.y, 0);
    const uint32_t w1_1 = tf_common::fp4pair(words.y, 4);
    const uint32_t w1_2 = tf_common::fp4pair(words.y, 8);
    const uint32_t w1_3 = tf_common::fp4pair(words.y, 12);
    f[8]  = __uint_as_float(w1_0 << 16) * g2;
    f[9]  = __uint_as_float(w1_0 & 0xFFFF0000u) * g2;
    f[10] = __uint_as_float(w1_1 << 16) * g2;
    f[11] = __uint_as_float(w1_1 & 0xFFFF0000u) * g2;
    f[12] = __uint_as_float(w1_2 << 16) * g3;
    f[13] = __uint_as_float(w1_2 & 0xFFFF0000u) * g3;
    f[14] = __uint_as_float(w1_3 << 16) * g3;
    f[15] = __uint_as_float(w1_3 & 0xFFFF0000u) * g3;

    // 16-pt in-register FWHT (bits b0, b3, b4, b5)
#pragma unroll
    for (int st = 1; st <= 8; st <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; i += st * 2) {
#pragma unroll
            for (int j = 0; j < st; ++j) {
                const float a = f[i + j];
                const float b = f[i + j + st];
                f[i + j] = a + b;
                f[i + j + st] = a - b;
            }
        }
    }
    // Cross-lane 4-pt FWHT (bits b1, b2 across c = lane & 3)
    const unsigned full = 0xffffffffu;
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
        const bool hi = (c & d) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float o = __shfl_xor_sync(full, f[i], d);
            f[i] = hi ? (o - f[i]) : (f[i] + o);
        }
    }
    // Scale by 1/8 and apply Rademacher signs
    const uint32_t m0 = sign_mask32(static_cast<uint32_t>(g * 2));
    const uint32_t m1 = sign_mask32(static_cast<uint32_t>(g * 2 + 1));
#pragma unroll
    for (int idx = 0; idx < 16; ++idx) {
        const int b5 = (idx >> 3) & 1;
        const int b4 = (idx >> 2) & 1;
        const int b3 = (idx >> 1) & 1;
        const int b0 = idx & 1;
        const int bit = (b4 << 4) | (b3 << 3) | (c << 1) | b0;
        const uint32_t m = b5 ? m1 : m0;
        const float s = ((m >> bit) & 1u) ? -0.125f : 0.125f;
        f[idx] *= s;
    }

    // 4x4 transpose across c = 0..3 for each half (h=0: f[0..7], h=1: f[8..15])
    auto transpose_half = [&](int base, float (&out)[8]) {
        float p0x = f[base + 0], p0y = f[base + 1];
        float p1x = f[base + 2], p1y = f[base + 3];
        float p2x = f[base + 4], p2y = f[base + 5];
        float p3x = f[base + 6], p3y = f[base + 7];
        // xor 1
        const float a0x = __shfl_xor_sync(full, (c & 1) ? p0x : p1x, 1);
        const float a0y = __shfl_xor_sync(full, (c & 1) ? p0y : p1y, 1);
        const float a2x = __shfl_xor_sync(full, (c & 1) ? p2x : p3x, 1);
        const float a2y = __shfl_xor_sync(full, (c & 1) ? p2y : p3y, 1);
        if (c & 1) { p0x = a0x; p0y = a0y; p2x = a2x; p2y = a2y; }
        else       { p1x = a0x; p1y = a0y; p3x = a2x; p3y = a2y; }
        // xor 2
        const float b0x = __shfl_xor_sync(full, (c & 2) ? p0x : p2x, 2);
        const float b0y = __shfl_xor_sync(full, (c & 2) ? p0y : p2y, 2);
        const float b1x = __shfl_xor_sync(full, (c & 2) ? p1x : p3x, 2);
        const float b1y = __shfl_xor_sync(full, (c & 2) ? p1y : p3y, 2);
        if (c & 2) { p0x = b0x; p0y = b0y; p1x = b1x; p1y = b1y; }
        else       { p2x = b0x; p2y = b0y; p3x = b1x; p3y = b1y; }
        out[0] = p0x; out[1] = p0y; out[2] = p1x; out[3] = p1y;
        out[4] = p2x; out[5] = p2y; out[6] = p3x; out[7] = p3y;
    };
    transpose_half(0, h0);
    transpose_half(8, h1);
}

// Same 4-lane unpack + inverse RHT-64, but returns two uint4s of packed BF16 (8 bf16 each) for h=0 and h=1!
// Packing to bf16x2 BEFORE the 4x4 transpose halves warp shuffles and keeps registers ultra-low!
__device__ __forceinline__ void unpack_inv_rht64_4lane_bf16(uint2 words, uint32_t sc4, float row_scale, int g, int c,
                                                            uint4& out0, uint4& out1) {
    float sc[4];
    e4m3_quad_f32(sc4, sc);
    const float g0 = sc[0] * row_scale;
    const float g1 = sc[1] * row_scale;
    const float g2 = sc[2] * row_scale;
    const float g3 = sc[3] * row_scale;
    float f[16];
    const uint32_t w0_0 = tf_common::fp4pair(words.x, 0);
    const uint32_t w0_1 = tf_common::fp4pair(words.x, 4);
    const uint32_t w0_2 = tf_common::fp4pair(words.x, 8);
    const uint32_t w0_3 = tf_common::fp4pair(words.x, 12);
    f[0] = __uint_as_float(w0_0 << 16) * g0;
    f[1] = __uint_as_float(w0_0 & 0xFFFF0000u) * g0;
    f[2] = __uint_as_float(w0_1 << 16) * g0;
    f[3] = __uint_as_float(w0_1 & 0xFFFF0000u) * g0;
    f[4] = __uint_as_float(w0_2 << 16) * g1;
    f[5] = __uint_as_float(w0_2 & 0xFFFF0000u) * g1;
    f[6] = __uint_as_float(w0_3 << 16) * g1;
    f[7] = __uint_as_float(w0_3 & 0xFFFF0000u) * g1;

    const uint32_t w1_0 = tf_common::fp4pair(words.y, 0);
    const uint32_t w1_1 = tf_common::fp4pair(words.y, 4);
    const uint32_t w1_2 = tf_common::fp4pair(words.y, 8);
    const uint32_t w1_3 = tf_common::fp4pair(words.y, 12);
    f[8]  = __uint_as_float(w1_0 << 16) * g2;
    f[9]  = __uint_as_float(w1_0 & 0xFFFF0000u) * g2;
    f[10] = __uint_as_float(w1_1 << 16) * g2;
    f[11] = __uint_as_float(w1_1 & 0xFFFF0000u) * g2;
    f[12] = __uint_as_float(w1_2 << 16) * g3;
    f[13] = __uint_as_float(w1_2 & 0xFFFF0000u) * g3;
    f[14] = __uint_as_float(w1_3 << 16) * g3;
    f[15] = __uint_as_float(w1_3 & 0xFFFF0000u) * g3;

#pragma unroll
    for (int st = 1; st <= 8; st <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; i += st * 2) {
#pragma unroll
            for (int j = 0; j < st; ++j) {
                const float a = f[i + j];
                const float b = f[i + j + st];
                f[i + j] = a + b;
                f[i + j + st] = a - b;
            }
        }
    }
    const unsigned full = 0xffffffffu;
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
        const bool hi = (c & d) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float o = __shfl_xor_sync(full, f[i], d);
            f[i] = hi ? (o - f[i]) : (f[i] + o);
        }
    }
    const uint32_t m0 = sign_mask32(static_cast<uint32_t>(g * 2));
    const uint32_t m1 = sign_mask32(static_cast<uint32_t>(g * 2 + 1));
    auto pack_transpose_half = [&](int base, uint32_t m) -> uint4 {
        uint32_t r[4];
#pragma unroll
        for (int q2 = 0; q2 < 4; ++q2) {
            const int bit = (q2 << 3) | (c << 1);
            const float s0 = ((m >> bit) & 1u) ? -0.125f : 0.125f;
            const float s1 = ((m >> (bit + 1)) & 1u) ? -0.125f : 0.125f;
            const float v0 = f[base + q2 * 2] * s0;
            const float v1 = f[base + q2 * 2 + 1] * s1;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r[q2]) : "f"(v0), "f"(v1));
        }
        const uint32_t u0 = __shfl_xor_sync(full, (c & 1) ? r[0] : r[1], 1);
        const uint32_t u2 = __shfl_xor_sync(full, (c & 1) ? r[2] : r[3], 1);
        if (c & 1) { r[0] = u0; r[2] = u2; } else { r[1] = u0; r[3] = u2; }
        const uint32_t v0 = __shfl_xor_sync(full, (c & 2) ? r[0] : r[2], 2);
        const uint32_t v1 = __shfl_xor_sync(full, (c & 2) ? r[1] : r[3], 2);
        if (c & 2) { r[0] = v0; r[1] = v1; } else { r[2] = v0; r[3] = v1; }
        return make_uint4(r[0], r[1], r[2], r[3]);
    };
    out0 = pack_transpose_half(0, m0);
    out1 = pack_transpose_half(8, m1);
}

}  // namespace tf_rht4
