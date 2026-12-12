// Shared sm_110a zero-spill inline epilogue quantization primitives for TensorFold v13 DRAM-Zero Fusion:
//   - Canonical 128x4 cuBLASLt/CUTLASS scale-factor swizzle (`sf_swizzle_128x4`)
//   - In-register 8-lane x 8-elem Block-64 forward RHT + NVFP4 (E2M1x2 + VEC16_UE4M3, 4B packed SF stores)
//   - In-register plain NVFP4 (gs=16, no FWHT)
//   - In-register block-32 MXFP8 (E4M3 + UE8M0) in 3 zero-SMEM warp topologies:
//       * 4-lane x 8 floats/lane (`quant_block32_mxfp8_4lane_emit` -> thor_lane, GDN back_norm, HC upmix)
//       * 8-lane x 4 floats/lane (`quant_block32_mxfp8_8lane_emit` -> DSA epilogue_mxf8_coalesced_hv)
//       * 1-thread x 32 floats   (`quant_block32_mxfp8_1thread_emit` -> DSA split_merge_mxf8)
// Shared by V13-F1 (thor_lane.cu, thor_attn_tc_d8.cuh), V13-F2 (thor_gdn.cu), and V13-F3 (thor_hc_d8.cuh).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "rht4.cuh"

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define TF_RHT4_EPI_F2FP 1
#else
#define TF_RHT4_EPI_F2FP 0
#endif

namespace rht4_epi {

// Exact cuBLASLt 128x4 swizzled VEC16_UE4M3 / VEC32_UE8M0 scale-factor byte offset.
// `col` is g16 in [0, K/16) with cp = ((K >> 4) + 3) & ~3 for NVFP4, or
//          g32 in [0, K/32) with cp = ((K >> 5) + 3) & ~3 for MXFP8.
// When (col & 3) == 0, the returned byte offset is 4-byte aligned and 4 consecutive col scales are contiguous.
__device__ __host__ __forceinline__ size_t sf_swizzle_128x4(long long row, int col, int cp) {
    return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
            ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}

// Exact FP32 lookup table for (e4m3_to_f32(b) != 0 ? 4.0f / e4m3_to_f32(b) : 0.0f), b in [0..127].
// Matches thor_experts_w4a4.cuh W4_INV_E4M3 bit-for-bit; eliminates MUFU.RCP and E4M3 decode on the hot path.
[[maybe_unused]] static __device__ __constant__ const float W4_INV_E4M3[128] = {
    0.0f,         2048.0f,       1024.0f,       682.6667f,     512.0f,        409.6f,        341.333344f,   292.571442f,
    256.0f,       227.555557f,   204.8f,        186.181824f,   170.666672f,   157.538467f,   146.285721f,   136.53334f,
    128.0f,       113.777779f,   102.4f,        93.09091f,     85.3333359f,   78.76923f,     73.14286f,     68.26667f,
    64.0f,        56.88889f,     51.2f,         46.5454559f,   42.6666679f,   39.3846169f,   36.57143f,     34.1333351f,
    32.0f,        28.4444447f,   25.6f,         23.272728f,    21.333334f,    19.6923084f,   18.2857151f,   17.0666676f,
    16.0f,        14.2222223f,   12.8f,         11.636364f,    10.666667f,    9.846154f,     9.142858f,     8.533334f,
    8.0f,         7.111111f,     6.4f,          5.818182f,     5.33333349f,   4.923077f,     4.571429f,     4.266667f,
    4.0f,         3.55555558f,   3.2f,          2.909091f,     2.66666675f,   2.46153855f,   2.28571439f,   2.13333344f,
    2.0f,         1.77777779f,   1.6f,          1.4545455f,    1.33333337f,   1.23076928f,   1.14285719f,   1.06666672f,
    1.0f,         0.8888889f,    0.8f,          0.727272749f,  0.6666667f,    0.615384638f,  0.5714286f,    0.533333361f,
    0.5f,         0.444444448f,  0.4f,          0.363636374f,  0.333333343f,  0.307692319f,  0.2857143f,    0.266666681f,
    0.25f,        0.222222224f,  0.2f,          0.181818187f,  0.166666672f,  0.15384616f,   0.142857149f,  0.13333334f,
    0.125f,       0.111111112f,  0.1f,          0.09090909f,   0.0833333358f, 0.07692308f,   0.0714285746f, 0.06666667f,
    0.0625f,      0.055555556f,  0.05f,         0.0454545468f, 0.0416666679f, 0.03846154f,   0.0357142873f, 0.0333333351f,
    0.03125f,     0.027777778f,  0.025f,        0.0227272734f, 0.020833334f,  0.01923077f,   0.0178571437f, 0.0166666675f,
    0.015625f,    0.013888889f,  0.0125f,       0.0113636367f, 0.010416667f,  0.009615385f,  0.008928572f,  0.0f,
};

__device__ __forceinline__ uint16_t cvt_e4m3x2_f32(float lo, float hi) {
#if TF_RHT4_EPI_F2FP
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(lo), "f"(hi));
    return h;
#else
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ uint32_t cvt_e4m3x4_f32(float a, float b, float c, float d) {
    const uint16_t p0 = cvt_e4m3x2_f32(a, b);
    const uint16_t p1 = cvt_e4m3x2_f32(c, d);
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

__device__ __forceinline__ uint32_t cvt_e4m3_byte(float v) {
#if TF_RHT4_EPI_F2FP
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h) : "f"(0.0f), "f"(v));
    return static_cast<uint32_t>(h & 0xFFu);
#else
    return static_cast<uint32_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint32_t b) {
#if TF_RHT4_EPI_F2FP
    const uint16_t h = static_cast<uint16_t>(b & 0xFFu);
    uint32_t bf2;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(h));
    return __uint_as_float(bf2 << 16);
#else
    return tf_common::e4m3f(b & 0xFFu);
#endif
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_f32(float lo_val, float hi_val) {
#if TF_RHT4_EPI_F2FP
    uint32_t out;
    asm("{\n\t.reg .b8 q;\n\tcvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\tcvt.u32.u8 %0, q;\n\t}\n"
        : "=r"(out)
        : "f"(hi_val), "f"(lo_val));
    return out;
#else
    auto q1 = [](float v) -> uint32_t {
        const float a = fabsf(v);
        uint32_t c = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u : (a < 1.75f) ? 3u
                   : (a <= 2.5f) ? 4u : (a < 3.5f) ? 5u : (a <= 5.0f) ? 6u : 7u;
        return (v < 0.0f && c != 0u) ? (c | 8u) : c;
    };
    return q1(lo_val) | (q1(hi_val) << 4);
#endif
}

__device__ __forceinline__ float blk8_bf16_absmax(const uint4& raw) {
#if TF_RHT4_EPI_F2FP
    uint32_t m0, m1, m;
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m0) : "r"(raw.x & 0x7FFF7FFFu), "r"(raw.y & 0x7FFF7FFFu));
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m1) : "r"(raw.z & 0x7FFF7FFFu), "r"(raw.w & 0x7FFF7FFFu));
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m) : "r"(m0), "r"(m1));
    return fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#else
    const float a0 = fmaxf(fabsf(__uint_as_float(raw.x << 16)), fabsf(__uint_as_float(raw.x & 0xFFFF0000u)));
    const float a1 = fmaxf(fabsf(__uint_as_float(raw.y << 16)), fabsf(__uint_as_float(raw.y & 0xFFFF0000u)));
    const float a2 = fmaxf(fabsf(__uint_as_float(raw.z << 16)), fabsf(__uint_as_float(raw.z & 0xFFFF0000u)));
    const float a3 = fmaxf(fabsf(__uint_as_float(raw.w << 16)), fabsf(__uint_as_float(raw.w & 0xFFFF0000u)));
    return fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
#endif
}

// Compute canonical non-clipping OCP MXFP8 UE8M0 scale byte `e_out` and exact power-of-two `inv_scale_out = 2^(127-e)`
// from a 32-element block absmax (bit-exact to thor_lane.cu::tf_thor_lane_quant_mxfp8).
__device__ __forceinline__ void mxfp8_ue8m0_from_amax(float amax, bool valid, uint32_t& e_out, float& inv_scale_out) {
    uint32_t e = 127u;
    float inv_scale = 1.0f;
    if (valid && amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
    }
    e_out = e;
    inv_scale_out = inv_scale;
}

// Apply deterministic Block-64 Rademacher signs (matching tf_rht4::sign_mask32 / Zig rhtSignMask32) to 8 contiguous
// float elements held by lane `lane_in_8` (0..7) inside 64-element block `blk64`.
__device__ __forceinline__ void apply_rht64_signs_8(float (&v)[8], int blk64, int lane_in_8) {
    const uint32_t smask =
        tf_rht4::sign_mask32(static_cast<uint32_t>(blk64 * 2 + (lane_in_8 >> 2))) >> ((lane_in_8 & 3) * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = __uint_as_float(__float_as_uint(v[e]) ^ (((smask >> e) & 1u) << 31));
    }
}

// Unpack 8 contiguous BF16 values from `raw` with inline Rademacher sign flip for (blk64, lane_in_8).
__device__ __forceinline__ void unpack_bf16x8_rht64_signs(const uint4& raw, int blk64, int lane_in_8, float (&v)[8]) {
    const uint32_t smask =
        tf_rht4::sign_mask32(static_cast<uint32_t>(blk64 * 2 + (lane_in_8 >> 2))) >> ((lane_in_8 & 3) * 8);
    v[0] = __uint_as_float((raw.x << 16) ^ (((smask >> 0) & 1u) << 31));
    v[1] = __uint_as_float((raw.x & 0xFFFF0000u) ^ (((smask >> 1) & 1u) << 31));
    v[2] = __uint_as_float((raw.y << 16) ^ (((smask >> 2) & 1u) << 31));
    v[3] = __uint_as_float((raw.y & 0xFFFF0000u) ^ (((smask >> 3) & 1u) << 31));
    v[4] = __uint_as_float((raw.z << 16) ^ (((smask >> 4) & 1u) << 31));
    v[5] = __uint_as_float((raw.z & 0xFFFF0000u) ^ (((smask >> 5) & 1u) << 31));
    v[6] = __uint_as_float((raw.w << 16) ^ (((smask >> 6) & 1u) << 31));
    v[7] = __uint_as_float((raw.w & 0xFFFF0000u) ^ (((smask >> 7) & 1u) << 31));
}

// In-register Block-64 Walsh-Hadamard transform (8 consecutive lanes x 8 elems/lane = 64 elems, 0 SMEM, 0 spills):
// 3 local register butterflies (bits 0, 1, 2) + 3 warp shfl_xor butterflies (bits 3, 4, 5 on lane_in_8) * (1/8.0f).
__device__ __forceinline__ void fwht64_8x8_reg(float (&v)[8], int lane_in_8, unsigned full_mask = 0xffffffffu) {
    // Local 8-pt FWHT (bits 0, 1, 2)
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i] + v[i + 1];
        const float b = v[i] - v[i + 1];
        v[i] = a;
        v[i + 1] = b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float a = v[i + j] + v[i + j + 2];
            const float b = v[i + j] - v[i + j + 2];
            v[i + j] = a;
            v[i + j + 2] = b;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j] + v[j + 4];
        const float b = v[j] - v[j + 4];
        v[j] = a;
        v[j + 4] = b;
    }
    // Cross-lane 8-pt FWHT (bits 3, 4, 5 within each 8-lane sub-block)
#pragma unroll
    for (int d = 1; d <= 4; d <<= 1) {
        const bool hi = (lane_in_8 & d) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(full_mask, v[e], d);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= 0.125f;
}

// Quantize one already-rotated (or plain) 64-element block held across 8 consecutive lanes (lane_in_8 = 0..7, 8 floats/lane)
// into row-major CUDA_R_4F_E2M1 X_q [M, K/2] + 128x4 swizzled VEC16_UE4M3 X_sf [M_pad128, K/16] using fixed global scale
// `act_gs` (4.0f for thor_lane activations). Zero SMEM, zero MUFU.RCP (W4_INV_E4M3 LUT), 4-byte packed SF store.
__device__ __forceinline__ void quant_block64_nvfp4_emit(const float (&v)[8], long long row, int blk64, int lane_in_8,
                                                         float act_gs, uint8_t* __restrict__ X_q,
                                                         uint8_t* __restrict__ X_sf, int K, int kp16_pad4, bool valid,
                                                         unsigned full_mask = 0xffffffffu) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    // gs = 16 spans 2 adjacent lanes (lane_in_8 and lane_in_8 ^ 1)
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 1));
    uint32_t sf8 = valid ? cvt_e4m3_byte(amax * (act_gs * (1.0f / 6.0f))) : 0u;
    if (valid && amax > 0.0f && sf8 == 0u) sf8 = 1u;
    const float mul = valid ? (W4_INV_E4M3[sf8 & 127u] * (act_gs * 0.25f)) : 0.0f;
    if (valid) {
        const uint32_t q0 = cvt_e2m1x2_f32(v[0] * mul, v[1] * mul);
        const uint32_t q1 = cvt_e2m1x2_f32(v[2] * mul, v[3] * mul);
        const uint32_t q2 = cvt_e2m1x2_f32(v[4] * mul, v[5] * mul);
        const uint32_t q3 = cvt_e2m1x2_f32(v[6] * mul, v[7] * mul);
        *reinterpret_cast<uint32_t*>(X_q + row * (K >> 1) + blk64 * 32 + lane_in_8 * 4) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    // Pack 4 gs=16 scales for blk64 (from lane_in_8 = 0, 2, 4, 6) into one aligned 4-byte store.
    const uint32_t s1 = __shfl_down_sync(full_mask, sf8, 2);
    const uint32_t s2 = __shfl_down_sync(full_mask, sf8, 4);
    const uint32_t s3 = __shfl_down_sync(full_mask, sf8, 6);
    if (lane_in_8 == 0) {
        const uint32_t sf4 = (sf8 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(X_sf + sf_swizzle_128x4(row, blk64 << 2, kp16_pad4)) = sf4;
    }
}

// Convenience: inline Block-64 RHT + NVFP4 emit from 8 FP32 registers (for F2 GDN / F3 HC epilogues).
__device__ __forceinline__ void quant_block64_rht4_nvfp4_emit(float (&v)[8], long long row, int blk64, int lane_in_8,
                                                              float act_gs, uint8_t* __restrict__ X_q,
                                                              uint8_t* __restrict__ X_sf, int K, int kp16_pad4,
                                                              bool valid, unsigned full_mask = 0xffffffffu) {
    apply_rht64_signs_8(v, blk64, lane_in_8);
    fwht64_8x8_reg(v, lane_in_8, full_mask);
    quant_block64_nvfp4_emit(v, row, blk64, lane_in_8, act_gs, X_q, X_sf, K, kp16_pad4, valid, full_mask);
}

// Convenience: inline Block-64 RHT + NVFP4 emit from 8 packed BF16 values in `raw` (for thor_lane & shared SwiGLU).
__device__ __forceinline__ void quant_block64_rht4_nvfp4_bf16x8_emit(const uint4& raw, long long row, int blk64,
                                                                     int lane_in_8, float act_gs,
                                                                     uint8_t* __restrict__ X_q,
                                                                     uint8_t* __restrict__ X_sf, int K, int kp16_pad4,
                                                                     bool valid, unsigned full_mask = 0xffffffffu) {
    float v[8];
    unpack_bf16x8_rht64_signs(raw, blk64, lane_in_8, v);
    fwht64_8x8_reg(v, lane_in_8, full_mask);
    quant_block64_nvfp4_emit(v, row, blk64, lane_in_8, act_gs, X_q, X_sf, K, kp16_pad4, valid, full_mask);
}

// Convenience: plain (no FWHT) NVFP4 emit from 8 packed BF16 values in `raw` (2 lanes = gs=16, 8 lanes = 4B SF).
__device__ __forceinline__ void quant_block64_plain_nvfp4_bf16x8_emit(const uint4& raw, long long row, int blk64,
                                                                      int lane_in_8, float act_gs,
                                                                      uint8_t* __restrict__ X_q,
                                                                      uint8_t* __restrict__ X_sf, int K, int kp16_pad4,
                                                                      bool valid, unsigned full_mask = 0xffffffffu) {
    float amax = blk8_bf16_absmax(raw);
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 1));
    uint32_t sf8 = valid ? cvt_e4m3_byte(amax * (act_gs * (1.0f / 6.0f))) : 0u;
    if (valid && amax > 0.0f && sf8 == 0u) sf8 = 1u;
    const float mul = valid ? (W4_INV_E4M3[sf8 & 127u] * (act_gs * 0.25f)) : 0.0f;
    if (valid) {
        const uint32_t q0 = cvt_e2m1x2_f32(__uint_as_float(raw.x << 16) * mul, __uint_as_float(raw.x & 0xFFFF0000u) * mul);
        const uint32_t q1 = cvt_e2m1x2_f32(__uint_as_float(raw.y << 16) * mul, __uint_as_float(raw.y & 0xFFFF0000u) * mul);
        const uint32_t q2 = cvt_e2m1x2_f32(__uint_as_float(raw.z << 16) * mul, __uint_as_float(raw.z & 0xFFFF0000u) * mul);
        const uint32_t q3 = cvt_e2m1x2_f32(__uint_as_float(raw.w << 16) * mul, __uint_as_float(raw.w & 0xFFFF0000u) * mul);
        *reinterpret_cast<uint32_t*>(X_q + row * (K >> 1) + blk64 * 32 + lane_in_8 * 4) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    const uint32_t s1 = __shfl_down_sync(full_mask, sf8, 2);
    const uint32_t s2 = __shfl_down_sync(full_mask, sf8, 4);
    const uint32_t s3 = __shfl_down_sync(full_mask, sf8, 6);
    if (lane_in_8 == 0) {
        const uint32_t sf4 = (sf8 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(X_sf + sf_swizzle_128x4(row, blk64 << 2, kp16_pad4)) = sf4;
    }
}

// Block-32 MXFP8 emit: 4 consecutive lanes (lane_in_4 = 0..3) x 8 contiguous floats/lane = 32 elements.
// 100% local to 4 lanes, zero cross-head/cross-CTA sync, coalesced 8-byte uint2 store per lane (32 B/group).
__device__ __forceinline__ void quant_block32_mxfp8_4lane_emit(const float (&v)[8], long long row, int blk32,
                                                               int lane_in_4, uint8_t* __restrict__ X_q,
                                                               uint8_t* __restrict__ X_sf, int K, int kp32_pad4,
                                                               bool valid, unsigned full_mask = 0xffffffffu) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 2));
    uint32_t e;
    float inv_scale;
    mxfp8_ue8m0_from_amax(amax, valid, e, inv_scale);
    if (valid) {
        const uint32_t w0 = cvt_e4m3x4_f32(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
        const uint32_t w1 = cvt_e4m3x4_f32(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
        *reinterpret_cast<uint2*>(X_q + row * K + blk32 * 32 + lane_in_4 * 8) = make_uint2(w0, w1);
    }
    if (lane_in_4 == 0) X_sf[sf_swizzle_128x4(row, blk32, kp32_pad4)] = static_cast<uint8_t>(e);
}

// Block-32 MXFP8 emit from 8 packed BF16 values in `raw` (4 lanes x 8 bf16/lane = 32 elems).
__device__ __forceinline__ void quant_block32_mxfp8_4lane_bf16x8_emit(const uint4& raw, long long row, int blk32,
                                                                      int lane_in_4, uint8_t* __restrict__ X_q,
                                                                      uint8_t* __restrict__ X_sf, int K, int kp32_pad4,
                                                                      bool valid, unsigned full_mask = 0xffffffffu) {
    float amax = blk8_bf16_absmax(raw);
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 2));
    uint32_t e;
    float inv_scale;
    mxfp8_ue8m0_from_amax(amax, valid, e, inv_scale);
    if (valid) {
        const uint32_t w0 = cvt_e4m3x4_f32(__uint_as_float(raw.x << 16) * inv_scale,
                                           __uint_as_float(raw.x & 0xFFFF0000u) * inv_scale,
                                           __uint_as_float(raw.y << 16) * inv_scale,
                                           __uint_as_float(raw.y & 0xFFFF0000u) * inv_scale);
        const uint32_t w1 = cvt_e4m3x4_f32(__uint_as_float(raw.z << 16) * inv_scale,
                                           __uint_as_float(raw.z & 0xFFFF0000u) * inv_scale,
                                           __uint_as_float(raw.w << 16) * inv_scale,
                                           __uint_as_float(raw.w & 0xFFFF0000u) * inv_scale);
        *reinterpret_cast<uint2*>(X_q + row * K + blk32 * 32 + lane_in_4 * 8) = make_uint2(w0, w1);
    }
    if (lane_in_4 == 0) X_sf[sf_swizzle_128x4(row, blk32, kp32_pad4)] = static_cast<uint8_t>(e);
}

// Block-32 MXFP8 emit: 8 consecutive lanes (lane_in_8 = 0..7) x 4 contiguous floats/lane = 32 elements.
// Matches DSA `epilogue_mxf8_coalesced_hv` Phase 2 layout (g4_r = lane & 7, 4 elems/lane).
// Writes coalesced 32B/group (4B/lane) into X_q and returns UE8M0 scale byte `e` (caller can pack 4 scales into uint32
// for aligned 4B SF stores, or pass `write_sf = true` for immediate byte store).
__device__ __forceinline__ uint32_t quant_block32_mxfp8_8lane_emit(float f0, float f1, float f2, float f3,
                                                                   long long row, int blk32, int lane_in_8,
                                                                   uint8_t* __restrict__ X_q,
                                                                   uint8_t* __restrict__ X_sf, int K, int kp32_pad4,
                                                                   bool valid, bool write_sf = true,
                                                                   unsigned full_mask = 0xffffffffu) {
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(full_mask, amax, 4));
    uint32_t e;
    float inv_scale;
    mxfp8_ue8m0_from_amax(amax, valid, e, inv_scale);
    if (valid) {
        const uint32_t q4 = cvt_e4m3x4_f32(f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale);
        *reinterpret_cast<uint32_t*>(X_q + row * K + blk32 * 32 + lane_in_8 * 4) = q4;
    }
    if (write_sf && lane_in_8 == 0) {
        X_sf[sf_swizzle_128x4(row, blk32, kp32_pad4)] = static_cast<uint8_t>(e);
    }
    return e;
}

// Block-32 MXFP8 emit: 1 thread holding 32 contiguous BF16 values (4 x uint4 = 32 bf16, zero shuffles!).
// Used by DSA `split_merge_mxf8_impl` (each thread owns 128 dims = 4 exact 32-element MXFP8 blocks).
__device__ __forceinline__ uint32_t quant_block32_mxfp8_1thread_bf16x32_emit(const uint4 (&raw)[4], long long row,
                                                                             int blk32, uint8_t* __restrict__ X_q,
                                                                             int K) {
    const float a0 = blk8_bf16_absmax(raw[0]);
    const float a1 = blk8_bf16_absmax(raw[1]);
    const float a2 = blk8_bf16_absmax(raw[2]);
    const float a3 = blk8_bf16_absmax(raw[3]);
    const float amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
    uint32_t e;
    float inv_scale;
    mxfp8_ue8m0_from_amax(amax, true, e, inv_scale);
    uint4* const dst = reinterpret_cast<uint4*>(X_q + row * K + blk32 * 32);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint4& r0 = raw[2 * p + 0];
        const uint4& r1 = raw[2 * p + 1];
        const uint32_t w0 = cvt_e4m3x4_f32(__uint_as_float(r0.x << 16) * inv_scale,
                                           __uint_as_float(r0.x & 0xFFFF0000u) * inv_scale,
                                           __uint_as_float(r0.y << 16) * inv_scale,
                                           __uint_as_float(r0.y & 0xFFFF0000u) * inv_scale);
        const uint32_t w1 = cvt_e4m3x4_f32(__uint_as_float(r0.z << 16) * inv_scale,
                                           __uint_as_float(r0.z & 0xFFFF0000u) * inv_scale,
                                           __uint_as_float(r0.w << 16) * inv_scale,
                                           __uint_as_float(r0.w & 0xFFFF0000u) * inv_scale);
        const uint32_t w2 = cvt_e4m3x4_f32(__uint_as_float(r1.x << 16) * inv_scale,
                                           __uint_as_float(r1.x & 0xFFFF0000u) * inv_scale,
                                           __uint_as_float(r1.y << 16) * inv_scale,
                                           __uint_as_float(r1.y & 0xFFFF0000u) * inv_scale);
        const uint32_t w3 = cvt_e4m3x4_f32(__uint_as_float(r1.z << 16) * inv_scale,
                                           __uint_as_float(r1.z & 0xFFFF0000u) * inv_scale,
                                           __uint_as_float(r1.w << 16) * inv_scale,
                                           __uint_as_float(r1.w & 0xFFFF0000u) * inv_scale);
        dst[p] = make_uint4(w0, w1, w2, w3);
    }
    return e;
}

// Alias matching blueprint signature for 4-lane callers passing a float[8] block.
__device__ __forceinline__ void quant_block32_mxfp8_emit(const float (&v)[8], long long row, int blk32, int lane_in_4,
                                                         uint8_t* __restrict__ X_q, uint8_t* __restrict__ X_sf, int K,
                                                         int kp32_pad4, bool valid = true) {
    quant_block32_mxfp8_4lane_emit(v, row, blk32, lane_in_4, X_q, X_sf, K, kp32_pad4, valid);
}

}  // namespace rht4_epi
