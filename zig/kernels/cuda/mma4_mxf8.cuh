// MXFP8 helpers on the checkpoint math's tensor-core steps: block-scaled mmas, E2M1 operand expansion, UE8M0 scales.
#pragma once

#include <math.h>
#include <stdint.h>

#include "common/mma_mxf8.cuh"

namespace mma4 {

// Block-scaled MXFP8 x MXFP8 (e4m3 x e4m3) m16n8k32 MMA with per-32 UE8M0 scales (sm_120a / sm_121a).
__device__ __forceinline__ void mma_mxf8_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              uint32_t sa, uint32_t sb) {
    tf_common::mma_mxf8_e4m3_ptx(d, a, b0, b1, sa, sb);
}

// Block-scaled MXFP8 x MXFP4 (e4m3 x e2m1) m16n8k32 MMA with per-32 UE8M0 scales (sm_120a / sm_121a).
__device__ __forceinline__ void mma_mxf8_e2m1(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              uint32_t sa, uint32_t sb) {
    tf_common::mma_mxf8_e2m1_ptx(d, a, b0, b1, sa, sb);
}

// Expand four packed E2M1 nibbles into bits [5:2] of four 8-bit lanes (e2m1-in-e2m3 slot) for mxf8f6f4 B operands.
__device__ __forceinline__ uint32_t e2m1x4_to_breg(uint16_t packed4) {
    const uint32_t v = packed4;
    const uint32_t even = ((v & 0x000Fu) << 2) | ((v & 0x0F00u) << 10);
    const uint32_t odd = ((v & 0x00F0u) << 6) | ((v & 0xF000u) << 14);
    return even | odd;
}

// Power-of-two UE8M0 scale byte 2^ceil(log2(max(amax, 1e-4) / 448)); returns 255 (NaN) on non-finite amax.
__device__ __forceinline__ uint8_t act_quant_mxf8_scale(float amax) {
    if (!(amax >= 0.0f) || amax > 3.402823466e+38f) return 255u;
    const float x = __fdiv_rn(amax > 1e-4f ? amax : 1e-4f, 448.0f);
    const uint32_t u = __float_as_uint(x);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t biased = exp + ((u & 0x7FFFFFu) != 0u ? 1u : 0u);
    return static_cast<uint8_t>(biased < 254u ? biased : 254u);
}

// Exact reciprocal 2^(127 - sf) of a UE8M0 scale byte for E4M3 quantization (NaN propagates on sf == 255).
__device__ __forceinline__ float ue8m0_inv_scale(uint8_t sf) {
    if (sf >= 254u) return sf == 254u ? 0x1p-127f : NAN;
    return __uint_as_float((254u - static_cast<uint32_t>(sf)) << 23);
}

}  // namespace mma4
