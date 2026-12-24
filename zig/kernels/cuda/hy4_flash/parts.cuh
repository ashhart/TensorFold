// Hy4-flash device parts that the indexer, MLA c2, Engram FP8 and hc headers share byte for byte.
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

namespace hy4s {

// The low and high bf16 of a packed word, as fp32.
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// bf16 bits to fp32, fp32 to bf16 bits (RN), and the round trip.
__device__ __forceinline__ float bf(unsigned short bits) { return __uint_as_float((unsigned)bits << 16); }

__device__ __forceinline__ unsigned short round_bf(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float round_bf_f(float v) { return bf(round_bf(v)); }

// GPT-J pair rotation `(q * cos) + (rotate_half(q) * sin)` matching `apply_rotary_pos_emb`.
__device__ __forceinline__ void rope_pair(float x0, float x1, float c, float s, float& y0, float& y1) {
    y0 = __fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, s));
    y1 = __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
}

}  // namespace hy4s
