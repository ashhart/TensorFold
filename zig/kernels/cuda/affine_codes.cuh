// Ours: MLX affine codes read for the lane matmul's MMAs, shared by affine8.cu and affine_prefill.cu.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tf_affine8 {

// Code i of an MLX row packed `bits` wide, low code first, in little-endian words (a code may cross a word).
__device__ __forceinline__ uint32_t code_at(const uint32_t* __restrict__ row, long long i, int bits) {
    const long long bit = i * bits;
    const int sh = static_cast<int>(bit & 31);
    const long long wd = bit >> 5;
    uint32_t v = row[wd] >> sh;
    if (sh + bits > 32) v |= row[wd + 1] << (32 - sh);
    return v & ((1u << bits) - 1u);
}

// Bytes at s and s + 8 of w as a bf16 pair via (0x4300 | (q & 0x7F)) - (q < 128 ? 128 : 0) == q.
__device__ __forceinline__ uint32_t byte_pair(uint32_t w, int s) {
    const uint32_t p = __byte_perm(w, 0u, s == 0 ? 0x4140u : 0x4342u);
    const uint32_t t = (p & 0x007F007Fu) | 0x43004300u;
    const uint32_t c = ((~p) & 0x00800080u) * 0x86u;
    uint32_t r;
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(c));
#else
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(c | 0x80008000u));
#endif
    return r;
}

// Fused bf16x2 multiply-add: round(a * b + c) once to bf16 per lane.
__device__ __forceinline__ uint32_t fma2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Codes q (a bf16 pair) at broadcast bf16 s and b as dequantRow8 rounds them: fp32 q * s, + b, then bf16 ties to even.
__device__ __forceinline__ uint32_t deq2_fp32(uint32_t q, uint32_t s, uint32_t b) {
    const float sf = __uint_as_float(s << 16), bf = __uint_as_float(b << 16);
    const float lo = __fadd_rn(__fmul_rn(__uint_as_float(q << 16), sf), bf);
    const float hi = __fadd_rn(__fmul_rn(__uint_as_float(q & 0xFFFF0000u), sf), bf);
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Codes c0 (low half) and c1 (high) of up to 6 bits as a bf16 pair: bf16 0x4300 | c is 128 + c, exactly.
__device__ __forceinline__ uint32_t code_pair(uint32_t r) {
    r |= 0x43004300u;
    const __nv_bfloat162 h = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&r), __floats2bfloat162_rn(128.0f, 128.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Pair i of a lane's BITS words: first codes stream through the low halves, second through the high halves.
template <int BITS>
__device__ __forceinline__ uint32_t pair_at(const uint32_t (&w)[BITS], int i) {
    constexpr uint32_t M = (1u << BITS) - 1u;
    const int o = i * BITS, h = o >> 4, sh = o & 15;
    if (sh + BITS <= 16) return code_pair((w[h] >> sh) & (M | M << 16));
    const uint32_t lo = __byte_perm(w[h], w[h + 1], 0x5410), hi = __byte_perm(w[h], w[h + 1], 0x7632);
    return code_pair(((lo >> sh) & M) | ((hi >> sh) & M) << 16);
}

}  // namespace tf_affine8
