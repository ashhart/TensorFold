#pragma once

// HIP-RMS-W32 and HIP-RETRIEVE-W32's W32 sums (docs/kernel-contract.md) for the Inkling 2 kernels that run them.

#include <hip/hip_runtime.h>
#include <cstdint>
#include "inkling2/zmath.hpp"

namespace ink2w {

constexpr int kLanes = 32;              // a W32 sum's lanes: element e goes to lane (e / 8) % 32
constexpr int kChunk = 8;               // elements a lane takes a step, its chunk
constexpr int kRound = kLanes * kChunk;  // elements a wave takes a step; a W32 row is a whole number of them

__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }

// Chunk c of a bf16 row (elements 8c to 8c + 7), widened to f32.
__device__ __forceinline__ void chunk(const uint16_t* row, int c, float (&x)[kChunk]) {
    const uint4 w = reinterpret_cast<const uint4*>(row)[c];
    x[0] = ink2z::lo16(w.x), x[1] = ink2z::hi16(w.x), x[2] = ink2z::lo16(w.y), x[3] = ink2z::hi16(w.y);
    x[4] = ink2z::lo16(w.z), x[5] = ink2z::hi16(w.z), x[6] = ink2z::lo16(w.w), x[7] = ink2z::hi16(w.w);
}

// Chunk c of an f32 row.
__device__ __forceinline__ void chunk(const float* row, int c, float (&x)[kChunk]) {
    const float4 a = ld4(row + kChunk * c), b = ld4(row + kChunk * c + 4);
    x[0] = a.x, x[1] = a.y, x[2] = a.z, x[3] = a.w, x[4] = b.x, x[5] = b.y, x[6] = b.z, x[7] = b.w;
}

// The baselines' 1 / sqrt: a correctly rounded square root, then a correctly rounded division (not rsqrt).
__device__ __forceinline__ float invSqrt(float v) { return 1.0f / sqrtf(v); }

// rho's inverse from a row's sum of squares: the mean over n, plus eps, then 1 / sqrt, each an fp32 step.
__device__ __forceinline__ float inverse(float squares, int n, float eps) {
    const float mean = squares / static_cast<float>(n);
    return invSqrt(mean + eps);
}

// The W32 butterfly: xor 1, 2, 4, 8, 16, a balanced tree in lane order; addition commutes, so every lane agrees.
template <bool Descending = false>
__device__ __forceinline__ float butterfly(float v) {
    if (Descending) {
#pragma unroll
        for (int o = kLanes / 2; o >= 1; o >>= 1) v = v + __shfl_xor(v, o);
    } else {
#pragma unroll
        for (int o = 1; o < kLanes; o <<= 1) v = v + __shfl_xor(v, o);
    }
    return v;
}

// HIP-RMS-W32's lane step: a chunk's squares into the lane's chain, ascending, one fmaf each.
__device__ __forceinline__ float squares(const float (&x)[kChunk], float s) {
#pragma unroll
    for (int j = 0; j < kChunk; ++j) s = fmaf(x[j], x[j], s);
    return s;
}

// HIP-RETRIEVE-W32's lane step: a chunk of q against the normalized source x * inv, ascending, one fmaf each.
__device__ __forceinline__ float dot(const float (&q)[kChunk], const float (&x)[kChunk], float inv, float d) {
#pragma unroll
    for (int j = 0; j < kChunk; ++j) d = fmaf(q[j], x[j] * inv, d);
    return d;
}

}  // namespace ink2w
