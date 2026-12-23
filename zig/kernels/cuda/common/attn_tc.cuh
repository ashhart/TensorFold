// Tensor-core attention fold parts shared by the prompt, window, tree, block, Idol and Qwen3.5 kernels (#6939).
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

namespace tf_attn_tc {

constexpr float LOG2E = 1.4426950408889634f;

// e^x as ex2.approx.f32 of x * log2(e), the product rounded once.
__device__ __forceinline__ float texp(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(__fmul_rn(x, LOG2E)));
    return y;
}

// a / b as div.full.f32 (approximate, full range), not the IEEE-rounded quotient.
__device__ __forceinline__ float tdiv(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

// Two values as one bf16 pair, each rounded to nearest even, lo in the low half.
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// A D-wide bf16 tile row's 16-byte chunk c, swizzled so ldmatrix's eight rows fall on distinct banks.
template <int D>
__device__ __forceinline__ int sw(int r, int c) { return r * (D / 8) + (c ^ (r & 7)); }

// The sum of a fragment row's 8 values over its 4 lanes: per value xor 2 then xor 1, then the fixed 8-way tree.
__device__ __forceinline__ float rowsum(const float (&c)[8]) {
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = __fadd_rn(c[j], __shfl_xor_sync(0xffffffffu, c[j], 2));
        w[j] = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
    }
    return __fadd_rn(__fadd_rn(__fadd_rn(w[0], w[4]), __fadd_rn(w[2], w[6])),
                     __fadd_rn(__fadd_rn(w[1], w[5]), __fadd_rn(w[3], w[7])));
}

}  // namespace tf_attn_tc
