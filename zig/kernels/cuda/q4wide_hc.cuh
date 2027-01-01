// One block owns a full Qwen4 (row, stream). Keep the rounded residual through the next normalization.
#pragma once
#include "common/fold.cuh"
#include "common/glue_math.cuh"
#define TF_HC_EXP tf_glue::tf_exp
#define TF_HC_SIGMOID tf_glue::tf_sigmoid
#define TF_HC_SILU tf_glue::tf_silu
#include "../metal/core/hc_activation.h"

namespace q4wide {
// A contract control sets bf16_sums: every add of the squares then rounds to BF16, which gate 4 must catch.
template <bool bf16_sums>
__device__ __forceinline__ float hc_sum_round(float x) {
    if constexpr (bf16_sums) return __bfloat162float(__float2bfloat16_rn(x));
    return x;
}

template <bool bf16_sums>
__device__ __forceinline__ void hc_norm(
    unsigned short* h, const unsigned short* branch, const unsigned short* injection,
    const float* scale, unsigned short* norm, float eps, int round_mid) {
    constexpr int width = 2048, streams = 4;
    const size_t row = blockIdx.x;
    const int stream = blockIdx.y, t = threadIdx.x;
    const int col = stream * width + t;
    const size_t at = row * streams * width + col;
    const unsigned short gate = injection[row * streams + stream];
    __shared__ float partial[8][8];
    __shared__ float rinv;
    float v[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = 256 * c;
        const unsigned short bits = tf_hc_branch(h[at + d], branch[row * width + t + d], gate, round_mid);
        h[at + d] = bits;
        v[c] = tf_wo_bf(bits);
        float ss = hc_sum_round<bf16_sums>(__fmul_rn(v[c], v[c]));
        if constexpr (bf16_sums) {
            for (int o = 16; o > 0; o >>= 1) ss = hc_sum_round<true>(ss + __shfl_xor_sync(0xffffffffu, ss, o));
        } else {
            ss = tf_common::warp_sum(ss);
        }
        if ((t & 31) == 0) partial[t >> 5][c] = ss;
    }
    __syncthreads();
    // Match fn_hc_writeback0's eight ordered warp sums, then fn_hc_normalize_cols' ordered slice sums.
    if (t < 32) {
        float slice = 0.0f;
        if (t < 8) {
            if constexpr (bf16_sums) {
                for (int w = 0; w < 8; ++w) slice = hc_sum_round<true>(__fadd_rn(slice, partial[w][t]));
            } else {
                slice = tf_common::sum_rn<8>(8, [&](int w) { return partial[w][t]; });
            }
        }
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c)
            total = hc_sum_round<bf16_sums>(__fadd_rn(total, __shfl_sync(0xffffffffu, slice, c)));
        if (t == 0) rinv = tf_common::rms_scale(total, width, eps);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = 256 * c;
        const float y = __fmul_rn(__fmul_rn(v[c], rinv), scale[col + d]);
        norm[at + d] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
    }
}
}  // namespace q4wide
