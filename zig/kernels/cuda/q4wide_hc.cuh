// One block owns a full Qwen4 (row, stream). Keep the rounded residual through the next normalization.
#pragma once
#include "common/fold.cuh"
#include "common/glue_math.cuh"
#define TF_HC_EXP tf_glue::tf_exp
#define TF_HC_SIGMOID tf_glue::tf_sigmoid
#define TF_HC_SILU tf_glue::tf_silu
#include "../metal/core/hc_activation.h"

extern "C" __global__ void __launch_bounds__(256) tf_q4wide_hc_norm(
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
        const float ss = tf_common::warp_sum(__fmul_rn(v[c], v[c]));
        if ((t & 31) == 0) partial[t >> 5][c] = ss;
    }
    __syncthreads();
    // Match fn_hc_writeback0's eight ordered warp sums, then fn_hc_normalize_cols' ordered slice sums.
    if (t < 32) {
        float slice = 0.0f;
        if (t < 8) slice = tf_common::sum_rn<8>(8, [&](int w) { return partial[w][t]; });
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c)
            total = __fadd_rn(total, __shfl_sync(0xffffffffu, slice, c));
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
