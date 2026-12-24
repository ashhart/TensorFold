// GLM-5.4's loop: the key list of a layer's second cycle, and the gate that blends each cycle's rows with its input.
#pragma once

#include "common/reduce.cuh"
#include "glm_pdl.cuh"

// A block a row at q: the first cycle's keys (picks, else all q + 1), then its newest `window` own, p at row p + shift.
extern "C" __global__ void tf_glm_loop_tokens(const int* __restrict__ picks, const int* __restrict__ picked, int w,
                                              const int* pos, long long shift, int window, int* __restrict__ tokens,
                                              int* __restrict__ counts) {
    glm_pdl::enter();
    const int r = blockIdx.x, q = *pos + r;
    const int kept = picked ? picked[r] : 0, first = kept ? kept : q + 1, own = q + 1 < window ? q + 1 : window;
    int* row = tokens + static_cast<long long>(r) * (w + window);
    if (first > w) {  // a row past the list with no picks: the caller's error, never written past
        if (threadIdx.x == 0) counts[r] = 0;
        return;
    }
    for (int i = threadIdx.x; i < first; i += blockDim.x) row[i] = kept ? picks[static_cast<long long>(r) * w + i] : i;
    for (int i = threadIdx.x; i < own; i += blockDim.x) row[first + i] = static_cast<int>(q - own + 1 + i + shift);
    if (threadIdx.x == 0) counts[r] = first + own;
}

// A block a row, 256 threads: x0 + sigmoid(rmsnorm(x0) . w + bias) (h - x0) into h, summed in fp32 and rounded once.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_loop_gate(const __nv_bfloat16* __restrict__ x0, __nv_bfloat16* __restrict__ h,
                     const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias, int d, float eps) {
    glm_pdl::enter();
    __shared__ float scratch[8];
    const __nv_bfloat16* x = x0 + static_cast<long long>(blockIdx.x) * d;
    __nv_bfloat16* y = h + static_cast<long long>(blockIdx.x) * d;
    float squares = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < d; i += 256) {
        const float v = __bfloat162float(x[i]);
        squares = __fmaf_rn(v, v, squares);
        dot = __fmaf_rn(v, __bfloat162float(w[i]), dot);
    }
    squares = tf_common::block_sum_tree(squares, scratch, 8);
    dot = tf_common::block_sum_tree(dot, scratch, 8);
    const float z = dot / sqrtf(squares / static_cast<float>(d) + eps) + __bfloat162float(*bias);
    const float beta = 1.0f / (1.0f + expf(-z));
    for (int i = threadIdx.x; i < d; i += 256) {
        const float v = __bfloat162float(x[i]);
        y[i] = __float2bfloat16_rn(__fmaf_rn(beta, __bfloat162float(y[i]) - v, v));
    }
}
