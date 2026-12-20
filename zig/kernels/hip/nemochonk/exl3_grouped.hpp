#pragma once

// NemoChonk's routed EXL3 linear for prompt rows: pairs sorted by expert, each expert's tiles read once for its rows.

#include "exl3/exl3_core.hpp"

// A tier's pairs by expert: order [pairs] sorted row -> pair, slot [pairs] pair -> sorted row (-1: not this tier),
// offsets [experts + 1] each expert's first sorted row, the last entry the tier's rows; one workgroup, experts <= 1024.
// The order within an expert is free: linear_body gives a row the same bits whatever rows share its pass.
extern "C" __global__ void __launch_bounds__(1024)
tf_nc_sort_pairs(const int* local, int pairs, int experts, int* order, int* slot, int* offsets) {
    __shared__ int count[1025];
    for (int e = threadIdx.x; e <= experts; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = local[p];
        if (e >= 0 && e < experts) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = count[e];
            offsets[e] = run;
            count[e] = run;
            run += c;
        }
        offsets[experts] = run;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = local[p];
        const int at = (e >= 0 && e < experts) ? atomicAdd(&count[e], 1) : -1;
        slot[p] = at;
        if (at >= 0) order[at] = p;
    }
}

// xh sorted row i = rot_in by its expert's suh of input row order[i] / x_div (gather) or row i (rows already sorted).
extern "C" __global__ void __launch_bounds__(128)
tf_nc_rot_in_sorted(const void* x, int x_kind, int x_div, int gather, const __half* suh, const int* local,
                    const int* order, const int* offsets, int experts, __half* xh, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, i = blockIdx.y;
    if (blk * 128 >= K || i >= offsets[experts]) return;
    const int p = order[i], e = local[p];
    const long long k = blk * 128 + 4 * lane, from = (long long)(gather ? p / x_div : i) * K + k;
    rot_block(x, x_kind, from, suh + (long long)e * K, k, xh, (long long)i * K + k, lane);
}

// ys [rows, N] fp32, sorted rows: a workgroup per (128 columns, expert) runs linear_body over that expert's rows.
template <int K2>
__device__ __forceinline__ void linear_grouped_body(const __half* xh, const uint32_t* T, long long expert_words,
                                                    long long stride_k, long long stride_nb, const __half* svh,
                                                    const int* offsets, float* ys, int K, int N) {
    const int e = blockIdx.y, r0 = offsets[e], M = offsets[e + 1] - r0;
    if (M <= 0) return;
    linear_body<K2, 4>(xh + (long long)r0 * K, T + e * expert_words, stride_k, stride_nb, svh + (long long)e * N,
                       ys + (long long)r0 * N, 0, M, K, N);
}

#define TF_NC_LINEAR_GROUPED(K2_)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) tf_nc_linear_grouped_k##K2_(                                     \
        const __half* xh, const uint32_t* T, long long expert_words, long long stride_k, long long stride_nb,          \
        const __half* svh, const int* offsets, float* ys, int K, int N) {                                              \
        linear_grouped_body<K2_>(xh, T, expert_words, stride_k, stride_nb, svh, offsets, ys, K, N);                    \
    }
TF_NC_LINEAR_GROUPED(6)
#undef TF_NC_LINEAR_GROUPED

// y row p (fp32 [pairs, n]) = ys row slot[p], or zeros for a pair outside the tier; a float4 a thread.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_gather_rows(const float* ys, const int* slot, float* y, int n) {
    const int c = (blockIdx.x * 128 + threadIdx.x) * 4, p = blockIdx.y;
    if (c >= n) return;
    const int at = slot[p];
    const float4 v =
        at >= 0 ? *reinterpret_cast<const float4*>(ys + (long long)at * n + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(y + (long long)p * n + c) = v;
}
