// Frozen generic index scores use the same inputs and reduction order as the pre-specialization kernels.
#pragma once
#include "flashnext/streams.hpp"
namespace {
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_ctl_idx_scores(const float* q, const void* pooled, const int* complete, float* scores, int kind, int rows, int heads,
                 int dims, int blocks, long long stride, int top) {
    constexpr int kMost = 8;
    // the block's rows of q, staged once for its eight waves when they fit
    constexpr int kStage = 512;
    __shared__ float qs[8 * kStage];
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.x * kFnWaves, b = b0 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8, r1 = min(rows, r0 + 8);
    bool tile = false;  // a graph launches over a bound of blocks: those no row scores read nothing
    if (b0 < blocks)
        for (int r = r0; r < r1; ++r) tile = tile || (complete[r] > top && b0 < complete[r]);
    if (!tile) return;
    const int width = heads * dims;
    const bool staged = width <= kStage;
    if (staged)
        for (int i = threadIdx.x; i < (r1 - r0) * width; i += kFnThreads)
            qs[i] = q[static_cast<long long>(r0) * width + i];
    __syncthreads();
    bool wanted = false;
    for (int r = r0; r < r1; ++r) wanted = wanted || (complete[r] > top && b < complete[r]);
    if (b >= blocks || !wanted) return;
    float key[kMost];
#pragma unroll
    for (int i = 0; i < kMost; ++i) {
        const int d = lane + 32 * i;
        key[i] = d < dims ? load(pooled, kind, static_cast<long long>(b) * dims + d) : 0.f;
    }
    const float norm = sqrtf(static_cast<float>(dims));
    for (int r = r0; r < r1; ++r) {
        if (complete[r] <= top || b >= complete[r]) continue;
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = staged ? qs + ((r - r0) * heads + h) * dims
                                     : q + (static_cast<long long>(r) * heads + h) * dims;
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < kMost; ++i) {
                const int d = lane + 32 * i;
                if (d < dims) dot += qh[d] * key[i];
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor(dot, mask, 32);
            total += fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[r * stride + b] = total / norm;
    }
}
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_ctl_idx_scores_tree(const float* q, const void* pooled, const void* row_pooled, const int* pos0_ptr,
                      const int* complete, float* scores, int kind, int rows, int heads, int dims, int blocks,
                      long long stride, int top, int ratio, int extra_blocks) {
    constexpr int kMost = 8;
    constexpr int kStage = 512;
    __shared__ float qs[8 * kStage];
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.x * kFnWaves, b = b0 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8, r1 = min(rows, r0 + 8);
    bool tile = false;
    if (b0 < blocks)
        for (int r = r0; r < r1; ++r) tile = tile || (complete[r] > top && b0 < complete[r]);
    if (!tile) return;
    const int width = heads * dims;
    const bool staged = width <= kStage;
    if (staged)
        for (int i = threadIdx.x; i < (r1 - r0) * width; i += kFnThreads)
            qs[i] = q[static_cast<long long>(r0) * width + i];
    __syncthreads();
    bool wanted = false;
    for (int r = r0; r < r1; ++r) wanted = wanted || (complete[r] > top && b < complete[r]);
    if (b >= blocks || !wanted) return;
    const int base_b = pos0_ptr[0] / ratio;
    const bool shared_block = b < base_b;
    const int eb = b - base_b;
    if (!shared_block && eb >= extra_blocks) return;
    float key[kMost];
    if (shared_block) {
#pragma unroll
        for (int i = 0; i < kMost; ++i) {
            const int d = lane + 32 * i;
            key[i] = d < dims ? load(pooled, kind, static_cast<long long>(b) * dims + d) : 0.f;
        }
    }
    const float norm = sqrtf(static_cast<float>(dims));
    for (int r = r0; r < r1; ++r) {
        if (complete[r] <= top || b >= complete[r]) continue;
        if (!shared_block) {
            const long long rslot = static_cast<long long>(r) * extra_blocks + eb;
#pragma unroll
            for (int i = 0; i < kMost; ++i) {
                const int d = lane + 32 * i;
                key[i] = d < dims ? load(row_pooled, kind, rslot * dims + d) : 0.f;
            }
        }
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = staged ? qs + ((r - r0) * heads + h) * dims
                                     : q + (static_cast<long long>(r) * heads + h) * dims;
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < kMost; ++i) {
                const int d = lane + 32 * i;
                if (d < dims) dot += qh[d] * key[i];
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor(dot, mask, 32);
            total += fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[r * stride + b] = total / norm;
    }
}
}
