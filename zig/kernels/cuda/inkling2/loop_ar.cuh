// tf_ink2_loop_ar with a thread's columns in registers (C <= 2560): loop_math.cu includes it after ar().
#pragma once
#include "common/warp_scatter.cuh"

namespace ink2l {

constexpr int kArRegCols = 5;  // columns a thread holds: C <= kArRegCols x 512 (loop_math_cuda.zig ar_reg_width)

// ar()'s sums and roundings with one load of each input and one block reduction a pass for all sources and queries
template <int KC>
__device__ __forceinline__ void arReg(const ArArgs a) {
    constexpr int kN = kMaxBlocks + 1, kQ = kMaxQueries;
    __shared__ float sh[32 * kN * kQ];
    __shared__ float wts[kQ][kN];
    __shared__ float rr[kN];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1, t = threadIdx.x, C = a.C;
    // slot p < kMaxBlocks holds block p, slot kMaxBlocks the partial: source n_blocks, the last in every sum
    const auto on = [&](int p) { return p < a.n_blocks || p == kMaxBlocks; };
    const auto lg = [&](int p) { return p < kMaxBlocks ? p : a.n_blocks; };
    float x[kN][KC], qc[kQ][KC];
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        const int c = t + k * 512;
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            float v = 0.0f;
            if (c < C) {
                if (j < a.n_blocks) v = bf(a.blocks[j][row * C + c]);
                else if (j == kMaxBlocks)
                    v = a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                       : static_cast<const float*>(a.partial)[row * C + c];
            }
            x[j][k] = v;
        }
#pragma unroll
        for (int q = 0; q < kQ; ++q) qc[q][k] = q < a.nq && c < C ? a.query[static_cast<size_t>(q) * C + c] : 0.0f;
    }
    float ss[kN] = {};
#pragma unroll
    for (int k = 0; k < KC; ++k)
        if (t + k * 512 < C)
#pragma unroll
            for (int j = 0; j < kN; ++j)
                if (on(j)) ss[j] = __fmaf_rn(x[j][k], x[j][k], ss[j]);
    tf_common::block_sums_stage1(ss, sh, on);
    __syncthreads();
    if (t < 32) {
        const float tot = tf_common::block_sums_stage2<kN>(sh);
        if (t < kN && on(t)) rr[lg(t)] = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(C)), a.eps));
    }
    __syncthreads();
    float dots[kN * kQ] = {};
    const auto live = [&](int i) { return on(i / kQ) && i % kQ < a.nq; };
#pragma unroll
    for (int k = 0; k < KC; ++k)
        if (t + k * 512 < C)
#pragma unroll
            for (int j = 0; j < kN; ++j)
                if (on(j)) {
                    const float normalized = __fmul_rn(x[j][k], rr[lg(j)]);
#pragma unroll
                    for (int q = 0; q < kQ; ++q)
                        if (q < a.nq) dots[j * kQ + q] = __fmaf_rn(qc[q][k], normalized, dots[j * kQ + q]);
                }
    tf_common::block_sums_stage1(dots, sh, live);
    __syncthreads();
    if (t < 32) {
        const float tot = tf_common::block_sums_stage2<kN * kQ>(sh);
        if (t < kN * kQ && live(t)) wts[t % kQ][lg(t / kQ)] = __fmul_rn(tot, queryScale(C));
        __syncwarp();
        if (t < a.nq) {  // ar()'s softmax, a thread a query, over the sources in order
            float* l = wts[t];
            float m = -INFINITY, d = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
            for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        if (q >= a.nq) break;
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c >= C) continue;
            float h = 0.0f;
#pragma unroll
            for (int j = 0; j < kN; ++j)
                if (on(j)) h = __fmaf_rn(wts[q][lg(j)], __fmul_rn(x[j][k], rr[lg(j)]), h);
            out[c] = h;
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar_reg(const ink2l::ArArgs a) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::arReg<ink2l::kArRegCols>(a);
}
