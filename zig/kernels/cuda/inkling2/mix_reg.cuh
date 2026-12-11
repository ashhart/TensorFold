// tf_ink2_mix with a thread's columns in registers (C <= 2560): ops.cu includes it after mix.cuh.
#pragma once
#include "common/warp_scatter.cuh"

constexpr int kMixRegCols = 5;  // columns a thread holds: C <= kMixRegCols x 512 (ops.zig mix_reg_width)

// mixRow's sums and roundings with one load of each input: thread t holds columns t + 512 k, sources in slots
template <int KC>
__device__ __forceinline__ void mixRowReg(const MixArgs& a) {
    constexpr int kN = kMaxBlocks + 1, kQ = kMaxQueries;
    __shared__ float sh[32 * kN * kQ];
    __shared__ float wts[kQ][kN];
    __shared__ float rr[kN];
    __shared__ float rq[kQ];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1, t = threadIdx.x;
    // slot p < kMaxBlocks holds block p, slot kMaxBlocks the partial: source n_blocks, the last in every sum
    const auto on = [&](int p) { return p < a.n_blocks || p == kMaxBlocks; };
    const auto lg = [&](int p) { return p < kMaxBlocks ? p : a.n_blocks; };
    float x[kN][KC];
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
    }
    if (a.query) {
        float qc[kQ][KC];
#pragma unroll
        for (int k = 0; k < KC; ++k)
#pragma unroll
            for (int q = 0; q < kQ; ++q)
                qc[q][k] = q < a.nq && t + k * 512 < C ? a.query[static_cast<size_t>(q) * C + t + k * 512] : 0.0f;
        float ss[kN] = {};
#pragma unroll
        for (int k = 0; k < KC; ++k)
            if (t + k * 512 < C)
#pragma unroll
                for (int j = 0; j < kN; ++j)
                    if (on(j)) ss[j] += x[j][k] * x[j][k];
        tf_common::block_sums_stage1(ss, sh, on);
        __syncthreads();
        if (t < 32) {
            const float tot = tf_common::block_sums_stage2<kN>(sh);
            if (t < kN && on(t)) rr[lg(t)] = rsqrtf(tot / C + 1e-6f);
        }
        __syncthreads();
        float v[kN * kQ] = {};
        const auto live = [&](int i) { return on(i / kQ) && i % kQ < a.nq; };
#pragma unroll
        for (int k = 0; k < KC; ++k)
            if (t + k * 512 < C)
#pragma unroll
                for (int j = 0; j < kN; ++j)
                    if (on(j)) {
                        const float normalized = x[j][k] * rr[lg(j)];
#pragma unroll
                        for (int q = 0; q < kQ; ++q)
                            if (q < a.nq) v[j * kQ + q] += qc[q][k] * normalized;
                    }
        tf_common::block_sums_stage1(v, sh, live);
        __syncthreads();
        if (t < 32) {
            const float tot = tf_common::block_sums_stage2<kN * kQ>(sh);
            if (t < kN * kQ && live(t)) wts[t % kQ][lg(t / kQ)] = tot * rsqrtf(static_cast<float>(C));
            __syncwarp();
            if (t < a.nq) {  // mixRow's softmax, a thread a query, over the sources in order
                float* l = wts[t];
                float m = -INFINITY, s = 0.0f;
                for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
                for (int j = 0; j < n; ++j) s += expf(l[j] - m);
                for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / s;
            }
        }
        __syncthreads();
    }
    float s[kQ] = {0.0f, 0.0f, 0.0f};
    float hc[kQ][KC];
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        const int c = t + k * 512;
        float h[kQ] = {0.0f, 0.0f, 0.0f};
        if (c < C) {
            if (a.query) {
#pragma unroll
                for (int j = 0; j < kN; ++j)
                    if (on(j))
#pragma unroll
                        for (int q = 0; q < kQ; ++q)
                            if (q < a.nq) h[q] += wts[q][lg(j)] * (x[j][k] * rr[lg(j)]);
            } else {
                h[0] = x[kMaxBlocks][k];
            }
        }
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            s[q] += h[q] * h[q];  // columns past C add 0.0f * 0.0f, as in mixRow
            hc[q][k] = h[q];
        }
    }
    const auto qlive = [&](int q) { return q < a.nq; };
    tf_common::block_sums_stage1(s, sh, qlive);
    __syncthreads();
    if (t < 32) {
        const float tot = tf_common::block_sums_stage2<kQ>(sh);
        if (t < a.nq) rq[t] = rsqrtf(tot / C + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        if (q >= a.nq) break;
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) o[c] = tobf(bf(a.norm[q][c]) * (hc[q][k] * rq[q]));
        }
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_reg(const MixArgs a) { mixRowReg<kMixRegCols>(a); }

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_roles_reg(const MixRoles r) {
    mixRowReg<kMixRegCols>(r.a[blockIdx.z]);
}
