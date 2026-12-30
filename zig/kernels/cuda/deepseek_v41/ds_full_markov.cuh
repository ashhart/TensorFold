// Full-vocabulary semi-autoregressive DSpark Markov scoring kernels (TF_DSV41_DRAFT_FULL_MARKOV).
#pragma once

#include <cmath>
#include <cstdint>

#include "common/cp_async.cuh"

namespace dsv41_glue {

__device__ __forceinline__ float fm_bf(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ float fm_dot8(uint4 a, uint4 b, float dot) {
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.x << 16), __uint_as_float(b.x << 16)));
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.x & 0xffff0000u), __uint_as_float(b.x & 0xffff0000u)));
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.y << 16), __uint_as_float(b.y << 16)));
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.y & 0xffff0000u), __uint_as_float(b.y & 0xffff0000u)));
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.z << 16), __uint_as_float(b.z << 16)));
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.z & 0xffff0000u), __uint_as_float(b.z & 0xffff0000u)));
    dot = __fadd_rn(dot, __fmul_rn(__uint_as_float(a.w << 16), __uint_as_float(b.w << 16)));
    return __fadd_rn(dot, __fmul_rn(__uint_as_float(a.w & 0xffff0000u), __uint_as_float(b.w & 0xffff0000u)));
}

// Seed prev[s] = s64[s * n] (the staged anchor token for each slot s in 0..S-1). Grid (1, 1, 1), block (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32)
dsv41_ds_fm_init(const long long* __restrict__ s64, int S, int n, int vocab_total, int* __restrict__ prev) {
    const int s = static_cast<int>(threadIdx.x);
    if (s >= S) return;
    const long long a = s64[static_cast<long long>(s) * n];
    prev[s] = (a >= 0 && a < vocab_total) ? static_cast<int>(a) : -1;
}

// Step j (0 <= j < n): scores[s, v] = base[(s * n + j) * V + v] + dot(w2[vocab_lo + v], w1[prev[s]]); 8 warps/CTA.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_fm_score(const float* __restrict__ base, const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                  const int* __restrict__ prev, float* __restrict__ scores, int S, int n, int j, int V, int vocab_lo,
                  int vocab_total, int R) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (R == 256 && S <= 16) {
        __shared__ __align__(16) uint16_t sh_w1[16][256];
        for (int s = 0; s < S; ++s) {
            const int p = prev[s];
            sh_w1[s][tid] = (p >= 0 && p < vocab_total) ? w1[static_cast<size_t>(p) * 256 + tid] : uint16_t{0};
        }
        __syncthreads();
        for (int v = static_cast<int>(blockIdx.x) * 8 + warp; v < V; v += static_cast<int>(gridDim.x) * 8) {
            const uint4* w2p = reinterpret_cast<const uint4*>(w2 + static_cast<size_t>(vocab_lo + v) * 256 + lane * 8);
            const uint4 wv = tf_common::ld_nc_evict_first(w2p);
            for (int s = 0; s < S; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&sh_w1[s][lane * 8]);
                float dot = fm_dot8(wv, av, 0.0f);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, o));
                if (lane == 0) {
                    const size_t idx = static_cast<size_t>(s * n + j) * V + v;
                    scores[static_cast<size_t>(s) * V + v] = __fadd_rn(base[idx], dot);
                }
            }
        }
    } else {
        for (int v = static_cast<int>(blockIdx.x) * 8 + warp; v < V; v += static_cast<int>(gridDim.x) * 8) {
            const uint16_t* row2 = w2 + static_cast<size_t>(vocab_lo + v) * R;
            for (int s = 0; s < S; ++s) {
                const int p = prev[s];
                float dot = 0.0f;
                if (p >= 0 && p < vocab_total) {
                    const uint16_t* row1 = w1 + static_cast<size_t>(p) * R;
                    for (int r = lane; r < R; r += 32) dot = __fadd_rn(dot, __fmul_rn(fm_bf(row2[r]), fm_bf(row1[r])));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, o));
                if (lane == 0) {
                    const size_t idx = static_cast<size_t>(s * n + j) * V + v;
                    scores[static_cast<size_t>(s) * V + v] = __fadd_rn(base[idx], dot);
                }
            }
        }
    }
}

// Per slot s: greedy argmax over step_all [W][S][2*k], strip exact dot into gathered_dst [W][S*n][2*k], advance prev.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_fm_step(const float* __restrict__ step_all, const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                 int* __restrict__ prev, float* __restrict__ gathered_dst, int W, int S, int n, int j, int k,
                 int vocab_total, int R) {
    __shared__ float sh_val[256];
    __shared__ int sh_id[256];
    __shared__ __align__(16) uint16_t sh_w1[256];
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (s >= S) return;
    const int old_prev = prev[s];
    if (R == 256) {
        sh_w1[tid] = (old_prev >= 0 && old_prev < vocab_total) ? w1[static_cast<size_t>(old_prev) * 256 + tid] : 0;
    }
    const int C = W * k;
    float bv = -INFINITY;
    int bi = -1;
    for (int idx = tid; idx < C; idx += 256) {
        const int w = idx / k;
        const int t = idx - w * k;
        const float* in_row = step_all + (static_cast<long long>(w) * S + s) * 2 * k;
        const float sc = in_row[t];
        const int id = __float_as_int(in_row[k + t]);
        if (id >= 0 && (bi < 0 || sc > bv || (sc == bv && id < bi))) {
            bv = sc;
            bi = id;
        }
    }
    sh_val[tid] = bv;
    sh_id[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = sh_val[tid + stride];
            const int oi = sh_id[tid + stride];
            const float cv = sh_val[tid];
            const int ci = sh_id[tid];
            if (oi >= 0 && (ci < 0 || ov > cv || (ov == cv && oi < ci))) {
                sh_val[tid] = ov;
                sh_id[tid] = oi;
            }
        }
        __syncthreads();
    }
    const int best_id = sh_id[0];
    const long long rows = static_cast<long long>(S) * n;
    for (int idx = tid; idx < C; idx += 256) {
        const int w = idx / k;
        const int t = idx - w * k;
        const float* in_row = step_all + (static_cast<long long>(w) * S + s) * 2 * k;
        const float sc = in_row[t];
        const int id = __float_as_int(in_row[k + t]);
        float out_val = sc;
        if (id >= 0 && id < vocab_total && old_prev >= 0 && old_prev < vocab_total) {
            float dot = 0.0f;
            if (R == 256) {
                const uint16_t* row2 = w2 + static_cast<size_t>(id) * 256;
                for (int r = 0; r < 256; r += 8) {
                    const uint4 a = *reinterpret_cast<const uint4*>(&sh_w1[r]);
                    const uint4 b = *reinterpret_cast<const uint4*>(row2 + r);
                    dot = fm_dot8(a, b, dot);
                }
            } else {
                const uint16_t* row1 = w1 + static_cast<size_t>(old_prev) * R;
                const uint16_t* row2 = w2 + static_cast<size_t>(id) * R;
                for (int r = 0; r < R; ++r) dot = __fadd_rn(dot, __fmul_rn(fm_bf(row1[r]), fm_bf(row2[r])));
            }
            out_val = __fsub_rn(sc, dot);
        }
        float* out_row = gathered_dst + (static_cast<long long>(w) * rows + static_cast<long long>(s) * n + j) * 2 * k;
        out_row[t] = out_val;
        out_row[k + t] = __int_as_float(id);
    }
    __syncthreads();
    if (tid == 0 && best_id >= 0 && best_id < vocab_total) prev[s] = best_id;
}

}  // namespace dsv41_glue
