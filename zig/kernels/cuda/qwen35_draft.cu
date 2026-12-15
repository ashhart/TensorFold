// DFlash2 drafter glue on CUDA (cuda_draft.zig): a block of rows over the target's taps, draft_ops.metal's rounding.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/reduce.cuh"

namespace tf_q35d {

constexpr int HD = 128;  // the drafter's head width (q, k, v)

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

using tf_common::warp_sum;

}  // namespace tf_q35d

using namespace tf_q35d;

// A full-block sum: warp reduce, then one shared cross-warp round (warp_sum alone leaves every

// non-first warp's partial on the floor — the S4 writer bug class). blockDim <= 32 warps.
__device__ __forceinline__ float tf_lilicorr_block_sum(float v, float* red) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int w = 0; w < (int)(blockDim.x / 32); ++w) total += red[w];
        red[0] = total;
    }
    __syncthreads();
    return red[0];
}

// Tap rows (start + i) of a stream's ring of R rows, `width` bf16 each, into OUT rows 0..n. Grid (n), 256 threads.
extern "C" __global__ void tf_q35d_gather_taps(const __nv_bfloat16* __restrict__ RING, int R, long long start, int width,
                                                  __nv_bfloat16* __restrict__ OUT) {
    const long long row = start + blockIdx.x;
    const __nv_bfloat16* src = RING + (size_t)(row % R) * width;
    __nv_bfloat16* dst = OUT + (size_t)blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
}

// Rows of a window to gather, by value (a tree's kept path).
struct TapRows {
    int n;
    int rows[64];
};

// Tap rows (start + rows.rows[i]) of a stream's ring into OUT rows 0..n: a kept path's rows in order. Grid (n).
extern "C" __global__ void tf_q35d_gather_rows(const __nv_bfloat16* __restrict__ RING, int R, long long start, TapRows rows, int width,
                                                  __nv_bfloat16* __restrict__ OUT) {
    const long long row = start + rows.rows[blockIdx.x];
    const __nv_bfloat16* src = RING + (size_t)(row % R) * width;
    __nv_bfloat16* dst = OUT + (size_t)blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
}

// TF_X_DRAFT_GATHER: the two gathers above, 16 bytes a thread over (rows, ceil(width / 2048)) blocks, same bytes.
extern "C" __global__ void tf_q35d_gather_taps_vec(const __nv_bfloat16* __restrict__ RING, int R, long long start, int width,
                                                     __nv_bfloat16* __restrict__ OUT) {
    const long long row = start + blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= width / 8) return;
    reinterpret_cast<uint4*>(OUT + (size_t)blockIdx.x * width)[i] = reinterpret_cast<const uint4*>(RING + (size_t)(row % R) * width)[i];
}

extern "C" __global__ void tf_q35d_gather_rows_vec(const __nv_bfloat16* __restrict__ RING, int R, long long start, TapRows rows, int width,
                                                     __nv_bfloat16* __restrict__ OUT) {
    const long long row = start + rows.rows[blockIdx.x];
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= width / 8) return;
    reinterpret_cast<uint4*>(OUT + (size_t)blockIdx.x * width)[i] = reinterpret_cast<const uint4*>(RING + (size_t)(row % R) * width)[i];
}

// y[t, c] = sum over lags l of (BASE[l, c] + DYN[t, l, c / group]) * x[t - l, c] in bf16 steps; x[-1] = 0; RES last.
extern "C" __global__ void tf_q35d_dyn_conv(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ DYN,
                                               const __nv_bfloat16* __restrict__ BASE, const __nv_bfloat16* __restrict__ RES,
                                               __nv_bfloat16* __restrict__ OUT, int D, int group, int branch) {
    const int t = blockIdx.x;
    const int groups = D / group;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const int g = c / group;
        float total = 0.0f;
#pragma unroll
        for (int l = 0; l < 2; l++) {
            if (t - l < 0) continue;
            const float x = bf(X[(size_t)(t - l) * D + c]);
            total = rbf(total + rbf(bf(BASE[(branch * 2 + l) * D + c]) * x));
            total = rbf(total + rbf(bf(DYN[(size_t)t * (4 * groups) + (branch * 2 + l) * groups + g]) * x));
        }
        if (RES != nullptr) total = rbf(total + bf(RES[(size_t)t * D + c]));
        OUT[(size_t)t * D + c] = __float2bfloat16_rn(total);
    }
}

// Per-head RMSNorm then rotate-half RoPE at position pos0 + row; OUT packed (rows, heads, HD), grid (rows * heads).
extern "C" __global__ void __launch_bounds__(32) tf_q35d_norm_rope(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                                                                      __nv_bfloat16* __restrict__ OUT, int heads, int stride, long long pos0,
                                                                      float eps, float theta, const float* phase_words) {
    const int head = blockIdx.x % heads;
    const size_t m = blockIdx.x / heads;
    const int t = threadIdx.x;
    const __nv_bfloat16* x = X + m * stride + head * HD;
    float v[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = bf(x[4 * t + i]);
        acc += v[i] * v[i];
    }
    acc = warp_sum(acc);
    const float inv = rsqrtf(acc / (float)HD + eps);
    float n[4];
#pragma unroll
    for (int i = 0; i < 4; i++) n[i] = rbf(rbf(v[i] * inv) * bf(W[4 * t + i]));
    // the pair of lane element d is d + HD / 2: this lane's partner values come from the lane HD / 8 = 16 away
    const float pos = (float)(pos0 + (long long)m);
    __nv_bfloat16* out = OUT + (m * heads + head) * HD;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = 4 * t + i;
        const float partner = __shfl_xor_sync(0xffffffffu, n[i], 16);
        const int j = d < HD / 2 ? d : d - HD / 2;
        float sn, cs;
        if (phase_words) {
            const size_t phase_at = (size_t)(pos0 + (long long)m) * HD + 2 * j;
            cs = phase_words[phase_at]; sn = phase_words[phase_at + 1];
        } else {
            const float angle = pos * powf(theta, -(float)j / (float)(HD / 2));
            sincosf(angle, &sn, &cs);
        }
        out[d] = __float2bfloat16_rn(d < HD / 2 ? n[i] * cs - partner * sn : n[i] * cs + partner * sn);
    }
}

// Rows of packed (kv_heads, HD) keys and values at positions pos0 + i into a layer's rings (slot pos % W).
extern "C" __global__ void tf_q35d_ring_put(const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
                                               __nv_bfloat16* __restrict__ RK, __nv_bfloat16* __restrict__ RV, int width, long long pos0, int W) {
    const int i = blockIdx.x;
    const size_t slot = (size_t)((pos0 + i) % W);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        RK[slot * width + c] = K[(size_t)i * width + c];
        RV[slot * width + c] = V[(size_t)i * width + c];
    }
}

// Block attention: a row sees ring positions [max(begin, p - window + 1), pos0) and every block row; a warp a row.
extern "C" __global__ void __launch_bounds__(32) tf_q35d_attn(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KB,
                                                                 const __nv_bfloat16* __restrict__ VB, const __nv_bfloat16* __restrict__ RK,
                                                                 const __nv_bfloat16* __restrict__ RV, int rows, int heads, int kv_heads, int W,
                                                                 long long begin, long long pos0, int window, __nv_bfloat16* __restrict__ OUT) {
    constexpr int DPL = HD / 32;
    const int lane = threadIdx.x;
    const int m = blockIdx.x, h = blockIdx.y;
    const int kvh = h / (heads / kv_heads);
    const int width = kv_heads * HD;
    const float scale = rsqrtf((float)HD);
    float q[DPL], o[DPL];
#pragma unroll
    for (int i = 0; i < DPL; i++) {
        q[i] = bf(Q[((size_t)m * heads + h) * HD + lane * DPL + i]);
        o[i] = 0.0f;
    }
    float mx = -INFINITY, l = 0.0f;
    const long long p = pos0 + m;
    long long first = p - window + 1;
    if (first < begin) first = begin;
    for (long long pos = first; pos < pos0; pos++) {
        const __nv_bfloat16* k = RK + (size_t)(pos % W) * width + kvh * HD + lane * DPL;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; i++) dot = fmaf(q[i], bf(k[i]), dot);
        const float s = warp_sum(dot) * scale;
        const float mn = fmaxf(mx, s);
        const float a = __expf(mx - mn), b = __expf(s - mn);
        l = l * a + b;
        const __nv_bfloat16* v = RV + (size_t)(pos % W) * width + kvh * HD + lane * DPL;
#pragma unroll
        for (int i = 0; i < DPL; i++) o[i] = fmaf(b, bf(v[i]), o[i] * a);
        mx = mn;
    }
    for (int r = 0; r < rows; r++) {
        const __nv_bfloat16* k = KB + ((size_t)r * kv_heads + kvh) * HD + lane * DPL;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; i++) dot = fmaf(q[i], bf(k[i]), dot);
        const float s = warp_sum(dot) * scale;
        const float mn = fmaxf(mx, s);
        const float a = __expf(mx - mn), b = __expf(s - mn);
        l = l * a + b;
        const __nv_bfloat16* v = VB + ((size_t)r * kv_heads + kvh) * HD + lane * DPL;
#pragma unroll
        for (int i = 0; i < DPL; i++) o[i] = fmaf(b, bf(v[i]), o[i] * a);
        mx = mn;
    }
#pragma unroll
    for (int i = 0; i < DPL; i++) OUT[((size_t)m * heads + h) * HD + lane * DPL + i] = __float2bfloat16_rn(o[i] / l);
}

#include "qwen35_draft_frame.cuh"
#include "qwen35_dspine.cuh"

// token_states[r, t] = sum_i bf(EMB[r, i]) * W[t, i] + B[t]: the LiLiCorr head's first

// projection on device (W row-major [out_dim, in_dim] f32; EMB bf16 widened in-kernel).

// Grid (rows), block (out_dim) — one thread per output element (naive dot; S2 prices correctness).
extern "C" __global__ void tf_token_proj(const __nv_bfloat16* __restrict__ EMB, const float* __restrict__ W,
                                          const float* __restrict__ B, float* __restrict__ OUT,
                                          int in_dim, int out_dim) {
    const int t = threadIdx.x;
    if (t >= out_dim) return;
    const float* w = W + (size_t)t * in_dim;
    float acc = 0.f;
    const __nv_bfloat16* row = EMB + (size_t)blockIdx.x * in_dim;
    for (int i = 0; i < in_dim; ++i) acc += bf(row[i]) * w[i];
    OUT[(size_t)blockIdx.x * out_dim + t] = acc + B[t];
}

#include "qwen35_draft_lilicorr.cuh"
