#include <cuda_bf16.h>
#include <math.h>
#include <stddef.h>

#include "common/reduce.cuh"

// Looped Qwen3.8-27B adapter glue: workspace entry, cross-pass mixer, pass-gated LoRA; FP32 inside, BF16 at the LoRA.
static __device__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
static __device__ float round_bf(float x) { return bf(__float2bfloat16_rn(x)); }
static __device__ bool past(const int* p, int row) { return p && row >= p[2]; }

// The block's sum: each warp's butterfly, then one over the eight warp sums (common/reduce.cuh).
static __device__ float block_total(float v, float* scratch) { return tf_common::block_sum_tree(v, scratch, 8); }

static __device__ float sum_squares(const __nv_bfloat16* x, int d, float* scratch) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += 256) { float v = bf(x[i]); s = __fadd_rn(s, __fmul_rn(v, v)); }
    return block_total(s, scratch);
}

// u[row][k] = sum_i cat(norm0(x0), norm1(x1))[i] * a[k][i]; x1 is null for the mixer. Grid (rows, rank), block (256).
extern "C" __global__ void qwen35_loop_down(const __nv_bfloat16* x0, const float* w0, const __nv_bfloat16* x1,
                                              const float* w1, const float* a, float* u, int d, int rank,
                                              float eps, const int* p) {
    int row = blockIdx.x, k = blockIdx.y;
    if (past(p, row)) return;
    __shared__ float scratch[8];
    int parts = x1 ? 2 : 1;
    float acc = 0.0f;
    for (int q = 0; q < parts; ++q) {
        const __nv_bfloat16* xq = (q ? x1 : x0) + (size_t)row * d;
        const float* wq = q ? w1 : w0;
        float inv = 1.0f / sqrtf(__fadd_rn(sum_squares(xq, d, scratch) / d, eps));
        const float* col = a + (size_t)k * parts * d + (size_t)q * d;
        for (int i = threadIdx.x; i < d; i += 256)
            acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(__fmul_rn(bf(xq[i]), inv), wq[i]), col[i]));
    }
    float s = block_total(acc, scratch);
    if (!threadIdx.x) u[(size_t)row * rank + k] = s;
}

// out = anchor + gs * (s_hat - anchor) + gm * (u @ b^T); s_hat is norm_s(s_prev) at anchor's RMS. Grid (rows).
extern "C" __global__ void qwen35_loop_entry(const __nv_bfloat16* anchor, const __nv_bfloat16* s_prev, const float* ws,
                                               const float* u, const float* b, const float* gs, const float* gm,
                                               __nv_bfloat16* out, int d, int rank, float eps, float match_eps,
                                               const int* p) {
    int row = blockIdx.x;
    if (past(p, row)) return;
    __shared__ float scratch[8];
    const __nv_bfloat16* an = anchor + (size_t)row * d;
    const __nv_bfloat16* sp = s_prev + (size_t)row * d;
    float inv = 1.0f / sqrtf(__fadd_rn(sum_squares(sp, d, scratch) / d, eps));
    // ns = norm_s(s_prev); the match scales ns by rms(anchor) / rms(ns), both with the match epsilon.
    float s = 0.0f, t = 0.0f;
    for (int i = threadIdx.x; i < d; i += 256) {
        float ns = __fmul_rn(__fmul_rn(bf(sp[i]), inv), ws[i]);
        s = __fadd_rn(s, __fmul_rn(ns, ns));
        t = __fadd_rn(t, __fmul_rn(bf(an[i]), bf(an[i])));
    }
    float src = sqrtf(__fadd_rn(block_total(s, scratch) / d, match_eps));
    float ref = sqrtf(__fadd_rn(block_total(t, scratch) / d, match_eps));
    float scale = ref / src;
    for (int i = threadIdx.x; i < d; i += 256) {
        float ns = __fmul_rn(__fmul_rn(bf(sp[i]), inv), ws[i]);
        float delta = 0.0f;
        for (int k = 0; k < rank; ++k) delta = __fadd_rn(delta, __fmul_rn(u[(size_t)row * rank + k], b[(size_t)i * rank + k]));
        float af = bf(an[i]);
        float v = __fadd_rn(__fadd_rn(af, __fmul_rn(gs[i], __fsub_rn(__fmul_rn(ns, scale), af))), __fmul_rn(gm[i], delta));
        out[(size_t)row * d + i] = __float2bfloat16_rn(v);
    }
}

// x += dk * x + g * (u @ b^T), in place. Grid (rows), block (256).
extern "C" __global__ void qwen35_loop_mix(__nv_bfloat16* x, const float* u, const float* b, const float* g,
                                             const float* dk, int d, int rank, const int* p) {
    int row = blockIdx.x;
    if (past(p, row)) return;
    for (int i = threadIdx.x; i < d; i += 256) {
        float delta = 0.0f;
        for (int k = 0; k < rank; ++k) delta = __fadd_rn(delta, __fmul_rn(u[(size_t)row * rank + k], b[(size_t)i * rank + k]));
        float xf = bf(x[(size_t)row * d + i]);
        float v = __fadd_rn(__fadd_rn(xf, __fmul_rn(dk[i], xf)), __fmul_rn(g[i], delta));
        x[(size_t)row * d + i] = __float2bfloat16_rn(v);
    }
}

// t[row][k] = bf16(sum_i x[row][i] * a_t[i][k]). Grid (rows, rank), block (256).
extern "C" __global__ void qwen35_loop_lora_down(const __nv_bfloat16* x, const __nv_bfloat16* a_t, __nv_bfloat16* t,
                                                   int in, int rank, const int* p) {
    int row = blockIdx.x, k = blockIdx.y;
    if (past(p, row)) return;
    __shared__ float scratch[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < in; i += 256) acc = __fadd_rn(acc, __fmul_rn(bf(x[(size_t)row * in + i]), bf(a_t[(size_t)i * rank + k])));
    float s = block_total(acc, scratch);
    if (!threadIdx.x) t[(size_t)row * rank + k] = __float2bfloat16_rn(s);
}

// out[row][col0 + j] = bf16(out + bf16(sum_k t[row][k] * b_t[k][j])). Grid (rows), block (256).
extern "C" __global__ void qwen35_loop_lora_up(__nv_bfloat16* out, const __nv_bfloat16* t, const __nv_bfloat16* b_t,
                                                 int n, int rank, int stride, int col0, const int* p) {
    int row = blockIdx.x;
    if (past(p, row)) return;
    for (int j = threadIdx.x; j < n; j += 256) {
        float acc = 0.0f;
        for (int k = 0; k < rank; ++k) acc = __fadd_rn(acc, __fmul_rn(bf(t[(size_t)row * rank + k]), bf(b_t[(size_t)k * n + j])));
        __nv_bfloat16* o = out + (size_t)row * stride + col0 + j;
        *o = __float2bfloat16_rn(__fadd_rn(bf(*o), round_bf(acc)));
    }
}

// out[row] = bf16(h[row] + add[row]), the pending residual folded in; out may be h. Grid (rows), block (256).
extern "C" __global__ void qwen35_loop_sum(const __nv_bfloat16* h, const __nv_bfloat16* add, __nv_bfloat16* out,
                                             int d, const int* p) {
    int row = blockIdx.x;
    if (past(p, row)) return;
    for (int i = threadIdx.x; i < d; i += 256) {
        size_t at = (size_t)row * d + i;
        out[at] = __float2bfloat16_rn(__fadd_rn(bf(h[at]), bf(add[at])));
    }
}
