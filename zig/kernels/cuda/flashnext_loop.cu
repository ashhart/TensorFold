// Looped Qwen3.8-Flash-Next overlay (--loop-adapter): entry, cross-pass mixers, low-rank adds; fixed-order fp32 sums.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/glue_math.cuh"

using namespace tf_glue;
using tf_common::block_sum_serial;

// Per (row, stream) RMSNorm of bf16 X into fp32 OUT (times W), and RMS = sqrt(mean + eps) when given; grid (rows, S).
extern "C" __global__ void __launch_bounds__(256) fn_loop_rms(const __nv_bfloat16* X, long long ldx, const float* W, float* OUT,
                                                             long long ldo, int off, float* RMS, int H, float eps) {
    __shared__ float red[8];
    const int r = blockIdx.x, s = blockIdx.y, S = gridDim.y;
    const __nv_bfloat16* x = X + r * ldx + static_cast<long long>(s) * H;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) ss = __fadd_rn(ss, __fmul_rn(bf(x[d]), bf(x[d])));
    const float total = block_sum_serial(ss, red);
    const float ms = __fadd_rn(__fdiv_rn(total, static_cast<float>(H)), eps);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(ms));
    if (RMS != nullptr && threadIdx.x == 0) RMS[r * S + s] = __fsqrt_rn(ms);
    float* o = OUT + r * ldo + off + static_cast<long long>(s) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) o[d] = __fmul_rn(__fmul_rn(bf(x[d]), inv), W[s * H + d]);
}

// The low-rank down step: T[r * rank + j] = sum_k x[r, k] * A[j, k], A fp32 [rank, in]. Grid (rows, rank), 256 threads.
template <typename X>
__device__ __forceinline__ void loop_down(const X* x, long long ldx, const float* A, float* T, int in) {
    __shared__ float red[8];
    const int r = blockIdx.x, j = blockIdx.y, rank = gridDim.y;
    const X* row = x + r * ldx;
    const float* a = A + static_cast<long long>(j) * in;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < in; k += blockDim.x) {
        float v;
        if constexpr (sizeof(X) == 2) v = bf(row[k]); else v = row[k];
        acc = __fmaf_rn(v, a[k], acc);
    }
    const float total = block_sum_serial(acc, red);
    if (threadIdx.x == 0) T[r * rank + j] = total;
}

extern "C" __global__ void __launch_bounds__(256) fn_loop_down_bf16(const __nv_bfloat16* X, long long ldx, const float* A, float* T, int in) {
    loop_down(X, ldx, A, T, in);
}

extern "C" __global__ void __launch_bounds__(256) fn_loop_down_f32(const float* X, long long ldx, const float* A, float* T, int in) {
    loop_down(X, ldx, A, T, in);
}

// One output column's delta: sum_j T[r, j] * B[c, j] in ascending j, B fp32 [out, rank] (alpha / rank, gates folded).
__device__ __forceinline__ float loop_up(const float* T, const float* B, int r, int c, int rank) {
    const float* t = T + static_cast<long long>(r) * rank;
    const float* b = B + static_cast<long long>(c) * rank;
    float acc = 0.0f;
    for (int j = 0; j < rank; ++j) acc = __fmaf_rn(t[j], b[j], acc);
    return acc;
}

// A bf16 projection column plus its delta, both rounded: vLLM's `out + delta.to(bf16)`. Grid (rows, out / 256 up).
extern "C" __global__ void __launch_bounds__(256) fn_loop_up_bf16(const float* T, const float* B, __nv_bfloat16* Y, long long ldy,
                                                                 int out, int rank) {
    const int r = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= out) return;
    __nv_bfloat16* y = Y + r * ldy + c;
    *y = __float2bfloat16_rn(__fadd_rn(bf(*y), rbf(loop_up(T, B, r, c, rank))));
}

// An fp32 output (a K slice, router logits, an expert slot, a delta buffer): add, or store when ADD is 0.
extern "C" __global__ void __launch_bounds__(256) fn_loop_up_f32(const float* T, const float* B, float* Y, long long ldy, int out,
                                                                int rank, int add) {
    const int r = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= out) return;
    float* y = Y + r * ldy + c;
    const float d = loop_up(T, B, r, c, rank);
    *y = add ? __fadd_rn(*y, d) : d;
}

// HCWorkspaceEntry: h = a + gs * (ns * rms_a - a) + gm * delta, NS the first W columns of the [rows, 2W] norm rows.
extern "C" __global__ void __launch_bounds__(256) fn_loop_entry(const __nv_bfloat16* ANCHOR, const float* NS, const float* RMS,
                                                               const float* DELTA, const float* GS, const float* GM,
                                                               __nv_bfloat16* HOUT, int W, int H) {
    const int r = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= W) return;
    const long long at = static_cast<long long>(r) * W + i;
    const float a = bf(ANCHOR[at]);
    const float s_hat = __fmul_rn(NS[static_cast<long long>(r) * 2 * W + i], RMS[r * (W / H) + i / H]);
    const float kept = __fadd_rn(a, __fmul_rn(GS[i], __fsub_rn(s_hat, a)));
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(kept, __fmul_rn(GM[i], DELTA[at])));
}

// HCCrossPassMixer in place on the streams: h = x + dk * x + g * delta.
extern "C" __global__ void __launch_bounds__(256) fn_loop_mixer(__nv_bfloat16* HX, const float* DELTA, const float* G, const float* DK,
                                                               int W) {
    const int r = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= W) return;
    const long long at = static_cast<long long>(r) * W + i;
    const float x = bf(HX[at]);
    HX[at] = __float2bfloat16_rn(__fadd_rn(__fadd_rn(x, __fmul_rn(DK[i], x)), __fmul_rn(G[i], DELTA[at])));
}

// The shared expert's act from its bf16 gate and up rows, and the act's 32-wide group sums the 4-bit down lane reads.
extern "C" __global__ void __launch_bounds__(256) fn_loop_swiglu(const __nv_bfloat16* G, const __nv_bfloat16* U, __nv_bfloat16* ACT,
                                                                float* XS, int F) {
    const int r = blockIdx.x;
    for (int g = threadIdx.x; g < F / 32; g += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const long long at = static_cast<long long>(r) * F + g * 32 + k;
            const float a = rbf(__fmul_rn(rbf(tf_silu(bf(G[at]))), bf(U[at])));
            ACT[at] = __float2bfloat16_rn(a);
            sum = __fadd_rn(sum, a);
        }
        XS[static_cast<long long>(r) * (F / 32) + g] = sum;
    }
}

// LoopCD-Hidden in place on the streams entering the coda (vLLM's outlier_guarded_loopcd_hidden at outlier 0, thinking on):
// h = m + omega * (m - ref) in fp32, then h * (rms(m) / rms(h)) over each group of H columns when RMS_MATCH (rms =
// sqrt(mean + eps); H = W: one RMS over all four streams, as vLLM), rounded to bf16. Grid (rows, W / H), 256 threads.
extern "C" __global__ void __launch_bounds__(256) fn_loop_cd(__nv_bfloat16* M, const __nv_bfloat16* REF, float omega, int rms_match,
                                                            int H, float eps) {
    __shared__ float red_m[8];
    __shared__ float red_h[8];
    const long long at = static_cast<long long>(blockIdx.x) * gridDim.y * H + static_cast<long long>(blockIdx.y) * H;
    __nv_bfloat16* m = M + at;
    const __nv_bfloat16* ref = REF + at;
    float scale = 1.0f;
    if (rms_match) {
        float sm = 0.0f, sh = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float mv = bf(m[d]);
            const float hv = __fadd_rn(mv, __fmul_rn(omega, __fsub_rn(mv, bf(ref[d]))));
            sm = __fadd_rn(sm, __fmul_rn(mv, mv));
            sh = __fadd_rn(sh, __fmul_rn(hv, hv));
        }
        const float tm = block_sum_serial(sm, red_m);
        const float th = block_sum_serial(sh, red_h);
        const float rm = __fsqrt_rn(__fadd_rn(__fdiv_rn(tm, static_cast<float>(H)), eps));
        const float rh = __fsqrt_rn(__fadd_rn(__fdiv_rn(th, static_cast<float>(H)), eps));
        scale = __fdiv_rn(rm, rh);
    }
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float mv = bf(m[d]);
        const float hv = __fadd_rn(mv, __fmul_rn(omega, __fsub_rn(mv, bf(ref[d]))));
        m[d] = __float2bfloat16_rn(rms_match ? __fmul_rn(hv, scale) : hv);
    }
}

// bf16 rows into fp32 rows (the shared expert's down lane writes bf16 at one K slice). Grid (rows, cols / 256 up).
extern "C" __global__ void __launch_bounds__(256) fn_loop_widen(const __nv_bfloat16* X, float* Y, int cols) {
    const int r = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const long long at = static_cast<long long>(r) * cols + c;
    Y[at] = bf(X[at]);
}
