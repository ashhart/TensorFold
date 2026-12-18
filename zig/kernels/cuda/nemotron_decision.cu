// Nemotron 3.5 Decision's glue (families/nemotron_decision/kernels.zig): torch's bf16 rounding over fp32 sums.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"
#include "prefill_attention.cuh"

using namespace tf_glue;

namespace {

constexpr int NT = 256;   // threads a row block
constexpr int MAXE = 16;  // elements a thread holds: rows up to NT * MAXE = 4096 wide

}  // namespace

// Block a row of ROWS (null: row b): h = bf16(h + y) in place (y null: h as is), x = bf16(w * bf16(h * inv_rms)).
extern "C" __global__ void __launch_bounds__(NT) tf_nd_add_rms(__nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ Y,
                                                                 const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ X,
                                                                 const int* __restrict__ ROWS, int D, float eps) {
    __shared__ float red[NT / 32];
    const int64_t at = static_cast<int64_t>(ROWS ? ROWS[blockIdx.x] : blockIdx.x) * D;
    float x[MAXE];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXE; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i >= D) continue;
        if (Y) {
            const __nv_bfloat16 h = __float2bfloat16_rn(__fadd_rn(bf(H[at + i]), bf(Y[at + i])));
            H[at + i] = h;
            x[k] = bf(h);
        } else {
            x[k] = bf(H[at + i]);
        }
        acc = __fadd_rn(acc, __fmul_rn(x[k], x[k]));
    }
    const float inv = tf_common::rms_scale(tf_common::block_sum_serial(acc, red), D, eps);
    const int64_t out = ROWS ? static_cast<int64_t>(blockIdx.x) * D : at;
#pragma unroll
    for (int k = 0; k < MAXE; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i < D) X[out + i] = __float2bfloat16_rn(__fmul_rn(bf(W[i]), rbf(__fmul_rn(x[k], inv))));
    }
}

// Block a row, warp a head: q|k|v rotated by the bf16 CS/SN tables at POS (torch's three roundings), q times QS[p].
extern "C" __global__ void __launch_bounds__(NT) tf_nd_rope(const __nv_bfloat16* __restrict__ QKV, const int* __restrict__ POS,
                                                              const __nv_bfloat16* __restrict__ CS, const __nv_bfloat16* __restrict__ SN,
                                                              const __nv_bfloat16* __restrict__ QS, __nv_bfloat16* __restrict__ Q,
                                                              __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, int H, int KV) {
    constexpr int D = 128, HALF = 64;
    const int64_t t = blockIdx.x;
    const int lane = threadIdx.x & 31, heads = H + 2 * KV;
    const int64_t p = POS[t];
    const float qs = bf(QS[p]);
    for (int h = threadIdx.x >> 5; h < heads; h += NT / 32) {
        const __nv_bfloat16* src = QKV + (t * heads + h) * D;
        if (h >= H + KV) {
            const uint2* s2 = reinterpret_cast<const uint2*>(src);
            reinterpret_cast<uint2*>(V + (t * KV + h - H - KV) * D)[lane] = s2[lane];
            continue;
        }
        __nv_bfloat16* dst = h < H ? Q + (t * H + h) * D : K + (t * KV + h - H) * D;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = lane + 32 * j;  // i < HALF: the pair (i, i + HALF)
            const float a = bf(src[i]), b = bf(src[i + HALF]);
            const float c0 = bf(CS[p * D + i]), s0 = bf(SN[p * D + i]);
            const float c1 = bf(CS[p * D + i + HALF]), s1 = bf(SN[p * D + i + HALF]);
            // q * cos + rotate_half(q) * sin, each product and the sum rounded to bf16
            float lo = rbf(__fadd_rn(rbf(__fmul_rn(a, c0)), rbf(__fmul_rn(-b, s0))));
            float hi = rbf(__fadd_rn(rbf(__fmul_rn(b, c1)), rbf(__fmul_rn(a, s1))));
            if (h < H) {
                lo = rbf(__fmul_rn(lo, qs));
                hi = rbf(__fmul_rn(hi, qs));
            }
            dst[i] = __float2bfloat16_rn(lo);
            dst[i + HALF] = __float2bfloat16_rn(hi);
        }
    }
}

// Thread a (position, frequency): torch's rotary tables on the device (cosf, sinf, logf), each rounded to bf16 once.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_rope_table(const float* __restrict__ INV, __nv_bfloat16* __restrict__ CS,
                                                                    __nv_bfloat16* __restrict__ SN, __nv_bfloat16* __restrict__ QS,
                                                                    int P, int half, float att, float beta, float orig) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x;
    if (i >= static_cast<int64_t>(P) * half) return;
    const int p = static_cast<int>(i / half), f = static_cast<int>(i % half);
    const float ang = __fmul_rn(static_cast<float>(p), INV[f]);
    const __nv_bfloat16 c = __float2bfloat16_rn(__fmul_rn(cosf(ang), att));
    const __nv_bfloat16 s = __float2bfloat16_rn(__fmul_rn(sinf(ang), att));
    const int64_t row = static_cast<int64_t>(p) * 2 * half;
    CS[row + f] = c;
    CS[row + half + f] = c;
    SN[row + f] = s;
    SN[row + half + f] = s;
    if (f == 0) QS[p] = __float2bfloat16_rn(__fadd_rn(1.0f, __fmul_rn(beta, logf(__fadd_rn(1.0f, floorf(__fdiv_rn(static_cast<float>(p), orig)))))));
}

// Block (row, column block): out = bf16(bf16(silu(gate)) * up) from G rows gate | up.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_silu_mul(const __nv_bfloat16* __restrict__ G, __nv_bfloat16* __restrict__ O, int F) {
    const int64_t t = blockIdx.x;
    const int i = blockIdx.y * NT + threadIdx.x;
    if (i >= F) return;
    const float s = rbf(tf_silu(bf(G[t * 2 * F + i])));
    O[t * F + i] = __float2bfloat16_rn(__fmul_rn(s, bf(G[t * 2 * F + F + i])));
}

// Block a candidate: out = bf16(dot(normed row ROW[j], head row CAND[j])) widened to fp32, the reference's logit.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_readout(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ E,
                                                                 const int* __restrict__ CAND, const int* __restrict__ ROW,
                                                                 float* __restrict__ O, int D) {
    __shared__ float red[NT / 32];
    const int64_t row = CAND[blockIdx.x], x = ROW[blockIdx.x];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D; i += NT) acc = __fmaf_rn(bf(X[x * D + i]), bf(E[row * D + i]), acc);
    const float s = tf_common::block_sum_serial(acc, red);
    if (threadIdx.x == 0) O[blockIdx.x] = rbf(s);
}

// Thread a value: e4m3 = satfinite(x * inv), a per-tensor static FP8 input scale's activations (n values).
extern "C" __global__ void __launch_bounds__(NT) tf_nd_quant_fp8(const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ Q, float inv,
                                                                   int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x;
    if (i >= n) return;
    const __nv_fp8_e4m3 q(__fmul_rn(bf(X[i]), inv));
    Q[i] = *reinterpret_cast<const uint8_t*>(&q);
}

namespace {

// e2m1 nearest, ties to the even code: 0, .5, 1, 1.5, 2, 3, 4, 6, saturating.
__device__ __forceinline__ uint32_t e2m1(float v) {
    const float a = fabsf(v);
    const uint32_t c = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.0f ? 6u : 7u;
    return c | (v < 0.0f && c ? 8u : 0u);
}

}  // namespace

namespace {

// One 16-value block as NVFP4: e4m3 sf = g amax / 6 at (r, c) of the 128x4-tiled scales (CP columns), e2m1 pairs.
__device__ __forceinline__ void quant16(const float (&x)[16], uint8_t* __restrict__ Q, uint8_t* __restrict__ SF, float g, int r, int c,
                                        int K, int CP) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(x[j]));
    const __nv_fp8_e4m3 sf(__fmul_rn(g, __fdiv_rn(amax, 6.0f)));
    const float sv = static_cast<float>(sf);
    const float os = sv == 0.0f ? 0.0f : __fdiv_rn(1.0f, __fmul_rn(sv, __fdiv_rn(1.0f, g)));
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) w[j / 8] |= e2m1(__fmul_rn(x[j], os)) << (4 * (j % 8));
    reinterpret_cast<uint2*>(Q + static_cast<int64_t>(r) * (K / 2) + c * 8)[0] = make_uint2(w[0], w[1]);
    const int64_t at = (static_cast<int64_t>(r / 128) * (CP / 4) + c / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (c % 4);
    SF[at] = *reinterpret_cast<const uint8_t*>(&sf);
}

__device__ __forceinline__ uint8_t fp8(float x) {
    const __nv_fp8_e4m3 q(x);
    return *reinterpret_cast<const uint8_t*>(&q);
}

}  // namespace

// Thread a 16-value block of row r of X [rows, K]: its NVFP4 codes and block scale at global g.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_quant_nvfp4(const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ Q,
                                                                     uint8_t* __restrict__ SF, float g, int rows, int K, int CP) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x;
    const int C = K / 16;
    if (i >= static_cast<int64_t>(rows) * C) return;
    const int r = static_cast<int>(i / C), c = static_cast<int>(i % C);
    const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r) * K + c * 16);
    const uint4 lo = src[0], hi = src[1];
    const __nv_bfloat16* v0 = reinterpret_cast<const __nv_bfloat16*>(&lo);
    const __nv_bfloat16* v1 = reinterpret_cast<const __nv_bfloat16*>(&hi);
    float x[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = bf(v0[j]);
        x[8 + j] = bf(v1[j]);
    }
    quant16(x, Q, SF, g, r, c, K, CP);
}

// Thread a 16-value block of row r: bf16(bf16(silu(gate)) * up) from GU [rows, 2F], as NVFP4 (mode 2) or FP8 (mode 1).
extern "C" __global__ void __launch_bounds__(NT) tf_nd_silu_quant(const __nv_bfloat16* __restrict__ GU, uint8_t* __restrict__ Q,
                                                                    uint8_t* __restrict__ SF, float g, int rows, int F, int CP, int mode) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x;
    const int C = F / 16;
    if (i >= static_cast<int64_t>(rows) * C) return;
    const int r = static_cast<int>(i / C), c = static_cast<int>(i % C);
    const uint4* gp = reinterpret_cast<const uint4*>(GU + static_cast<int64_t>(r) * 2 * F + c * 16);
    const uint4* upp = reinterpret_cast<const uint4*>(GU + static_cast<int64_t>(r) * 2 * F + F + c * 16);
    const uint4 gv[2] = {gp[0], gp[1]}, uv[2] = {upp[0], upp[1]};
    const __nv_bfloat16* gate = reinterpret_cast<const __nv_bfloat16*>(gv);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(uv);
    float x[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = rbf(__fmul_rn(rbf(tf_silu(bf(gate[j]))), bf(up[j])));
    if (mode == 2) return quant16(x, Q, SF, g, r, c, F, CP);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (j % 4 == 0) w[j / 4] = 0u;
        w[j / 4] |= static_cast<uint32_t>(fp8(__fmul_rn(x[j], g))) << (8 * (j % 4));
    }
    reinterpret_cast<uint4*>(Q + static_cast<int64_t>(r) * F + c * 16)[0] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Block a row, 16 values a thread: h = bf16(h + y), x = bf16(w * bf16(h * inv_rms)) as NVFP4 (2) or FP8 (1) codes.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_add_rms_quant(__nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ Y,
                                                                       const __nv_bfloat16* __restrict__ W, uint8_t* __restrict__ Q,
                                                                       uint8_t* __restrict__ SF, float g, int D, float eps, int CP, int mode) {
    __shared__ float red[NT / 32];
    const int r = blockIdx.x, c = threadIdx.x;
    const int64_t at = static_cast<int64_t>(r) * D + c * 16;
    const bool live = c * 16 < D;
    float x[16];
    float acc = 0.0f;
    if (live) {
        uint4 hv[2], yv[2];
        hv[0] = reinterpret_cast<const uint4*>(H + at)[0];
        hv[1] = reinterpret_cast<const uint4*>(H + at)[1];
        if (Y) {
            yv[0] = reinterpret_cast<const uint4*>(Y + at)[0];
            yv[1] = reinterpret_cast<const uint4*>(Y + at)[1];
        }
        __nv_bfloat16* hb = reinterpret_cast<__nv_bfloat16*>(hv);
        const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(yv);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (Y) hb[j] = __float2bfloat16_rn(__fadd_rn(bf(hb[j]), bf(yb[j])));
            x[j] = bf(hb[j]);
            acc = __fadd_rn(acc, __fmul_rn(x[j], x[j]));
        }
        if (Y) {
            reinterpret_cast<uint4*>(H + at)[0] = hv[0];
            reinterpret_cast<uint4*>(H + at)[1] = hv[1];
        }
    }
    const float inv = tf_common::rms_scale(tf_common::block_sum_serial(acc, red), D, eps);
    if (!live) return;
    uint4 wv[2];
    wv[0] = reinterpret_cast<const uint4*>(W + c * 16)[0];
    wv[1] = reinterpret_cast<const uint4*>(W + c * 16)[1];
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(wv);
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = rbf(__fmul_rn(bf(wb[j]), rbf(__fmul_rn(x[j], inv))));
    if (mode == 2) return quant16(x, Q, SF, g, r, c, D, CP);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (j % 4 == 0) w[j / 4] = 0u;
        w[j / 4] |= static_cast<uint32_t>(fp8(__fmul_rn(x[j], g))) << (8 * (j % 4));
    }
    reinterpret_cast<uint4*>(Q + static_cast<int64_t>(r) * D + c * 16)[0] = make_uint4(w[0], w[1], w[2], w[3]);
}

#include "nemotron_decision_bf16attn.cuh"
