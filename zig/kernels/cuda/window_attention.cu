// Sliding-window attention for every CUDA family (float64 references: core/attention_ref.zig): decode and prompt rows.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "attn_odd.cuh"
#include "common/kv_pages.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"
#include "window_split.cuh"

// Prompt rows: prefill_attention.cu's tensor-core kernel with a window (keys (pos - win, pos]) and a ring of keys.
namespace tf_window_prompt {

using tf_common::Pg;
using qmm_frag::commit;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;
using qmm_frag::mma;
using qmm_frag::mma0;

constexpr int BN = 64, HALF = 32;             // keys a tile (the fold's unit), keys a staging slot
constexpr float LOG2E = 1.4426950408889634f;

using tf_common::cp_wait;

__device__ __forceinline__ float texp(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(__fmul_rn(x, LOG2E)));
    return y;
}

__device__ __forceinline__ float tdiv(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

template <int D>
__device__ __forceinline__ int sw(int r, int c) { return r * (D / 8) + (c ^ (r & 7)); }

__device__ __forceinline__ float rowsum(const float (&c)[8]) {
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = __fadd_rn(c[j], __shfl_xor_sync(0xffffffffu, c[j], 2));
        w[j] = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
    }
    return __fadd_rn(__fadd_rn(__fadd_rn(w[0], w[4]), __fadd_rn(w[2], w[6])),
                     __fadd_rn(__fadd_rn(w[1], w[5]), __fadd_rn(w[3], w[7])));
}

#include "window_prompt_rows.cuh"

// Decode on tensor cores (d 128): a row's heads one mma tile; warps take every 4th 32-key tile, fold in warp order.
template <bool ODD>
__device__ __forceinline__ bool decode_tc_rows(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ pos, const int* __restrict__ slot, int h, int hk, int win,
    long long ring, float scale) {
    constexpr int D = 128, C = D / 8, K16 = D / 16, NB = D / 8, HB = 32;
    extern __shared__ uint4 smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g8 = lane / 4, qd = lane % 4, mt = lane / 8;
    const int64_t r = blockIdx.x;
    const int kh = blockIdx.y, G = h / hk;
    uint4* ks = smem + warp * 2 * HB * C;
    uint4* vs = ks + HB * C;
    const int p = pos[r];
    const int64_t base = (slot != nullptr ? static_cast<int64_t>(slot[r]) : 0) * ring;
    const int lo = win > 0 ? max(p - win + 1, 0) : 0;
    const int lor = static_cast<int>(lo % ring);
    uint32_t qa[K16][4];
    {
        const int h0 = g8, h1 = g8 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((int64_t)r * h + kh * G + min(h0, G - 1)) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + ((int64_t)r * h + kh * G + min(h1, G - 1)) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = h0 < G ? q0[8 * k + qd] : 0u;
            qa[k][1] = h1 < G ? q1[8 * k + qd] : 0u;
            qa[k][2] = h0 < G ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = h1 < G ? q1[8 * k + qd + 4] : 0u;
        }
    }
    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    // K of tile t loads while tile t - 4's values fold in, V of tile t while its scores run: one commit group each
    auto stage = [&](uint4* dst, const __nv_bfloat16* src, int t) {
        if (t <= p / HB) {
            const int r0 = static_cast<int>((t * HB) % ring);
#pragma unroll 4
            for (int i = lane; i < HB * C; i += 32) {
                const int j = i / C, key = t * HB + j;
                const bool in = key >= lo && key <= p;
                int row = r0 + j;
                if (row >= ring) row -= static_cast<int>(ring);
                cp16z(dst + sw<D>(j, i % C), src + ((base + (in ? row : lor)) * hk + kh) * D + (i % C) * 8, in);
            }
        }
        commit();
    };
    stage(ks, kc, lo / HB + warp);
    stage(vs, vc, lo / HB + warp);
    for (int t = lo / HB + warp; t <= p / HB; t += 4) {
        cp_wait<1>(); // tile t's K (its V may still be in flight)
        __syncwarp();
        float sc[4][4];
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
        __syncwarp();
        stage(ks, kc, t + 4);
        const int kb = t * HB + 2 * qd;
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = kb + 8 * n;
            const bool i0 = c >= lo && c <= p, i1 = c + 1 >= lo && c + 1 <= p;
            sc[n][0] = i0 ? __fmul_rn(sc[n][0], scale) : -INFINITY;
            sc[n][1] = i1 ? __fmul_rn(sc[n][1], scale) : -INFINITY;
            sc[n][2] = i0 ? __fmul_rn(sc[n][2], scale) : -INFINITY;
            sc[n][3] = i1 ? __fmul_rn(sc[n][3], scale) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        // each head's own max (no key for it: m stays, exp2(+0) is exactly 1), so a NaN head moves only its row
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1));
        float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            sc[n][0] = sc[n][0] != -INFINITY ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = sc[n][1] != -INFINITY ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = sc[n][2] != -INFINITY ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = sc[n][3] != -INFINITY ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
            c0 = __fadd_rn(c0, __fadd_rn(sc[n][0], sc[n][1]));
            c1 = __fadd_rn(c1, __fadd_rn(sc[n][2], sc[n][3]));
        }
        for (int x = 1; x <= 2; x *= 2) {
            c0 = __fadd_rn(c0, __shfl_xor_sync(0xffffffffu, c0, x));
            c1 = __fadd_rn(c1, __shfl_xor_sync(0xffffffffu, c1, x));
        }
        l0 = __fmaf_rn(l0, a0, c0);
        l1 = __fmaf_rn(l1, a1, c1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        cp_wait<1>(); // tile t's V (the next K may still be in flight)
        if constexpr (ODD) attn_odd::clean_rows<D, HB>(vs, lane, 32); // the chunks this lane copied
        __syncwarp();
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
#pragma unroll
        for (int i = 0; i < NB; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, vs + sw<D>(8 * (mt % 2) + lane % 8, i + mt / 2));
            mma(o[i], pa[0], b[0], b[1]);
            mma(o[i + 1], pa[0], b[2], b[3]);
        }
#pragma unroll
        for (int i = 0; i < NB; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, vs + sw<D>(16 + 8 * (mt % 2) + lane % 8, i + mt / 2));
            mma(o[i], pa[1], b[0], b[1]);
            mma(o[i + 1], pa[1], b[2], b[3]);
        }
        __syncwarp();
        stage(vs, vc, t + 4);
    }
    cp_wait<0>();
    const int na = min(4, p / HB - lo / HB + 1); // warps that saw keys
    if constexpr (ODD) {
        const auto krow = [&](int k) { return kc + ((base + k % ring) * hk + kh) * D; };
        const auto vrow = [&](int k) { return vc + ((base + k % ring) * hk + kh) * D; };
        const auto qrow = [&](int m) { return q + ((int64_t)r * h + kh * G + m) * D; };
        const auto each = [&](int, auto f) { for (int k = lo; k <= p; ++k) f(krow(k)); }; // the row's window
        auto w = attn_odd::weights<D>(qrow, each, scale, lane);
        const auto vis = [&](int m, int) { return m < G; };
        for (int t = lo / HB + warp; t <= p / HB; t += 4) // after the last tile: no rescale turns an infinity into NaN
            attn_odd::add_back<D>(o, vrow, krow, max(lo, t * HB), min(p + 1, t * HB + HB), lane, vis, l0, l1, w);
    }
    if (na == 1) { // one warp's fold is the result (the merge below would scale it by exp(0) = 1)
        if (warp == 0) {
            bool nan = false;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                const int d = 8 * i + 2 * qd;
                const float x0 = tdiv(o[i][0], l0), x1 = tdiv(o[i][1], l0), x2 = tdiv(o[i][2], l1), x3 = tdiv(o[i][3], l1);
                if (g8 < G) *reinterpret_cast<uint32_t*>(out + ((int64_t)r * h + kh * G + g8) * D + d) = pack(x0, x1);
                if (g8 + 8 < G) *reinterpret_cast<uint32_t*>(out + ((int64_t)r * h + kh * G + g8 + 8) * D + d) = pack(x2, x3);
                nan |= (g8 < G && (x0 != x0 || x1 != x1)) || (g8 + 8 < G && (x2 != x2 || x3 != x3));
            }
            // a NaN output (a 0 x inf the fold could not avoid; an infinity here is float64's): the warp again as ODD
            if (!ODD && __any_sync(0xffffffffu, nan)) return true;
        }
        return false;
    }
    __syncthreads();
    float* os = reinterpret_cast<float*>(smem);   // [4 warps][16 heads][D]
    float* ms = os + 4 * 16 * D;                  // [4][16]
    float* ls = ms + 4 * 16;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
        os[(warp * 16 + g8) * D + d] = o[i][0];
        os[(warp * 16 + g8) * D + d + 1] = o[i][1];
        os[(warp * 16 + g8 + 8) * D + d] = o[i][2];
        os[(warp * 16 + g8 + 8) * D + d + 1] = o[i][3];
    }
    if (qd == 0) {
        ms[warp * 16 + g8] = m0, ls[warp * 16 + g8] = l0;
        ms[warp * 16 + g8 + 8] = m1, ls[warp * 16 + g8 + 8] = l1;
    }
    __syncthreads();
    float* as = ls + 4 * 16; // [4][16]: warp w's factor for head hd
    float* il = as + 4 * 16;  // [16]: the folded l
    if (threadIdx.x < 16) {
        const int hd = threadIdx.x;
        float mm = -INFINITY;
        for (int w = 0; w < 4; ++w) mm = fmaxf(mm, ms[w * 16 + hd]);
        float l = 0.0f;
        for (int w = 0; w < 4; ++w) {
            const float mw = ms[w * 16 + hd];
            const float a = mw == -INFINITY ? 0.0f : texp(__fsub_rn(mw, mm));
            as[w * 16 + hd] = a;
            if (mw != -INFINITY) l = __fmaf_rn(a, ls[w * 16 + hd], l);
        }
        il[hd] = l;
    }
    __syncthreads();
    bool nan = false;
    for (int idx = threadIdx.x; idx < G * D / 2; idx += 128) {
        const int hd = idx / (D / 2), e = 2 * (idx % (D / 2));
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (ms[w * 16 + hd] == -INFINITY) continue;
            const float a = as[w * 16 + hd];
            const float2 v = *reinterpret_cast<const float2*>(os + (w * 16 + hd) * D + e);
            acc0 = __fmaf_rn(a, v.x, acc0);
            acc1 = __fmaf_rn(a, v.y, acc1);
        }
        if (ODD && (acc0 != acc0 || acc1 != acc1)) { // NaN: a replayed infinity (float64's) met a factor of 0; kept
            acc0 = acc1 = 0.0f;
            for (int w = 0; w < 4; ++w) {
                if (ms[w * 16 + hd] == -INFINITY) continue;
                const float a = as[w * 16 + hd];
                acc0 = attn_odd::fold(os[(w * 16 + hd) * D + e], a, acc0);
                acc1 = attn_odd::fold(os[(w * 16 + hd) * D + e + 1], a, acc1);
            }
        }
        const float l = il[hd];
        const float x0 = tdiv(acc0, l), x1 = tdiv(acc1, l);
        *reinterpret_cast<uint32_t*>(out + ((int64_t)r * h + kh * G + hd) * D + e) = pack(x0, x1);
        nan |= x0 != x0 || x1 != x1;
    }
    // a NaN output (a 0 x inf in a fold or here; an infinity is float64's then): the block again as ODD
    return !ODD && __syncthreads_or(nan);
}

// A NaN output, the block (or its one warp with keys) again: NaN and inf out of the mma, added at float64's weights.
__device__ __noinline__ void decode_tc_odd(const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                           __nv_bfloat16* out, const int* pos, const int* slot, int h, int hk, int win,
                                           long long ring, float scale) {
    decode_tc_rows<true>(q, kc, vc, out, pos, slot, h, hk, win, ring, scale);
}

extern "C" __global__ void __launch_bounds__(128) tf_window_decode_tc(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ pos, const int* __restrict__ slot, int h, int hk, int win,
    long long ring, float scale) {
    if (decode_tc_rows<false>(q, kc, vc, out, pos, slot, h, hk, win, ring, scale))
        decode_tc_odd(q, kc, vc, out, pos, slot, h, hk, win, ring, scale);
}

} // namespace tf_window_prompt

// Head dim 128, eight warps, four or eight query heads a block, eight staging slots.
template __global__ void tf_window_prompt::wattn_kernel<128, 8, 4, 8>(const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, int, int, int,
    int, int, float, int, int);
template __global__ void tf_window_prompt::wattn_kernel<128, 8, 8, 8>(const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, int, int, int,
    int, int, float, int, int);
// Ripple's group 10 (no multiple of 4): two query heads a block, so 64 rows a block; each warp's arithmetic as above.
template __global__ void tf_window_prompt::wattn_kernel<128, 8, 2, 8>(const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, int, int, int,
    int, int, float, int, int);

// Kolibri-1's full layers' prompt rows over pages: head dim 128, eight warps, four or eight query heads a block.
#define TF_WATTN_PG(NAME, HPC)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                              \
        NAME(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,                               \
             const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK,     \
             int G, float scale, int win, int ring, const int* __restrict__ tab, long long page, int tok) {         \
        tf_window_prompt::wattn_pg<128, 8, HPC, 8>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, tab, page, tok); \
    }

TF_WATTN_PG(tf_window_prompt_h4_pg, 4)
TF_WATTN_PG(tf_window_prompt_h8_pg, 8)
// Ripple's global layers over pages: two query heads a block.
TF_WATTN_PG(tf_window_prompt_h2_pg, 2)

// Ripple's prompt rows (group 10, 2 query heads a block) by wattn_mb_rows, tf_window_prompt_h2_pg's bits; 5 slots.
extern "C" __global__ void __launch_bounds__(256, 1)
    tf_window_prompt_h2_mb(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                           const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H,
                           int HK, int G, float scale, int win, int ring) {
    if (tf_window_prompt::wattn_mb_rows<128, 8, 2, 5, 2>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring))
        tf_window_prompt::wattn_odd<128, 8, 2, 10>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring);
}

extern "C" __global__ void __launch_bounds__(256, 1)
    tf_window_prompt_h2_mb_pg(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                              const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W,
                              int H, int HK, int G, float scale, int win, int ring, const int* __restrict__ tab,
                              long long page, int tok) {
    const tf_common::Pg pg{tab, page, tok, 0};
    if (tf_window_prompt::wattn_mb_rows<128, 8, 2, 5, 2>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, pg))
        tf_window_prompt::wattn_odd_pg<128, 8, 2, 10>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, pg);
}
