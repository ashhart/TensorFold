#pragma once

// NemoChonk's routed EXL3 linear for prompt rows: pairs sorted by expert, each expert's tiles read once for its rows.

#include "exl3/exl3_core.hpp"
#include "nemochonk/exl3_wmma.hpp"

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
// An expert of `wide` rows or more is the matrix-core kernel's.
template <int K2>
__device__ __forceinline__ void linear_grouped_body(const __half* xh, const uint32_t* T, long long expert_words,
                                                    long long stride_k, long long stride_nb, const __half* svh,
                                                    const int* offsets, float* ys, int K, int N, int wide) {
    const int e = blockIdx.y, r0 = offsets[e], M = offsets[e + 1] - r0;
    if (M <= 0 || M >= wide) return;
    linear_body<K2, 4>(xh + (long long)r0 * K, T + e * expert_words, stride_k, stride_nb, svh + (long long)e * N,
                       ys + (long long)r0 * N, 0, M, K, N);
}

// The grouped linear on gfx12's matrix cores for an expert of `wide` rows or more: a workgroup per (128 columns,
// expert) decodes a tile once for a slab of its rows, on the plan of linear_wmma_body; K % (512 / MT) == 0.
template <int K2>
__device__ __forceinline__ void linear_grouped_wmma_body(const __half* xh_, const uint32_t* T, long long expert_words,
                                                         long long stride_k, long long stride_nb, const __half* svh_,
                                                         const int* offsets, float* ys, int K, int N, int wide) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2, WN = 4, WK = kWmmaWaves / WN, NT = 8 / WN, W = NT * TW, MT = kGroupedTiles;
    constexpr int KC = 512 / MT, LDX = KC + 8, D = KC / 16 / WK;
    static_assert(W <= 128 && W % 4 == 0 && MT * 16 * KC / 8 == 4 * 256, "wmma linear tiles a wave, 4 pieces a thread");
    const int e = blockIdx.y, first = offsets[e], rows = offsets[e + 1] - first;
    if (rows < wide) return;
    const int nb = blockIdx.x, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave / WK, wk = wave % WK, mine = (K >> 4) / WK;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[MT * 16 * LDX];
        __attribute__((aligned(16))) float red[WK][16][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[kWmmaWaves][128];

    const int m = lane & 15, h = lane >> 4;
    const int s0 = (stream_end<K2>(32 * (m & 7) + 4 * (m >> 3) + 2 * h) - 16 + 128 * K2) % (128 * K2);
    const uint32_t* tiles = T + e * expert_words + (long long)nb * stride_nb;
    const uint32_t* strip = tiles + (long long)wk * stride_k + (long long)wn * W;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0, col = nb * 128 + 4 * lane;
    const __half* svh = svh_ + (long long)e * N + col;
    auto fetch = [&](int jj) -> w_u32x4 {
        const uint32_t* at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * stride_k + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const w_u32x4*>(at)));
    };
    for (int m0 = 0; m0 < rows; m0 += 16 * MT) {
        const int M = min(rows - m0, 16 * MT);
        const __half* xh = xh_ + (long long)(first + m0) * K;
        int xrow[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) xrow[mt] = (mt * 16 + m < M) ? (mt * 16 + m) * LDX : 0;
        w_f32x8 acc[MT][NT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[mt][t] = w_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        w_u32x4 pf[D];
#pragma unroll
        for (int p = 0; p < D; ++p) pf[p] = fetch(p);
        XPieces stage;
        x_load(stage, xh, M, K, 0, KC / 8);
        for (int c0 = 0; c0 < mine; c0 += D) {
            lds_barrier();
            x_store(stage, sm.xs, M, KC / 8, LDX);
            if (c0 + D < mine) x_load(stage, xh, M, K, (c0 + D) * WK << 4, KC / 8);
            lds_barrier();
#pragma unroll
            for (int p = 0; p < D; ++p) {
                __builtin_amdgcn_wave_barrier();
                *reinterpret_cast<w_u32x4*>(&ws[wave][4 * lane]) = pf[p];
                pf[p] = fetch(c0 + p + D);
                __builtin_amdgcn_wave_barrier();
                const int kx = ((p * WK + wk) << 4) + 8 * h;
                w_f16x8 b[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) b[t] = decode_frag<K2>(&ws[wave][t * TW], s0);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt * 16 >= M) break;
                    const w_f16x8 xa = *reinterpret_cast<const w_f16x8*>(&sm.xs[xrow[mt] + kx]);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b[t], acc[mt][t]);
                }
            }
        }
        // a 16-row tile at a time: the two K waves' sums meet in LDS, then a wave rotates and scales two rows
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r0 = mt * 16;
            if (r0 >= M) break;
            lds_barrier();
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (r0 + 8 * h + i < M) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[mt][t][i];
            lds_barrier();
            for (int r = wave; r < 16 && r0 + r < M; r += kWmmaWaves) {
                const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
                const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
                float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
                fwht128(v, lane);
                float* dst = ys + (long long)(first + m0 + r0 + r) * N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[j] = v[j] * kHadScale * __half2float(svh[j]);
            }
        }
    }
#else
    (void)xh_, (void)T, (void)expert_words, (void)stride_k, (void)stride_nb, (void)svh_, (void)offsets, (void)ys;
    (void)K, (void)N, (void)wide;
    __builtin_trap();
#endif
}

#define TF_NC_LINEAR_GROUPED(K2_)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) tf_nc_linear_grouped_k##K2_(                                     \
        const __half* xh, const uint32_t* T, long long expert_words, long long stride_k, long long stride_nb,          \
        const __half* svh, const int* offsets, float* ys, int K, int N, int wide) {                                    \
        linear_grouped_body<K2_>(xh, T, expert_words, stride_k, stride_nb, svh, offsets, ys, K, N, wide);              \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) tf_nc_linear_grouped_wmma_k##K2_(                                \
        const __half* xh, const uint32_t* T, long long expert_words, long long stride_k, long long stride_nb,          \
        const __half* svh, const int* offsets, float* ys, int K, int N, int wide) {                                    \
        linear_grouped_wmma_body<K2_>(xh, T, expert_words, stride_k, stride_nb, svh, offsets, ys, K, N, wide);         \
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
