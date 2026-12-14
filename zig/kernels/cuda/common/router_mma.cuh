// Router logits on mma tiles for Flash Next and GLM: each logit (or K slice's partial) one mma chain from zero.
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"

namespace tf_router_mma {

// OUT[m, e] = x[m] . w[e], 8*ET experts a warp, RT tiles of 16 rows, one mma chain over K, STAGES of KC (row sums fixed).
template <int WARPS, int STAGES, int KC, int RT = 1, bool EFAST = false, bool SLICED = false, int ET = 1>
__device__ __forceinline__ void logits(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                                       float* __restrict__ OUT, int M, int D, int E, int SK = 1) {
    constexpr int LD = KC + 8, EB = 8 * WARPS * ET, XR = 16 * RT, ROWS = XR + EB;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto tile = reinterpret_cast<__nv_bfloat16 (*)[ROWS][LD]>(smem_raw);  // [STAGES] XR input rows, then EB expert rows
    const int K = SLICED ? D / SK : D;  // SLICED: block z sums K slice z into OUT[z][m][e]; w rows stay D apart
    if (SLICED) {
        X += static_cast<long long>(blockIdx.z) * K;
        W += static_cast<long long>(blockIdx.z) * K;
        OUT += static_cast<long long>(blockIdx.z) * M * E;
    }
    const int m0 = (EFAST ? blockIdx.y : blockIdx.x) * XR, e0 = (EFAST ? blockIdx.x : blockIdx.y) * EB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int stages = (K + KC - 1) / KC;
    const int xr = min(XR, M - m0);  // input rows past M stay zero: written once, never staged
    for (int v = threadIdx.x; v < STAGES * (XR - xr) * (KC / 8); v += blockDim.x) {
        const int per = (XR - xr) * (KC / 8);
        *reinterpret_cast<uint4*>(&tile[v / per][xr + (v % per) / (KC / 8)][8 * (v % (KC / 8))]) = make_uint4(0, 0, 0, 0);
    }
    auto stage = [&](int st) {
        const int k0 = st * KC, buf = st % STAGES;
        for (int v = threadIdx.x; v < (xr + EB) * (KC / 8); v += blockDim.x) {
            const int i = v / (KC / 8), k = k0 + 8 * (v % (KC / 8));
            const bool x_row = i < xr;
            const int row = x_row ? i : XR + i - xr;
            const int r = x_row ? m0 + i : e0 + i - xr;
            const bool read = k < K && (x_row || r < E);
            const __nv_bfloat16* src = x_row ? X + static_cast<long long>(r) * x_ld + (read ? k : 0)
                                             : W + static_cast<long long>(read ? r : 0) * D + (read ? k : 0);
            qmm_frag::cp16z(&tile[buf][row][8 * (v % (KC / 8))], src, read);
        }
    };
    float acc[RT][ET][4] = {};
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < stages) stage(st);
        qmm_frag::commit();
    }
    for (int st = 0; st < stages; ++st) {
        if (st + STAGES - 1 < stages) stage(st + STAGES - 1);
        qmm_frag::commit();
        qmm_frag::wait<STAGES - 1>();
        __syncthreads();
        const int buf = st % STAGES;
        const int steps = min(KC, K - st * KC) / 16;
        for (int kk = 0; kk < steps; ++kk) {
            uint32_t b[ET][2];
#pragma unroll
            for (int ej = 0; ej < ET; ++ej)
                qmm_frag::ldmatrix2(b[ej], &tile[buf][XR + (warp * ET + ej) * 8 + lane % 8][kk * 16 + ((lane / 8) % 2) * 8]);
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &tile[buf][i * 16 + lane % 16][kk * 16 + (lane / 16) * 8]);
#pragma unroll
                for (int ej = 0; ej < ET; ++ej) qmm_frag::mma(acc[i][ej], a, b[ej][0], b[ej][1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int ej = 0; ej < ET; ++ej) {
        const int e = e0 + (warp * ET + ej) * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + i * 16 + g + 8 * h;
                if (r >= M) continue;
                if (e < E) OUT[static_cast<long long>(r) * E + e] = acc[i][ej][2 * h];
                if (e + 1 < E) OUT[static_cast<long long>(r) * E + e + 1] = acc[i][ej][2 * h + 1];
            }
    }
}

// V16.4-L2b: Wide 20-SM SW128 3-stage BF16->FP32 MMA router logits (KC=64, 1 __syncthreads()/stage, 0-way SMEM).
// Preserves exact ascending-K mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 accumulation matching `logits` bit-for-bit.
template <int WM, int WN, int RT, int ET, int STAGES = 3, bool EFAST = true>
__device__ __forceinline__ void logits_sw128(const __nv_bfloat16* __restrict__ X, int x_ld,
                                             const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT, int M,
                                             int D, int E) {
    static_assert(STAGES >= 2, "logits_sw128 requires at least 2 pipeline stages");
    constexpr int KC = 64;
    constexpr int BM = WM * RT * 16;
    constexpr int BN = WN * ET * 8;
    constexpr int THREADS = WM * WN * 32;
    constexpr int ROWS_PER_IT = THREADS / 8;
    static_assert(BM % ROWS_PER_IT == 0 && BN % ROWS_PER_IT == 0, "tile dims must divide ROWS_PER_IT");
    static_assert(ROWS_PER_IT % 8 == 0, "ROWS_PER_IT must be multiple of 8 for constant SW128 XOR");
    constexpr int A_ITERS = BM / ROWS_PER_IT;
    constexpr int B_ITERS = BN / ROWS_PER_IT;
    constexpr int A_STG = BM * KC * 2;
    constexpr int B_STG = BN * KC * 2;
    constexpr int STAGE_B = A_STG + B_STG;

    const int m0 = (EFAST ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x)) * BM;
    const int e0 = (EFAST ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y)) * BN;
    if (m0 >= M || e0 >= E) return;

    extern __shared__ __align__(128) unsigned char smem_sw128[];
    const uint32_t sm_base = qmm_frag::smem(smem_sw128);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WN;
    const int warp_n = warp % WN;

    const int c8 = tid & 7;
    const int rb0 = tid >> 3;
    const uint32_t col_sw = static_cast<uint32_t>((c8 ^ (rb0 & 7)) << 4);
    const uint32_t a_off0 = static_cast<uint32_t>(rb0 * 128) + col_sw;
    const uint32_t b_off0 = static_cast<uint32_t>(A_STG + rb0 * 128) + col_sw;

    // Single base pointer + uniform stride per operand: 100% coalesced 128B loads, zero div/mod inside K-loop.
    const int x_r0 = m0 + rb0;
    const int w_r0 = e0 + rb0;
    const long long x_step = static_cast<long long>(ROWS_PER_IT) * x_ld;
    const long long w_step = static_cast<long long>(ROWS_PER_IT) * D;
    const __nv_bfloat16* const x_base0 = X + static_cast<long long>(x_r0) * x_ld + (c8 << 3);
    const __nv_bfloat16* const w_base0 = W + static_cast<long long>(w_r0) * D + (c8 << 3);
    const int stages = (D + KC - 1) / KC;
    if (stages <= 0) return;

    auto stage = [&](int st, int buf) {
        const int k0 = st * KC;
        const bool k_ok = (k0 + (c8 << 3)) < D;
        const uint32_t stg_base = sm_base + static_cast<uint32_t>(buf * STAGE_B);
        const __nv_bfloat16* xp = x_base0 + k0;
        const __nv_bfloat16* wp = w_base0 + k0;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const bool ok = k_ok && (x_r0 + it * ROWS_PER_IT < M);
            qmm_frag::cp16z(stg_base + a_off0 + static_cast<uint32_t>(it * ROWS_PER_IT * 128), ok ? xp : X, ok);
            xp += x_step;
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const bool ok = k_ok && (w_r0 + it * ROWS_PER_IT < E);
            qmm_frag::cp16z(stg_base + b_off0 + static_cast<uint32_t>(it * ROWS_PER_IT * 128), ok ? wp : W, ok);
            wp += w_step;
        }
    };

    float acc[RT][ET][4] = {};

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < stages) stage(st, st);
        qmm_frag::commit();
    }

    const int a_row = lane & 15;
    const int a_row_sw = a_row & 7;
    const int a_half = lane >> 4;
    const uint32_t warp_a_row_off = static_cast<uint32_t>((warp_m * RT * 16 + a_row) * 128);

    const int b_lane7 = lane & 7;
    const int b_half = (lane >> 3) & 1;
    const uint32_t warp_b_row_off = static_cast<uint32_t>(A_STG + (warp_n * ET * 8 + b_lane7) * 128);
    const bool warp_has_e = (e0 + warp_n * ET * 8) < E;

    int buf_rd = 0;
    int buf_wr = STAGES - 1;
    for (int st = 0; st < stages; ++st) {
        if constexpr (STAGES >= 3) {
            qmm_frag::wait<STAGES - 2>();
            __syncthreads();
            if (st + STAGES - 1 < stages) stage(st + STAGES - 1, buf_wr);
            qmm_frag::commit();
        } else {
            if (st + 1 < stages) stage(st + 1, buf_wr);
            qmm_frag::commit();
            qmm_frag::wait<1>();
            __syncthreads();
        }

        if (warp_has_e) {
            const uint32_t stg_base = sm_base + static_cast<uint32_t>(buf_rd * STAGE_B);
            const uint32_t a_base = stg_base + warp_a_row_off;
            const uint32_t b_base = stg_base + warp_b_row_off;
            const int rem_k = D - st * KC;
            if (rem_k >= KC) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a[RT][4];
                    uint32_t b[ET][2];
                    const uint32_t a_col = static_cast<uint32_t>(((kk * 2 + a_half) ^ a_row_sw) << 4);
                    const uint32_t b_col = static_cast<uint32_t>(((kk * 2 + b_half) ^ b_lane7) << 4);
#pragma unroll
                    for (int i = 0; i < RT; ++i)
                        qmm_frag::ldmatrix4(a[i], a_base + static_cast<uint32_t>(i * 16 * 128) + a_col);
#pragma unroll
                    for (int ej = 0; ej < ET; ++ej)
                        qmm_frag::ldmatrix2(b[ej], b_base + static_cast<uint32_t>(ej * 8 * 128) + b_col);
#pragma unroll
                    for (int ej = 0; ej < ET; ++ej)
#pragma unroll
                        for (int i = 0; i < RT; ++i)
                            qmm_frag::mma(acc[i][ej], a[i], b[ej][0], b[ej][1]);
                }
            } else {
                const int steps = rem_k >> 4;
                for (int kk = 0; kk < steps; ++kk) {
                    uint32_t a[RT][4];
                    uint32_t b[ET][2];
                    const uint32_t a_col = static_cast<uint32_t>(((kk * 2 + a_half) ^ a_row_sw) << 4);
                    const uint32_t b_col = static_cast<uint32_t>(((kk * 2 + b_half) ^ b_lane7) << 4);
#pragma unroll
                    for (int i = 0; i < RT; ++i)
                        qmm_frag::ldmatrix4(a[i], a_base + static_cast<uint32_t>(i * 16 * 128) + a_col);
#pragma unroll
                    for (int ej = 0; ej < ET; ++ej)
                        qmm_frag::ldmatrix2(b[ej], b_base + static_cast<uint32_t>(ej * 8 * 128) + b_col);
#pragma unroll
                    for (int ej = 0; ej < ET; ++ej)
#pragma unroll
                        for (int i = 0; i < RT; ++i)
                            qmm_frag::mma(acc[i][ej], a[i], b[ej][0], b[ej][1]);
                }
            }
        }

        if constexpr (STAGES == 2) __syncthreads();
        ++buf_rd;
        if (buf_rd == STAGES) buf_rd = 0;
        ++buf_wr;
        if (buf_wr == STAGES) buf_wr = 0;
    }
    qmm_frag::wait<0>();

    if (!warp_has_e) return;
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int ej = 0; ej < ET; ++ej) {
        const int e = e0 + (warp_n * ET + ej) * 8 + 2 * t;
        if (e >= E) continue;
        const bool e1_ok = (e + 1 < E);
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + (warp_m * RT + i) * 16 + g + 8 * h;
                if (r >= M) continue;
                float* const dst = OUT + static_cast<long long>(r) * E + e;
                dst[0] = acc[i][ej][2 * h];
                if (e1_ok) dst[1] = acc[i][ej][2 * h + 1];
            }
    }
}

}  // namespace tf_router_mma
