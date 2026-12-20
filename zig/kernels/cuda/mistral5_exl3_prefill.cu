// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) non-gated 2-matrix latent-1536 EXL3 prefill...

#include "mistral5_exl3_common.cuh"

namespace tf_ml5_exl3_pf {

using namespace tf_ml5_exl3;
using tf_common::cp16z;
using tf_common::cp_commit;
using tf_common::cp_wait;
using qmm_frag::ldmatrix2;
using qmm_frag::ldmatrix4;

constexpr int NB = 8;  // 8 x 16 = 128 output columns per CTA item (1 Hadamard block)

template <int CPR>
__device__ __forceinline__ int swz(int r, int c) {
    static_assert(CPR == 8 || CPR == 4, "rows of 64 or 32 halves");
    return CPR == 8 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
}

// Decode a 16x16 trellis tile from shared memory into MMA A-fragment of W^T.
template <int CB, int K2>
__device__ __forceinline__ void decode_a(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
        for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
    }
    a[0] = cb_pair<CB>(st[0], st[1]);
    a[1] = cb_pair<CB>(st[4], st[5]);
    a[2] = cb_pair<CB>(st[2], st[3]);
    a[3] = cb_pair<CB>(st[6], st[7]);
}

template <int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct Cfg {
    static constexpr int BM = NG * 8;
    static constexpr int W = NB / MTL;         // MATS = 1: all warps cover the 8 column tiles
    static constexpr int THREADS = W * 32;
    static constexpr int CPR = KS * 2;         // 16-byte chunks per activation row
    static constexpr int LDA = KS * 16;        // half elements per activation row in smem
    static constexpr int TW = 4 * K2;          // uint32 words per 16x16 trellis tile
    static constexpr int LDE = 132;            // bank-conflict-free epilogue row stride
    static constexpr int ER = NGR * 8;
    static constexpr int ROUNDS = NG / NGR;
    static constexpr size_t A_BYTES = (size_t)BM * LDA * sizeof(half);
    static constexpr size_t W_BYTES = (size_t)KS * NB * TW * sizeof(uint32_t);
    static constexpr size_t STAGE = A_BYTES + W_BYTES;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t EPI = (size_t)ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
    static constexpr int MINB = (2 * (SMEM + 1536) <= 102400 && THREADS <= 256 && MTL * NG <= 16) ? 2 : 1;
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0 && NB % MTL == 0, "tiling");
    static_assert(A_BYTES % 16 == 0 && (TW * 4) % 16 == 0, "16-byte stages");
};

template <int N8, int CB, int K2, int MTL, int NG, int KS, int NSA, int NGR, typename LoadFn>
__device__ __forceinline__ void kloop(float (&acc)[MTL][NG][4], const unsigned char* smem, int S, int slice, int lr,
                                      int lc, const LaneMap<K2>& map, LoadFn&& load_stage) {
    using C = Cfg<K2, MTL, NG, KS, NSA, NGR>;
    constexpr int LDA = C::LDA, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2;
#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const half* A = reinterpret_cast<const half*>(st);
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + slice * MTL * TW;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) decode_a<CB, K2>(Wd + (kk * NB + l) * TW, map, af[l]);
            const int chunk = swz<CPR>(lr, kk * 2 + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA + chunk * 8);
                const uint32_t b01[2] = {b[0], b[1]}, b23[2] = {b[2], b[3]};
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    mma16816(acc[l][2 * np], af[l], b01);
                    mma16816(acc[l][2 * np + 1], af[l], b23);
                }
            }
            if constexpr ((N8 & 1) != 0) {
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA + chunk * 8);
#pragma unroll
                for (int l = 0; l < MTL; ++l) mma16816(acc[l][2 * PAIRS], af[l], b);
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }
}

// One (pass, 128-column block) item for non-gated w1 (IS_W1=true) or w2 (IS_W1=false).
template <bool IS_W1, int CB, int K2, int MTL, int NG, int KS, int NSA, int NGR>
__device__ __forceinline__ void gm2_item(const PrefillArgs& a, unsigned char* smem, const int* rows_sh, int e, int cnt,
                                         int nb) {
    using C = Cfg<K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR, TW = C::TW,
                  W = C::W;
    constexpr int ACH = BM * CPR, WCH = KS * NB * K2;
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.k, N = a.n, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint32_t* te = reinterpret_cast<const uint32_t*>(a.tp[e]);
    const int cnt16 = (cnt + 15) & ~15;

    int a_row[APT], w_src[WPT];
#pragma unroll
    for (int j = 0; j < APT; ++j) {
        const int i = threadIdx.x + j * THREADS, r = i / CPR;
        int v = -1;
        if (i < ACH && r < cnt16) v = rows_sh[r] < 0 ? -2 : rows_sh[r];
        a_row[j] = v;
    }
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int i = threadIdx.x + j * THREADS, q = i % K2, n = (i / K2) % NB, kk = i / (K2 * NB);
        w_src[j] = (kk * NTILES + nb * NB + n) * TW + q * 4;
    }

    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        half* ra = reinterpret_cast<half*>(st);
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        const int k0 = s * KS * 16;
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS, row = a_row[j];
            if (row != -1) {
                const int r = i / CPR, c = i % CPR;
                cp16z(ra + (size_t)r * LDA + swz<CPR>(r, c) * 8,
                      a.x + (row < 0 ? 0 : (size_t)row * K + c * 8 + k0), row >= 0);
            }
        }
        const size_t ws = (size_t)s * KS * NTILES * TW;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (WCH % THREADS == 0 || i < WCH) {
                const int q = i % K2, n = (i / K2) % NB, kk = i / (K2 * NB);
                cp16z(rw + (kk * NB + n) * TW + q * 4, te + ws + w_src[j], true);
            }
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.0f;

    const int n8 = (cnt + 7) >> 3;
#define ML5_PF_K(G) kloop<G, CB, K2, MTL, NG, KS, NSA, NGR>(acc, smem, S, warp, lr, lc, map, load_stage)
    switch (n8 <= 8 ? n8 : (n8 + 1) & ~1) {
        case 1: ML5_PF_K(1); break;
        case 2: ML5_PF_K(2); break;
        case 3: ML5_PF_K(3); break;
        case 4: ML5_PF_K(4); break;
        case 5: if constexpr (NG >= 6) ML5_PF_K(5); break;
        case 6: if constexpr (NG >= 6) ML5_PF_K(6); break;
        case 7: if constexpr (NG >= 8) ML5_PF_K(7); break;
        case 8: if constexpr (NG >= 8) ML5_PF_K(8); break;
        default: if constexpr (NG >= 8) ML5_PF_K(8); break;
    }
#undef ML5_PF_K

#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + (size_t)(8 * n + 2 * t) * LDE + warp * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t ecol = (size_t)e * N + nb * 128 + c0;
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            fwht128(v, lane);
            if constexpr (IS_W1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float xval = v[j] * HAD_SCALE * __half2float(a.svh[ecol + j]);
                    const float act = clamped_relu2(xval, a.clamp_scale, a.inv_clamp_scale, a.act_mode);
                    v[j] = act * __half2float(a.suh_next[ecol + j]);
                }
                fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd_out + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
            } else {
                float4 o;
                o.x = v[0] * HAD_SCALE * __half2float(a.svh[ecol + 0]);
                o.y = v[1] * HAD_SCALE * __half2float(a.svh[ecol + 1]);
                o.z = v[2] * HAD_SCALE * __half2float(a.svh[ecol + 2]);
                o.w = v[3] * HAD_SCALE * __half2float(a.svh[ecol + 3]);
                *reinterpret_cast<float4*>(a.y_out + (size_t)row * N + nb * 128 + c0) = o;
            }
        }
    }
}

// Fast-zero epilogue for pruned/dropped experts (k2 == 0 or tp == 0).
template <bool IS_W1, int THREADS>
__device__ __forceinline__ void zero_item(const PrefillArgs& a, const int* rows_sh, int cnt, int nb) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, W = THREADS / 32;
    const int c0 = 4 * lane;
    for (int r = warp; r < cnt; r += W) {
        const int row = rows_sh[r];
        if constexpr (IS_W1) {
            half2* o = reinterpret_cast<half2*>(a.xd_out + (size_t)row * a.n + nb * 128 + c0);
            o[0] = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
            o[1] = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
        } else {
            *reinterpret_cast<float4*>(a.y_out + (size_t)row * a.n + nb * 128 + c0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// Ultra-low-bit half-bit width set: 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 bpw (K2 = 2..8).
#define ML5_PF_WIDTHS_8(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8)
constexpr int ML5_PF_NW8 = 7;

template <int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct RingDepth {
    static constexpr bool fits2(int n) {
        return 2 * (Cfg<K2, MTL, NG, KS, 2, NGR>::STAGE * (size_t)n + 1536) <= 102400;
    }
    static constexpr int cut(int n) { return n <= 2 || fits2(n) ? n : cut(n - 1); }
    static constexpr int value = Cfg<4, MTL, NG, KS, NSA, NGR>::MINB == 2 ? cut(NSA) : NSA;
};

template <int MTL, int NG, int KS, int NSA, int NGR>
struct SmemMax8 {
#define ML5_SM8(K) Cfg<K, MTL, NG, KS, RingDepth<K, MTL, NG, KS, NSA, NGR>::value, NGR>::SMEM,
    static constexpr size_t list[ML5_PF_NW8] = {ML5_PF_WIDTHS_8(ML5_SM8)};
#undef ML5_SM8
    static constexpr size_t max_from(int i) {
        return i == ML5_PF_NW8 ? 0 : (list[i] > max_from(i + 1) ? list[i] : max_from(i + 1));
    }
    static constexpr size_t SMEM = max_from(0);
    static constexpr int THREADS = Cfg<4, MTL, NG, KS, NSA, NGR>::THREADS;
    static constexpr int MINB = (2 * (SMEM + 1536) <= 102400 && THREADS <= 256 && MTL * NG <= 16) ? 2 : 1;
};

// Default non-gated prefill geometry: MTL=2 (4 warps = 128 threads), NG=8 (BM=64), KS=4 (64 K/stage), NSA=3, NGR=4....
template <bool IS_W1, int CB, int MTL, int NG, int KS, int NSA, int NGR>
__device__ __forceinline__ void gm2_driver_k2_8(const PrefillArgs& a) {
    using S = SmemMax8<MTL, NG, KS, NSA, NGR>;
    constexpr int BM = NG * 8, THREADS = S::THREADS;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[BM];
    __shared__ int item_sh;
    const int NBLK = a.n >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) item_sh = a.ticket ? atomicAdd(a.ticket, 1) : next;
        next += gridDim.x;
        __syncthreads();
        const int item = item_sh;
        if (item >= total) break;
        const int tt = item / NBLK, nb = item % NBLK;
        const int e = a.pe[tt], off = a.poff[tt], cnt = a.pcnt[tt];
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[i] = i < cnt ? a.order[off + i] : -1;
        __syncthreads();
        const int k2 = a.k2e[e];
        if (k2 == 0 || a.tp[e] == 0) {
            zero_item<IS_W1, THREADS>(a, rows_sh, cnt, nb);
            continue;
        }
        switch (k2) {
#define ML5_PF_CASE(K)                                                                                  \
    case K:                                                                                             \
        gm2_item<IS_W1, CB, K, MTL, NG, KS, RingDepth<K, MTL, NG, KS, NSA, NGR>::value, NGR>(          \
            a, smem, rows_sh, e, cnt, nb);                                                              \
        break;
            ML5_PF_WIDTHS_8(ML5_PF_CASE)
#undef ML5_PF_CASE
            default:
                __trap();
        }
    }
}

}  // namespace tf_ml5_exl3_pf

extern "C" {

// Single-CTA stable pass planner supporting E up to 512 inclusive (Flash-422B: E = 512, sentinel = 512). Static smem...
__global__ void __launch_bounds__(512) tf_ml5_exl3_plan(const tf_ml5_exl3::PlanArgs a) {
    constexpr int NT = 512, NW = NT / 32, EMAX = tf_ml5_exl3::EMAX;
    __shared__ int cnt[EMAX + 1];
    __shared__ int pend[EMAX];
    __shared__ int wc[NW][EMAX + 1];
    __shared__ int scan_tmp[NT];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int E = a.experts, V = E + 1, P = a.p, bm = a.bm;

    for (int v = tid; v < V; v += NT) cnt[v] = 0;
    __syncthreads();
    for (int i = tid; i < P; i += NT) {
        const int raw = a.pick[i];
        const int v = (raw >= 0 && raw < E) ? raw : E;
        atomicAdd(&cnt[v], 1);
    }
    __syncthreads();

    auto block_scan = [&](int x) {
        scan_tmp[tid] = x;
        __syncthreads();
        for (int o = 1; o < NT; o <<= 1) {
            const int y = tid >= o ? scan_tmp[tid - o] : 0;
            __syncthreads();
            scan_tmp[tid] += y;
            __syncthreads();
        }
        const int r = scan_tmp[tid];
        __syncthreads();
        return r;
    };

    const int c0 = 2 * tid < V ? cnt[2 * tid] : 0;
    const int c1 = 2 * tid + 1 < V ? cnt[2 * tid + 1] : 0;
    const int b_end = block_scan(c0 + c1);
    const int n0 = 2 * tid < E ? (c0 + bm - 1) / bm : 0;
    const int n1 = 2 * tid + 1 < E ? (c1 + bm - 1) / bm : 0;
    const int p_end = block_scan(n0 + n1);
    __syncthreads();
    if (2 * tid < V) cnt[2 * tid] = b_end - c0 - c1;
    if (2 * tid + 1 < V) cnt[2 * tid + 1] = b_end - c1;
    if (2 * tid < E) pend[2 * tid] = p_end - n1;
    if (2 * tid + 1 < E) pend[2 * tid + 1] = p_end;
    __syncthreads();

    const int tmax = P / bm + E + 1;
    const int npe_last = E > 0 ? pend[E - 1] : 0;
    for (int t = tid; t < tmax; t += NT) {
        int lo = 0, hi = E;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (pend[mid] <= t) lo = mid + 1;
            else hi = mid;
        }
        const int e = lo < E - 1 ? lo : E - 1;
        const int ce = (e + 1 < V ? cnt[e + 1] : P) - cnt[e];
        const int npe_e = (ce + bm - 1) / bm;
        const long long j = (long long)t - (pend[e] - npe_e);
        long long o = (long long)cnt[e] + j * bm;
        const long long cap = P - 1 > 0 ? P - 1 : 0;
        if (o > cap) o = cap;
        long long c = (long long)ce - j * bm;
        c = c < 0 ? 0 : (c > bm ? bm : c);
        a.pe[t] = e;
        a.poff[t] = (int)o;
        a.pcnt[t] = (int)c;
    }
    if (tid == 0) a.npass[0] = npe_last;
    __syncthreads();

    for (int base = 0; base < P; base += NT) {
        for (int i = tid; i < NW * V; i += NT) (&wc[0][0])[(i / V) * (EMAX + 1) + i % V] = 0;
        __syncthreads();
        const int i = base + tid;
        const bool live = i < P;
        const int raw = live ? a.pick[i] : -1;
        const int v = live ? ((raw >= 0 && raw < E) ? raw : E) : -1;
        const unsigned same = __match_any_sync(0xffffffffu, v);
        const int before = __popc(same & ((1u << lane) - 1u));
        if (live && before == 0) wc[warp][v] = __popc(same);
        __syncthreads();
        if (live) {
            int slot = cnt[v] + before;
            for (int w = 0; w < warp; ++w) slot += wc[w][v];
            a.order[slot] = i;
        }
        __syncthreads();
        for (int u = tid; u < V; u += NT) {
            int s = 0;
            for (int w = 0; w < NW; ++w) s += wc[w][u];
            cnt[u] += s;
        }
        __syncthreads();
    }
}

// Non-gated w1 prefill GEMM (mul1, K2 in {0, 2..8}, BM = 64, 4 warps = 128 threads, MINB = 2).
__global__ void __launch_bounds__(
    tf_ml5_exl3_pf::SmemMax8<2, 8, 4, 3, 4>::THREADS,
    tf_ml5_exl3_pf::SmemMax8<2, 8, 4, 3, 4>::MINB)
tf_ml5_exl3_prefill_w1_mul1_k2_8(const tf_ml5_exl3::PrefillArgs a) {
    tf_ml5_exl3_pf::gm2_driver_k2_8<true, 2, 2, 8, 4, 3, 4>(a);
}

// Non-gated w2 prefill GEMM (mul1, K2 in {0, 2..8}, BM = 64, 4 warps = 128 threads, MINB = 2).
__global__ void __launch_bounds__(
    tf_ml5_exl3_pf::SmemMax8<2, 8, 4, 3, 4>::THREADS,
    tf_ml5_exl3_pf::SmemMax8<2, 8, 4, 3, 4>::MINB)
tf_ml5_exl3_prefill_w2_mul1_k2_8(const tf_ml5_exl3::PrefillArgs a) {
    tf_ml5_exl3_pf::gm2_driver_k2_8<false, 2, 2, 8, 4, 3, 4>(a);
}

}  // extern "C"
