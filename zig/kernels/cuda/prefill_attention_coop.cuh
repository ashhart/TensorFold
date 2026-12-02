// TF_QWEN_PROMPT_SPLITK_ROWS: hpattn8(_whole)_kernel<256, 8, 2, 2>'s rows bit for bit for prompt chunks past 64 rows.

// P warps run one chain together, so a mid-size chunk fills the card; every output keeps the body's own operations.

// A block holds CH chains of one key head and one 64-row block; grid (64-row blocks x 24 / CH, key heads).
#pragma once
#include "prefill_attention.cuh"

namespace tf_prefill_attention_coop {

using namespace tf_prefill_attention;
using qmm_frag::ldmatrix2;

constexpr int D = 256, C = D / 8, K16 = D / 16, NB = 2 * K16, CS = C;  // NB == C: 32 output tiles of 8 dims
constexpr int G6 = 6;                                                   // query heads a key head (Qwen3.8-27B)
constexpr int CHAINS = 4 * G6;                                          // chains a (64-row block, key head)

template <int P, int CH>
struct Shape {
    static_assert(P == 1 || P == 2 || P == 4, "P warps a chain: 1, 2 or 4");
    static_assert(CHAINS % CH == 0, "a block's chains divide a 64-row block's");
    static constexpr int WARPS = P * CH, THREADS = 32 * WARPS, NS = 2;
    static constexpr int NPI = 4 / P;  // n-tiles of a 32-key item a warp scores
    static constexpr int DT = NB / P;  // output tiles a warp owns
    static constexpr int SLOTS = NS * HALF * CS, QS = CH * 16 * CS;   // uint4
    static constexpr int XP = CH * 8 * 2 * 32;                         // uint32: pa words [chain][n-tile][word][lane]
    static constexpr int XW = CH * 8 * 16, XT = CH * P * 16;           // float: w[n] [chain][n-tile][row], tm [chain][part][row]
    static constexpr int SMEM = (SLOTS + QS) * 16 + (XP + XW + XT) * 4;
    static constexpr int PERB = CHAINS / CH;  // blocks a (64-row block, key head)
};

template <int P, int CH, bool HPAGED>
__global__ void __launch_bounds__(32 * P * CH, 1)
coop_kernel(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
            const float* __restrict__ ks, const float* __restrict__ vs, __nv_bfloat16* __restrict__ out, int p0, int W,
            int H, int HK, int G, float scale, int CAP, const int* __restrict__ PT, long long PS, int PTOK) {
    using S = Shape<P, CH>;
    constexpr int THREADS = S::THREADS, NS = S::NS, NPI = S::NPI, DT = S::DT;
    extern __shared__ uint4 smem[];
    uint4* slots = smem;
    uint4* qs = smem + S::SLOTS;
    uint32_t* xp = reinterpret_cast<uint32_t*>(qs + S::QS);
    float* xw = reinterpret_cast<float*>(xp + S::XP);
    float* xt = xw + S::XW;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int chain = warp / P, part = warp % P;
    const int blk = blockIdx.x / S::PERB, c0i = (blockIdx.x % S::PERB) * CH, ci = c0i + chain;
    const int hk = blockIdx.y, head = hk * G6 + ci % G6;
    const int b0 = blk * 64, wrow = b0 + 16 * (ci / G6);
    if (b0 + 16 * (c0i / G6) >= W) return;  // every chain of this block lies past the chunk
    const int last = min(b0 + 64, W) - 1;   // the tile kernel's block: its last row's tiles
    const int tiles = (p0 + last) / BN + 1, items = 4 * tiles, limit = p0 + W;
    (void)H;
    (void)G;
    auto row_of = [&](int row) -> int64_t {
        if constexpr (HPAGED) return PT ? (int64_t)hk * PTOK + row % PTOK : (int64_t)hk * CAP + row;
        else return (int64_t)hk * CAP + row;
    };
    auto page_of = [&](int row) -> int64_t {
        if constexpr (HPAGED) return PT ? (int64_t)PT[row / PTOK] * PS : 0;
        else return 0;
    };
    // the body's F8 fetch / put: an item's e4m3 words and scales loaded a step ahead, widened into its slot
    constexpr int PER = (HALF * C + THREADS - 1) / THREADS;
    uint2 pre[PER];
    float pre_s[PER];
    auto fetch = [&](int item) {
        const uint8_t* src = item % 4 < 2 ? kc : vc;
        const float* sc = item % 4 < 2 ? ks : vs;
        const int key0 = (item / 4) * BN + (item % 2) * HALF;
        int lo = 0;
        int64_t first = 0;
        if constexpr (HPAGED) {
            lo = PT ? min(key0, limit - 1) / PTOK * PTOK : 0;
            first = PT ? (int64_t)PT[lo / PTOK] * PS : 0;
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int i = threadIdx.x + j * THREADS, key = key0 + i / C;
            pre[j] = make_uint2(0u, 0u);
            pre_s[j] = 0.0f;
            if (i < HALF * C && key < limit) {
                if constexpr (HPAGED) {
                    const bool near = PT && key >= lo && key - lo < PTOK;
                    const int64_t r = near ? (int64_t)hk * PTOK + (key - lo) : row_of(key), pg = near ? first : page_of(key);
                    pre[j] = __ldg(reinterpret_cast<const uint2*>(src + pg + r * D + (i % C) * 8));
                    pre_s[j] = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(sc) + pg) + r);
                } else {
                    const int64_t r = row_of(key);
                    pre[j] = __ldg(reinterpret_cast<const uint2*>(src + r * D + (i % C) * 8));
                    pre_s[j] = __ldg(sc + r);
                }
            }
        }
    };
    auto put = [&](int item) {
        uint4* dst = slots + (item % NS) * HALF * CS;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (i >= HALF * C) continue;
            uint4 w;
            const __nv_fp8x2_storage_t* e = reinterpret_cast<const __nv_fp8x2_storage_t*>(&pre[j]);
            uint32_t* o = reinterpret_cast<uint32_t*>(&w);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 x = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(e[k], __NV_E4M3)));
                o[k] = pack(__fmul_rn(x.x, pre_s[j]), __fmul_rn(x.y, pre_s[j]));
            }
            dst[sw<8 * CS>(i / C, i % C)] = w;
        }
    };
    // the body's staged queries (QREG false at D = 256): chain c's 16 rows of its head
    for (int i = threadIdx.x; i < CH * 16 * C; i += THREADS) {
        const int c = c0i + i / (16 * C), row = b0 + 16 * (c / G6) + (i / C) % 16, hd = hk * G6 + c % G6;
        cp16z(qs + sw<8 * CS>(i / C, i % C), q + ((int64_t)min(row, W - 1) * H + hd) * D + (i % C) * 8, row < W);
    }
    commit();
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        if (i < items) {
            fetch(i);
            put(i);
        }
        commit();
    }
    if (NS < items) fetch(NS);
    float o[DT][4];
#pragma unroll
    for (int i = 0; i < DT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[2 * NPI][4];
    uint32_t pa[4][4];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + wrow + g, pos1 = pos0 + 8;
    auto take = [&](int it) -> const uint4* {
        cp_wait<NS - 1>();
        __syncthreads();
        return slots + (it % NS) * HALF * CS;
    };
    auto done = [&](int it) {
        __syncthreads();
        if (it + NS < items) {
            put(it + NS);
            if (it + NS + 1 < items) fetch(it + NS + 1);
        }
        commit();
    };
    auto chain_sync = [&] {  // the chain's P warps (named barrier 1 + chain; 0 is __syncthreads')
        if constexpr (P > 1) asm volatile("bar.sync %0, %1;\n" ::"r"(1 + chain), "r"(32 * P) : "memory");
        else __syncwarp();
    };
    // the warp's n-tiles of an item: n = part * NPI + u, u < NPI (of the item's four)
    auto scores = [&](float (*s)[4], const uint4* sl) {
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t a[4];
            ldmatrix4(a, qs + sw<8 * CS>(chain * 16 + lane % 16, 2 * k + lane / 16));
            if constexpr (NPI == 1) {
                uint32_t b[2];
                ldmatrix2(b, sl + sw<8 * CS>(8 * part + lane % 8, 2 * k + (lane / 8) % 2));
                if (k == 0) mma0(s[0], a, b[0], b[1]);
                else mma(s[0], a, b[0], b[1]);
            } else {
#pragma unroll
                for (int u = 0; u < NPI; u += 2) {
                    uint32_t b[4];
                    ldmatrix4(b, sl + sw<8 * CS>(8 * (part * NPI + u + mt / 2) + lane % 8, 2 * k + mt % 2));
                    if (k == 0) {
                        mma0(s[u], a, b[0], b[1]);
                        mma0(s[u + 1], a, b[2], b[3]);
                    } else {
                        mma(s[u], a, b[0], b[1]);
                        mma(s[u + 1], a, b[2], b[3]);
                    }
                }
            }
        }
    };
    auto values = [&](const uint32_t (&pa0)[4], const uint32_t (&pa1)[4], const uint4* sl) {
#if defined(TF_COOP_PLANT) && TF_COOP_PLANT == 2  // negative control: keys 16-31 before keys 0-15
#pragma unroll
        for (int i = 0; i < DT; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<8 * CS>(16 + 8 * (mt % 2) + lane % 8, (part * DT + i + mt / 2) ^ PATTN_VLANE));
            mma(o[i], pa1, b[0], b[1]);
            mma(o[i + 1], pa1, b[2], b[3]);
        }
#endif
#pragma unroll
        for (int i = 0; i < DT; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<8 * CS>(8 * (mt % 2) + lane % 8, (part * DT + i + mt / 2) ^ PATTN_VLANE));
            mma(o[i], pa0, b[0], b[1]);
            mma(o[i + 1], pa0, b[2], b[3]);
        }
#if !defined(TF_COOP_PLANT) || TF_COOP_PLANT != 2
#pragma unroll
        for (int i = 0; i < DT; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<8 * CS>(16 + 8 * (mt % 2) + lane % 8, (part * DT + i + mt / 2) ^ PATTN_VLANE));
            mma(o[i], pa1, b[0], b[1]);
            mma(o[i + 1], pa1, b[2], b[3]);
        }
#endif
    };
    uint32_t* xpc = xp + chain * 8 * 2 * 32;
    float* xwc = xw + chain * 8 * 16;
    float* xtc = xt + chain * P * 16;
#if defined(TF_COOP_PLANT) && TF_COOP_PLANT == 3  // negative control: a group folds only its own rows' tiles
    const int own_tiles = (p0 + min(wrow + 15, W - 1)) / BN + 1;
#endif
    for (int t = 0; t < tiles; ++t) {
        const int it = 4 * t;
        scores(&sc[0], take(it));
        done(it);
        scores(&sc[NPI], take(it + 1));
        done(it + 1);
        const int kb = t * BN + 2 * qd;
        auto ntile = [&](int u) { return u < NPI ? part * NPI + u : 4 + part * NPI + (u - NPI); };
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2 * NPI; ++u) {
            const int c = kb + 8 * ntile(u);
            sc[u][0] = c <= pos0 ? __fmul_rn(sc[u][0], scale) : -INFINITY;
            sc[u][1] = c + 1 <= pos0 ? __fmul_rn(sc[u][1], scale) : -INFINITY;
            sc[u][2] = c <= pos1 ? __fmul_rn(sc[u][2], scale) : -INFINITY;
            sc[u][3] = c + 1 <= pos1 ? __fmul_rn(sc[u][3], scale) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[u][0], sc[u][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[u][2], sc[u][3]));
        }
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        if constexpr (P > 1) {
            if (qd == 0) {
                xtc[part * 16 + g] = tm0;
                xtc[part * 16 + g + 8] = tm1;
            }
        }
        const uint4* v0 = take(it + 2);  // its barrier also publishes the partial maxima
        if constexpr (P > 1) {
            tm0 = -INFINITY;
            tm1 = -INFINITY;
#pragma unroll
            for (int pp = 0; pp < P; ++pp) {
                tm0 = fmaxf(tm0, xtc[pp * 16 + g]);
                tm1 = fmaxf(tm1, xtc[pp * 16 + g + 8]);
            }
        }
        const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
        const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
#pragma unroll
        for (int u = 0; u < 2 * NPI; ++u) {
            const int n = ntile(u), c = kb + 8 * n;
            sc[u][0] = act0 && c <= pos0 ? texp(__fsub_rn(sc[u][0], n0)) : 0.0f;
            sc[u][1] = act0 && c + 1 <= pos0 ? texp(__fsub_rn(sc[u][1], n0)) : 0.0f;
            sc[u][2] = act1 && c <= pos1 ? texp(__fsub_rn(sc[u][2], n1)) : 0.0f;
            sc[u][3] = act1 && c + 1 <= pos1 ? texp(__fsub_rn(sc[u][3], n1)) : 0.0f;
            const float c0 = __fadd_rn(sc[u][0], sc[u][1]), c1 = __fadd_rn(sc[u][2], sc[u][3]);
            // rowsum's quad sums of n-tile n (equal in the quad's four lanes)
            const float x0 = __fadd_rn(c0, __shfl_xor_sync(0xffffffffu, c0, 2));
            const float w0 = __fadd_rn(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
            const float x1 = __fadd_rn(c1, __shfl_xor_sync(0xffffffffu, c1, 2));
            const float w1 = __fadd_rn(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
            if (qd == 0) {
                xwc[n * 16 + g] = w0;
                xwc[n * 16 + g + 8] = w1;
            }
            xpc[(n * 2 + 0) * 32 + lane] = pack(sc[u][0], sc[u][1]);
            xpc[(n * 2 + 1) * 32 + lane] = pack(sc[u][2], sc[u][3]);
        }
        chain_sync();
        float wa[8], wb[8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            wa[n] = xwc[n * 16 + g];
            wb[n] = xwc[n * 16 + g + 8];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int w = 0; w < 4; ++w) pa[j][w] = xpc[((2 * j + w / 2) * 2 + w % 2) * 32 + lane];
#if defined(TF_COOP_PLANT) && TF_COOP_PLANT == 1  // the negative controls' only use: rowsum's tree reassociated
        const float s0 = __fadd_rn(__fadd_rn(__fadd_rn(wa[0], wa[1]), __fadd_rn(wa[2], wa[3])),
                                   __fadd_rn(__fadd_rn(wa[4], wa[5]), __fadd_rn(wa[6], wa[7])));
#else
        const float s0 = __fadd_rn(__fadd_rn(__fadd_rn(wa[0], wa[4]), __fadd_rn(wa[2], wa[6])),
                                   __fadd_rn(__fadd_rn(wa[1], wa[5]), __fadd_rn(wa[3], wa[7])));
#endif
        const float s1 = __fadd_rn(__fadd_rn(__fadd_rn(wb[0], wb[4]), __fadd_rn(wb[2], wb[6])),
                                   __fadd_rn(__fadd_rn(wb[1], wb[5]), __fadd_rn(wb[3], wb[7])));
#if defined(TF_COOP_PLANT) && TF_COOP_PLANT == 3
        if (t >= own_tiles) {
            done(it + 2);
            take(it + 3);
            done(it + 3);
            continue;
        }
#endif
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < DT; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        values(pa[0], pa[1], v0);
        done(it + 2);
        values(pa[2], pa[3], take(it + 3));
        done(it + 3);
    }
    cp_wait<0>();
    const int r0 = wrow + g, r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < DT; ++i) {
        const int d = 8 * (part * DT + i) + 2 * qd;
        if (r0 < W)
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + head) * D + d) = pack(tdiv(o[i][0], l0), tdiv(o[i][1], l0));
        if (r1 < W)
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + head) * D + d) = pack(tdiv(o[i][2], l1), tdiv(o[i][3], l1));
    }
}

}  // namespace tf_prefill_attention_coop
