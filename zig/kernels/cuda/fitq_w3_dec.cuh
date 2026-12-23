// Direct-from-sW FITQ warp decoder: zero sA SMEM, 0-bank-conflict LDS.128, compile-time shifts, 0 spills.
#pragma once
#include <type_traits>
#include "fitq_codes.cuh"

namespace tf_fitq {

// Per-warp compressed-weight slice for j=2*wr, 2*wr+1 loaded via 0-bank-conflict LDS.128 from staged sW.
template <class Dec> struct W3Slice;

// Split-trellis FQ10 (t3p5, t4, t5, t6, fq2, fq2p5, fq3, fq6)
template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct W3Slice<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    using Dec = FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>;
    static constexpr int NC = (KS_C == 6) ? 4 : (KS_C == 8) ? 5 : 6;
    static constexpr int NF = (F_BITS == 0) ? 1 : (F_BITS == 1) ? 2 : (F_BITS == 2) ? 4 : (F_BITS == 3) ? 6 : 8;
    uint32_t wc[NC];
    uint32_t wf[NF];

    FQ_DEV void load(const uint4* __restrict__ sw4, int wr, int lane) {
        if constexpr (KS_C == 6) {
            // W_C = 12 words (chunks 0, 1, 2); stride 3 words per wr.
            if (wr == 0) {
                const uint4 p = sw4[2 * 32 + lane], c = sw4[0 * 32 + lane];
                wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z;
            } else if (wr == 1) {
                const uint4 p = sw4[0 * 32 + lane], c = sw4[1 * 32 + lane];
                wc[0] = p.z; wc[1] = p.w; wc[2] = c.x; wc[3] = c.y;
            } else if (wr == 2) {
                const uint4 p = sw4[1 * 32 + lane], c = sw4[2 * 32 + lane];
                wc[0] = p.y; wc[1] = p.z; wc[2] = p.w; wc[3] = c.x;
            } else {
                const uint4 c = sw4[2 * 32 + lane];
                wc[0] = c.x; wc[1] = c.y; wc[2] = c.z; wc[3] = c.w;
            }
        } else if constexpr (KS_C == 8) {
            // KS_C == 8: W_C = 16 words (chunks 0..3); stride 4 words per wr.
            const uint4 p = sw4[((wr + 3) & 3) * 32 + lane];
            const uint4 c = sw4[wr * 32 + lane];
            wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        } else {
            // KS_C == 10: W_C = 20 words (chunks 0..4); stride 5 words per wr.
            if (wr == 0) {
                const uint4 p = sw4[4 * 32 + lane], c0 = sw4[0 * 32 + lane], c1 = sw4[1 * 32 + lane];
                wc[0] = p.w; wc[1] = c0.x; wc[2] = c0.y; wc[3] = c0.z; wc[4] = c0.w; wc[5] = c1.x;
            } else if (wr == 1) {
                const uint4 c0 = sw4[1 * 32 + lane], c1 = sw4[2 * 32 + lane];
                wc[0] = c0.x; wc[1] = c0.y; wc[2] = c0.z; wc[3] = c0.w; wc[4] = c1.x; wc[5] = c1.y;
            } else if (wr == 2) {
                const uint4 c0 = sw4[2 * 32 + lane], c1 = sw4[3 * 32 + lane];
                wc[0] = c0.y; wc[1] = c0.z; wc[2] = c0.w; wc[3] = c1.x; wc[4] = c1.y; wc[5] = c1.z;
            } else {
                const uint4 c0 = sw4[3 * 32 + lane], c1 = sw4[4 * 32 + lane];
                wc[0] = c0.z; wc[1] = c0.w; wc[2] = c1.x; wc[3] = c1.y; wc[4] = c1.z; wc[5] = c1.w;
            }
        }
        constexpr int C_CH = Dec::W_C / 4;
        if constexpr (F_BITS == 0) {
        } else if constexpr (F_BITS == 1) {
            const uint4 f0 = sw4[(C_CH + (wr >> 1)) * 32 + lane];
            if ((wr & 1) == 0) { wf[0] = f0.x; wf[1] = f0.y; }
            else               { wf[0] = f0.z; wf[1] = f0.w; }
        } else if constexpr (F_BITS == 2) {
            const uint4 f0 = sw4[(C_CH + wr) * 32 + lane];
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
        } else if constexpr (F_BITS == 3) {
            const int bch = C_CH + ((3 * wr) >> 1);
            const uint4 f0 = sw4[bch * 32 + lane], f1 = sw4[(bch + 1) * 32 + lane];
            if ((wr & 1) == 0) {
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w; wf[4] = f1.x; wf[5] = f1.y;
            } else {
                wf[0] = f0.z; wf[1] = f0.w; wf[2] = f1.x; wf[3] = f1.y; wf[4] = f1.z; wf[5] = f1.w;
            }
        } else {
            const uint4 f0 = sw4[(C_CH + 2 * wr) * 32 + lane];
            const uint4 f1 = sw4[(C_CH + 2 * wr + 1) * 32 + lane];
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
            wf[4] = f1.x; wf[5] = f1.y; wf[6] = f1.z; wf[7] = f1.w;
        }
    }

    // Decode 4 IMMA A-registers for (dj in {0,1}, f in {0,1}) directly into a[4].
    FQ_DEV void decode(int dj, int f, uint32_t (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(dj, f, i);
            uint32_t x;
            if constexpr (KS_C == 8) {
                const int k_off = (tl + 1) >> 2;
                const int r8 = (tl + 1) & 3;
                x = (r8 == 0) ? wc[k_off] : __byte_perm(wc[k_off + 1], wc[k_off], r8 == 1 ? 0x6543 : r8 == 2 ? 0x5432 : 0x4321);
            } else {
                const int bb = (tl + 1) * KS_C;
                const int idx = bb >> 5, r = bb & 31;
                x = (r == 0) ? wc[idx] : __funnelshift_l(wc[idx + 1], wc[idx], r);
            }
            if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
            const uint32_t A = x * fq10_k0(tl & 3);
            uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) {
                c += (x * fq10_k1(tl & 3)) & 0x0F0F0F0Fu;
            } else if constexpr (N_NIBBLES == 4) {
                const uint32_t B = x * fq10_k1(tl & 3);
                c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            if constexpr (F_BITS == 0) {
                if constexpr (SC == 1) a[i] = c;
                else a[i] = SC * c;
            } else {
                uint32_t fv;
                if constexpr (F_BITS == 1) {
                    const uint32_t wfv = wf[tl >> 3];
                    const int sh = tl & 7;
                    fv = (sh == 0) ? (wfv & 0x01010101u) : ((wfv >> sh) & 0x01010101u);
                } else if constexpr (F_BITS == 2) {
                    const uint32_t wfv = wf[tl >> 2];
                    const int sh = tl & 3;
                    fv = (sh == 0) ? (wfv & 0x03030303u) : ((wfv >> (2 * sh)) & 0x03030303u);
                } else if constexpr (F_BITS == 3) {
                    const int gg = tl >> 3, sh = tl & 7;
                    const uint32_t u0 = wf[3 * gg], u1 = wf[3 * gg + 1], u2 = wf[3 * gg + 2];
                    if (sh == 0) fv = u0 & 0x07070707u;
                    else if (sh == 1) fv = (u0 >> 3) & 0x07070707u;
                    else if (sh == 2) fv = u1 & 0x07070707u;
                    else if (sh == 3) fv = (u1 >> 3) & 0x07070707u;
                    else if (sh == 4) fv = u2 & 0x07070707u;
                    else if (sh == 5) fv = (u2 >> 3) & 0x07070707u;
                    else if (sh == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                } else {
                    const uint32_t wfv = wf[tl >> 1];
                    fv = (tl & 1) ? ((wfv >> 4) & 0x0F0F0F0Fu) : (wfv & 0x0F0F0F0Fu);
                }
                if constexpr (SC == 1) a[i] = c + DELTA * fv;
                else a[i] = SC * c + DELTA * fv;
            }
        }
    }
};

// Plain8 (T8)
template <> struct W3Slice<T8> {
    uint4 u[4];
    FQ_DEV void load(const uint4* __restrict__ sw4, int wr, int lane) {
#pragma unroll
        for (int k = 0; k < 4; ++k) u[k] = sw4[(4 * wr + k) * 32 + lane];
    }
    FQ_DEV void decode(int dj, int f, uint32_t (&a)[4]) const {
        const uint4& u0 = u[2 * dj];
        const uint4& u1 = u[2 * dj + 1];
        if (f == 0) { a[0] = u0.x; a[1] = u1.x; a[2] = u0.y; a[3] = u1.y; }
        else        { a[0] = u0.z; a[1] = u1.z; a[2] = u0.w; a[3] = u1.w; }
    }
};

// Low-bit SyAv (t2, t2p5, t3)
template <int KS, int W> struct W3Slice<SyAv<KS, W>> {
    static constexpr int NW = 1 + KS / 2;  // 5 (t2), 6 (t2p5), 7 (t3)
    uint32_t wc[NW];
    FQ_DEV void load(const uint4* __restrict__ sw4, int wr, int lane) {
        if constexpr (KS == 8) {
            const uint4 p = sw4[((wr + 3) & 3) * 32 + lane], c = sw4[wr * 32 + lane];
            wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        } else if constexpr (KS == 10) {
            // W = 20 (5 chunks), stride 5 words per wr: wr0: [19,0..4], wr1: [4..9], wr2: [9..14], wr3: [14..19]
            if (wr == 0) {
                const uint4 p = sw4[4 * 32 + lane], c0 = sw4[0 * 32 + lane], c1 = sw4[1 * 32 + lane];
                wc[0] = p.w; wc[1] = c0.x; wc[2] = c0.y; wc[3] = c0.z; wc[4] = c0.w; wc[5] = c1.x;
            } else if (wr == 1) {
                const uint4 c0 = sw4[1 * 32 + lane], c1 = sw4[2 * 32 + lane];
                wc[0] = c0.x; wc[1] = c0.y; wc[2] = c0.z; wc[3] = c0.w; wc[4] = c1.x; wc[5] = c1.y;
            } else if (wr == 2) {
                const uint4 c0 = sw4[2 * 32 + lane], c1 = sw4[3 * 32 + lane];
                wc[0] = c0.y; wc[1] = c0.z; wc[2] = c0.w; wc[3] = c1.x; wc[4] = c1.y; wc[5] = c1.z;
            } else {
                const uint4 c0 = sw4[3 * 32 + lane], c1 = sw4[4 * 32 + lane];
                wc[0] = c0.z; wc[1] = c0.w; wc[2] = c1.x; wc[3] = c1.y; wc[4] = c1.z; wc[5] = c1.w;
            }
        } else {
            // KS == 12, W = 24 (6 chunks), stride 6 words/wr: wr0 [23,0..5], wr1 [5..11], wr2 [11..17], wr3 [17..23]
            if (wr == 0) {
                const uint4 p = sw4[5 * 32 + lane], c0 = sw4[0 * 32 + lane], c1 = sw4[1 * 32 + lane];
                wc[0] = p.w; wc[1] = c0.x; wc[2] = c0.y; wc[3] = c0.z; wc[4] = c0.w; wc[5] = c1.x; wc[6] = c1.y;
            } else if (wr == 1) {
                const uint4 c0 = sw4[1 * 32 + lane], c1 = sw4[2 * 32 + lane];
                wc[0] = c0.y; wc[1] = c0.z; wc[2] = c0.w; wc[3] = c1.x; wc[4] = c1.y; wc[5] = c1.z; wc[6] = c1.w;
            } else if (wr == 2) {
                const uint4 c0 = sw4[2 * 32 + lane], c1 = sw4[3 * 32 + lane], c2 = sw4[4 * 32 + lane];
                wc[0] = c0.w; wc[1] = c1.x; wc[2] = c1.y; wc[3] = c1.z; wc[4] = c1.w; wc[5] = c2.x; wc[6] = c2.y;
            } else {
                const uint4 c0 = sw4[4 * 32 + lane], c1 = sw4[5 * 32 + lane];
                wc[0] = c0.y; wc[1] = c0.z; wc[2] = c0.w; wc[3] = c1.x; wc[4] = c1.y; wc[5] = c1.z; wc[6] = c1.w;
            }
        }
    }
    FQ_DEV void decode(int dj, int f, uint32_t (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(dj, f, i);
            const int bb = (tl + 1) * KS;
            const int idx = bb >> 5, r = bb & 31;
            const uint32_t x = (r == 0) ? wc[idx] : __funnelshift_l(wc[idx + 1], wc[idx], r);
            a[i] = SyAv<KS, W>::val(x, tl & 3);
        }
    }
};

// Stage one 128x64 compressed weight tile (WCH*32 uint4s) via cp.async16 across NTHREADS (128 or 256).
template <class Dec, int NTHREADS>
FQ_DEV void w3_stage_w(const uint4* __restrict__ wbase, int kt_idx, uint4* __restrict__ dst) {
    constexpr int WCH = Dec::WORDS / 4;
    constexpr int TOTAL = WCH * 32;
    const uint4* src = wbase + size_t(kt_idx) * TOTAL;
    constexpr int FULL = TOTAL / NTHREADS;
    constexpr int REM = TOTAL % NTHREADS;
#pragma unroll
    for (int m = 0; m < FULL; ++m) {
        const int idx = int(threadIdx.x) + NTHREADS * m;
        cp_async16(dst + idx, src + idx, 16);
    }
    if constexpr (REM > 0) {
        const int idx = int(threadIdx.x) + NTHREADS * FULL;
        if (int(threadIdx.x) < REM) cp_async16(dst + idx, src + idx, 16);
    }
}

FQ_DEV void w3_st_cs2(uint2* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

}  // namespace tf_fitq
