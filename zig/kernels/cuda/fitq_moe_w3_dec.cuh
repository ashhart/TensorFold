// Direct-from-sW MoE prefill geometry traits, split warp decoders, and MMA step helpers.
#pragma once
#include "common/cp_async.cuh"
#include "fitq_rf_pre.cuh"
#include "fitq_w3_dec.cuh"

namespace tf_fitq {

FQ_DEV void w3_cp_wait1() { tf_common::cp_wait<1>(); }

struct Pre4W3 {
    static constexpr int TOK = 64, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;   // 6144 B (t2..t6)
    static constexpr int W_MAX_ALL = 16 * 512;  // 8192 B (t2..plain8)
    static constexpr int B_BYTES = TOK * BROW;  // 4096 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 10240 B
    static constexpr int STAGE_ALL = W_MAX_ALL + B_BYTES;  // 12288 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 30720 B
    static constexpr int TOK_OFF_ALL = STAGES * STAGE_ALL; // 36864 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 8 + 16;   // 31248 B (30.5 KiB -> occ=3 sm_86, occ=4 sm_80)
    static constexpr int SMEM_ALL = TOK_OFF_ALL + TOK * 8 + 16; // 37392 B (36.5 KiB -> occ=2 sm_86, occ=4 sm_80)
};

struct Pre8W3 {
    static constexpr int TOK = 128, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;   // 6144 B
    static constexpr int W_MAX_ALL = 16 * 512;  // 8192 B
    static constexpr int B_BYTES = TOK * BROW;  // 8192 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 14336 B
    static constexpr int STAGE_ALL = W_MAX_ALL + B_BYTES;  // 16384 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 43008 B
    static constexpr int TOK_OFF_ALL = STAGES * STAGE_ALL; // 49152 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 12;  // 44544 B (43.5 KiB -> occ=2 sm_86, occ=3 sm_80)
    static constexpr int SMEM_ALL = TOK_OFF_ALL + TOK * 12;// 50688 B (49.5 KiB -> occ=2 sm_86/sm_80)
};

FQ_DEV int w3_bf_ucol(int ucol) {
    return ucol ^ ((ucol & 32) >> 3);
}

// Per-code traits for direct-from-sW MoE prefill (strict 0 spills on sm_80 & sm_86).
template <class Dec> struct W3PrefillTraits {
    static constexpr bool USE_LDS128_MN8 = false;
    static constexpr bool USE_UNROLL3_PRE4 = false;
    static constexpr bool USE_UNROLL3_TOK16 = false;
};
template <> struct W3PrefillTraits<T8> {
    static constexpr bool USE_LDS128_MN8 = true;
    static constexpr bool USE_UNROLL3_PRE4 = true;
    static constexpr bool USE_UNROLL3_TOK16 = false;
};
template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct W3PrefillTraits<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    // t6, t4, and t3p5 use LDS.128; t5 uses 2-half LDS.64 to avoid register spills.
    static constexpr bool USE_LDS128_MN8 = (KS_C == 8 && F_BITS == 4);
    static constexpr bool USE_UNROLL3_PRE4 = (KS_C == 8 && F_BITS == 4);
    static constexpr bool USE_UNROLL3_TOK16 = false;
};

// Low-register dj-split warp decoder loading fine weights per dj for bank-conflict-free LDS.128.
template <class Dec> struct W3SplitDec {
    FQ_DEV static void decode_all(const uint4* __restrict__ sw4, int wr, int lane,
                                  uint32_t (&a00)[4], uint32_t (&a10)[4],
                                  uint32_t (&a01)[4], uint32_t (&a11)[4]) {
        W3Slice<Dec> ws;
        ws.load(sw4, wr, lane);
        ws.decode(0, 0, a00);
        ws.decode(1, 0, a10);
        ws.decode(0, 1, a01);
        ws.decode(1, 1, a11);
    }
};

template <> struct W3SplitDec<T8> {
    FQ_DEV static void decode_all(const uint4* __restrict__ sw4, int wr, int lane,
                                  uint32_t (&a00)[4], uint32_t (&a10)[4],
                                  uint32_t (&a01)[4], uint32_t (&a11)[4]) {
        {
            const uint4 u0 = sw4[(4 * wr + 0) * 32 + lane];
            const uint4 u1 = sw4[(4 * wr + 1) * 32 + lane];
            a00[0] = u0.x; a00[1] = u1.x; a00[2] = u0.y; a00[3] = u1.y;
            a01[0] = u0.z; a01[1] = u1.z; a01[2] = u0.w; a01[3] = u1.w;
        }
        {
            const uint4 u2 = sw4[(4 * wr + 2) * 32 + lane];
            const uint4 u3 = sw4[(4 * wr + 3) * 32 + lane];
            a10[0] = u2.x; a10[1] = u3.x; a10[2] = u2.y; a10[3] = u3.y;
            a11[0] = u2.z; a11[1] = u3.z; a11[2] = u2.w; a11[3] = u3.w;
        }
    }
};

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct W3SplitDec<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    using Dec = FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>;
    static constexpr int NC = (KS_C == 6) ? 4 : (KS_C == 8) ? 5 : 6;
    static constexpr int C_CH = Dec::W_C / 4;

    FQ_DEV static void load_c(const uint4* __restrict__ sw4, int wr, int lane, uint32_t (&wc)[NC]) {
        if constexpr (KS_C == 6) {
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
            const uint4 p = sw4[((wr + 3) & 3) * 32 + lane];
            const uint4 c = sw4[wr * 32 + lane];
            wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        } else {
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
    }

    template <int DJ, int F>
    FQ_DEV static void dec_one(const uint32_t (&wc)[NC], const uint32_t* wf, uint32_t (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(DJ, F, i);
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
            } else if constexpr (F_BITS == 2 && DELTA == 4 && SC == 1) {
                const uint32_t wfv = wf[(tl - 8 * DJ) >> 2];
                const int sh = tl & 3;
                uint32_t dfv;
                if (sh == 0) dfv = (wfv << 2) & 0x0C0C0C0Cu;
                else if (sh == 1) dfv = wfv & 0x0C0C0C0Cu;
                else if (sh == 2) dfv = (wfv >> 2) & 0x0C0C0C0Cu;
                else dfv = (wfv >> 4) & 0x0C0C0C0Cu;
                a[i] = c + dfv;
            } else {
                uint32_t fv;
                if constexpr (F_BITS == 1) {
                    const int sh = tl & 7;
                    fv = (sh == 0) ? (wf[0] & 0x01010101u) : ((wf[0] >> sh) & 0x01010101u);
                } else if constexpr (F_BITS == 2) {
                    const uint32_t wfv = wf[(tl - 8 * DJ) >> 2];
                    const int sh = tl & 3;
                    fv = (sh == 0) ? (wfv & 0x03030303u) : ((wfv >> (2 * sh)) & 0x03030303u);
                } else if constexpr (F_BITS == 3) {
                    const int sh = tl & 7;
                    const uint32_t u0 = wf[0], u1 = wf[1], u2 = wf[2];
                    if (sh == 0) fv = u0 & 0x07070707u;
                    else if (sh == 1) fv = (u0 >> 3) & 0x07070707u;
                    else if (sh == 2) fv = u1 & 0x07070707u;
                    else if (sh == 3) fv = (u1 >> 3) & 0x07070707u;
                    else if (sh == 4) fv = u2 & 0x07070707u;
                    else if (sh == 5) fv = (u2 >> 3) & 0x07070707u;
                    else if (sh == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                } else {
                    const uint32_t wfv = wf[(tl - 8 * DJ) >> 1];
                    fv = (tl & 1) ? ((wfv >> 4) & 0x0F0F0F0Fu) : (wfv & 0x0F0F0F0Fu);
                }
                if constexpr (SC == 1) a[i] = c + DELTA * fv;
                else if constexpr (SC == 4) a[i] = (c << 2) + DELTA * fv;
                else a[i] = SC * c + DELTA * fv;
            }
        }
    }

    FQ_DEV static void decode_all(const uint4* __restrict__ sw4, int wr, int lane,
                                  uint32_t (&a00)[4], uint32_t (&a10)[4],
                                  uint32_t (&a01)[4], uint32_t (&a11)[4]) {
        if constexpr (KS_C == 8 && F_BITS == 4) {
            uint32_t wc[5];
            uint32_t wf[4];
            {
                const uint4 p = sw4[((wr + 3) & 3) * 32 + lane];
                const uint4 c = sw4[wr * 32 + lane];
                const uint4 f0 = sw4[(C_CH + 2 * wr) * 32 + lane];
                wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = 0u; wc[4] = 0u;
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
                dec_one<0, 0>(wc, wf, a00);
                dec_one<0, 1>(wc, wf, a01);
            }
            {
                const uint4 c = sw4[wr * 32 + lane];
                const uint4 f1 = sw4[(C_CH + 2 * wr + 1) * 32 + lane];
                wc[0] = 0u; wc[1] = 0u; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
                wf[0] = f1.x; wf[1] = f1.y; wf[2] = f1.z; wf[3] = f1.w;
                dec_one<1, 0>(wc, wf, a10);
                dec_one<1, 1>(wc, wf, a11);
            }
            return;
        }
        uint32_t wc[NC];
        load_c(sw4, wr, lane, wc);
        if constexpr (F_BITS == 0) {
            dec_one<0, 0>(wc, nullptr, a00); dec_one<0, 1>(wc, nullptr, a01);
            dec_one<1, 0>(wc, nullptr, a10); dec_one<1, 1>(wc, nullptr, a11);
        } else if constexpr (F_BITS == 1) {
            const uint4 f0 = sw4[(C_CH + (wr >> 1)) * 32 + lane];
            uint32_t wf[1];
            wf[0] = ((wr & 1) == 0) ? f0.x : f0.z;
            dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
            wf[0] = ((wr & 1) == 0) ? f0.y : f0.w;
            dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
        } else if constexpr (F_BITS == 3) {
            const int bch = C_CH + ((3 * wr) >> 1);
            const uint4 f0 = sw4[bch * 32 + lane], f1 = sw4[(bch + 1) * 32 + lane];
            uint32_t wf[3];
            if ((wr & 1) == 0) {
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z;
                dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
                wf[0] = f0.w; wf[1] = f1.x; wf[2] = f1.y;
                dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
            } else {
                wf[0] = f0.z; wf[1] = f0.w; wf[2] = f1.x;
                dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
                wf[0] = f1.y; wf[1] = f1.z; wf[2] = f1.w;
                dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
            }
        } else if constexpr (F_BITS == 4) {
            const uint4 f0 = sw4[(C_CH + 2 * wr) * 32 + lane];
            const uint4 f1 = sw4[(C_CH + 2 * wr + 1) * 32 + lane];
            uint32_t wf[4];
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
            dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
            wf[0] = f1.x; wf[1] = f1.y; wf[2] = f1.z; wf[3] = f1.w;
            dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
        } else {
            const uint4 f0 = sw4[(C_CH + wr) * 32 + lane];
            uint32_t wf[2];
            wf[0] = f0.x; wf[1] = f0.y;
            dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
            wf[0] = f0.z; wf[1] = f0.w;
            dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
        }
    }
};

// Code-aware MMA step for 2x(MN) tile: 0-bank-conflict LDS.128 on t6/t4/t3p5/T8, 0-spill 2-half LDS.64 on t5/SyAv MN>4.
template <class Dec, int MN, int BROW, int MIN_WN = 1>
FQ_DEV void w3_mma_step_2x(const uint4* __restrict__ sw, int wr, int lane,
                           const uint8_t* __restrict__ sb_c, int wn, int (&acc)[2][8][4]) {
    if constexpr (MN > 4) {
        if constexpr (W3PrefillTraits<Dec>::USE_LDS128_MN8) {
            uint32_t a00[4], a10[4], a01[4], a11[4];
            W3SplitDec<Dec>::decode_all(sw, wr, lane, a00, a10, a01, a11);
#pragma unroll
            for (int k0 = 0; k0 < MN; ++k0) {
                if (k0 < MIN_WN || k0 < wn) {
                    const uint4 b = *reinterpret_cast<const uint4*>(sb_c + 8 * k0 * BROW);
                    mma_u8(acc[0][k0], a00, b.x, b.y);
                    mma_u8(acc[1][k0], a10, b.x, b.y);
                    mma_u8(acc[0][k0], a01, b.z, b.w);
                    mma_u8(acc[1][k0], a11, b.z, b.w);
                }
            }
        } else {
            W3Slice<Dec> ws;
            ws.load(sw, wr, lane);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                uint32_t a0[4], a1[4];
                ws.decode(0, f, a0);
                ws.decode(1, f, a1);
#pragma unroll
                for (int k0 = 0; k0 < MN; ++k0) {
                    if (k0 < MIN_WN || k0 < wn) {
                        const uint2 b = *reinterpret_cast<const uint2*>(sb_c + 8 * k0 * BROW + 8 * f);
                        mma_u8(acc[0][k0], a0, b.x, b.y);
                        mma_u8(acc[1][k0], a1, b.x, b.y);
                    }
                }
            }
        }
        return;
    }
    uint32_t a00[4], a10[4], a01[4], a11[4];
    W3SplitDec<Dec>::decode_all(sw, wr, lane, a00, a10, a01, a11);
    constexpr int NCH = (MN + 1) / 2;
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
        const int k0 = 2 * ch;
        const int k1 = (k0 + 1 < MN) ? (k0 + 1) : -1;
        uint4 b0 = (ch == 0 || k0 < wn) ? *reinterpret_cast<const uint4*>(sb_c + 8 * k0 * BROW) : make_uint4(0u, 0u, 0u, 0u);
        uint4 b1 = (k1 >= 0 && k1 < wn) ? *reinterpret_cast<const uint4*>(sb_c + 8 * k1 * BROW) : make_uint4(0u, 0u, 0u, 0u);
        if (ch == 0 || k0 < wn) {
            mma_u8(acc[0][k0], a00, b0.x, b0.y);
            mma_u8(acc[1][k0], a10, b0.x, b0.y);
            mma_u8(acc[0][k0], a01, b0.z, b0.w);
            mma_u8(acc[1][k0], a11, b0.z, b0.w);
        }
        if (k1 >= 0 && k1 < wn) {
            mma_u8(acc[0][k1], a00, b1.x, b1.y);
            mma_u8(acc[1][k1], a10, b1.x, b1.y);
            mma_u8(acc[0][k1], a01, b1.z, b1.w);
            mma_u8(acc[1][k1], a11, b1.z, b1.w);
        }
    }
}

}  // namespace tf_fitq
