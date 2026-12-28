// FITQ tile decoders (SPEC 6): regs(w, f, a) = tile row f, four u8 a word; all-zero streams decode to zero.
#pragma once
#include "fitq_common.cuh"

namespace tf_fitq {

// 32-bit window of a lane's circular MSB-first stream ending at stream bit e (newest bit lowest).
template <int WORDS> FQ_DEV uint32_t win32(const uint32_t (&w)[WORDS], int e) {
    const int b = ((e - 32) % (32 * WORDS) + 32 * WORDS) % (32 * WORDS), i0 = b >> 5, r = b & 31;
    return r == 0 ? w[i0] : __funnelshift_l(w[(i0 + 1) % WORDS], w[i0], r);
}

// Unified low-bit SyAv family (SPEC 6.4): V=4, L=32, phase t mod 4, shared K_T2 (t2, t2p5, t3).
template <int KS, int W> struct SyAv {
    static constexpr int WORDS = W;
    FQ_DEV static uint32_t val(uint32_t x, int p) {
        const uint32_t r1 = x * (p == 0 ? 0x229C08B7u : p == 1 ? 0x1721C301u : p == 2 ? 0x1CBE79B1u : 0xEF93FDEDu);
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
    FQ_DEV static void regs(const uint32_t (&w)[WORDS], int f, uint32_t (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int t = 4 * f + i; a[i] = val(win32<WORDS>(w, (t + 1) * KS), t & 3); }
    }
};
using SyAv4f4 = SyAv<8, 16>;    // t2: 2.0 bits, kS=8
using SyAvT2p5 = SyAv<10, 20>;  // t2p5: 2.5 bits, kS=10
using SyAvT3 = SyAv<12, 24>;    // t3: 3.0 bits, kS=12

// Plain 8-bit (SPEC 5.2): no decode.
struct T8 {
    static constexpr int WORDS = 64;
    FQ_DEV static void regs(const uint32_t (&w)[WORDS], int f, uint32_t (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = w[4 * f + i];
    }
};

// Plain 8-bit with zero-extra-register half-tile software pipeline (fitq_t8_pipe.cuh).
struct T8Pipe : T8 {
    static constexpr bool T8_HALF_PIPE = true;
};

// FITQ split-trellis V=4 shared odd multipliers (phase t & 3; SPEC 6.5a, 6.6).
static __host__ __device__ constexpr uint32_t fq10_k0(int p) {
    return p == 0 ? 0xA4B0A0D3u : p == 1 ? 0x56A38BFBu : p == 2 ? 0x67BC822Du : 0xED744423u;
}
static __host__ __device__ constexpr uint32_t fq10_k1(int p) {
    return p == 0 ? 0xCA260199u : p == 1 ? 0xE0A3BAE7u : p == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// FITQ split-trellis V=4 family (1.0 t3p5..t6; 2.0 fq1p75..fq6): coarse ring w[0..W_C-1] + optional planar fine.
template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1 = false, int U4V_NT4 = 0, bool U4V_R2 = true, bool GX_U4 = false>
struct FQ10Code {
    static_assert(N_NIBBLES == 2 || N_NIBBLES == 3 || N_NIBBLES == 4, "FITQ split-trellis uses Q2, Q3, or Q4");
    static_assert(F_BITS >= 0 && F_BITS <= 4, "FITQ split-trellis fine bits must be 0..4");
    static constexpr int L = L_BITS, KSC = KS_C, FB = F_BITS, NIB = N_NIBBLES;
    static constexpr uint32_t S = SC, D = DELTA;
    static constexpr int W_C = 2 * KS_C;
    static constexpr int WORDS = W_C + 8 * F_BITS;
    static constexpr bool PIPE1 = P1;
    static constexpr int FQ10_NT4 = U4V_NT4;
    static constexpr bool FQ10_RING2 = U4V_R2;
    static constexpr bool FQ10_U4 = GX_U4;

    FQ_DEV static uint32_t win_c(const uint32_t (&w)[WORDS], int e) {
        const int b = ((e - 32) % (32 * W_C) + 32 * W_C) % (32 * W_C);
        const int i0 = b >> 5, r = b & 31;
        uint32_t x;
        if constexpr (KS_C % 8 == 0) {
            x = (r == 0) ? w[i0] : __byte_perm(w[(i0 + 1) % W_C], w[i0], r == 8 ? 0x6543 : r == 16 ? 0x5432 : 0x4321);
        } else {
            x = (r == 0) ? w[i0] : __funnelshift_l(w[(i0 + 1) % W_C], w[i0], r);
        }
        if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
        return x;
    }

    FQ_DEV static uint32_t fine_raw(const uint32_t (&w)[WORDS], int t) {
        if constexpr (F_BITS == 0) {
            return 0u;
        } else if constexpr (F_BITS == 1) {
            const uint32_t wf = w[W_C + (t >> 3)];
            const int s = t & 7;
            return s == 0 ? (wf & 0x01010101u) : ((wf >> s) & 0x01010101u);
        } else if constexpr (F_BITS == 2) {
            const uint32_t wf = w[W_C + (t >> 2)];
            const int s = t & 3;
            return s == 0 ? (wf & 0x03030303u) : ((wf >> (2 * s)) & 0x03030303u);
        } else if constexpr (F_BITS == 3) {
            const int g = t >> 3, s = t & 7;
            const uint32_t u0 = w[W_C + 3 * g], u1 = w[W_C + 3 * g + 1], u2 = w[W_C + 3 * g + 2];
            if (s == 0) return u0 & 0x07070707u;
            if (s == 1) return (u0 >> 3) & 0x07070707u;
            if (s == 2) return u1 & 0x07070707u;
            if (s == 3) return (u1 >> 3) & 0x07070707u;
            if (s == 4) return u2 & 0x07070707u;
            if (s == 5) return (u2 >> 3) & 0x07070707u;
            if (s == 6) return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        } else {
            const uint32_t wf = w[W_C + (t >> 1)];
            return (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
        }
    }

    // Single-accumulator fine nibble helper for zero-sum u4v (t3p5 and t4: 4*f2 in high nibble).
    FQ_DEV static uint32_t fine_single_u4(const uint32_t (&w)[WORDS], int t) {
        if constexpr (F_BITS == 1 && DELTA == 8) {
            const uint32_t wf = w[W_C + (t >> 3)];
            const int s = t & 7;
            if (s == 0) return (wf << 3) & 0x08080808u;
            if (s == 1) return (wf << 2) & 0x08080808u;
            if (s == 2) return (wf << 1) & 0x08080808u;
            if (s == 3) return wf & 0x08080808u;
            return (wf >> (s - 3)) & 0x08080808u;
        } else if constexpr (F_BITS == 2 && DELTA == 4) {
            const uint32_t wf = w[W_C + (t >> 2)];
            const int s = t & 3;
            if (s == 0) return (wf << 6) & 0xC0C0C0C0u;
            if (s == 1) return (wf << 4) & 0xC0C0C0C0u;
            if (s == 2) return (wf << 2) & 0xC0C0C0C0u;
            return wf & 0xC0C0C0C0u;
        } else {
            return fine_raw(w, t);
        }
    }

    FQ_DEV static void regs(const uint32_t (&w)[WORDS], int f, uint32_t (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * f + i;
            const uint32_t x = win_c(w, (t + 1) * KS_C);
            const uint32_t A = x * fq10_k0(t & 3);
            uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) {
                const uint32_t B = x * fq10_k1(t & 3);
                c += B & 0x0F0F0F0Fu;
            } else if constexpr (N_NIBBLES == 4) {
                const uint32_t B = x * fq10_k1(t & 3);
                c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            if constexpr (F_BITS == 0) {
                if constexpr (SC == 1) a[i] = c;
                else                   a[i] = SC * c;
            } else {
                const uint32_t fv = fine_raw(w, t);
                if constexpr (SC == 1) a[i] = c + DELTA * fv;
                else                   a[i] = SC * c + DELTA * fv;
            }
        }
    }
};

// FITQ 2.0 V=8 trellis family (fq1 u4_v8; fq1p25 and fq1p5 q2_v8): 32 steps per tile, shared fq10_k0/k1.
template <int KS, bool Q2>
struct FQ20V8Code {
    static_assert(KS >= 2 && (KS & 1) == 0, "FITQ 2.0 V=8 requires even KS >= 2");
    static constexpr int V = 8, L = 32, KSC = KS, FB = 0, WORDS = KS;

    FQ_DEV static uint32_t win_c(const uint32_t (&w)[WORDS], int e) {
        const int b = ((e - 32) % (32 * WORDS) + 32 * WORDS) % (32 * WORDS);
        const int i0 = b >> 5, r = b & 31;
        if constexpr (KS % 8 == 0) {
            return (r == 0) ? w[i0] : __byte_perm(w[(i0 + 1) % WORDS], w[i0], r == 8 ? 0x6543 : r == 16 ? 0x5432 : 0x4321);
        } else {
            return (r == 0) ? w[i0] : __funnelshift_l(w[(i0 + 1) % WORDS], w[i0], r);
        }
    }

    FQ_DEV static void regs(const uint32_t (&w)[WORDS], int f, uint32_t (&a)[4]) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = 2 * f + h;
            const uint32_t x = win_c(w, (t + 1) * KS);
            const uint32_t A = x * fq10_k0(t & 3);
            if constexpr (Q2) {
                const uint32_t B = x * fq10_k1(t & 3);
                a[2 * h]     = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                a[2 * h + 1] = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            } else {
                a[2 * h]     = A & 0x0F0F0F0Fu;
                a[2 * h + 1] = (A >> 4) & 0x0F0F0F0Fu;
            }
        }
    }
};

// FITQ 2.0 V=16 trellis family (fq0p5 v16_lin; fq0p75 v16_tern): 16 steps per tile, shared fq10_k0.
template <int KS, bool TERN>
struct FQ20V16Code {
    static_assert(KS >= 4 && (KS & 1) == 0, "FITQ 2.0 V=16 requires even KS >= 4");
    static constexpr int V = 16, L = 32, KSC = KS, FB = 0, WORDS = KS / 2;

    FQ_DEV static uint32_t win_c(const uint32_t (&w)[WORDS], int e) {
        const int b = ((e - 32) % (32 * WORDS) + 32 * WORDS) % (32 * WORDS);
        const int i0 = b >> 5, r = b & 31;
        if constexpr (KS % 8 == 0) {
            return (r == 0) ? w[i0] : __byte_perm(w[(i0 + 1) % WORDS], w[i0], r == 8 ? 0x6543 : r == 16 ? 0x5432 : 0x4321);
        } else {
            return (r == 0) ? w[i0] : __funnelshift_l(w[(i0 + 1) % WORDS], w[i0], r);
        }
    }

    FQ_DEV static void regs(const uint32_t (&w)[WORDS], int f, uint32_t (&a)[4]) {
        const uint32_t x = win_c(w, (f + 1) * KS);
        const uint32_t A = x * fq10_k0(f & 3);
        const uint32_t S = TERN ? (A - ((A >> 1) & 0x55555555u)) : A;
#pragma unroll
        for (int q = 0; q < 4; ++q) a[q] = (S >> (2 * q)) & 0x03030303u;
    }
};

using Fq10T3p5 = FQ10Code<24, 6, 2, 2, 1, 4>;
using Fq10T4   = FQ10Code<32, 8, 2, 3, 1, 4>;
using Fq10T5   = FQ10Code<32, 8, 3, 3, 4, 7>;
using Fq10T6   = FQ10Code<32, 8, 4, 3, 4, 3>;
using Fq10T3p5P = FQ10Code<24, 6, 2, 2, 1, 4, true>;
using Fq10T4P   = FQ10Code<32, 8, 2, 3, 1, 4, true>;
using Fq10T5P   = FQ10Code<32, 8, 3, 3, 4, 7, true>;
using Fq10T6P   = FQ10Code<32, 8, 4, 3, 4, 3, true>;
using Fq10T3p5U4v = FQ10Code<24, 6, 2, 2, 1, 4, false, 1, true>;
using Fq10T3p5U8v = FQ10Code<24, 6, 2, 2, 1, 4, false, 2, false>;
using Fq10T4U4v   = FQ10Code<32, 8, 2, 3, 1, 4, false, 1, true>;
using Fq10T4U8v   = FQ10Code<32, 8, 2, 3, 1, 4, false, 2, true>;
using Fq10T5U4v   = FQ10Code<32, 8, 3, 3, 4, 7, false, 1, true>;
using Fq10T6U4v   = FQ10Code<32, 8, 4, 3, 4, 3, false, 1, true>;
using Fq10T3p5Gx  = FQ10Code<24, 6, 2, 2, 1, 4, false, 0, true, true>;
using Fq10T4Gx    = FQ10Code<32, 8, 2, 3, 1, 4, false, 0, true, true>;
using Fq10T5Gx    = FQ10Code<32, 8, 3, 3, 4, 7, false, 0, true, true>;
using Fq10T6Gx    = FQ10Code<32, 8, 4, 3, 4, 3, false, 0, true, true>;

// Complete 16-code FITQ 2.0 device decoders (fq0p5..fq6 plus plain8).
using Fq20Fq0p5  = FQ20V16Code<8, false>;          // fq0p5:  0.50 bpw, V=16, L=32, kS=8,  W=4
using Fq20Fq0p75 = FQ20V16Code<12, true>;          // fq0p75: 0.75 bpw, V=16, L=32, kS=12, W=6
using Fq20Fq1    = FQ20V8Code<8, false>;           // fq1:    1.00 bpw, V=8,  L=32, kS=8,  W=8
using Fq20Fq1p25 = FQ20V8Code<10, true>;           // fq1p25: 1.25 bpw, V=8,  L=32, kS=10, W=10
using Fq20Fq1p5  = FQ20V8Code<12, true>;           // fq1p5:  1.50 bpw, V=8,  L=32, kS=12, W=12
using Fq20Fq1p75 = FQ10Code<32, 7, 0, 2, 1, 0>;    // fq1p75: 1.75 bpw, V=4,  L=32, kS=7,  W=14
using Fq20Fq2    = FQ10Code<32, 8, 0, 3, 1, 0>;    // fq2:    2.00 bpw, V=4,  L=32, kS=8,  W=16
using Fq20Fq2p5  = FQ10Code<32, 10, 0, 3, 1, 0>;   // fq2p5:  2.50 bpw, V=4,  L=32, kS=10, W=20
using Fq20Fq3    = FQ10Code<32, 8, 1, 2, 1, 8>;    // fq3:    3.00 bpw, V=4,  L=32, kS=12, W=24
using Fq20Fq3p5  = FQ10Code<24, 6, 2, 2, 1, 4>;    // fq3p5:  3.50 bpw, V=4,  L=24, kS=14, W=28
using Fq20Fq4    = FQ10Code<32, 8, 2, 3, 1, 4>;    // fq4:    4.00 bpw, V=4,  L=32, kS=16, W=32
using Fq20Fq4p5  = FQ10Code<32, 10, 2, 3, 1, 4>;   // fq4p5:  4.50 bpw, V=4,  L=32, kS=18, W=36
using Fq20Fq5    = FQ10Code<32, 8, 3, 3, 4, 7>;    // fq5:    5.00 bpw, V=4,  L=32, kS=20, W=40
using Fq20Fq5p5  = FQ10Code<24, 6, 4, 3, 3, 4>;    // fq5p5:  5.50 bpw, V=4,  L=24, kS=22, W=44
using Fq20Fq6    = FQ10Code<32, 8, 4, 4, 3, 4>;    // fq6:    6.00 bpw, V=4,  L=32, kS=24, W=48
using Fq20Plain8 = T8;                             // plain8: 8.00 bpw, raw u8,            W=64
using Fq20Fq2P    = FQ10Code<32, 8, 0, 3, 1, 0, true>;
using Fq20Fq2p5P  = FQ10Code<32, 10, 0, 3, 1, 0, true>;
using Fq20Fq3P    = FQ10Code<32, 8, 1, 2, 1, 8, true>;
using Fq20Fq5p5P  = FQ10Code<24, 6, 4, 3, 3, 4, true>;
using Fq20Fq6P    = FQ10Code<32, 8, 4, 4, 3, 4, true>;
using Fq20Fq2U4v   = FQ10Code<32, 8, 0, 3, 1, 0, false, 1, true>;
using Fq20Fq2p5U4v = FQ10Code<32, 10, 0, 3, 1, 0, false, 1, true>;
using Fq20Fq3U4v   = FQ10Code<32, 8, 1, 2, 1, 8, false, 1, true>;
using Fq20Fq5p5U4v = FQ10Code<24, 6, 4, 3, 3, 4, false, 1, true>;
using Fq20Fq6U4v   = FQ10Code<32, 8, 4, 4, 3, 4, false, 1, true>;
using Fq20Fq2Gx    = FQ10Code<32, 8, 0, 3, 1, 0, false, 0, true, true>;
using Fq20Fq2p5Gx  = FQ10Code<32, 10, 0, 3, 1, 0, false, 0, true, true>;
using Fq20Fq3Gx    = FQ10Code<32, 8, 1, 2, 1, 8, false, 0, true, true>;
using Fq20Fq5p5Gx  = FQ10Code<24, 6, 4, 3, 3, 4, false, 0, true, true>;
using Fq20Fq6Gx    = FQ10Code<32, 8, 4, 4, 3, 4, false, 0, true, true>;

static_assert(Fq20Fq0p5::WORDS == 4 && Fq20Fq0p75::WORDS == 6 && Fq20Fq1::WORDS == 8, "FITQ 2.0 W mismatch");
static_assert(Fq20Fq1p25::WORDS == 10 && Fq20Fq1p5::WORDS == 12 && Fq20Fq1p75::WORDS == 14, "FITQ 2.0 W mismatch");
static_assert(Fq20Fq2::WORDS == 16 && Fq20Fq2p5::WORDS == 20 && Fq20Fq3::WORDS == 24, "FITQ 2.0 W mismatch");
static_assert(Fq20Fq3p5::WORDS == 28 && Fq20Fq4::WORDS == 32 && Fq20Fq4p5::WORDS == 36, "FITQ 2.0 W mismatch");
static_assert(Fq20Fq5::WORDS == 40 && Fq20Fq5p5::WORDS == 44 && Fq20Fq6::WORDS == 48, "FITQ 2.0 W mismatch");
static_assert(Fq20Plain8::WORDS == 64, "FITQ 2.0 W mismatch");

// Stream register r of a tile (compile-time r after unrolling; unused registers of regs() are dead code).
template <class Dec> FQ_DEV uint32_t sreg(const uint32_t (&w)[Dec::WORDS], int r) { uint32_t a[4]; Dec::regs(w, r >> 2, a); return a[r & 3]; }

// The 4 A registers of IMMA (j, f) of a warp tile.
template <class Dec> FQ_DEV void tile_regs(const uint32_t (&w)[Dec::WORDS], int j, int f, uint32_t (&a)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = sreg<Dec>(w, REG(j, f, i));
}

}  // namespace tf_fitq
