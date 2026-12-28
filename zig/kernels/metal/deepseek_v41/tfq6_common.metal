// DeepSeek-V4.1 Native Metal 4 TFQ Routed MoE Kernels: common helpers, decoders, and FWHT-128 input prep.
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#define TF_UNROLL  _Pragma("clang loop unroll(full)")
#define TF_UNROLL2 _Pragma("clang loop unroll_count(2)")
// The type of a block's sums; a family that sums in FP32 defines it before this file.
#ifndef TFQ6_SUM4
#define TFQ6_SUM4 half4
#endif

constant uint  TFQ6_SEED           = 0x9E375A5Au;
constant uint  TFQ6_NO_VEC         = 0xFFFFFFFFu;
constant float TFQ6_FWHT_SCALE     = 0.08838834764831845f;     // 1 / sqrt(128)
constant float TFQ6_FWHT_SCALE_Q4  = 0.022097086912079613f;    // (1 / sqrt(128)) / 4.0f

constant float TFQ6_UNIT_TBL[13] = {
    0.0f, 0.075f, 0.095f,
    0.1025f, 0.1120f, 0.0975f, 0.1060f, 0.1000f,
    0.0520f, 0.0310f, 0.0310f, 0.0360f, 0.0368f
};

struct Tfq6ExpertDesc {
    ulong g_w_off;
    ulong u_w_off;
    ulong d_w_off;
    uint  g_sc_off;
    uint  u_sc_off;
    uint  d_sc_off;
    uint  g_su_off;
    uint  u_su_off;
    uint  d_su_off;
    uint  g_sv_off;
    uint  u_sv_off;
    uint  d_sv_off;
    uchar g_r2;
    uchar u_r2;
    uchar d_r2;
    uchar flags; // bit0: shared gate/up prep, bit1: gate A8, bit2: up A8, bit3: down A8
};

struct Tfq6MoeArgs {
    uint  K;          // hidden (5120)
    uint  N;          // expert_width (2304)
    uint  topk;       // 6
    uint  n_pairs;    // rows * topk
    uint  ks_gu;      // split-K for gate/up (1)
    uint  ks_dn;      // split-K for down (1)
    float swiglu_lim; // 10.0
    uint  pad0;
};

// Orthonormal 128-point FWHT in registers across one 32-lane simdgroup (4 elems/lane, 0 barriers!)
inline void tfq6_fwht128_simd4(thread float4& v, ushort lane, float scale) {
    TF_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * scale;
}

inline char4 tfq6_quant_a8_simd4(float4 v, thread float& x_sc) {
    const float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    x_sc = (amax > 0.0f) ? precise::divide(amax, 127.0f) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? precise::divide(1.0f, x_sc) : 0.0f;
    return char4(clamp(rint(v * inv_sc), float4(-127.0f), float4(127.0f)));
}

inline void tfq6_prep_a8_simd4(thread float4& v, ushort lane) {
    tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
    float x_sc;
    const float4 x_i8 = float4(tfq6_quant_a8_simd4(v, x_sc));
    v = x_i8 * (x_sc * 0.25f);
}

// Comptime-Templated Zero-Branch IH-4 SWAR Decoder (R2 = 7..12 -> 3.5..6.0 bpw)
struct Tfq6LaneConst {
    uint m0a, m1a, m0b, m1b;
    uint widx0, widx1, off, roff, lo_mask;
    uint fi, f_sh;
    bool is_l0;
};

template <uint R2>
inline Tfq6LaneConst tfq6_make_lane_const(ushort lane) {
    constexpr uint KS_C = (R2 & 1u) ? 6u : 8u;
    constexpr uint F_BITS = (R2 - 3u) >> 1;
    constexpr uint W_C = (R2 & 1u) ? 12u : 16u;
    const uint l = uint(lane);
    const bool odd = (l & 1u) != 0u;
    const uint m0a = odd ? 0x3C6EF373u : 0x6A09E667u;
    const uint m1a = odd ? 0x1F83D9ABu : 0x510E527Fu;
    const uint m0b = odd ? 0xA54FF53Bu : 0xBB67AE85u;
    const uint m1b = odd ? 0x5BE0CD19u : 0x9B05688Du;
    const uint b0  = (32u - 18u + KS_C) + (2u * KS_C) * l;
    const uint widx = b0 >> 5;
    const uint widx0 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint widx1 = (F_BITS > 0u) ? widx : min(widx, W_C - 1u);
    const uint off  = b0 & 31u;
    const uint roff = (32u - off) & 31u;
    const uint lo_mask = (off != 0u) ? 0xFFFFFFFFu : 0u;
    uint fi = W_C, f_sh = 0u;
    if constexpr (F_BITS == 1u || F_BITS == 3u) { fi = W_C + (l >> 2); f_sh = (l & 3u) * 2u; }
    else if constexpr (F_BITS == 2u)            { fi = W_C + (l >> 1); f_sh = (l & 1u) * 4u; }
    else if constexpr (F_BITS == 4u)            { fi = W_C + l;        f_sh = 0u; }
    return Tfq6LaneConst{m0a, m1a, m0b, m1b, widx0, widx1, off, roff, lo_mask, fi, f_sh, widx == 0u};
}

template <uint R2>
inline uint2 tfq6_decode_adj_u2_t(const device uint* w, Tfq6LaneConst lc) {
    constexpr uint KS_C   = (R2 & 1u) ? 6u : 8u;
    constexpr uint F_BITS = (R2 - 3u) >> 1;
    constexpr uint A_MUL  = (R2 <= 7u) ? 1u : ((R2 == 8u) ? 2u : 3u);
    constexpr uint B_MUL  = (R2 == 5u) ? 6u : ((R2 == 6u || R2 == 8u || R2 == 9u || R2 == 10u) ? 5u : ((R2 == 7u) ? 3u : ((R2 >= 11u) ? 2u : 0u)));
    constexpr uint B2     = 2u * B_MUL;
    constexpr uint BIAS_B = (R2 <= 4u) ? 98u : ((R2 == 5u) ? 92u : ((R2 == 6u) ? 93u : ((R2 == 7u) ? 89u : ((R2 == 8u) ? 53u : ((R2 <= 10u) ? 3u : 8u)))));
    constexpr uint BIAS_SWAR = BIAS_B * 0x01010101u;
    constexpr uint M_NIB  = 0x0F0F0F0Fu;

    const packed_uint2 pw = *reinterpret_cast<const device packed_uint2*>(w + lc.widx0);
    const uint t0w = select(pw.x, TFQ6_SEED, lc.is_l0);
    const uint t1w = select(pw.y, pw.x, lc.is_l0);
    uint u;
    if constexpr (KS_C == 8u) {
        u = (t0w << lc.off) | (t1w >> lc.roff);
    } else {
        u = (t0w << lc.off) | ((t1w >> lc.roff) & lc.lo_mask);
    }
    const uint x0  = u >> 14u;
    const uint x1  = (KS_C == 8u) ? extract_bits(u, 6u, 18u) : extract_bits(u, 8u, 18u);
    const uint rx0 = insert_bits(u >> 21u, x0, 11u, 7u);
    const uint rx1 = (KS_C == 8u)
        ? insert_bits(extract_bits(u, 13u, 11u), x1, 11u, 7u)
        : insert_bits(extract_bits(u, 15u, 11u), x1, 11u, 7u);

    const uint A0 = x0 * lc.m0a, B0 = rx0 * lc.m1a;
    const uint A1 = x1 * lc.m0b, B1 = rx1 * lc.m1b;

    uint fb0 = BIAS_SWAR, fb1 = BIAS_SWAR;
    if constexpr (F_BITS == 1u) {
        const uint fw = w[lc.fi] >> lc.f_sh;
        fb0 = (fw & 0x01010101u) * B2 + BIAS_SWAR;
        fb1 = ((fw >> 1) & 0x01010101u) * B2 + BIAS_SWAR;
    } else if constexpr (F_BITS == 2u) {
        const uint fw = w[lc.fi] >> lc.f_sh;
        const uint f0 = fw & 0x03030303u;
        const uint f1 = (fw >> 2) & 0x03030303u;
        if constexpr (B2 == 6u) {
            fb0 = f0 * 6u + BIAS_SWAR;
            fb1 = f1 * 6u + BIAS_SWAR;
        } else {
            fb0 = f0 * 10u + BIAS_SWAR;
            fb1 = f1 * 10u + BIAS_SWAR;
        }
    } else if constexpr (F_BITS == 3u) {
        const uint p0 = w[lc.fi] >> lc.f_sh;
        const uint p1 = w[lc.fi + 8u] >> lc.f_sh;
        const uint p2 = w[lc.fi + 16u] >> lc.f_sh;
        const uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
        const uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
        fb0 = f0 * 10u + BIAS_SWAR;
        fb1 = f1 * 10u + BIAS_SWAR;
    } else if constexpr (F_BITS == 4u) {
        const uint fw = w[lc.fi];
        fb0 = ((fw & 0x0F0F0F0Fu) << 2) + BIAS_SWAR;
        fb1 = (((fw >> 4) & 0x0F0F0F0Fu) << 2) + BIAS_SWAR;
    }

    const uint s0 = ((A0 & M_NIB) + (B0 & M_NIB)) + (((A0 >> 4) & M_NIB) + ((B0 >> 4) & M_NIB));
    const uint s1 = ((A1 & M_NIB) + (B1 & M_NIB)) + (((A1 >> 4) & M_NIB) + ((B1 >> 4) & M_NIB));
    uint u0, u1;
    if constexpr (A_MUL == 1u) {
        u0 = s0 + fb0;
        u1 = s1 + fb1;
    } else if constexpr (A_MUL == 2u) {
        u0 = (s0 << 1) + fb0;
        u1 = (s1 << 1) + fb1;
    } else {
        u0 = s0 * 3u + fb0;
        u1 = s1 * 3u + fb1;
    }
    return uint2(u0 ^ 0x80808080u, u1 ^ 0x80808080u);
}

// Dynamic decoder for low rates (0.5..3.0 bpw).
[[clang::noinline]] uint2 tfq6_decode_low_dyn(const device uint* w, uint r2, ushort lane) {
    const uint ks_c = (r2 <= 2u) ? (r2 << 1u) : ((r2 & 1u) ? 6u : 8u);
    const uint f_bits = (r2 <= 2u) ? 0u : ((r2 - 3u) >> 1);
    const uint w_c = ks_c << 1u;
    const uint l = uint(lane);
    const bool odd = (l & 1u) != 0u;
    const uint m0a = odd ? 0x3C6EF373u : 0x6A09E667u;
    const uint m1a = odd ? 0x1F83D9ABu : 0x510E527Fu;
    const uint m0b = odd ? 0xA54FF53Bu : 0xBB67AE85u;
    const uint m1b = odd ? 0x5BE0CD19u : 0x9B05688Du;
    const uint b0  = (32u - 18u + ks_c) + (2u * ks_c) * l;
    const uint widx = b0 >> 5;
    const uint off = b0 & 31u;
    const uint roff = (32u - off) & 31u;
    const uint t0w = select(w[(widx > 0u) ? (widx - 1u) : 0u], TFQ6_SEED, widx == 0u);
    const uint t1w = w[(f_bits > 0u) ? widx : min(widx, w_c - 1u)];
    const uint u = (t0w << off) | ((t1w >> roff) & ((off != 0u) ? 0xFFFFFFFFu : 0u));
    const uint x0 = u >> 14u;
    const uint x1 = extract_bits(u, 14u - ks_c, 18u);
    const uint rx0 = insert_bits(u >> 21u, x0, 11u, 7u);
    const uint rx1 = insert_bits(extract_bits(u, 21u - ks_c, 11u), x1, 11u, 7u);
    const uint A0 = x0 * m0a, B0 = rx0 * m1a, A1 = x1 * m0b, B1 = rx1 * m1b;
    const uint bias = ((r2 <= 4u) ? 98u : ((r2 == 5u) ? 92u : 93u)) * 0x01010101u;
    uint fb0 = bias, fb1 = bias;
    if (f_bits == 1u) {
        const uint b2 = (r2 == 5u) ? 12u : 10u;
        const uint fw = w[w_c + (l >> 2)] >> ((l & 3u) * 2u);
        fb0 = (fw & 0x01010101u) * b2 + bias;
        fb1 = ((fw >> 1) & 0x01010101u) * b2 + bias;
    }
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    const uint s0 = ((A0 & M_NIB) + (B0 & M_NIB)) + (((A0 >> 4) & M_NIB) + ((B0 >> 4) & M_NIB));
    const uint s1 = ((A1 & M_NIB) + (B1 & M_NIB)) + (((A1 >> 4) & M_NIB) + ((B1 >> 4) & M_NIB));
    return uint2((s0 + fb0) ^ 0x80808080u, (s1 + fb1) ^ 0x80808080u);
}

// Templated Ultra-Lean `cnt == 1` Inner Loop (Zero register spills, FP16 FMA!)
template <uint R2>
inline float tfq6_dot_m1_t(
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X_e,
    ushort lane
) {
    constexpr uint TW = 4u * R2;
    const float UNIT4 = TFQ6_UNIT_TBL[R2] * 4.0f;
    const Tfq6LaneConst lc = tfq6_make_lane_const<R2>(lane);
    const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(TW));
    const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
    const uint col8 = (uint(lane) & 1u) * 8u;

    float acc = 0.0f;
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(TW);
        const device half* xb = X_e + bc * 128u + col8;
        TFQ6_SUM4 hacc = TFQ6_SUM4(0.0h);
        TF_UNROLL2 for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint2 pk = tfq6_decode_adj_u2_t<R2>(wblk + ulong(tc8) * (8ul * ulong(TW)), lc);
            const ulong2 xv = *reinterpret_cast<const device ulong2*>(xb + tc8 * 16u);
            hacc = fma(half4(as_type<char4>(pk.x)), as_type<half4>(xv.x), hacc);
            hacc = fma(half4(as_type<char4>(pk.y)), as_type<half4>(xv.y), hacc);
        }
        const float bacc = (float(hacc.x) + float(hacc.y)) + (float(hacc.z) + float(hacc.w));
        acc = fma(bacc, float(sc_row[bc]) * UNIT4, acc);
    }
    return acc + simd_shuffle_xor(acc, 1);
}

inline float tfq6_dispatch_m1(
    uint r2,
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X_e,
    ushort lane
) {
    switch (r2) {
        case 7u:  return tfq6_dot_m1_t<7u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
        case 8u:  return tfq6_dot_m1_t<8u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
        case 9u:  return tfq6_dot_m1_t<9u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
        case 10u: return tfq6_dot_m1_t<10u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
        case 11u: return tfq6_dot_m1_t<11u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
        case 12u: return tfq6_dot_m1_t<12u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
        default: {
            const uint tw = 4u * r2;
            const float unit4 = TFQ6_UNIT_TBL[r2] * 4.0f;
            const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(tw));
            const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
            const uint col8 = (uint(lane) & 1u) * 8u;
            float acc = 0.0f;
            for (uint bc = bc0; bc < bc1; ++bc) {
                const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(tw);
                const device half* xb = X_e + bc * 128u + col8;
                TFQ6_SUM4 hacc = TFQ6_SUM4(0.0h);
                for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const uint2 pk = tfq6_decode_low_dyn(wblk + ulong(tc8) * (8ul * ulong(tw)), r2, lane);
                    const device half4* xp = reinterpret_cast<const device half4*>(xb + tc8 * 16u);
                    hacc = fma(half4(as_type<char4>(pk.x)), xp[0], hacc);
                    hacc = fma(half4(as_type<char4>(pk.y)), xp[1], hacc);
                }
                acc = fma((float(hacc.x) + float(hacc.y)) + (float(hacc.z) + float(hacc.w)), float(sc_row[bc]) * unit4, acc);
            }
            return acc + simd_shuffle_xor(acc, 1);
        }
    }
}


// Wave 11: Dedicated Lean 2-Token (`cnt == 2`) Core (ZERO X2/X3 register bloat!)
template <uint R2>
inline float2 tfq6_dot_m2_t(
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X0, const device half* X1,
    ushort lane
) {
    constexpr uint TW = 4u * R2;
    const float UNIT4 = TFQ6_UNIT_TBL[R2] * 4.0f;
    const Tfq6LaneConst lc = tfq6_make_lane_const<R2>(lane);
    const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(TW));
    const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
    const uint col8 = (uint(lane) & 1u) * 8u;
    float2 acc = float2(0.0f);
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(TW);
        const uint xoff = bc * 128u + col8;
        TFQ6_SUM4 h0 = TFQ6_SUM4(0.0h), h1 = TFQ6_SUM4(0.0h);
        TF_UNROLL2 for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint2 pk = tfq6_decode_adj_u2_t<R2>(wblk + ulong(tc8) * (8ul * ulong(TW)), lc);
            const half4 w0 = half4(as_type<char4>(pk.x));
            const half4 w1 = half4(as_type<char4>(pk.y));
            const uint co = xoff + tc8 * 16u;
            const ulong2 xv0 = *reinterpret_cast<const device ulong2*>(X0 + co);
            const ulong2 xv1 = *reinterpret_cast<const device ulong2*>(X1 + co);
            h0 = fma(w1, as_type<half4>(xv0.y), fma(w0, as_type<half4>(xv0.x), h0));
            h1 = fma(w1, as_type<half4>(xv1.y), fma(w0, as_type<half4>(xv1.x), h1));
        }
        const float su_sc = float(sc_row[bc]) * UNIT4;
        acc.x = fma((float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), su_sc, acc.x);
        acc.y = fma((float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), su_sc, acc.y);
    }
    return acc + simd_shuffle_xor(acc, 1);
}

inline float2 tfq6_dispatch_m2(
    uint r2,
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X0, const device half* X1,
    ushort lane
) {
    switch (r2) {
        case 7u:  return tfq6_dot_m2_t<7u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        case 8u:  return tfq6_dot_m2_t<8u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        case 9u:  return tfq6_dot_m2_t<9u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        case 10u: return tfq6_dot_m2_t<10u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        case 11u: return tfq6_dot_m2_t<11u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        case 12u: return tfq6_dot_m2_t<12u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        default: {
            const uint tw = 4u * r2;
            const float unit4 = TFQ6_UNIT_TBL[r2] * 4.0f;
            const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(tw));
            const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
            const uint col8 = (uint(lane) & 1u) * 8u;
            float2 acc = float2(0.0f);
            for (uint bc = bc0; bc < bc1; ++bc) {
                const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(tw);
                const uint xoff = bc * 128u + col8;
                TFQ6_SUM4 h0 = TFQ6_SUM4(0.0h), h1 = TFQ6_SUM4(0.0h);
                for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const uint2 pk = tfq6_decode_low_dyn(wblk + ulong(tc8) * (8ul * ulong(tw)), r2, lane);
                    const half4 w0 = half4(as_type<char4>(pk.x));
                    const half4 w1 = half4(as_type<char4>(pk.y));
                    const uint co = xoff + tc8 * 16u;
                    const device half4* p0 = reinterpret_cast<const device half4*>(X0 + co);
                    const device half4* p1 = reinterpret_cast<const device half4*>(X1 + co);
                    h0 = fma(w1, p0[1], fma(w0, p0[0], h0));
                    h1 = fma(w1, p1[1], fma(w0, p1[0], h1));
                }
                const float su_sc = float(sc_row[bc]) * unit4;
                acc.x = fma((float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), su_sc, acc.x);
                acc.y = fma((float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), su_sc, acc.y);
            }
            return acc + simd_shuffle_xor(acc, 1);
        }
    }
}

// Templated Multi-Token (`cnt >= 2`: fast lean n_tok==2 path + 3..4 path!)
template <uint R2>
inline float4 tfq6_dot_multi_t(
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X0, const device half* X1,
    const device half* X2, const device half* X3,
    uint n_tok,
    ushort lane
) {
    constexpr uint TW = 4u * R2;
    const float UNIT4 = TFQ6_UNIT_TBL[R2] * 4.0f;
    const Tfq6LaneConst lc = tfq6_make_lane_const<R2>(lane);
    const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(TW));
    const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
    const uint col8 = (uint(lane) & 1u) * 8u;

    if (n_tok == 2u) {
        const float2 a2 = tfq6_dot_m2_t<R2>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        return float4(a2.x, a2.y, 0.0f, 0.0f);
    }
    if (n_tok == 3u) {
        float3 acc = float3(0.0f);
        for (uint bc = bc0; bc < bc1; ++bc) {
            const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(TW);
            const uint xoff = bc * 128u + col8;
            TFQ6_SUM4 h0 = TFQ6_SUM4(0.0h), h1 = TFQ6_SUM4(0.0h), h2 = TFQ6_SUM4(0.0h);
            TF_UNROLL2 for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const uint2 pk = tfq6_decode_adj_u2_t<R2>(wblk + ulong(tc8) * (8ul * ulong(TW)), lc);
                const half4 w0 = half4(as_type<char4>(pk.x));
                const half4 w1 = half4(as_type<char4>(pk.y));
                const uint co = xoff + tc8 * 16u;
                const ulong2 xv0 = *reinterpret_cast<const device ulong2*>(X0 + co);
                const ulong2 xv1 = *reinterpret_cast<const device ulong2*>(X1 + co);
                const ulong2 xv2 = *reinterpret_cast<const device ulong2*>(X2 + co);
                h0 = fma(w1, as_type<half4>(xv0.y), fma(w0, as_type<half4>(xv0.x), h0));
                h1 = fma(w1, as_type<half4>(xv1.y), fma(w0, as_type<half4>(xv1.x), h1));
                h2 = fma(w1, as_type<half4>(xv2.y), fma(w0, as_type<half4>(xv2.x), h2));
            }
            const float su_sc = float(sc_row[bc]) * UNIT4;
            acc.x = fma((float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), su_sc, acc.x);
            acc.y = fma((float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), su_sc, acc.y);
            acc.z = fma((float(h2.x) + float(h2.y)) + (float(h2.z) + float(h2.w)), su_sc, acc.z);
        }
        acc += simd_shuffle_xor(acc, 1);
        return float4(acc.x, acc.y, acc.z, 0.0f);
    }
    if (n_tok == 1u) {
        const float a0 = tfq6_dot_m1_t<R2>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, lane);
        return float4(a0, 0.0f, 0.0f, 0.0f);
    }

    // n_tok == 4u: branchless TF_UNROLL2 + parallel 128-bit ulong2 loads!
    float4 acc = float4(0.0f);
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(TW);
        const uint xoff = bc * 128u + col8;
        TFQ6_SUM4 h0 = TFQ6_SUM4(0.0h), h1 = TFQ6_SUM4(0.0h), h2 = TFQ6_SUM4(0.0h), h3 = TFQ6_SUM4(0.0h);
        TF_UNROLL2 for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint2 pk = tfq6_decode_adj_u2_t<R2>(wblk + ulong(tc8) * (8ul * ulong(TW)), lc);
            const half4 w0 = half4(as_type<char4>(pk.x));
            const half4 w1 = half4(as_type<char4>(pk.y));
            const uint co = xoff + tc8 * 16u;
            const ulong2 xv0 = *reinterpret_cast<const device ulong2*>(X0 + co);
            const ulong2 xv1 = *reinterpret_cast<const device ulong2*>(X1 + co);
            const ulong2 xv2 = *reinterpret_cast<const device ulong2*>(X2 + co);
            const ulong2 xv3 = *reinterpret_cast<const device ulong2*>(X3 + co);
            h0 = fma(w1, as_type<half4>(xv0.y), fma(w0, as_type<half4>(xv0.x), h0));
            h1 = fma(w1, as_type<half4>(xv1.y), fma(w0, as_type<half4>(xv1.x), h1));
            h2 = fma(w1, as_type<half4>(xv2.y), fma(w0, as_type<half4>(xv2.x), h2));
            h3 = fma(w1, as_type<half4>(xv3.y), fma(w0, as_type<half4>(xv3.x), h3));
        }
        const float su_sc = float(sc_row[bc]) * UNIT4;
        acc.x = fma((float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), su_sc, acc.x);
        acc.y = fma((float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), su_sc, acc.y);
        acc.z = fma((float(h2.x) + float(h2.y)) + (float(h2.z) + float(h2.w)), su_sc, acc.z);
        acc.w = fma((float(h3.x) + float(h3.y)) + (float(h3.z) + float(h3.w)), su_sc, acc.w);
    }
    return acc + simd_shuffle_xor(acc, 1);
}

inline float4 tfq6_dispatch_multi(
    uint r2,
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X0, const device half* X1,
    const device half* X2, const device half* X3,
    uint n_tok,
    ushort lane
) {
    switch (r2) {
        case 7u:  return tfq6_dot_multi_t<7u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        case 8u:  return tfq6_dot_multi_t<8u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        case 9u:  return tfq6_dot_multi_t<9u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        case 10u: return tfq6_dot_multi_t<10u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        case 11u: return tfq6_dot_multi_t<11u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        case 12u: return tfq6_dot_multi_t<12u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        default: {
            const uint tw = 4u * r2;
            const float unit4 = TFQ6_UNIT_TBL[r2] * 4.0f;
            const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(tw));
            const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
            const uint col8 = (uint(lane) & 1u) * 8u;
            float4 acc = float4(0.0f);
            for (uint bc = bc0; bc < bc1; ++bc) {
                const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(tw);
                const uint xoff = bc * 128u + col8;
                TFQ6_SUM4 h0 = TFQ6_SUM4(0.0h), h1 = TFQ6_SUM4(0.0h), h2 = TFQ6_SUM4(0.0h), h3 = TFQ6_SUM4(0.0h);
                for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const uint2 pk = tfq6_decode_low_dyn(wblk + ulong(tc8) * (8ul * ulong(tw)), r2, lane);
                    const half4 w0 = half4(as_type<char4>(pk.x));
                    const half4 w1 = half4(as_type<char4>(pk.y));
                    const uint co = xoff + tc8 * 16u;
                    const device half4* p0 = reinterpret_cast<const device half4*>(X0 + co);
                    h0 = fma(w1, p0[1], fma(w0, p0[0], h0));
                    if (n_tok > 1u) { const device half4* p1 = reinterpret_cast<const device half4*>(X1 + co); h1 = fma(w1, p1[1], fma(w0, p1[0], h1)); }
                    if (n_tok > 2u) { const device half4* p2 = reinterpret_cast<const device half4*>(X2 + co); h2 = fma(w1, p2[1], fma(w0, p2[0], h2)); }
                    if (n_tok > 3u) { const device half4* p3 = reinterpret_cast<const device half4*>(X3 + co); h3 = fma(w1, p3[1], fma(w0, p3[0], h3)); }
                }
                const float su_sc = float(sc_row[bc]) * unit4;
                acc.x = fma((float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), su_sc, acc.x);
                if (n_tok > 1u) acc.y = fma((float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), su_sc, acc.y);
                if (n_tok > 2u) acc.z = fma((float(h2.x) + float(h2.y)) + (float(h2.z) + float(h2.w)), su_sc, acc.z);
                if (n_tok > 3u) acc.w = fma((float(h3.x) + float(h3.y)) + (float(h3.z) + float(h3.w)), su_sc, acc.w);
            }
            return acc + simd_shuffle_xor(acc, 1);
        }
    }
}

// KERNEL 1: In-Register 32-Lane FWHT-128 Input Prep (Zero TG SRAM, 1/4 pre-scale) Grid: (n_bc = K/128, max_slots
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_prep_x(
    const device bfloat*         hn2     [[buffer(0)]],
    const device uint*           slots   [[buffer(1)]],
    const device uint*           nslots  [[buffer(2)]],
    const device uint*           pairs   [[buffer(3)]],
    const device Tfq6ExpertDesc* descs   [[buffer(4)]],
    const device half*           su_sv   [[buffer(5)]],
    device half*                 x_rot_g [[buffer(6)]],
    device half*                 x_rot_u [[buffer(7)]],
    constant Tfq6MoeArgs&        a       [[buffer(8)]],
    uint3 gid   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.y;
    if (slot >= nslots[0]) return;
    const uint bc = gid.x;
    const uint c0 = bc * 128u;
    if (c0 >= a.K) return;

    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq6ExpertDesc d = descs[e];

    float4 sg = float4(1.0f);
    if (d.g_su_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.g_su_off + c0;
        sg = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    const bool shared_su = (d.flags & 1u) != 0u;
    float4 su = shared_su ? sg : float4(1.0f);
    if (!shared_su && d.u_su_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.u_su_off + c0;
        su = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }

    for (uint j = 0u; j < cnt; ++j) {
        const uint pos = start + j;
        const uint row = pairs[pos] / a.topk;
        const device bfloat* src = hn2 + ulong(row) * ulong(a.K) + c0;
        const float4 xraw = float4(float(src[lane]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
        float4 vg = xraw * sg;
        if ((d.flags & 2u) != 0u) tfq6_prep_a8_simd4(vg, lane);
        else tfq6_fwht128_simd4(vg, lane, TFQ6_FWHT_SCALE_Q4);
        device half* dg = x_rot_g + ulong(pos) * ulong(a.K) + c0;
        dg[lane]       = half(clamp(vg.x, -65504.0f, 65504.0f));
        dg[lane + 32u] = half(clamp(vg.y, -65504.0f, 65504.0f));
        dg[lane + 64u] = half(clamp(vg.z, -65504.0f, 65504.0f));
        dg[lane + 96u] = half(clamp(vg.w, -65504.0f, 65504.0f));
        if (!shared_su) {
            float4 vu = xraw * su;
            if ((d.flags & 4u) != 0u) tfq6_prep_a8_simd4(vu, lane);
            else tfq6_fwht128_simd4(vu, lane, TFQ6_FWHT_SCALE_Q4);
            device half* du = x_rot_u + ulong(pos) * ulong(a.K) + c0;
            du[lane]       = half(clamp(vu.x, -65504.0f, 65504.0f));
            du[lane + 32u] = half(clamp(vu.y, -65504.0f, 65504.0f));
            du[lane + 64u] = half(clamp(vu.z, -65504.0f, 65504.0f));
            du[lane + 96u] = half(clamp(vu.w, -65504.0f, 65504.0f));
        }
    }
}
