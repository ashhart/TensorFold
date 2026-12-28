// Zero-barrier register-shuffle M=1 FITQ 2.0 GEMV for all 16 codes (appended after fitq2_nax_common.metal).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct Q4Fq2GemvAddr {
    ushort ja, jna, jb, jnb;
    uint ra, sra, rb, srb;
    uint k0a, k1a, k0b, k1b;
};

template <uint WC, uint KS>
inline Q4Fq2GemvAddr q4_fq2_gemv_addr(uint rn, uint hk) {
    Q4Fq2GemvAddr a;
    constexpr uint NB = WC << 5u;
    const uint sa = hk << 1u, sb = sa | 1u;
    const uint ea = (4u * rn + sa + 1u) * KS;
    const uint ba = (ea >= 32u) ? (ea - 32u) : (ea + NB - 32u);
    a.ja = ushort(ba >> 5u); a.jna = ushort((uint(a.ja) + 1u == WC) ? 0u : (uint(a.ja) + 1u));
    a.ra = ba & 31u; a.sra = (32u - a.ra) & 31u;
    const uint eb = (4u * rn + sb + 1u) * KS;
    const uint bb = (eb >= 32u) ? (eb - 32u) : (eb + NB - 32u);
    a.jb = ushort(bb >> 5u); a.jnb = ushort((uint(a.jb) + 1u == WC) ? 0u : (uint(a.jb) + 1u));
    a.rb = bb & 31u; a.srb = (32u - a.rb) & 31u;
    a.k0a = q4_fq2_k0[sa]; a.k1a = q4_fq2_k1[sa];
    a.k0b = q4_fq2_k0[sb]; a.k1b = q4_fq2_k1[sb];
    return a;
}

template <uint CODE>
inline uint q4_fq2_coarse_eval(uint x, uint k0, uint k1) {
    if constexpr (CODE == 9u || CODE == 13u) x &= 0x00FFFFFFu;
    const uint a = x * k0;
    uint c = a - 15u * ((a >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE == 6u || CODE == 7u || CODE == 10u || CODE == 11u || CODE == 12u || CODE == 13u) {
        c += (x * k1) & 0x0F0F0F0Fu;
    } else if constexpr (CODE == 14u) {
        const uint b = x * k1;
        c += b - 15u * ((b >> 4u) & 0x0F0F0F0Fu);
    }
    return c;
}

inline uint q4_fq2_fine3_reg(uint u0, uint u1, uint u2, uint rem) {
    switch (rem) {
        case 0u: return u0 & 0x07070707u;
        case 1u: return (u0 >> 3u) & 0x07070707u;
        case 2u: return u1 & 0x07070707u;
        case 3u: return (u1 >> 3u) & 0x07070707u;
        case 4u: return u2 & 0x07070707u;
        case 5u: return (u2 >> 3u) & 0x07070707u;
        case 6u: return ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        default: return ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    }
}

// Evaluates 32 output rows (N-pair: t0 -> acc0, t1 -> acc1) over `steps` K-tiles with 0 TG SRAM & 0 barriers.
template <uint CODE, typename XPtr>
inline void q4_fq2_gemv_m1_kloop(
    const device uint* r0, XPtr x_base, uint steps, ushort lane, thread float& acc0, thread float& acc1
) {
    constexpr uint W = q4_fq2_code_w<CODE>();
    constexpr uint PAIR_W = 2u * W;
    constexpr float CEN = q4_fq2_code_c<CODE>();
    const float4 c4 = float4(CEN);
    const uint rn = uint(lane) >> 1u, hk = uint(lane) & 1u;
    const uint sa = hk << 1u, sb = sa | 1u;
    XPtr xp = x_base + (hk << 3u);
    if constexpr (CODE == 15u) {
        const uint ia = (rn << 2u) | sa, ib = (rn << 2u) | sb;
        for (uint step = 0u; step < steps; ++step) {
            const float4 xa = float4(q4_fq2_load_h4(xp)), xb = float4(q4_fq2_load_h4(xp + 4u));
            xp += 16u;
            acc0 += dot(float4(as_type<uchar4>(r0[ia])) - c4, xa) + dot(float4(as_type<uchar4>(r0[ib])) - c4, xb);
            acc1 += dot(float4(as_type<uchar4>(r0[64u + ia])) - c4, xa) + dot(float4(as_type<uchar4>(r0[64u + ib])) - c4, xb);
            r0 += 128u;
        }
        return;
    }
    const Q4Fq2GemvAddr ad = q4_fq2_gemv_addr<q4_fq2_code_wc<CODE>(), q4_fq2_code_ks<CODE>()>(rn, hk);
    const ushort p_lane = ushort((rn + 15u) & 15u), c_lane = ushort(rn);
    const uint sh_a = (hk == 0u) ? 8u : 24u, sr_a = 32u - sh_a;
    const uint k0a = ad.k0a, k1a = ad.k1a, k0b = ad.k0b, k1b = ad.k1b;
    if constexpr (CODE == 10u) {
        const ushort f_lane = ushort(16u + rn);
        const uint fsh_a = sa << 1u, fsh_b = sb << 1u;
        auto eval_fq4 = [&](uint w0, uint w1, float4 xa, float4 xb) {
            const uint p0 = simd_shuffle(w0, p_lane), c0 = simd_shuffle(w0, c_lane);
            const uint p1 = simd_shuffle(w1, p_lane), c1 = simd_shuffle(w1, c_lane);
            const uint f0 = simd_shuffle(w0, f_lane), f1 = simd_shuffle(w1, f_lane);
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            const uint wa0 = q4_fq2_coarse_eval<10u>(xa0, k0a, k1a) + (((f0 >> fsh_a) & 0x03030303u) << 2u);
            const uint wb0 = q4_fq2_coarse_eval<10u>(xb0, k0b, k1b) + (((f0 >> fsh_b) & 0x03030303u) << 2u);
            const uint wa1 = q4_fq2_coarse_eval<10u>(xa1, k0a, k1a) + (((f1 >> fsh_a) & 0x03030303u) << 2u);
            const uint wb1 = q4_fq2_coarse_eval<10u>(xb1, k0b, k1b) + (((f1 >> fsh_b) & 0x03030303u) << 2u);
            acc0 += dot(float4(as_type<uchar4>(wa0)) - c4, xa) + dot(float4(as_type<uchar4>(wb0)) - c4, xb);
            acc1 += dot(float4(as_type<uchar4>(wa1)) - c4, xa) + dot(float4(as_type<uchar4>(wb1)) - c4, xb);
        };
        uint step = 0u;
        for (; step + 1u < steps; step += 2u) {
            const float4 xa0 = float4(q4_fq2_load_h4(xp)), xb0 = float4(q4_fq2_load_h4(xp + 4u));
            const float4 xa1 = float4(q4_fq2_load_h4(xp + 16u)), xb1 = float4(q4_fq2_load_h4(xp + 20u));
            const uint w0a = r0[lane], w1a = r0[32u + lane], w0b = r0[64u + lane], w1b = r0[96u + lane];
            xp += 32u; r0 += 128u;
            eval_fq4(w0a, w1a, xa0, xb0);
            eval_fq4(w0b, w1b, xa1, xb1);
        }
        if (step < steps) eval_fq4(r0[lane], r0[32u + lane], float4(q4_fq2_load_h4(xp)), float4(q4_fq2_load_h4(xp + 4u)));
        return;
    }
    if constexpr (CODE == 14u) {
        const ushort p1_lane = ushort(16u + uint(p_lane)), c1_lane = ushort(16u + uint(c_lane));
        const ushort f0_lo_l = ushort((uint(lane) + 16u) & 31u), f0_hi_l = ushort(uint(lane) & 15u);
        auto eval_fq6 = [&](uint w0, uint w1, uint w2, float4 xa, float4 xb) {
            const uint p0 = simd_shuffle(w0, p_lane), c0 = simd_shuffle(w0, c_lane);
            const uint p1 = simd_shuffle(w1, p1_lane), c1 = simd_shuffle(w1, c1_lane);
            const uint fw0_lo = simd_shuffle(w0, f0_lo_l), fw0_hi = simd_shuffle(w1, f0_hi_l);
            const uint fw0 = (lane < 16u) ? fw0_lo : fw0_hi;
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            const uint wa0 = 3u * q4_fq2_coarse_eval<14u>(xa0, k0a, k1a) + ((fw0 & 0x0F0F0F0Fu) << 2u);
            const uint wb0 = 3u * q4_fq2_coarse_eval<14u>(xb0, k0b, k1b) + (((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u);
            const uint wa1 = 3u * q4_fq2_coarse_eval<14u>(xa1, k0a, k1a) + ((w2 & 0x0F0F0F0Fu) << 2u);
            const uint wb1 = 3u * q4_fq2_coarse_eval<14u>(xb1, k0b, k1b) + (((w2 >> 4u) & 0x0F0F0F0Fu) << 2u);
            acc0 += dot(float4(as_type<uchar4>(wa0)) - c4, xa) + dot(float4(as_type<uchar4>(wb0)) - c4, xb);
            acc1 += dot(float4(as_type<uchar4>(wa1)) - c4, xa) + dot(float4(as_type<uchar4>(wb1)) - c4, xb);
        };
        uint step = 0u;
        for (; step + 1u < steps; step += 2u) {
            const float4 xa0 = float4(q4_fq2_load_h4(xp)), xb0 = float4(q4_fq2_load_h4(xp + 4u));
            const float4 xa1 = float4(q4_fq2_load_h4(xp + 16u)), xb1 = float4(q4_fq2_load_h4(xp + 20u));
            const uint w0a = r0[lane], w1a = r0[32u + lane], w2a = r0[64u + lane];
            const uint w0b = r0[96u + lane], w1b = r0[128u + lane], w2b = r0[160u + lane];
            xp += 32u; r0 += 192u;
            eval_fq6(w0a, w1a, w2a, xa0, xb0);
            eval_fq6(w0b, w1b, w2b, xa1, xb1);
        }
        if (step < steps) eval_fq6(r0[lane], r0[32u + lane], r0[64u + lane], float4(q4_fq2_load_h4(xp)), float4(q4_fq2_load_h4(xp + 4u)));
        return;
    }
    for (uint step = 0u; step < steps; ++step) {
        const float4 xa = float4(q4_fq2_load_h4(xp)), xb = float4(q4_fq2_load_h4(xp + 4u));
        xp += 16u;
        uint wa0 = 0u, wb0 = 0u, wa1 = 0u, wb1 = 0u;
        if constexpr (CODE == 6u) {
            const uint raw = r0[lane];
            const uint p0 = simd_shuffle(raw, p_lane), c0 = simd_shuffle(raw, c_lane);
            const uint p1 = simd_shuffle(raw, ushort(16u + uint(p_lane))), c1 = simd_shuffle(raw, ushort(16u + uint(c_lane)));
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            wa0 = q4_fq2_coarse_eval<6u>(xa0, k0a, k1a); wb0 = q4_fq2_coarse_eval<6u>(xb0, k0b, k1b);
            wa1 = q4_fq2_coarse_eval<6u>(xa1, k0a, k1a); wb1 = q4_fq2_coarse_eval<6u>(xb1, k0b, k1b);
        } else if constexpr (CODE == 7u) {
            const uint w0 = (lane < 20u) ? r0[lane] : 0u, w1 = (lane < 20u) ? r0[20u + lane] : 0u;
            auto win = [&](uint reg, ushort j, ushort jn, uint r, uint sr) -> uint {
                const uint a = simd_shuffle(reg, j);
                return (r == 0u) ? a : ((a << r) | (simd_shuffle(reg, jn) >> sr));
            };
            wa0 = q4_fq2_coarse_eval<7u>(win(w0, ad.ja, ad.jna, ad.ra, ad.sra), k0a, k1a);
            wb0 = q4_fq2_coarse_eval<7u>(win(w0, ad.jb, ad.jnb, ad.rb, ad.srb), k0b, k1b);
            wa1 = q4_fq2_coarse_eval<7u>(win(w1, ad.ja, ad.jna, ad.ra, ad.sra), k0a, k1a);
            wb1 = q4_fq2_coarse_eval<7u>(win(w1, ad.jb, ad.jnb, ad.rb, ad.srb), k0b, k1b);
        } else if constexpr (CODE == 8u) {
            const uint w0 = (lane < 24u) ? r0[lane] : 0u, w1 = (lane < 24u) ? r0[24u + lane] : 0u;
            const uint p0 = simd_shuffle(w0, p_lane), c0 = simd_shuffle(w0, c_lane);
            const uint p1 = simd_shuffle(w1, p_lane), c1 = simd_shuffle(w1, c_lane);
            const ushort f_lane = ushort(16u + (rn >> 1u));
            const uint f0 = simd_shuffle(w0, f_lane), f1 = simd_shuffle(w1, f_lane);
            const uint fsh_a = ((rn & 1u) << 2u) | sa, fsh_b = fsh_a | 1u;
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            wa0 = q4_fq2_coarse_eval<8u>(xa0, k0a, k1a) + (((f0 >> fsh_a) & 0x01010101u) << 3u);
            wb0 = q4_fq2_coarse_eval<8u>(xb0, k0b, k1b) + (((f0 >> fsh_b) & 0x01010101u) << 3u);
            wa1 = q4_fq2_coarse_eval<8u>(xa1, k0a, k1a) + (((f1 >> fsh_a) & 0x01010101u) << 3u);
            wb1 = q4_fq2_coarse_eval<8u>(xb1, k0b, k1b) + (((f1 >> fsh_b) & 0x01010101u) << 3u);
        } else if constexpr (CODE == 9u) {
            const uint w0 = (lane < 28u) ? r0[lane] : 0u, w1 = (lane < 28u) ? r0[28u + lane] : 0u;
            auto win = [&](uint reg, ushort j, ushort jn, uint r, uint sr) -> uint {
                const uint a = simd_shuffle(reg, j);
                return (r == 0u) ? a : ((a << r) | (simd_shuffle(reg, jn) >> sr));
            };
            const ushort f_lane = ushort(12u + rn);
            const uint f0 = simd_shuffle(w0, f_lane), f1 = simd_shuffle(w1, f_lane);
            const uint fsh_a = sa << 1u, fsh_b = sb << 1u;
            wa0 = q4_fq2_coarse_eval<9u>(win(w0, ad.ja, ad.jna, ad.ra, ad.sra), k0a, k1a) + (((f0 >> fsh_a) & 0x03030303u) << 2u);
            wb0 = q4_fq2_coarse_eval<9u>(win(w0, ad.jb, ad.jnb, ad.rb, ad.srb), k0b, k1b) + (((f0 >> fsh_b) & 0x03030303u) << 2u);
            wa1 = q4_fq2_coarse_eval<9u>(win(w1, ad.ja, ad.jna, ad.ra, ad.sra), k0a, k1a) + (((f1 >> fsh_a) & 0x03030303u) << 2u);
            wb1 = q4_fq2_coarse_eval<9u>(win(w1, ad.jb, ad.jnb, ad.rb, ad.srb), k0b, k1b) + (((f1 >> fsh_b) & 0x03030303u) << 2u);
        } else {
            const uint cw0 = (lane < 16u) ? r0[lane] : 0u, fw0 = (lane < 24u) ? r0[16u + lane] : 0u;
            const uint cw1 = (lane < 16u) ? r0[40u + lane] : 0u, fw1 = (lane < 24u) ? r0[56u + lane] : 0u;
            const uint p0 = simd_shuffle(cw0, p_lane), c0 = simd_shuffle(cw0, c_lane);
            const uint p1 = simd_shuffle(cw1, p_lane), c1 = simd_shuffle(cw1, c_lane);
            const ushort g = ushort(3u * (rn >> 1u));
            const uint u00 = simd_shuffle(fw0, g), u01 = simd_shuffle(fw0, ushort(g + 1u)), u02 = simd_shuffle(fw0, ushort(g + 2u));
            const uint u10 = simd_shuffle(fw1, g), u11 = simd_shuffle(fw1, ushort(g + 1u)), u12 = simd_shuffle(fw1, ushort(g + 2u));
            const uint rem_a = ((rn & 1u) << 2u) | sa, rem_b = rem_a | 1u;
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            wa0 = 4u * q4_fq2_coarse_eval<12u>(xa0, k0a, k1a) + 7u * q4_fq2_fine3_reg(u00, u01, u02, rem_a);
            wb0 = 4u * q4_fq2_coarse_eval<12u>(xb0, k0b, k1b) + 7u * q4_fq2_fine3_reg(u00, u01, u02, rem_b);
            wa1 = 4u * q4_fq2_coarse_eval<12u>(xa1, k0a, k1a) + 7u * q4_fq2_fine3_reg(u10, u11, u12, rem_a);
            wb1 = 4u * q4_fq2_coarse_eval<12u>(xb1, k0b, k1b) + 7u * q4_fq2_fine3_reg(u10, u11, u12, rem_b);
        }
        r0 += PAIR_W;
        acc0 += dot(float4(as_type<uchar4>(wa0)) - c4, xa) + dot(float4(as_type<uchar4>(wb0)) - c4, xb);
        acc1 += dot(float4(as_type<uchar4>(wa1)) - c4, xa) + dot(float4(as_type<uchar4>(wb1)) - c4, xb);
    }
}

// Compact low-register M=1 dispatcher for mixed 2..4 bpw MoE layers (codes 6,7,8,9,10 only, 0 register spill).
template <typename XPtr>
inline void q4_fq2_gemv_m1_low4(
    uint code, const device uint* r0, XPtr x_base, uint steps, ushort lane, thread float& acc0, thread float& acc1
) {
    const uint rn = uint(lane) >> 1u, hk = uint(lane) & 1u;
    const uint sa = hk << 1u, sb = sa | 1u;
    const ushort p_lane = ushort((rn + 15u) & 15u), c_lane = ushort(rn);
    const uint sh_a = (hk == 0u) ? 8u : 24u, sr_a = 32u - sh_a;
    const uint k0a = q4_fq2_k0[sa], k1a = q4_fq2_k1[sa], k0b = q4_fq2_k0[sb], k1b = q4_fq2_k1[sb];
    XPtr xp = x_base + (hk << 3u);
    if (code == 8u) {
        const float4 c4 = float4(19.0f);
        const ushort f_lane = ushort(16u + (rn >> 1u));
        const uint fsh_a = ((rn & 1u) << 2u) | sa, fsh_b = fsh_a | 1u;
        for (uint step = 0u; step < steps; ++step) {
            const float4 xa = float4(q4_fq2_load_h4(xp)), xb = float4(q4_fq2_load_h4(xp + 4u));
            const uint w0 = (lane < 24u) ? r0[lane] : 0u, w1 = (lane < 24u) ? r0[24u + lane] : 0u;
            xp += 16u; r0 += 48u;
            const uint p0 = simd_shuffle(w0, p_lane), c0 = simd_shuffle(w0, c_lane), f0 = simd_shuffle(w0, f_lane);
            const uint p1 = simd_shuffle(w1, p_lane), c1 = simd_shuffle(w1, c_lane), f1 = simd_shuffle(w1, f_lane);
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            const uint wa0 = q4_fq2_coarse_eval<8u>(xa0, k0a, k1a) + (((f0 >> fsh_a) & 0x01010101u) << 3u);
            const uint wb0 = q4_fq2_coarse_eval<8u>(xb0, k0b, k1b) + (((f0 >> fsh_b) & 0x01010101u) << 3u);
            const uint wa1 = q4_fq2_coarse_eval<8u>(xa1, k0a, k1a) + (((f1 >> fsh_a) & 0x01010101u) << 3u);
            const uint wb1 = q4_fq2_coarse_eval<8u>(xb1, k0b, k1b) + (((f1 >> fsh_b) & 0x01010101u) << 3u);
            acc0 += dot(float4(as_type<uchar4>(wa0)) - c4, xa) + dot(float4(as_type<uchar4>(wb0)) - c4, xb);
            acc1 += dot(float4(as_type<uchar4>(wa1)) - c4, xa) + dot(float4(as_type<uchar4>(wb1)) - c4, xb);
        }
    } else if (code == 7u) {
        q4_fq2_gemv_m1_kloop<7u>(r0, x_base, steps, lane, acc0, acc1);
    } else if (code == 9u) {
        q4_fq2_gemv_m1_kloop<9u>(r0, x_base, steps, lane, acc0, acc1);
    } else if (code == 6u) {
        q4_fq2_gemv_m1_kloop<6u>(r0, x_base, steps, lane, acc0, acc1);
    } else {
        const float4 c4 = float4(28.5f);
        const ushort f_lane = ushort(16u + rn);
        const uint fsh_a = sa << 1u, fsh_b = sb << 1u;
        for (uint step = 0u; step < steps; ++step) {
            const float4 xa = float4(q4_fq2_load_h4(xp)), xb = float4(q4_fq2_load_h4(xp + 4u));
            const uint w0 = r0[lane], w1 = r0[32u + lane];
            xp += 16u; r0 += 64u;
            const uint p0 = simd_shuffle(w0, p_lane), c0 = simd_shuffle(w0, c_lane), f0 = simd_shuffle(w0, f_lane);
            const uint p1 = simd_shuffle(w1, p_lane), c1 = simd_shuffle(w1, c_lane), f1 = simd_shuffle(w1, f_lane);
            const uint xa0 = (p0 << sh_a) | (c0 >> sr_a), xb0 = (hk == 0u) ? ((p0 << 16u) | (c0 >> 16u)) : c0;
            const uint xa1 = (p1 << sh_a) | (c1 >> sr_a), xb1 = (hk == 0u) ? ((p1 << 16u) | (c1 >> 16u)) : c1;
            const uint wa0 = q4_fq2_coarse_eval<10u>(xa0, k0a, k1a) + (((f0 >> fsh_a) & 0x03030303u) << 2u);
            const uint wb0 = q4_fq2_coarse_eval<10u>(xb0, k0b, k1b) + (((f0 >> fsh_b) & 0x03030303u) << 2u);
            const uint wa1 = q4_fq2_coarse_eval<10u>(xa1, k0a, k1a) + (((f1 >> fsh_a) & 0x03030303u) << 2u);
            const uint wb1 = q4_fq2_coarse_eval<10u>(xb1, k0b, k1b) + (((f1 >> fsh_b) & 0x03030303u) << 2u);
            acc0 += dot(float4(as_type<uchar4>(wa0)) - c4, xa) + dot(float4(as_type<uchar4>(wb0)) - c4, xb);
            acc1 += dot(float4(as_type<uchar4>(wa1)) - c4, xa) + dot(float4(as_type<uchar4>(wb1)) - c4, xb);
        }
    }
}

template <typename XPtr>
inline void q4_fq2_gemv_m1_dispatch(
    uint code, uint words, const device uint* r0, XPtr x_base, uint steps, ushort lane,
    thread float& acc0, thread float& acc1
) {
    switch (code) {
        case 6u:  q4_fq2_gemv_m1_kloop<6u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 7u:  q4_fq2_gemv_m1_kloop<7u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 8u:  q4_fq2_gemv_m1_kloop<8u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 9u:  q4_fq2_gemv_m1_kloop<9u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 10u: q4_fq2_gemv_m1_kloop<10u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 12u: q4_fq2_gemv_m1_kloop<12u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 14u: q4_fq2_gemv_m1_kloop<14u>(r0, x_base, steps, lane, acc0, acc1); break;
        case 15u: q4_fq2_gemv_m1_kloop<15u>(r0, x_base, steps, lane, acc0, acc1); break;
        default: {
            const uint rn = uint(lane) >> 1u, hk = uint(lane) & 1u, sa = hk << 1u, sb = sa | 1u;
            const float4 c4 = float4(q4_fq2_centre[code]);
            const uint pair_w = 2u * words;
            XPtr xp = x_base + (hk << 3u);
            for (uint step = 0u; step < steps; ++step) {
                const float4 xa = float4(q4_fq2_load_h4(xp)), xb = float4(q4_fq2_load_h4(xp + 4u));
                xp += 16u;
                const uint wa0 = q4_fq2_step_gen(r0, code, rn, sa), wb0 = q4_fq2_step_gen(r0, code, rn, sb);
                const uint wa1 = q4_fq2_step_gen(r0 + words, code, rn, sa), wb1 = q4_fq2_step_gen(r0 + words, code, rn, sb);
                r0 += pair_w;
                acc0 += dot(float4(as_type<uchar4>(wa0)) - c4, xa) + dot(float4(as_type<uchar4>(wb0)) - c4, xb);
                acc1 += dot(float4(as_type<uchar4>(wa1)) - c4, xa) + dot(float4(as_type<uchar4>(wb1)) - c4, xb);
            }
            break;
        }
    }
}
#endif
