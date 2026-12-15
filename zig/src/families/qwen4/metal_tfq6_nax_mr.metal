// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
#if __METAL_VERSION__ >= 400
constant constexpr uint TFQ6_NAX_NONE = 0xFFFFFFFFu;
struct Tfq6Blocks {
    uint rows;
    uint top;
    uint experts;
    uint shared;
    uint hidden;
    uint inter;
    uint stage;
    uint tiles;
};
inline uint tfq6_nax_block_expert(const device int* picks, constant Tfq6Blocks& p, uint unit) {
    if (unit >= p.rows * p.top) return unit < p.rows * (p.top + 1u) ? p.shared : TFQ6_NAX_NONE;
    uint e = uint(picks[unit]);
    return e < p.experts ? e : TFQ6_NAX_NONE;
}
struct Tfq6NaxTinyCfg {
    uint kS, fb, tw, widx, widx_cl, R, f_off0;
    uint sh2, sh4, lsh, rsh, kA0, kB0, kA1, kB1;
    bool r_ge32;
};
inline Tfq6NaxTinyCfg tfq6_nax_tiny_cfg(uint r2, ushort lane) {
    Tfq6NaxTinyCfg c;
    c.kS = ((r2 & 1u) != 0u) ? 6u : 8u;
    uint W_c = ((r2 & 1u) != 0u) ? 12u : 16u;
    c.fb = (r2 - 3u) >> 1;
    c.tw = 4u * r2;
    uint b0 = (14u + c.kS) + (2u * c.kS) * uint(lane);
    c.widx = b0 >> 5;
    c.widx_cl = min(c.widx, W_c - 1u);
    c.R = (46u - c.kS) - (b0 & 31u);
    c.r_ge32 = (c.R >= 32u);
    c.rsh = c.r_ge32 ? (c.R - 32u) : c.R;
    c.lsh = 32u - c.R;
    c.f_off0 = W_c + ((c.fb == 2u) ? (uint(lane) >> 1) : ((c.fb == 4u) ? uint(lane) : (uint(lane) >> 2)));
    c.sh2 = (uint(lane) & 3u) * 2u;
    c.sh4 = (uint(lane) & 1u) * 4u;
    const bool odd = (lane & 1u) != 0u;
    c.kA0 = odd ? 0x3C6EF373u : 0x6A09E667u;
    c.kB0 = odd ? 0x1F83D9ABu : 0x510E527Fu;
    c.kA1 = odd ? 0xA54FF53Bu : 0xBB67AE85u;
    c.kB1 = odd ? 0x5BE0CD19u : 0x9B05688Du;
    return c;
}
inline void tfq6_nax_dec_fb3(const thread Tfq6NaxTinyCfg& c, uint t0w, uint t1w, uint p0, uint p1, uint p2, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint win = c.r_ge32 ? (t0w >> c.rsh) : ((t0w << c.lsh) | (t1w >> c.rsh));
    uint x0 = (win >> c.kS) & TFQ6_MASK, x1 = win & TFQ6_MASK;
    uint A0 = x0 * c.kA0, B0 = tfq6_ror18_7(x0) * c.kB0;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * c.kA1, B1 = tfq6_ror18_7(x1) * c.kB1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    p0 >>= c.sh2; p1 >>= c.sh2; p2 >>= c.sh2;
    uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
    uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
    w0 = as_type<char4>((s0 * 3u + f0 * 10u + 0x03030303u) ^ 0x80808080u);
    w1 = as_type<char4>((s1 * 3u + f1 * 10u + 0x03030303u) ^ 0x80808080u);
}
inline void tfq6_nax_dec_fb2_2_10(const thread Tfq6NaxTinyCfg& c, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint win = c.r_ge32 ? (t0w >> c.rsh) : ((t0w << c.lsh) | (t1w >> c.rsh));
    uint x0 = (win >> c.kS) & TFQ6_MASK, x1 = win & TFQ6_MASK;
    uint A0 = x0 * c.kA0, B0 = tfq6_ror18_7(x0) * c.kB0;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * c.kA1, B1 = tfq6_ror18_7(x1) * c.kB1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint fw = p0 >> c.sh4;
    uint f0 = fw & 0x03030303u, f1 = (fw >> 2) & 0x03030303u;
    w0 = as_type<char4>(((s0 << 1) + f0 * 10u + 0x35353535u) ^ 0x80808080u);
    w1 = as_type<char4>(((s1 << 1) + f1 * 10u + 0x35353535u) ^ 0x80808080u);
}
inline void tfq6_nax_dec_fb2_1_6(const thread Tfq6NaxTinyCfg& c, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint win = c.r_ge32 ? (t0w >> c.rsh) : ((t0w << c.lsh) | (t1w >> c.rsh));
    uint x0 = (win >> c.kS) & TFQ6_MASK, x1 = win & TFQ6_MASK;
    uint A0 = x0 * c.kA0, B0 = tfq6_ror18_7(x0) * c.kB0;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * c.kA1, B1 = tfq6_ror18_7(x1) * c.kB1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint fw = p0 >> c.sh4;
    uint f0 = fw & 0x03030303u, f1 = (fw >> 2) & 0x03030303u;
    w0 = as_type<char4>((s0 + f0 * 6u + 0x59595959u) ^ 0x80808080u);
    w1 = as_type<char4>((s1 + f1 * 6u + 0x59595959u) ^ 0x80808080u);
}
inline void tfq6_nax_dec_fb4_3_4(const thread Tfq6NaxTinyCfg& c, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint win = c.r_ge32 ? (t0w >> c.rsh) : ((t0w << c.lsh) | (t1w >> c.rsh));
    uint x0 = (win >> c.kS) & TFQ6_MASK, x1 = win & TFQ6_MASK;
    uint A0 = x0 * c.kA0, B0 = tfq6_ror18_7(x0) * c.kB0;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * c.kA1, B1 = tfq6_ror18_7(x1) * c.kB1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint f0 = p0 & M_NIB, f1 = (p0 >> 4) & M_NIB;
    w0 = as_type<char4>((s0 * 3u + (f0 << 2) + 0x08080808u) ^ 0x80808080u);
    w1 = as_type<char4>((s1 * 3u + (f1 << 2) + 0x08080808u) ^ 0x80808080u);
}
inline void tfq6_nax_dec_other(const thread Tfq6NaxTinyCfg& c, uint r2, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint win = c.r_ge32 ? (t0w >> c.rsh) : ((t0w << c.lsh) | (t1w >> c.rsh));
    uint x0 = (win >> c.kS) & TFQ6_MASK, x1 = win & TFQ6_MASK;
    uint A0 = x0 * c.kA0, B0 = tfq6_ror18_7(x0) * c.kB0;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * c.kA1, B1 = tfq6_ror18_7(x1) * c.kB1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint u0 = s0 * TFQ6_A_MUL[r2], u1 = s1 * TFQ6_A_MUL[r2];
    uint b2 = TFQ6_B2_MUL[r2];
    if (c.fb == 2u) {
        uint fw = p0 >> c.sh4;
        u0 += (fw & 0x03030303u) * b2; u1 += ((fw >> 2) & 0x03030303u) * b2;
    } else if (c.fb == 4u) {
        u0 += (p0 & M_NIB) * b2; u1 += ((p0 >> 4) & M_NIB) * b2;
    } else if (c.fb == 1u) {
        uint fw = p0 >> c.sh2;
        u0 += (fw & 0x01010101u) * b2; u1 += ((fw >> 1) & 0x01010101u) * b2;
    }
    uint bias = TFQ6_BIAS_SWAR[r2];
    w0 = as_type<char4>((u0 + bias) ^ 0x80808080u);
    w1 = as_type<char4>((u1 + bias) ^ 0x80808080u);
}
inline void tfq6_nax_quant128_i8(
    const device bfloat* row, const device half* su_ptr, bool has_su,
    uint c0, uint k, ushort lane,
    threadgroup int8_t* dst, thread float& sc_out
) {
    float4 vx = tfq6_load4_padded(row, c0, k, lane);
    if (has_su) {
        vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
    }
    tfq6_fwht128_simd4(vx, lane);
    const float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
    sc_out = sc;
}
inline void tfq6_nax_decode_block_to_sm_b(
    const device uint* blk, uint r2, const thread Tfq6NaxTinyCfg& c,
    ushort sg, ushort lane, threadgroup int8_t* sm_b
) {
    const ulong tc8_stride = 8ul * ulong(c.tw);
    const uint row_in_tile = uint(lane) >> 1;
    const uint col8 = (uint(lane) & 1u) * 8u;
    threadgroup int8_t* brow = sm_b + (uint(sg) * 16u + row_in_tile) * 128u + col8;
    if (c.fb == 3u) {
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl];
            const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl];
            const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
            char4 w0, w1;
            tfq6_nax_dec_fb3(c, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
            threadgroup int8_t* bp0 = brow + tc8 * 16u;
            *reinterpret_cast<threadgroup char4*>(bp0)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp0 + 4u) = w1;
            tfq6_nax_dec_fb3(c, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
            threadgroup int8_t* bp1 = bp0 + 16u;
            *reinterpret_cast<threadgroup char4*>(bp1)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp1 + 4u) = w1;
        }
    } else if (r2 == 8u) {
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
            char4 w0, w1;
            tfq6_nax_dec_fb2_2_10(c, a_t0, a_t1, a_p0, w0, w1);
            threadgroup int8_t* bp0 = brow + tc8 * 16u;
            *reinterpret_cast<threadgroup char4*>(bp0)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp0 + 4u) = w1;
            tfq6_nax_dec_fb2_2_10(c, b_t0, b_t1, b_p0, w0, w1);
            threadgroup int8_t* bp1 = bp0 + 16u;
            *reinterpret_cast<threadgroup char4*>(bp1)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp1 + 4u) = w1;
        }
    } else if (r2 == 7u) {
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
            char4 w0, w1;
            tfq6_nax_dec_fb2_1_6(c, a_t0, a_t1, a_p0, w0, w1);
            threadgroup int8_t* bp0 = brow + tc8 * 16u;
            *reinterpret_cast<threadgroup char4*>(bp0)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp0 + 4u) = w1;
            tfq6_nax_dec_fb2_1_6(c, b_t0, b_t1, b_p0, w0, w1);
            threadgroup int8_t* bp1 = bp0 + 16u;
            *reinterpret_cast<threadgroup char4*>(bp1)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp1 + 4u) = w1;
        }
    } else if (r2 == 12u) {
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
            char4 w0, w1;
            tfq6_nax_dec_fb4_3_4(c, a_t0, a_t1, a_p0, w0, w1);
            threadgroup int8_t* bp0 = brow + tc8 * 16u;
            *reinterpret_cast<threadgroup char4*>(bp0)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp0 + 4u) = w1;
            tfq6_nax_dec_fb4_3_4(c, b_t0, b_t1, b_p0, w0, w1);
            threadgroup int8_t* bp1 = bp0 + 16u;
            *reinterpret_cast<threadgroup char4*>(bp1)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp1 + 4u) = w1;
        }
    } else {
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
            char4 w0, w1;
            tfq6_nax_dec_other(c, r2, a_t0, a_t1, a_p0, w0, w1);
            threadgroup int8_t* bp0 = brow + tc8 * 16u;
            *reinterpret_cast<threadgroup char4*>(bp0)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp0 + 4u) = w1;
            tfq6_nax_dec_other(c, r2, b_t0, b_t1, b_p0, w0, w1);
            threadgroup int8_t* bp1 = bp0 + 16u;
            *reinterpret_cast<threadgroup char4*>(bp1)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp1 + 4u) = w1;
        }
    }
}
template <uint RB_PER_TG>
