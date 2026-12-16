// Metal 4 NAX int8 x int8 -> int32 (matmul2d 16x128x128) Multi-Row TFQ MoE Kernels. 0-ULP bit-exact to scalar tf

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

// Scalar nb==1 exact int32 dot over one 128x128 block (zero sm_b write!).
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

// Kernel 1b: K-split=16 Gate+Up projection using Metal 4 NAX int8 x int8 -> int32 matmul2d(16, 128, 128).
template <uint RB_PER_TG>
[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_gu_nax_i8_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs_g [[buffer(3)]],
    const device Tfq6ExpertDesc* descs_u [[buffer(4)]],
    const device bfloat* X             [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* DOT                  [[buffer(8)]],
    device float* XSC                  [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    (void)scales;
    const uint bc = gid.x, rb_grp = gid.y, job = gid.z >> 1, proj = gid.z & 1u;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb == 0u) return;
    const uint nb = min(tile.nb, 16u), expert = tile.expert, routed = P.rows * P.top;
    const bool is_shared = (expert == P.shared);
    const Tfq6ExpertDesc desc = (proj == 0u) ? descs_g[expert] : descs_u[expert];
    const bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;

    threadgroup int8_t sm_a[16 * 128];
    threadgroup uint sm_u[16];
    union Tfq6NaxGuSm { int8_t b[128 * 128]; int32_t c[16 * 128]; };
    threadgroup Tfq6NaxGuSm sm;

    for (uint m = uint(sg); m < 16u; m += 8u) {
        threadgroup int8_t* dst = sm_a + m * 128u;
        if (m < nb) {
            const uint u = is_shared ? (routed + tile.pad0 + m) : bucket_slots[tile.off + m];
            if (lane == 0u) sm_u[m] = u;
            const uint row_idx = is_shared ? (tile.pad0 + m) : (u / P.top);
            float sxs_val;
            tfq6_nax_quant128_i8(X + ulong(row_idx) * P.hidden, su_ptr, has_su, bc * 128u, P.hidden, lane, dst, sxs_val);
            if (lane == 0u && rb_grp == 0u) XSC[ulong(2u * u + proj) * 16u + bc] = sxs_val;
        } else {
            reinterpret_cast<threadgroup uint*>(dst)[lane] = 0u;
        }
    }

    const uint r2 = desc.rate_x2;
    const Tfq6NaxTinyCfg c = tfq6_nax_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), rb_stride = 16ul * blk_stride;

    constexpr auto mdesc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sm.b, dextents<int32_t, 2>(128, 128));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(sm.c, dextents<int32_t, 2>(128, 16));

    for (uint dr = 0u; dr < RB_PER_TG; ++dr) {
        const uint rb = rb_grp * RB_PER_TG + dr;
        const device uint* blk = W + desc.word_off + ulong(rb) * rb_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);
        tfq6_nax_decode_block_to_sm_b(blk, r2, c, sg, lane, sm.b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c_coop.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r0 = rb * 128u;
        for (uint m = uint(sg); m < nb; m += 8u) {
            device float4* dst = reinterpret_cast<device float4*>(DOT + (ulong(2u * sm_u[m] + proj) * 16u + bc) * P.inter + r0);
            const threadgroup int4* src = reinterpret_cast<const threadgroup int4*>(sm.c + m * 128u);
            dst[lane] = float4(src[lane]);
        }
        if (dr + 1u < RB_PER_TG) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("tfq6_mr_gu_nax_i8_rb1")]] [[kernel]] decltype(tfq6_mr_gu_nax_i8_tpl<1u>) tfq6_mr_gu_nax_i8_tpl<1u>;
template [[host_name("tfq6_mr_gu_nax_i8_rb2")]] [[kernel]] decltype(tfq6_mr_gu_nax_i8_tpl<2u>) tfq6_mr_gu_nax_i8_tpl<2u>;
template [[host_name("tfq6_mr_gu_nax_i8_rb4")]] [[kernel]] decltype(tfq6_mr_gu_nax_i8_tpl<4u>) tfq6_mr_gu_nax_i8_tpl<4u>;

// Kernel 1c: 64T GU Reduce + SiLU + PreQuant directly to int8_t ACT_Q (2x smaller ACT_Q, 0 half casts in Down!)
[[max_total_threads_per_threadgroup(64)]]
kernel void tfq6_mr_gu_reduce_preq_i8_64(
    const device half* scales               [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(2)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(3)]],
    const device Tfq6ExpertDesc* down_descs [[buffer(4)]],
    const device int* picks                 [[buffer(5)]],
    const device float* DOT                 [[buffer(6)]],
    const device float* XSC                 [[buffer(7)]],
    device int8_t* ACT_Q                    [[buffer(8)]],
    device float* ACT_SXS                   [[buffer(9)]],
    constant Tfq6Blocks& P                  [[buffer(10)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, unit = P.stage + gid.y, r0 = rb * 128u, n = P.inter;
    const uint expert = tfq6_nax_block_expert(picks, P, unit);
    if (expert == TFQ6_NAX_NONE) return;

    const Tfq6ExpertDesc desc = (sg == 0u) ? gate_descs[expert] : up_descs[expert];
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 16ul;
    const device float* xsc = XSC + ulong(2u * unit + uint(sg)) * 16ul;
    const device float* dp = DOT + ulong(2u * unit + uint(sg)) * 16ul * n + r0 + lane;
    const float unit_sc = tfq6_unit_f32(desc.rate_x2);

    float4 v = float4(0.0f);
    for (uint k = 0u; k < 16u; ++k) {
        const float c = (float(sc_row[k]) * unit_sc) * xsc[k];
        const ulong off = ulong(k) * n;
        v.x = fma(dp[off],       c, v.x);
        v.y = fma(dp[off + 32u], c, v.y);
        v.z = fma(dp[off + 64u], c, v.z);
        v.w = fma(dp[off + 96u], c, v.w);
    }
    tfq6_fwht128_simd4(v, lane);
    if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
        const device half* svp = su_sv + desc.sv_off + r0;
        v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
    }

    threadgroup float sm_up[128];
    if (sg == 1u) {
        sm_up[lane] = v.x; sm_up[lane + 32u] = v.y; sm_up[lane + 64u] = v.z; sm_up[lane + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float4 uv = float4(sm_up[lane], sm_up[lane + 32u], sm_up[lane + 64u], sm_up[lane + 96u]);
        float4 act = float4(
            float(bfloat((v.x / (1.0f + exp(-v.x))) * uv.x)),
            float(bfloat((v.y / (1.0f + exp(-v.y))) * uv.y)),
            float(bfloat((v.z / (1.0f + exp(-v.z))) * uv.z)),
            float(bfloat((v.w / (1.0f + exp(-v.w))) * uv.w))
        );
        const Tfq6ExpertDesc d_dn = down_descs[expert];
        if (((d_dn.flags & TFQ6_FLAG_HAS_SU) != 0u) && (d_dn.su_off != TFQ6_NO_VEC)) {
            const device half* sup = su_sv + d_dn.su_off + r0;
            act *= float4(float(sup[lane]), float(sup[lane + 32u]), float(sup[lane + 64u]), float(sup[lane + 96u]));
        }
        tfq6_fwht128_simd4(act, lane);
        const float amax = simd_max(max(max(fabs(act.x), fabs(act.y)), max(fabs(act.z), fabs(act.w))));
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0u) ACT_SXS[ulong(unit) * 4u + rb] = sc;
        const float4 q = clamp(rint(act * inv), -127.0f, 127.0f);
        device int8_t* dst_q = ACT_Q + ulong(unit) * 512u + r0;
        dst_q[lane]       = int8_t(q.x);
        dst_q[lane + 32u] = int8_t(q.y);
        dst_q[lane + 64u] = int8_t(q.z);
        dst_q[lane + 96u] = int8_t(q.w);
    }
}
#endif
