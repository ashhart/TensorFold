// Multi-row and single-row pre-quantized TFP6 MoE kernels for Qwen4.

constant constexpr uint TFQ6_BLOCK_NONE = 0xFFFFFFFFu;
struct Tfq6Blocks {
    uint rows;
    uint top;
    uint experts;  // routed experts; picks outside are skipped as the bucketing skips them
    uint shared;   // the shared expert's id
    uint hidden;
    uint inter;
    uint stage;    // 0: hidden -> gate and up, 1: inter -> down
    uint tiles;    // bucketed routed tiles to run; 0: every unit is its own job (one row)
};
inline uint tfq6_block_units(constant Tfq6Blocks& p) { return p.rows * (p.top + 1u); }
inline bool tfq6_block_grid(uint3 groups, uint3 size, uint3 want, uint threads) {
    return all(groups == want) && size.x == threads && size.y == 1u && size.z == 1u;
}
inline uint tfq6_block_expert(const device int* picks, constant Tfq6Blocks& p, uint unit) {
    if (unit >= p.rows * p.top) return unit < tfq6_block_units(p) ? p.shared : TFQ6_BLOCK_NONE;
    uint e = uint(picks[unit]);
    return e < p.experts ? e : TFQ6_BLOCK_NONE;
}

// Quantize one 128-element block of `row` into threadgroup int8_t sx[128] + sxs[0] (1 simdgroup = 32 lanes).

inline float tfq6_fma4_f(float4 a, float4 b, float acc) {
    acc = fma(a.x, b.x, acc);
    acc = fma(a.y, b.y, acc);
    acc = fma(a.z, b.z, acc);
    return fma(a.w, b.w, acc);
}

inline void tfq6_quant128_h16(
    const device bfloat* row, const device half* su_ptr, bool has_su,
    uint col0, uint k_lim, ushort lane, threadgroup half* dst, threadgroup float* out_scale
) {
    float4 v;
    const uint c0 = col0 + lane, c1 = c0 + 32u, c2 = c0 + 64u, c3 = c0 + 96u;
    v.x = (c0 < k_lim) ? float(row[c0]) : 0.0f;
    v.y = (c1 < k_lim) ? float(row[c1]) : 0.0f;
    v.z = (c2 < k_lim) ? float(row[c2]) : 0.0f;
    v.w = (c3 < k_lim) ? float(row[c3]) : 0.0f;
    if (has_su) {
        v.x *= float(su_ptr[c0]); v.y *= float(su_ptr[c1]);
        v.z *= float(su_ptr[c2]); v.w *= float(su_ptr[c3]);
    }
    tfq6_fwht128_simd4(v, lane);
    float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    amax = simd_max(amax);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) *out_scale = sc;
    float4 q = clamp(rint(v * inv), -127.0f, 127.0f);
    dst[lane] = half(q.x); dst[lane + 32u] = half(q.y);
    dst[lane + 64u] = half(q.z); dst[lane + 96u] = half(q.w);
}

inline float tfq6_fma8_h4(char4 w0, char4 w1, half4 x0, half4 x1, float acc) {
    const float4 fx0 = float4(x0), fx1 = float4(x1);
    acc = fma(float(w0.x), fx0.x, acc); acc = fma(float(w0.y), fx0.y, acc);
    acc = fma(float(w0.z), fx0.z, acc); acc = fma(float(w0.w), fx0.w, acc);
    acc = fma(float(w1.x), fx1.x, acc); acc = fma(float(w1.y), fx1.y, acc);
    acc = fma(float(w1.z), fx1.z, acc); acc = fma(float(w1.w), fx1.w, acc);
    return acc;
}

struct Tfq6TinyCfg {
    uint kS, fb, tw, widx, widx_cl, R, f_off0;
    uint sh2, sh4, lsh, rsh, kA0, kB0, kA1, kB1;
    bool r_ge32;
};
inline Tfq6TinyCfg tfq6_tiny_cfg(uint r2, ushort lane) {
    Tfq6TinyCfg c;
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
inline void tfq6_tiny_decode_fb3(const thread Tfq6TinyCfg& c, ushort lane, uint t0w, uint t1w, uint p0, uint p1, uint p2, thread char4& w0, thread char4& w1) {
    (void)lane;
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
inline void tfq6_tiny_decode_fb2_2_10(const thread Tfq6TinyCfg& c, ushort lane, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    (void)lane;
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
inline void tfq6_tiny_decode_fb2_1_6(const thread Tfq6TinyCfg& c, ushort lane, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    (void)lane;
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
inline void tfq6_tiny_decode_fb4_3_4(const thread Tfq6TinyCfg& c, ushort lane, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    (void)lane;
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
inline void tfq6_tiny_decode_other(const thread Tfq6TinyCfg& c, uint r2, ushort lane, uint t0w, uint t1w, uint p0, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    const bool odd = (lane & 1u) != 0u;
    uint win = (c.R >= 32u) ? (t0w >> (c.R - 32u)) : ((t0w << (32u - c.R)) | (t1w >> c.R));
    uint x0 = (win >> c.kS) & TFQ6_MASK, x1 = win & TFQ6_MASK;
    uint A0 = x0 * (odd ? 0x3C6EF373u : 0x6A09E667u), B0 = tfq6_ror18_7(x0) * (odd ? 0x1F83D9ABu : 0x510E527Fu);
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * (odd ? 0xA54FF53Bu : 0xBB67AE85u), B1 = tfq6_ror18_7(x1) * (odd ? 0x5BE0CD19u : 0x9B05688Du);
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint u0 = s0 * TFQ6_A_MUL[r2], u1 = s1 * TFQ6_A_MUL[r2];
    uint b2 = TFQ6_B2_MUL[r2];
    if (c.fb == 2u) {
        uint fw = p0 >> ((uint(lane) & 1u) * 4u);
        u0 += (fw & 0x03030303u) * b2; u1 += ((fw >> 2) & 0x03030303u) * b2;
    } else if (c.fb == 4u) {
        u0 += (p0 & M_NIB) * b2; u1 += ((p0 >> 4) & M_NIB) * b2;
    } else if (c.fb == 1u) {
        uint fw = p0 >> ((uint(lane) & 3u) * 2u);
        u0 += (fw & 0x01010101u) * b2; u1 += ((fw >> 1) & 0x01010101u) * b2;
    }
    uint bias = TFQ6_BIAS_SWAR[r2];
    w0 = as_type<char4>((u0 + bias) ^ 0x80808080u);
    w1 = as_type<char4>((u1 + bias) ^ 0x80808080u);
}



#define TFQ6_ACC8(XO) \
    b0 = tfq6_fma4_f(wf1, float4(x0[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x0[(XO)]), b0)); \
    b1 = tfq6_fma4_f(wf1, float4(x1[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x1[(XO)]), b1)); \
    b2 = tfq6_fma4_f(wf1, float4(x2[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x2[(XO)]), b2)); \
    b3 = tfq6_fma4_f(wf1, float4(x3[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x3[(XO)]), b3)); \
    b4 = tfq6_fma4_f(wf1, float4(x4[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x4[(XO)]), b4)); \
    if (nb >= 6u) b5 = tfq6_fma4_f(wf1, float4(x5[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x5[(XO)]), b5)); \
    if (nb >= 7u) b6 = tfq6_fma4_f(wf1, float4(x6[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x6[(XO)]), b6)); \
    if (nb >= 8u) b7 = tfq6_fma4_f(wf1, float4(x7[(XO) + 1u]), tfq6_fma4_f(wf0, float4(x7[(XO)]), b7));



[[max_total_threads_per_threadgroup(64)]]
kernel void tfq6_mr_gu_reduce_preq_64(
    const device half* scales               [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(2)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(3)]],
    const device Tfq6ExpertDesc* down_descs [[buffer(4)]],
    const device int* picks                 [[buffer(5)]],
    const device float* DOT                 [[buffer(6)]],
    const device float* XSC                 [[buffer(7)]],
    device half* ACT_Q                      [[buffer(8)]],
    device float* ACT_SXS                   [[buffer(9)]],
    constant Tfq6Blocks& P                  [[buffer(10)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, unit = P.stage + gid.y, r0 = rb * 128u, n = P.inter;
    const uint expert = tfq6_block_expert(picks, P, unit);
    if (expert == TFQ6_BLOCK_NONE) return;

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
        sm_up[lane]       = v.x;
        sm_up[lane + 32u] = v.y;
        sm_up[lane + 64u] = v.z;
        sm_up[lane + 96u] = v.w;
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
        device half* dst_q = ACT_Q + ulong(unit) * 512u + r0;
        dst_q[lane]       = half(q.x);
        dst_q[lane + 32u] = half(q.y);
        dst_q[lane + 64u] = half(q.z);
        dst_q[lane + 96u] = half(q.w);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_m1_gu_k16_rb2(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs_g [[buffer(3)]],
    const device Tfq6ExpertDesc* descs_u [[buffer(4)]],
    const device bfloat* X             [[buffer(5)]],
    const device int* picks            [[buffer(6)]],
    device float* DOT                  [[buffer(7)]],
    device float* XSC                  [[buffer(8)]],
    constant Tfq6Blocks& P             [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    (void)scales;
    const uint bc = gid.x, rb_pair = gid.y, unit = P.stage + (gid.z >> 1), proj = gid.z & 1u;
    const uint expert = tfq6_block_expert(picks, P, unit);
    if (expert == TFQ6_BLOCK_NONE) return;
    const Tfq6ExpertDesc desc = (proj == 0u) ? descs_g[expert] : descs_u[expert];
    const bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const uint routed = P.rows * P.top;
    const uint row_idx = (unit < routed) ? (unit / P.top) : (unit - routed);
    threadgroup half sx[128];
    threadgroup float sxs;
    if (sg == 0u) {
        tfq6_quant128_h16(X + ulong(row_idx) * P.hidden, su_ptr, has_su, bc * 128u, P.hidden, lane, sx, &sxs);
        if (lane == 0u && rb_pair == 0u) XSC[ulong(2u * unit + proj) * 16u + bc] = sxs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), rb_stride = 16ul * blk_stride, tc8_stride = 8ul * ulong(c.tw);
    const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(sx) + (uint(lane) & 1u) * 2u;
    for (uint dr = 0u; dr < 2u; ++dr) {
        const uint rb = rb_pair * 2u + dr;
        const device uint* blk = W + desc.word_off + ulong(rb) * rb_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);
        float b0 = 0.0f;
        if (c.fb == 3u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl];
                const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl];
                const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb3(c, lane, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb3(c, lane, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else if (r2 == 8u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_2_10(c, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb2_2_10(c, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else if (r2 == 7u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_1_6(c, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb2_1_6(c, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else if (c.fb == 4u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb4_3_4(c, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb4_3_4(c, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl];
                const uint a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl];
                const uint b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_other(c, r2, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_other(c, r2, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        }
        const float bacc = b0 + simd_shuffle_xor(b0, 1);
        if ((lane & 1u) == 0u) DOT[(ulong(2u * unit + proj) * 16u + bc) * P.inter + rb * 128u + uint(sg) * 16u + (uint(lane) >> 1)] = bacc;
    }
}

[[max_total_threads_per_threadgroup(1024)]]
kernel void tfq6_m1_down_preq_1024_w14(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs [[buffer(3)]],
    const device half* ACT_Q           [[buffer(4)]],
    const device float* ACT_SXS        [[buffer(5)]],
    const device int* picks            [[buffer(6)]],
    device bfloat* Y_OUT               [[buffer(7)]],
    device bfloat* Y_SHARED            [[buffer(8)]],
    constant Tfq6Blocks& P             [[buffer(9)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, unit = P.stage + gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const uint expert = tfq6_block_expert(picks, P, unit);
    if (expert == TFQ6_BLOCK_NONE) return;
    threadgroup half sx[4][128];
    if (sg < 4u) {
        reinterpret_cast<threadgroup half4*>(sx[sg])[lane] = reinterpret_cast<const device half4*>(ACT_Q + ulong(unit) * 512u + uint(sg) * 128u)[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Tfq6ExpertDesc desc = descs[expert];
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), tc8_stride = 8ul * ulong(c.tw);
    const uint b = uint(sg) >> 3, rsg = uint(sg) & 7u;
    const device uint* blk = W + desc.word_off + (ulong(rb) * 4ul + b) * blk_stride + ulong(rsg) * ulong(c.tw);
    const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(sx[b]) + (uint(lane) & 1u) * 2u;
    float b0 = 0.0f;
    if (c.fb == 3u) {
        for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl];
            const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl];
            const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
            char4 w0, w1; const uint xo = 4u * tc8;
            tfq6_tiny_decode_fb3(c, lane, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
            tfq6_tiny_decode_fb3(c, lane, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
        }
    } else if (r2 == 8u) {
        for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
            char4 w0, w1; const uint xo = 4u * tc8;
            tfq6_tiny_decode_fb2_2_10(c, lane, a_t0, a_t1, a_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
            tfq6_tiny_decode_fb2_2_10(c, lane, b_t0, b_t1, b_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
        }
    } else if (r2 == 7u) {
        for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
            char4 w0, w1; const uint xo = 4u * tc8;
            tfq6_tiny_decode_fb2_1_6(c, lane, a_t0, a_t1, a_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
            tfq6_tiny_decode_fb2_1_6(c, lane, b_t0, b_t1, b_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
        }
    } else if (c.fb == 4u) {
        for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
            char4 w0, w1; const uint xo = 4u * tc8;
            tfq6_tiny_decode_fb4_3_4(c, lane, a_t0, a_t1, a_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
            tfq6_tiny_decode_fb4_3_4(c, lane, b_t0, b_t1, b_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
        }
    } else {
        for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
            const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
            const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl];
            const uint a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
            const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl];
            const uint b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
            char4 w0, w1; const uint xo = 4u * tc8;
            tfq6_tiny_decode_other(c, r2, lane, a_t0, a_t1, a_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
            tfq6_tiny_decode_other(c, r2, lane, b_t0, b_t1, b_p0, w0, w1);
            b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
        }
    }
    const float bacc = b0 + simd_shuffle_xor(b0, 1);
    threadgroup float sm_out[4][128];
    if ((lane & 1u) == 0u) sm_out[b][rsg * 16u + (uint(lane) >> 1)] = bacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
        const float unit_sc = tfq6_unit_f32(r2);
        const device float* asx = ACT_SXS + ulong(unit) * 4u;
        float4 v = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
            v.x = fma(sm_out[k][lane],       sc_k, v.x);
            v.y = fma(sm_out[k][lane + 32u], sc_k, v.y);
            v.z = fma(sm_out[k][lane + 64u], sc_k, v.z);
            v.w = fma(sm_out[k][lane + 96u], sc_k, v.w);
        }
        tfq6_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
            const device half* svp = su_sv + desc.sv_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        device bfloat* out = unit < routed ? Y_OUT + ulong(unit) * n : Y_SHARED + ulong(unit - routed) * n;
        tfq6_store4_padded(out, r0, n, lane, v, 0u);
    }
}
