
// A8 expert projections for a few rows: every column block of every expert is its own threadgroup.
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
// A launch other than the grid blockPass dispatches writes nothing.
inline bool tfq6_block_grid(uint3 groups, uint3 size, uint3 want, uint threads) {
    return all(groups == want) && size.x == threads && size.y == 1u && size.z == 1u;
}
inline uint tfq6_block_expert(const device int* picks, constant Tfq6Blocks& p, uint unit) {
    if (unit >= p.rows * p.top) return unit < tfq6_block_units(p) ? p.shared : TFQ6_BLOCK_NONE;
    uint e = uint(picks[unit]);
    return e < p.experts ? e : TFQ6_BLOCK_NONE;
}

// A thread's 128-weight dot per unit: rate fixed for the loop, activations from threadgroup memory, same products.
template <uint R>
inline void tfq6_block_dot_rows(const device uint* W_rb, ulong blk, uint tw, uint r2, uint sg, uint r,
                                const threadgroup float4* xs, uint nb, thread float* acc) {
    TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
        const device uint* tile = W_rb + blk + ulong(8u * tc8 + sg) * ulong(tw);
        char4 w0, w1, w2, w3;
        tfq6_decode_lane8<R>(tile, r2, ushort(2u * r), w0, w1);
        tfq6_decode_lane8<R>(tile, r2, ushort(2u * r + 1u), w2, w3);
        for (uint m = 0u; m < nb; ++m) {
            const threadgroup float4* xp = xs + m * 32u + 4u * tc8;
            acc[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], acc[m]);
            acc[m] = tfq6_fma8_exact(w2, w3, xp[2], xp[3], acc[m]);
        }
    }
}
#define TFQ6_BLOCK_DOT_RATE(R) case R: tfq6_block_dot_rows<R>(W_rb, blk, tw, r2, sg, r, &xs[0][0], nb, acc); break;

// FWHT-128 and tfq6_moe_fill_sm_a8's int8 quantization of a row, as FP32; groups (k / 128, units * projections) of 32.
[[max_total_threads_per_threadgroup(32)]]
kernel void tfq6_block_quant(
    const device half* su_sv             [[buffer(0)]],
    const device Tfq6ExpertDesc* descs_a [[buffer(1)]],
    const device Tfq6ExpertDesc* descs_b [[buffer(2)]],
    const device bfloat* X               [[buffer(3)]],
    const device bfloat* X_SHARED        [[buffer(4)]],
    const device int* picks              [[buffer(5)]],
    device float* XQ                     [[buffer(6)]],
    device float* XSC                    [[buffer(7)]],
    constant Tfq6Blocks& P                   [[buffer(8)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort lane                          [[thread_index_in_simdgroup]],
    uint2 groups                         [[threadgroups_per_grid]],
    uint2 size                           [[threads_per_threadgroup]]
) {
    const uint projs = P.stage == 0u ? 2u : 1u, k = P.stage == 0u ? P.hidden : P.inter;
    if (P.stage > 1u || !tfq6_block_grid(uint3(groups, 1u), uint3(size, 1u), uint3(k >> 7, tfq6_block_units(P) * projs, 1u), 32u)) return;
    const uint bc = gid.x, unit = gid.y / projs, proj = gid.y % projs, routed = P.rows * P.top;
    const uint expert = tfq6_block_expert(picks, P, unit);
    if (expert == TFQ6_BLOCK_NONE) return;
    Tfq6ExpertDesc desc = proj == 0u ? descs_a[expert] : descs_b[expert];
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device bfloat* row;
    if (P.stage == 0u) row = X + ulong(unit < routed ? unit / P.top : unit - routed) * k;
    else row = unit < routed ? X + ulong(unit) * k : X_SHARED + ulong(unit - routed) * k;

    uint c0 = bc * 128u;
    device float* dst = XQ + ulong(gid.y) * k + c0;
    float4 vx = tfq6_load4_padded(row, c0, k, lane);
    if (has_su) {
        vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
    }
    tfq6_fwht128_simd4(vx, lane);
    float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
    if (lane == 0u) XSC[gid.y * (k >> 7) + bc] = sc;
}

inline uint tfq6_block_ih4(uint x, uint m0, uint m1) {
    constexpr uint M = 0x0F0F0F0Fu;
    const uint A = x * m0, B = tfq6_ror18_7(x) * m1;
    return (A & M) + ((A >> 4) & M) + (B & M) + ((B >> 4) & M);
}
// Four 18-bit states spaced six bits apart share a 36-bit window. The shift is always 4, 12, 20 or 28.
inline void tfq6_block_row9(const device uint* tile, uint r, thread char4& w0, thread char4& w1, thread char4& w2, thread char4& w3) {
    constexpr uint M1 = 0x01010101u;
    const uint b0 = 20u + 24u * r, widx = b0 >> 5, off = b0 & 31u;
    const uint t0 = (widx == 0u) ? TFQ6_SEED : tile[widx - 1u], t1 = tile[widx];
    const uint hi = (t0 << off) | (t1 >> (32u - off));
    const uint x3 = ((hi << 4) | ((t1 << off) >> 28)) & TFQ6_MASK;
    const uint s0 = tfq6_block_ih4(hi >> 14, TFQ6_M0[0], TFQ6_M1[0]);
    const uint s1 = tfq6_block_ih4((hi >> 8) & TFQ6_MASK, TFQ6_M0[1], TFQ6_M1[1]);
    const uint s2 = tfq6_block_ih4((hi >> 2) & TFQ6_MASK, TFQ6_M0[2], TFQ6_M1[2]);
    const uint s3 = tfq6_block_ih4(x3, TFQ6_M0[3], TFQ6_M1[3]);
    const uint wi = 12u + (r >> 1), sh = (r & 1u) * 4u;
    const uint a0 = tile[wi] >> sh, a1 = tile[wi + 8u] >> sh, a2 = tile[wi + 16u] >> sh;
    const uint f0 = (a0 & M1) | ((a1 & M1) << 1) | ((a2 & M1) << 2);
    const uint f1 = ((a0 >> 1) & M1) | (((a1 >> 1) & M1) << 1) | (((a2 >> 1) & M1) << 2);
    const uint f2 = ((a0 >> 2) & M1) | (((a1 >> 2) & M1) << 1) | (((a2 >> 2) & M1) << 2);
    const uint f3 = ((a0 >> 3) & M1) | (((a1 >> 3) & M1) << 1) | (((a2 >> 3) & M1) << 2);
    w0 = as_type<char4>((s0 * 3u + f0 * 10u + 0x03030303u) ^ 0x80808080u);
    w1 = as_type<char4>((s1 * 3u + f1 * 10u + 0x03030303u) ^ 0x80808080u);
    w2 = as_type<char4>((s2 * 3u + f2 * 10u + 0x03030303u) ^ 0x80808080u);
    w3 = as_type<char4>((s3 * 3u + f3 * 10u + 0x03030303u) ^ 0x80808080u);
}

// One unit per job needs no bucket walk. Each thread keeps the two eight-weight FMAs in tile order.
template <uint R>
inline float tfq6_block_dot_one(const device uint* block, const device float4* x, uint sg, ushort lane) {
    float sum = 0.0f;
    #pragma clang loop unroll_count(2)
    for (uint t = 0u; t < 8u; ++t) {
        const device uint* tile = block + (8u * t + sg) * (4u * R);
        char4 w0, w1, w2, w3;
        if (R == 9u) {
            tfq6_block_row9(tile, uint(lane) >> 1, w0, w1, w2, w3);
        } else {
            tfq6_decode_lane8<R>(tile, R, lane, w0, w1);
            tfq6_decode_lane8<R>(tile, R, ushort(lane + 1u), w2, w3);
        }
        const device float4* xp = x + 4u * t;
        sum = tfq6_fma8_exact(w0, w1, xp[0], xp[1], sum);
        sum = tfq6_fma8_exact(w2, w3, xp[2], xp[3], sum);
    }
    return sum;
}

// A 128x128 block's exact int8 dots, a thread per output row; groups (k / 128, n / 128, jobs * projections) of 128.
[[max_total_threads_per_threadgroup(128)]]
kernel void tfq6_block_dot(
    const device uint* W                 [[buffer(0)]],
    const device Tfq6ExpertDesc* descs_a [[buffer(1)]],
    const device Tfq6ExpertDesc* descs_b [[buffer(2)]],
    const device int* picks              [[buffer(3)]],
    const device Tfq6MoeTile* tiles      [[buffer(4)]],
    const device uint* bucket_slots      [[buffer(5)]],
    const device float4* XQ              [[buffer(6)]],
    device float* DOT                    [[buffer(7)]],
    constant Tfq6Blocks& P                   [[buffer(8)]],
    uint3 gid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    uint3 groups                         [[threadgroups_per_grid]],
    uint3 size                           [[threads_per_threadgroup]]
) {
    const uint projs = P.stage == 0u ? 2u : 1u;
    const uint k = P.stage == 0u ? P.hidden : P.inter, n = P.stage == 0u ? P.inter : P.hidden;
    const uint jobs = P.tiles == 0u ? tfq6_block_units(P) : P.tiles + (P.rows + TFQ6_MOE_TILE_BM - 1u) / TFQ6_MOE_TILE_BM;
    if (P.stage > 1u || !tfq6_block_grid(groups, size, uint3(k >> 7, n >> 7, jobs * projs), 128u)) return;
    const uint bc = gid.x, rb = gid.y, job = gid.z / projs, proj = gid.z % projs, routed = P.rows * P.top;
    uint expert, nb, first;
    bool bucketed = false;
    if (P.tiles == 0u) {
        expert = tfq6_block_expert(picks, P, job);
        nb = 1u;
        first = job;
    } else if (job < P.tiles) {
        Tfq6MoeTile tl = tiles[job];
        expert = tl.expert;
        nb = min(tl.nb, TFQ6_MOE_TILE_BM);
        first = tl.off;
        bucketed = true;
    } else {
        const uint at = (job - P.tiles) * TFQ6_MOE_TILE_BM;
        expert = P.shared;
        nb = at < P.rows ? min(TFQ6_MOE_TILE_BM, P.rows - at) : 0u;
        first = routed + at;
    }
    if (nb == 0u || expert == TFQ6_BLOCK_NONE) return;
    Tfq6ExpertDesc desc = proj == 0u ? descs_a[expert] : descs_b[expert];
    const uint n_bc = k >> 7, r2 = desc.rate_x2, tw = 4u * r2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * ulong(r2));
    const ulong blk = ulong(bc) * (64ul * ulong(tw));
    const uint sg = uint(tid) >> 4, r = uint(tid) & 15u;
    // Avoid the token buckets and the 16 accumulator array on a decode step.
    if (P.rows == 1u && P.tiles == 0u && r2 >= 3u && r2 <= 12u) {
        const device float4* xp = XQ + ((ulong(gid.z) * k + bc * 128u) >> 2);
        float sum = 0.0f;
        #define TFQ6_ONE(R) case R: sum = tfq6_block_dot_one<R>(W_rb + blk, xp, sg, ushort(2u * r)); break;
        switch (r2) {
            TFQ6_ONE(3u) TFQ6_ONE(4u) TFQ6_ONE(5u) TFQ6_ONE(6u)
            TFQ6_ONE(7u) TFQ6_ONE(8u) TFQ6_ONE(9u) TFQ6_ONE(10u) TFQ6_ONE(11u) TFQ6_ONE(12u)
        }
        #undef TFQ6_ONE
        DOT[(ulong(gid.z) * n + rb * 128u + uint(tid)) * n_bc + bc] = sum;
        return;
    }
    uint unit[TFQ6_MOE_TILE_BM];
    float acc[TFQ6_MOE_TILE_BM];
    for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) {
        unit[m] = m < nb ? (bucketed ? bucket_slots[first + m] : first + m) : 0u;
        acc[m] = 0.0f;
    }
    // Every unit's 128 activations once a threadgroup (nb and the units are uniform over it).
    threadgroup float4 xs[TFQ6_MOE_TILE_BM][32];
    if (tid < 32u)
        for (uint m = 0u; m < nb; ++m) xs[m][tid] = XQ[((ulong(unit[m] * projs + proj) * k + bc * 128u) >> 2) + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (r2) {
        TFQ6_BLOCK_DOT_RATE(3u) TFQ6_BLOCK_DOT_RATE(4u) TFQ6_BLOCK_DOT_RATE(5u) TFQ6_BLOCK_DOT_RATE(6u) TFQ6_BLOCK_DOT_RATE(7u)
        TFQ6_BLOCK_DOT_RATE(8u) TFQ6_BLOCK_DOT_RATE(9u) TFQ6_BLOCK_DOT_RATE(10u) TFQ6_BLOCK_DOT_RATE(11u) TFQ6_BLOCK_DOT_RATE(12u)
        default: tfq6_block_dot_rows<0u>(W_rb, blk, tw, r2, sg, r, &xs[0][0], nb, acc);
    }
    for (uint m = 0u; m < nb; ++m)
        DOT[(ulong(unit[m] * projs + proj) * n + rb * 128u + sg * 16u + r) * n_bc + bc] = acc[m];
}

// Blocks added in order, FWHT, sv, SiLU(gate) * up, as tfq6_moe_gu_swiglu_batched_a8; groups (inter / 128, units), 32.
[[max_total_threads_per_threadgroup(32)]]
kernel void tfq6_block_gate_up(
    const device half* scales               [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(2)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(3)]],
    const device int* picks                 [[buffer(4)]],
    const device float* DOT                 [[buffer(5)]],
    const device float* XSC                 [[buffer(6)]],
    device bfloat* ACT_OUT                  [[buffer(7)]],
    device bfloat* ACT_SHARED               [[buffer(8)]],
    constant Tfq6Blocks& P                      [[buffer(9)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort lane                             [[thread_index_in_simdgroup]],
    uint2 groups                            [[threadgroups_per_grid]],
    uint2 size                              [[threads_per_threadgroup]]
) {
    if (!tfq6_block_grid(uint3(groups, 1u), uint3(size, 1u), uint3(P.inter >> 7, tfq6_block_units(P), 1u), 32u)) return;
    const uint rb = gid.x, unit = gid.y, r0 = rb * 128u, n = P.inter, n_bc = P.hidden >> 7, routed = P.rows * P.top;
    const uint expert = tfq6_block_expert(picks, P, unit);
    if (expert == TFQ6_BLOCK_NONE) return;
    Tfq6ExpertDesc gd = gate_descs[expert];
    Tfq6ExpertDesc ud = up_descs[expert];
    const device half* sc_g = scales + ulong(gd.sc_off) + ulong(rb) * n_bc;
    const device half* sc_u = scales + ulong(ud.sc_off) + ulong(rb) * n_bc;
    bool g_has_sv = ((gd.flags & TFQ6_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ6_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ6_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_NO_VEC);
    float unit_g = tfq6_unit_f32(gd.rate_x2), unit_u = tfq6_unit_f32(ud.rate_x2);
    const device float* dg = DOT + (ulong(2u * unit) * n + r0 + lane) * n_bc;
    const device float* du = DOT + (ulong(2u * unit + 1u) * n + r0 + lane) * n_bc;
    const device float* xg = XSC + (2u * unit) * n_bc;
    const device float* xu = XSC + (2u * unit + 1u) * n_bc;
    const uint step = 32u * n_bc;

    float4 gv = float4(0.0f), uv = float4(0.0f);
    for (uint bc = 0u; bc < n_bc; ++bc) {
        float wsc_g = float(sc_g[bc]) * unit_g;
        float cg = wsc_g * xg[bc];
        gv.x = fma(dg[bc], cg, gv.x);
        gv.y = fma(dg[bc + step], cg, gv.y);
        gv.z = fma(dg[bc + 2u * step], cg, gv.z);
        gv.w = fma(dg[bc + 3u * step], cg, gv.w);
        float wsc_u = float(sc_u[bc]) * unit_u;
        float cu = wsc_u * xu[bc];
        uv.x = fma(du[bc], cu, uv.x);
        uv.y = fma(du[bc + step], cu, uv.y);
        uv.z = fma(du[bc + 2u * step], cu, uv.z);
        uv.w = fma(du[bc + 3u * step], cu, uv.w);
    }
    tfq6_fwht128_simd4(gv, lane);
    tfq6_fwht128_simd4(uv, lane);
    if (g_has_sv) {
        const device half* svp = su_sv + gd.sv_off + r0;
        gv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
    }
    if (u_has_sv) {
        const device half* svp = su_sv + ud.sv_off + r0;
        uv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
    }
    float4 act = float4(
        (gv.x / (1.0f + exp(-gv.x))) * uv.x,
        (gv.y / (1.0f + exp(-gv.y))) * uv.y,
        (gv.z / (1.0f + exp(-gv.z))) * uv.z,
        (gv.w / (1.0f + exp(-gv.w))) * uv.w
    );
    device bfloat* out = unit < routed ? ACT_OUT + ulong(unit) * n : ACT_SHARED + ulong(unit - routed) * n;
    tfq6_store4_padded(out, r0, n, lane, act, 0u);
}

// Blocks added in order, FWHT and sv, as tfq6_moe_down_batched_a8_bf16 ends; groups (hidden / 128, units) of 32.
[[max_total_threads_per_threadgroup(32)]]
kernel void tfq6_block_down(
    const device half* scales          [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq6ExpertDesc* descs [[buffer(2)]],
    const device int* picks            [[buffer(3)]],
    const device float* DOT            [[buffer(4)]],
    const device float* XSC            [[buffer(5)]],
    device bfloat* Y_OUT               [[buffer(6)]],
    device bfloat* Y_SHARED            [[buffer(7)]],
    constant Tfq6Blocks& P                 [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]],
    uint2 groups                       [[threadgroups_per_grid]],
    uint2 size                         [[threads_per_threadgroup]]
) {
    if (!tfq6_block_grid(uint3(groups, 1u), uint3(size, 1u), uint3(P.hidden >> 7, tfq6_block_units(P), 1u), 32u)) return;
    const uint rb = gid.x, unit = gid.y, r0 = rb * 128u, n = P.hidden, n_bc = P.inter >> 7, routed = P.rows * P.top;
    const uint expert = tfq6_block_expert(picks, P, unit);
    if (expert == TFQ6_BLOCK_NONE) return;
    Tfq6ExpertDesc desc = descs[expert];
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;
    float scale = tfq6_unit_f32(desc.rate_x2);
    const device float* d = DOT + (ulong(unit) * n + r0 + lane) * n_bc;
    const device float* xs = XSC + unit * n_bc;
    const uint step = 32u * n_bc;

    float4 v = float4(0.0f);
    for (uint bc = 0u; bc < n_bc; ++bc) {
        float wsc = float(sc_row[bc]) * scale;
        float c = wsc * xs[bc];
        v.x = fma(d[bc], c, v.x);
        v.y = fma(d[bc + step], c, v.y);
        v.z = fma(d[bc + 2u * step], c, v.z);
        v.w = fma(d[bc + 3u * step], c, v.w);
    }
    tfq6_fwht128_simd4(v, lane);
    if (has_sv) {
        v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
    }
    device bfloat* out = unit < routed ? Y_OUT + ulong(unit) * n : Y_SHARED + ulong(unit - routed) * n;
    tfq6_store4_padded(out, r0, n, lane, v, 0u);
}
