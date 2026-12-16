#if __METAL_VERSION__ >= 400
// K-split=4 NAX-i8 nb=1..16 down projection into DOT_DN (4 x 16 x tot_nm TGs, 256 threads).
[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_down_nax_i8_k4(
    const device uint* W               [[buffer(0)]],
    const device Tfq6ExpertDesc* descs [[buffer(1)]],
    const device int8_t* ACT_Q         [[buffer(2)]],
    const device Tfq6MoeTile* tiles    [[buffer(3)]],
    const device uint* bucket_slots    [[buffer(4)]],
    device float* DOT_DN               [[buffer(5)]],
    constant Tfq6Blocks& P             [[buffer(6)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint bc = gid.x, rb = gid.y, job = gid.z, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb == 0u) return;
    const uint nb = min(tile.nb, 16u), expert = tile.expert;
    const bool is_shared = (expert == P.shared);
    const Tfq6ExpertDesc desc = descs[expert];
    const uint r2 = desc.rate_x2;
    const Tfq6NaxTinyCfg c = tfq6_nax_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw);
    const device uint* blk = W + desc.word_off + ulong(rb) * 4ul * blk_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);

    threadgroup int8_t sm_a[16 * 128];
    threadgroup uint sm_u[16];
    union Tfq6NaxDn4Sm { int8_t b[128 * 128]; int32_t c[16 * 128]; };
    threadgroup Tfq6NaxDn4Sm sm;

    for (uint m = uint(sg); m < 16u; m += 8u) {
        threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(sm_a + m * 128u);
        if (m < nb) {
            const uint u = is_shared ? (routed + tile.pad0 + m) : bucket_slots[tile.off + m];
            if (lane == 0u) sm_u[m] = u;
            dst[lane] = reinterpret_cast<const device uint*>(ACT_Q + ulong(u) * 512u + bc * 128u)[lane];
        } else {
            dst[lane] = 0u;
        }
    }
    tfq6_nax_decode_block_to_sm_b(blk, r2, c, sg, lane, sm.b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sm.b, dextents<int32_t, 2>(128, 128));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(sm.c, dextents<int32_t, 2>(128, 16));
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, c_coop);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c_coop.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = uint(sg); m < nb; m += 8u) {
        device float4* dst = reinterpret_cast<device float4*>(DOT_DN + (ulong(sm_u[m]) * 4u + bc) * n + r0);
        dst[lane] = float4(reinterpret_cast<const threadgroup int4*>(sm.c + m * 128u)[lane]);
    }
}

// Kernel 2c: 32T 1-warp Down Reduce + FWHT128 + sv -> BF16 Y_OUT / Y_SHARED (grid: 16 x units)
[[max_total_threads_per_threadgroup(32)]]
kernel void tfq6_mr_down_reduce_k4(
    const device half* scales               [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6ExpertDesc* down_descs [[buffer(2)]],
    const device int* picks                 [[buffer(3)]],
    const device float* DOT_DN              [[buffer(4)]],
    const device float* ACT_SXS             [[buffer(5)]],
    device bfloat* Y_OUT                    [[buffer(6)]],
    device bfloat* Y_SHARED                 [[buffer(7)]],
    constant Tfq6Blocks& P                  [[buffer(8)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, unit = P.stage + gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const uint expert = tfq6_nax_block_expert(picks, P, unit);
    if (expert == TFQ6_NAX_NONE) return;

    const Tfq6ExpertDesc desc = down_descs[expert];
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
    const float unit_sc = tfq6_unit_f32(desc.rate_x2);
    const device float* asx = ACT_SXS + ulong(unit) * 4u;
    const device float* dp = DOT_DN + ulong(gid.y) * 4ul * n + r0 + lane;

    float4 v = float4(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
        const ulong off = ulong(k) * n;
        v.x = fma(dp[off],       sc_k, v.x);
        v.y = fma(dp[off + 32u], sc_k, v.y);
        v.z = fma(dp[off + 64u], sc_k, v.z);
        v.w = fma(dp[off + 96u], sc_k, v.w);
    }
    tfq6_fwht128_simd4(v, lane);
    if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
        const device half* svp = su_sv + desc.sv_off + r0;
        v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
    }
    device bfloat* out = (unit < routed) ? (Y_OUT + ulong(unit) * n) : (Y_SHARED + ulong(unit - routed) * n);
    tfq6_store4_padded(out, r0, n, lane, v, 0u);
}

// Kernel 3a: Shared Expert GU (runs concurrently with router+bucket — 0 tiles/picks dependency!) Grid: (16, 4, 2)
[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_gu_nax_i8_shared(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs_g [[buffer(3)]],
    const device Tfq6ExpertDesc* descs_u [[buffer(4)]],
    const device bfloat* X             [[buffer(5)]],
    device float* DOT                  [[buffer(6)]],
    device float* XSC                  [[buffer(7)]],
    constant Tfq6Blocks& P             [[buffer(8)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    (void)scales;
    const uint bc = gid.x, rb = gid.y, proj = gid.z;
    const uint nb = min(P.rows, 16u), expert = P.shared, routed = P.rows * P.top;
    const Tfq6ExpertDesc desc = (proj == 0u) ? descs_g[expert] : descs_u[expert];
    const bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;

    threadgroup int8_t sm_a[16 * 128];
    union Tfq6NaxShGuSm { int8_t b[128 * 128]; int32_t c[16 * 128]; };
    threadgroup Tfq6NaxShGuSm sm;

    for (uint m = uint(sg); m < 16u; m += 8u) {
        threadgroup int8_t* dst = sm_a + m * 128u;
        if (m < nb) {
            float sxs_val;
            tfq6_nax_quant128_i8(X + ulong(m) * P.hidden, su_ptr, has_su, bc * 128u, P.hidden, lane, dst, sxs_val);
            if (lane == 0u && rb == 0u) XSC[ulong(2u * (routed + m) + proj) * 16u + bc] = sxs_val;
        } else {
            reinterpret_cast<threadgroup uint*>(dst)[lane] = 0u;
        }
    }

    const uint r2 = desc.rate_x2;
    const Tfq6NaxTinyCfg c = tfq6_nax_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), rb_stride = 16ul * blk_stride;
    const device uint* blk = W + desc.word_off + ulong(rb) * rb_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);
    tfq6_nax_decode_block_to_sm_b(blk, r2, c, sg, lane, sm.b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sm.b, dextents<int32_t, 2>(128, 128));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(sm.c, dextents<int32_t, 2>(128, 16));
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, c_coop);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c_coop.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = rb * 128u;
    for (uint m = uint(sg); m < nb; m += 8u) {
        device float4* dst = reinterpret_cast<device float4*>(DOT + (ulong(2u * (routed + m) + proj) * 16u + bc) * P.inter + r0);
        dst[lane] = float4(reinterpret_cast<const threadgroup int4*>(sm.c + m * 128u)[lane]);
    }
}

// Kernel 3b: Shared Expert Down K4 (runs concurrently with routed GU_REDUCE! Writes disjoint DOT_DN_SH!) Grid: (4
[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_down_nax_i8_k4_shared(
    const device uint* W               [[buffer(0)]],
    const device Tfq6ExpertDesc* descs [[buffer(1)]],
    const device int8_t* ACT_Q         [[buffer(2)]],
    device float* DOT_DN_SH            [[buffer(3)]],
    constant Tfq6Blocks& P             [[buffer(4)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint bc = gid.x, rb = gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const uint nb = min(P.rows, 16u), expert = P.shared;
    const Tfq6ExpertDesc desc = descs[expert];
    const uint r2 = desc.rate_x2;
    const Tfq6NaxTinyCfg c = tfq6_nax_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw);
    const device uint* blk = W + desc.word_off + ulong(rb) * 4ul * blk_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);

    threadgroup int8_t sm_a[16 * 128];
    union Tfq6NaxShDnSm { int8_t b[128 * 128]; int32_t c[16 * 128]; };
    threadgroup Tfq6NaxShDnSm sm;

    for (uint m = uint(sg); m < 16u; m += 8u) {
        threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(sm_a + m * 128u);
        if (m < nb) {
            dst[lane] = reinterpret_cast<const device uint*>(ACT_Q + ulong(routed + m) * 512u + bc * 128u)[lane];
        } else {
            dst[lane] = 0u;
        }
    }
    tfq6_nax_decode_block_to_sm_b(blk, r2, c, sg, lane, sm.b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sm.b, dextents<int32_t, 2>(128, 128));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(sm.c, dextents<int32_t, 2>(128, 16));
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, c_coop);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c_coop.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = uint(sg); m < nb; m += 8u) {
        device float4* dst = reinterpret_cast<device float4*>(DOT_DN_SH + (ulong(m) * 4u + bc) * n + r0);
        dst[lane] = float4(reinterpret_cast<const threadgroup int4*>(sm.c + m * 128u)[lane]);
    }
}


// Wave 11B: Fused TFQ Down K4 Reduce + MoE Mix + HC Writeback + Unscaled NW + atomic HC_SS! Grid = (hidden/128
struct Tfq6MoeWbArgs {
    uint rows;
    uint top;
    uint experts;
    uint shared;
    uint hidden;
    uint inter;
    uint stage;
    uint round_mid;
};

[[max_total_threads_per_threadgroup(288)]]
kernel void tfq6_mr_down_reduce_mix_wb_norm_k4(
    const device half* scales               [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6ExpertDesc* down_descs [[buffer(2)]],
    const device int* picks                 [[buffer(3)]],
    const device float* DOT_DN              [[buffer(4)]],
    const device float* ACT_SXS             [[buffer(5)]],
    const device bfloat* W_ROUTE            [[buffer(6)]],
    const device bfloat* SH_GATE            [[buffer(7)]],
    device bfloat* H                        [[buffer(8)]],
    const device bfloat* INJ                [[buffer(9)]],
    const device float* NW                  [[buffer(10)]],
    device bfloat* OUT_NORM                 [[buffer(11)]],
    device atomic_int* HC_SS                [[buffer(12)]],
    device int* HC_SS_NEXT                  [[buffer(13)]],
    constant Tfq6MoeWbArgs& P               [[buffer(14)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort sgi                              [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, r = gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const uint unit = (uint(sgi) < P.top) ? (r * P.top + uint(sgi)) : (routed + r);
    const uint expert = (uint(sgi) < P.top) ? uint(picks[unit]) : P.shared;
    float4 v = float4(0.0f);
    if (expert < P.experts || uint(sgi) == P.top) {
        const Tfq6ExpertDesc desc = down_descs[expert];
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
        const float unit_sc = tfq6_unit_f32(desc.rate_x2);
        const device float* asx = ACT_SXS + ulong(unit) * 4ul;
        const device float* dp = DOT_DN + ulong(unit) * 4ul * n + r0 + lane;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
            const ulong off = ulong(k) * n;
            v.x = fma(dp[off],       sc_k, v.x);
            v.y = fma(dp[off + 32u], sc_k, v.y);
            v.z = fma(dp[off + 64u], sc_k, v.z);
            v.w = fma(dp[off + 96u], sc_k, v.w);
        }
        tfq6_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
            const device half* svp = su_sv + desc.sv_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
    }
    const float4 vb = float4(bfloat4(v));
    const float wt = (uint(sgi) < P.top)
        ? float(W_ROUTE[r * P.top + uint(sgi)])
        : (1.0f / (1.0f + metal::exp(-float(SH_GATE[r]))));
    threadgroup float sm[9][128];
    sm[sgi][lane]       = vb.x * wt;
    sm[sgi][lane + 32u] = vb.y * wt;
    sm[sgi][lane + 64u] = vb.z * wt;
    sm[sgi][lane + 96u] = vb.w * wt;
    if (rb == 0u && r == 0u && sgi == 4u) HC_SS_NEXT[lane] = 0; // 32 ints = 8*4
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi < 4u) {
        const uint s = uint(sgi);
        float4 br = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            br.x += sm[k][lane];
            br.y += sm[k][lane + 32u];
            br.z += sm[k][lane + 64u];
            br.w += sm[k][lane + 96u];
        }
        br = float4(bfloat4(br));
        const float iv = float(INJ[r * 4u + s]);
        const bool round_mid = (P.round_mid != 0u);
        const ulong off = ulong(r) * (4ul * n) + ulong(s) * n + r0 + lane;
        const ulong nw_off = ulong(s) * n + r0 + lane;
        const float h0 = float(H[off]), h1 = float(H[off + 32u]), h2 = float(H[off + 64u]), h3 = float(H[off + 96u]);
        const bfloat nh0 = round_mid ? bfloat(h0 + float(bfloat(br.x * iv))) : bfloat(fma(br.x, iv, h0));
        const bfloat nh1 = round_mid ? bfloat(h1 + float(bfloat(br.y * iv))) : bfloat(fma(br.y, iv, h1));
        const bfloat nh2 = round_mid ? bfloat(h2 + float(bfloat(br.z * iv))) : bfloat(fma(br.z, iv, h2));
        const bfloat nh3 = round_mid ? bfloat(h3 + float(bfloat(br.w * iv))) : bfloat(fma(br.w, iv, h3));
        H[off] = nh0; H[off + 32u] = nh1; H[off + 64u] = nh2; H[off + 96u] = nh3;
        const float4 hv = float4(float(nh0), float(nh1), float(nh2), float(nh3));
        OUT_NORM[off]       = bfloat(hv.x * NW[nw_off]);
        OUT_NORM[off + 32u] = bfloat(hv.y * NW[nw_off + 32u]);
        OUT_NORM[off + 64u] = bfloat(hv.z * NW[nw_off + 64u]);
        OUT_NORM[off + 96u] = bfloat(hv.w * NW[nw_off + 96u]);
        const float ss = simd_sum(fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, hv.w * hv.w))));
        if (lane == 0u) {
            atomic_fetch_add_explicit(HC_SS + r * 4u + s, int(rint(clamp(ss * 1024.0f, 0.0f, 1.0e8f))), memory_order_relaxed);
        }
    }
}

#endif
