// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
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
[[max_total_threads_per_threadgroup(256)]]
