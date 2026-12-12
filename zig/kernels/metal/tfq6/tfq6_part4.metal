
// Batched routed expert down_proj -> FP32 or BF16 [rows, top_k, orig_n] (0 bit diffs vs solo!)

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads.
template <typename T_OUT>
kernel void tfq6_moe_down_batched_impl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device T_OUT* Y_OUT                [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeExactSm sm;
    threadgroup uint sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_exact_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, ACT_IN, false, sm_slots, sm.a, sm.out, P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        tfq6_store4_padded(Y_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}

template [[host_name("tfq6_moe_down_batched")]]      [[kernel]] decltype(tfq6_moe_down_batched_impl<float>)  tfq6_moe_down_batched_impl<float>;
template [[host_name("tfq6_moe_down_batched_bf16")]] [[kernel]] decltype(tfq6_moe_down_batched_impl<bfloat>) tfq6_moe_down_batched_impl<bfloat>;

// Helper: quantize up to TFQ6_MOE_TILE_BM (16) bucketed token vectors for block `bc` into sm_a[16*128] + sm_xsc[16].
inline void tfq6_moe_fill_sm_a8(
    const device bfloat* X_in,
    const device half* su_ptr,
    bool has_su,
    bool is_up_src,
    const threadgroup uint* sm_slots,
    threadgroup int8_t* sm_a,
    threadgroup float* sm_xsc,
    constant Tfq6MoeParams& P,
    uint bc,
    uint nb,
    ushort sg,
    ushort lane
) {
    uint c0 = bc * 128u;
    for (uint rl = uint(sg); rl < TFQ6_MOE_TILE_BM; rl += 8u) {
        threadgroup int8_t* dst = sm_a + rl * 128u;
        if (rl < nb) {
            uint sl = sm_slots[rl];
            uint src_row = is_up_src ? (sl / P.top_k) : sl;
            float4 vx = tfq6_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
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
            if (lane == 0u) sm_xsc[rl] = sc;
        } else {
            dst[lane] = 0; dst[lane + 32u] = 0; dst[lane + 64u] = 0; dst[lane + 96u] = 0;
            if (lane == 0u) sm_xsc[rl] = 0.0f;
        }
    }
}

// Helper: single-projection A8 batched MoE pass (Metal 4 16x128x128 NAX / Metal 3.1 exact int32).
inline void tfq6_moe_a8_proj_pass(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    bool has_su,
    uint r2,
    const device bfloat* X_in,
    bool is_up_src,
    const threadgroup uint* sm_slots,
    threadgroup Tfq6MoeA8Tg16& tg,
    threadgroup int8_t* sm_a,
    threadgroup float* sm_xsc,
    threadgroup float* dst_out,
    constant Tfq6MoeParams& P,
    uint nb,
    ushort sg,
    ushort lane
) {
    uint n_bc = P.k >> 7;
    uint tw = 4u * r2;
    float unit = tfq6_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    constexpr auto desc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X_in, su_ptr, has_su, is_up_src, sm_slots, sm_a, sm_xsc, P, bc, nb, sg, lane);
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * sm_xsc[uint(idx[1])], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(dst_out, dextents<int32_t, 2>(128, 16));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    (void)tg;
    float acc[TFQ6_MOE_TILE_BM];
    TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X_in, su_ptr, has_su, is_up_src, sm_slots, sm_a, sm_xsc, P, bc, nb, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bacc[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < nb; ++m) {
                const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        for (uint m = 0u; m < nb; ++m) {
            float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
            if ((lane & 1u) == 0u) acc[m] = fma(s, wsc * sm_xsc[m], acc[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 1u) == 0u) {
        for (uint m = 0u; m < nb; ++m) dst_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

// Batched A8 INT8 2-proj Ergo MoE: up_proj + ReLU(x)^2 -> BF16
kernel void tfq6_moe_up_relu2_batched_a8(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* X             [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* ACT_OUT             [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_a8_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, X, true, sm_slots, tg, sm_a, sm_xsc, tg.out_gu[0], P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out_gu[0] + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}

// Batched A8 INT8 3-proj GLM/Inkling MoE: gate + up + SiLU(gate)*up -> BF16

// Uses Metal 4 16x128x128 NAX matmul2d (or Metal 3.1 exact int32) and shares sm_a when gate.su_off == up.su_off!
kernel void tfq6_moe_gu_swiglu_batched_a8(
    const device uint* W                    [[buffer(0)]],
    const device half* scales               [[buffer(1)]],
    const device half* su_sv                [[buffer(2)]],
    const device uchar* rb_rates            [[buffer(3)]],
    const device ulong* rb_woffs            [[buffer(4)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(5)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(6)]],
    const device bfloat* X                  [[buffer(7)]],
    const device Tfq6MoeTile* tiles         [[buffer(8)]],
    const device uint* bucket_slots         [[buffer(9)]],
    device bfloat* ACT_OUT                  [[buffer(10)]],
    constant Tfq6MoeParams& P               [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc gd = gate_descs[tl.expert];
    Tfq6ExpertDesc ud = up_descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2_g = 6u, r2_u = 6u;
    const device uint* W_rb_g = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, gd, rb, n_bc, r2_g);
    const device uint* W_rb_u = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, ud, rb, n_bc, r2_u);
    const device half* sc_g = scales + ulong(gd.sc_off) + ulong(rb) * n_bc;
    const device half* sc_u = scales + ulong(ud.sc_off) + ulong(rb) * n_bc;

    bool g_has_su = ((gd.flags & TFQ6_FLAG_HAS_SU) != 0u) && (gd.su_off != TFQ6_NO_VEC);
    bool g_has_sv = ((gd.flags & TFQ6_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ6_NO_VEC);
    bool u_has_su = ((ud.flags & TFQ6_FLAG_HAS_SU) != 0u) && (ud.su_off != TFQ6_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ6_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_NO_VEC);
    bool same_su  = (g_has_su == u_has_su) && (!g_has_su || (gd.su_off == ud.su_off));

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tw_g = 4u * r2_g, tw_u = 4u * r2_u;
    float unit_g = tfq6_unit_f32(r2_g), unit_u = tfq6_unit_f32(r2_u);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    constexpr auto desc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_g = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto acc_u = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
        ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cg = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cg);
        float wsc_g = float(sc_g[bc]) * unit_g;
        TFQ6_UNROLL for (ushort i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto idx = cg.get_multidimensional_index(i);
                if (uint(idx[1]) < tl.nb) acc_g[i] = fma(float(cg[i]), wsc_g * sm_xsc[uint(idx[1])], acc_g[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!same_su) {
            tfq6_moe_fill_sm_a8(X, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
        }
        ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cu = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cu);
        float wsc_u = float(sc_u[bc]) * unit_u;
        TFQ6_UNROLL for (ushort i = 0; i < cu.get_capacity(); ++i) {
            if (cu.is_valid_element(i)) {
                auto idx = cu.get_multidimensional_index(i);
                if (uint(idx[1]) < tl.nb) acc_u[i] = fma(float(cu[i]), wsc_u * sm_xsc[uint(idx[1])], acc_u[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutG(tg.out_gu[0], dextents<int32_t, 2>(128, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutU(tg.out_gu[1], dextents<int32_t, 2>(128, 16));
    acc_g.store(tOutG);
    acc_u.store(tOutU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    float acc_g[TFQ6_MOE_TILE_BM], acc_u[TFQ6_MOE_TILE_BM];
    TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
        float bg[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bg[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < tl.nb; ++m) {
                const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                bg[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bg[m]);
            }
        }
        float wsc_g = float(sc_g[bc]) * unit_g;
        for (uint m = 0u; m < tl.nb; ++m) {
            float s = bg[m] + simd_shuffle_xor(bg[m], 1);
            if ((lane & 1u) == 0u) acc_g[m] = fma(s, wsc_g * sm_xsc[m], acc_g[m]);
        }

        if (!same_su) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tfq6_moe_fill_sm_a8(X, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
        float bu[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bu[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < tl.nb; ++m) {
                const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                bu[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bu[m]);
            }
        }
        float wsc_u = float(sc_u[bc]) * unit_u;
        for (uint m = 0u; m < tl.nb; ++m) {
            float s = bu[m] + simd_shuffle_xor(bu[m], 1);
            if ((lane & 1u) == 0u) acc_u[m] = fma(s, wsc_u * sm_xsc[m], acc_u[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 1u) == 0u) {
        for (uint m = 0u; m < tl.nb; ++m) {
            tg.out_gu[0][m * 128u + uint(sg) * 16u + row_in_tile] = acc_g[m];
            tg.out_gu[1][m * 128u + uint(sg) * 16u + row_in_tile] = acc_u[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* yg = tg.out_gu[0] + rl * 128u;
        const threadgroup float* yu = tg.out_gu[1] + rl * 128u;
        float4 gv = float4(yg[lane], yg[lane + 32u], yg[lane + 64u], yg[lane + 96u]);
        float4 uv = float4(yu[lane], yu[lane + 32u], yu[lane + 64u], yu[lane + 96u]);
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
            tfq6m_activate(gv.x, uv.x, P.act_mode, P.cap0, P.cap1),
            tfq6m_activate(gv.y, uv.y, P.act_mode, P.cap0, P.cap1),
            tfq6m_activate(gv.z, uv.z, P.act_mode, P.cap0, P.cap1),
            tfq6m_activate(gv.w, uv.w, P.act_mode, P.cap0, P.cap1)
        );
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, act, 0u);
    }
}

// Batched A8 INT8 routed expert down_proj -> FP32 or BF16 [rows, top_k, orig_n]
template <typename T_OUT>
kernel void tfq6_moe_down_batched_a8_impl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device T_OUT* Y_OUT                [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_a8_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, ACT_IN, false, sm_slots, tg, sm_a, sm_xsc, tg.out_gu[0], P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out_gu[0] + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        tfq6_store4_padded(Y_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}

template [[host_name("tfq6_moe_down_batched_a8")]]      [[kernel]] decltype(tfq6_moe_down_batched_a8_impl<float>)  tfq6_moe_down_batched_a8_impl<float>;
template [[host_name("tfq6_moe_down_batched_a8_bf16")]] [[kernel]] decltype(tfq6_moe_down_batched_a8_impl<bfloat>) tfq6_moe_down_batched_a8_impl<bfloat>;
