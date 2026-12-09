
// Solo / small-M 3-proj GLM/Inkling MoE: gate + up + SiLU(gate) * up -> BF16

// Reuses rotated X in TG SRAM whenever gate & up share su_off!

// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
kernel void tfq6_moe_gate_up_silu_bf16(
    const device uint* W                    [[buffer(0)]],
    const device half* scales               [[buffer(1)]],
    const device half* su_sv                [[buffer(2)]],
    const device uchar* rb_rates            [[buffer(3)]],
    const device ulong* rb_woffs            [[buffer(4)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(5)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(6)]],
    const device bfloat* X                  [[buffer(7)]],
    const device uint* expert_inds          [[buffer(8)]],
    device bfloat* ACT_OUT                  [[buffer(9)]],
    constant Tfq6MoeParams& P               [[buffer(10)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq6ExpertDesc gd = gate_descs[e];
    Tfq6ExpertDesc ud = up_descs[e];
    uint n_bc = P.k >> 7;
    const device bfloat* x_row = X + ulong(row) * P.orig_k;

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

    threadgroup float sm_x[128];
    threadgroup float sm_out[128];
    float4 gv = float4(0.0f), uv = float4(0.0f);

    if (same_su) {
        const device half* su_ptr = g_has_su ? (su_sv + gd.su_off) : su_sv;
        uint tw_g = 4u * r2_g, tw_u = 4u * r2_u;
        float unit_g = tfq6_unit_f32(r2_g), unit_u = tfq6_unit_f32(r2_u);
        uint row_in_tile = uint(lane) >> 1;
        uint col8 = (uint(lane) & 1u) * 8u;
        float acc_g = 0.0f, acc_u = 0.0f;

        for (uint bc = 0u; bc < n_bc; ++bc) {
            if (sg == 0u) {
                uint c0 = bc * 128u;
                float4 vx = tfq6_load4_padded(x_row, c0, P.orig_k, lane);
                if (g_has_su) {
                    vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
                }
                tfq6_fwht128_simd4(vx, lane);
                sm_x[lane] = vx.x; sm_x[lane + 32u] = vx.y; sm_x[lane + 64u] = vx.z; sm_x[lane + 96u] = vx.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
            ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
            float bg = 0.0f, bu = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
                float4 x0 = xp[0], x1 = xp[1];
                char4 wg0, wg1, wu0, wu1;
                tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, wg0, wg1);
                bg = tfq6_fma8_exact(wg0, wg1, x0, x1, bg);
                tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, wu0, wu1);
                bu = tfq6_fma8_exact(wu0, wu1, x0, x1, bu);
            }
            acc_g = fma(bg, float(sc_g[bc]) * unit_g, acc_g);
            acc_u = fma(bu, float(sc_u[bc]) * unit_u, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc_g += simd_shuffle_xor(acc_g, 1);
        if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc_g;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            gv = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq6_fwht128_simd4(gv, lane);
            if (g_has_sv) {
                const device half* svp = su_sv + gd.sv_off + r0;
                gv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc_u += simd_shuffle_xor(acc_u, 1);
        if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc_u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uv = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq6_fwht128_simd4(uv, lane);
            if (u_has_sv) {
                const device half* svp = su_sv + ud.sv_off + r0;
                uv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
        }
    } else {
        gv = tfq6_moe_eval_rowblk_f32(
            W_rb_g, sc_g, x_row,
            g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_sv ? (su_sv + gd.sv_off) : su_sv,
            g_has_su, g_has_sv, r2_g, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
        );
        uv = tfq6_moe_eval_rowblk_f32(
            W_rb_u, sc_u, x_row,
            u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_sv ? (su_sv + ud.sv_off) : su_sv,
            u_has_su, u_has_sv, r2_u, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
        );
    }

    if (sg == 0u) {
        float4 act = float4(
            tfq6m_activate(gv.x, uv.x, P.act_mode, P.cap0, P.cap1),
            tfq6m_activate(gv.y, uv.y, P.act_mode, P.cap0, P.cap1),
            tfq6m_activate(gv.z, uv.z, P.act_mode, P.cap0, P.cap1),
            tfq6m_activate(gv.w, uv.w, P.act_mode, P.cap0, P.cap1)
        );
        tfq6_store4_padded(ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n, r0, P.orig_n, lane, act, 0u);
    }
}

// Solo / small-M parallel routed expert down_proj -> FP32 or BF16 [rows, top_k, orig_n]

// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
template <typename T_OUT>
kernel void tfq6_moe_down_impl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    device T_OUT* Y_OUT                [[buffer(8)]],
    constant Tfq6MoeParams& P          [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq6ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);

    threadgroup float sm_x[128];
    threadgroup float sm_out[128];
    float4 v = tfq6_moe_eval_rowblk_f32(
        W_rb, sc_row, ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k,
        has_su ? (su_sv + desc.su_off) : su_sv,
        has_sv ? (su_sv + desc.sv_off) : su_sv,
        has_su, has_sv, r2, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        tfq6_store4_padded(Y_OUT + (ulong(row) * P.top_k + slot) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}

template [[host_name("tfq6_moe_down_f32")]]  [[kernel]] decltype(tfq6_moe_down_impl<float>)  tfq6_moe_down_impl<float>;
template [[host_name("tfq6_moe_down_bf16")]] [[kernel]] decltype(tfq6_moe_down_impl<bfloat>) tfq6_moe_down_impl<bfloat>;

// Solo / small-M 3-proj routed expert down_proj + FP32 weighted top-k sum -> BF16

// Grid: threadgroups(P.n / 128, P.rows, 1) of 256 threads.
kernel void tfq6_moe_down_sum_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    const device float* expert_weights [[buffer(8)]],
    device bfloat* OUT                 [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    threadgroup float sm_x[128];
    threadgroup float sm_out[128];

    float4 total = float4(0.0f);
    for (uint slot = 0u; slot < P.top_k; ++slot) {
        uint e = expert_inds[ulong(row) * P.top_k + slot];
        float wk = expert_weights[ulong(row) * P.top_k + slot];
        Tfq6ExpertDesc desc = descs[e];

        uint r2 = 6u;
        const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
        bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
        bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);

        float4 v = tfq6_moe_eval_rowblk_f32(
            W_rb, sc_row, ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k,
            has_su ? (su_sv + desc.su_off) : su_sv,
            has_sv ? (su_sv + desc.sv_off) : su_sv,
            has_su, has_sv, r2, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
        );
        if (sg == 0u) total = fma(float4(wk), v, total);
    }
    if (sg == 0u) {
        tfq6_store4_padded(OUT + ulong(row) * P.orig_n, r0, P.orig_n, lane, total, P.add_res);
    }
}

// ============================================================================

// 7. Batched Expert-Tiled MoE Kernels (GPU Bucketing + A16 Exact & A8 NAX-i8)

//    - tfq6_moe_bucket_tokens         : GPU-resident bucketing (<= 512 experts)

//    - tfq6_moe_up_relu2_batched      : 2-proj Ergo A16 exact (0 bit diffs vs solo!)

//    - tfq6_moe_gu_swiglu_batched     : 3-proj GLM/Inkling A16 exact (0 bit diffs vs solo!)

//    - tfq6_moe_down_batched          : Ergo / GLM down_proj A16 exact -> FP32 (0 bit diffs!)

//    - tfq6_moe_up_relu2_batched_a8   : 2-proj Ergo A8 Metal 4 16x128x128 NAX / M3.1 int32

//    - tfq6_moe_gu_swiglu_batched_a8  : 3-proj GLM/Inkling A8 Metal 4 16x128x128 NAX / M3.1 int32

//    - tfq6_moe_down_batched_a8       : down_proj A8 Metal 4 16x128x128 NAX / M3.1 int32 -> FP32

// ============================================================================
kernel void tfq6_moe_bucket_tokens(
    const device uint* expert_inds  [[buffer(0)]],
    device Tfq6MoeTile* tiles       [[buffer(1)]],
    device uint* bucket_slots       [[buffer(2)]],
    constant Tfq6MoeBucketParams& P [[buffer(3)]],
    ushort tid                      [[thread_index_in_threadgroup]]
) {
    if (P.n_experts > 512u) return;
    uint bm = (P.tile_bm > 0u && P.tile_bm <= TFQ6_MOE_TILE_BM) ? P.tile_bm : TFQ6_MOE_TILE_BM;
    threadgroup uint cnt[512];
    threadgroup uint off[512];

    for (uint e = uint(tid); e < P.n_experts; e += 256u) cnt[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = P.rows * P.top_k;
    uint max_tiles = (total + bm - 1u) / bm + P.n_experts;
    if (tid == 0u) {
        for (uint s = 0u; s < total; ++s) {
            uint e = expert_inds[s];
            if (e < P.n_experts) cnt[e]++;
        }
        uint acc = 0u, nt = 0u;
        for (uint e = 0u; e < P.n_experts; ++e) {
            off[e] = acc;
            uint c = cnt[e];
            for (uint m = 0u; m < c; m += bm) {
                tiles[nt++] = { e, acc + m, min(bm, c - m), 0u };
            }
            acc += c;
        }
        for (uint t = nt; t < max_tiles; ++t) tiles[t] = { 0u, 0u, 0u, 0u };
        for (uint s = 0u; s < total; ++s) {
            uint e = expert_inds[s];
            if (e < P.n_experts) bucket_slots[off[e]++] = s;
        }
    }
}

// Helper: exact A16 single-projection batched expert dot into `sm_out[nb * 128]`.
inline void tfq6_moe_exact_proj_pass(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    bool has_su,
    uint r2,
    const device bfloat* X_in,
    bool is_up_src,
    const threadgroup uint* sm_slots,
    threadgroup float* sm_a,
    threadgroup float* sm_out,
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

    float acc[TFQ6_MOE_TILE_BM];
    TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < nb; rl += 8u) {
            uint sl = sm_slots[rl];
            uint src_row = is_up_src ? (sl / P.top_k) : sl;
            float4 vx = tfq6_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
            if (has_su) {
                vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
            }
            tfq6_fwht128_simd4(vx, lane);
            threadgroup float* dst = sm_a + rl * 128u;
            dst[lane] = vx.x; dst[lane + 32u] = vx.y; dst[lane + 64u] = vx.z; dst[lane + 96u] = vx.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bacc[m] = 0.0f;

        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < nb; ++m) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_a + m * 128u + xoff);
                bacc[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc[m]);
            }
        }
        float fsc = float(sc_row[bc]) * unit;
        for (uint m = 0u; m < nb; ++m) acc[m] = fma(bacc[m], fsc, acc[m]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint m = 0u; m < nb; ++m) {
        float v = acc[m] + simd_shuffle_xor(acc[m], 1);
        if ((lane & 1u) == 0u) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Batched 2-proj Ergo MoE: up_proj + ReLU(x)^2 -> BF16 (0 bit diffs vs tfq6_moe_up_relu2_bf16!)

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads.
kernel void tfq6_moe_up_relu2_batched(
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

    threadgroup Tfq6MoeExactSm sm;
    threadgroup uint sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_exact_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, X, true, sm_slots, sm.a, sm.out, P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}

// Batched 3-proj GLM/Inkling MoE: gate + up + SiLU(gate)*up -> BF16 (0 bit diffs vs solo!)

// Reuses rotated X across gate & up whenever gate.su_off == up.su_off!

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads.
kernel void tfq6_moe_gu_swiglu_batched(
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

    threadgroup Tfq6MoeExactSm sm_au;               // 8 KiB (sm_a in K-loop, out_u in epilogue)
    threadgroup float sm_g[TFQ6_MOE_TILE_BM * 128u]; // 8 KiB -> 16 KiB TG SRAM total!
    threadgroup uint sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (same_su) {
        const device half* su_ptr = g_has_su ? (su_sv + gd.su_off) : su_sv;
        uint tw_g = 4u * r2_g, tw_u = 4u * r2_u;
        float unit_g = tfq6_unit_f32(r2_g), unit_u = tfq6_unit_f32(r2_u);
        uint row_in_tile = uint(lane) >> 1;
        uint col8 = (uint(lane) & 1u) * 8u;

        float acc_g[TFQ6_MOE_TILE_BM], acc_u[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (uint bc = 0u; bc < n_bc; ++bc) {
            uint c0 = bc * 128u;
            for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
                uint src_row = sm_slots[rl] / P.top_k;
                float4 vx = tfq6_load4_padded(X + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
                if (g_has_su) {
                    vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
                }
                tfq6_fwht128_simd4(vx, lane);
                threadgroup float* dst = sm_au.a + rl * 128u;
                dst[lane] = vx.x; dst[lane + 32u] = vx.y; dst[lane + 64u] = vx.z; dst[lane + 96u] = vx.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
            ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
            float bg[TFQ6_MOE_TILE_BM], bu[TFQ6_MOE_TILE_BM];
            TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) { bg[m] = 0.0f; bu[m] = 0.0f; }

            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 wg0, wg1, wu0, wu1;
                tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, wg0, wg1);
                tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, wu0, wu1);
                uint xoff = tc8 * 16u + col8;
                for (uint m = 0u; m < tl.nb; ++m) {
                    const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_au.a + m * 128u + xoff);
                    float4 x0 = xp[0], x1 = xp[1];
                    bg[m] = tfq6_fma8_exact(wg0, wg1, x0, x1, bg[m]);
                    bu[m] = tfq6_fma8_exact(wu0, wu1, x0, x1, bu[m]);
                }
            }
            float fsc_g = float(sc_g[bc]) * unit_g;
            float fsc_u = float(sc_u[bc]) * unit_u;
            for (uint m = 0u; m < tl.nb; ++m) {
                acc_g[m] = fma(bg[m], fsc_g, acc_g[m]);
                acc_u[m] = fma(bu[m], fsc_u, acc_u[m]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < tl.nb; ++m) {
            float vg = acc_g[m] + simd_shuffle_xor(acc_g[m], 1);
            float vu = acc_u[m] + simd_shuffle_xor(acc_u[m], 1);
            if ((lane & 1u) == 0u) {
                sm_g[m * 128u + uint(sg) * 16u + row_in_tile]      = vg;
                sm_au.out[m * 128u + uint(sg) * 16u + row_in_tile] = vu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        tfq6_moe_exact_proj_pass(W_rb_g, sc_g, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, r2_g, X, true, sm_slots, sm_au.a, sm_g, P, tl.nb, sg, lane);
        tfq6_moe_exact_proj_pass(W_rb_u, sc_u, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, r2_u, X, true, sm_slots, sm_au.a, sm_au.out, P, tl.nb, sg, lane);
    }

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* yg = sm_g + rl * 128u;
        const threadgroup float* yu = sm_au.out + rl * 128u;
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
