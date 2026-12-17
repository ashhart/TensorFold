// KERNEL 2A: Ultra-Lean `cnt == 1` Gate/Up (ZERO multi-token register bloat!) Grid: (N/16, ks_gu, 2 * max_slots)
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_gu_1sg_m1(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           x_rot_g [[buffer(5)]],
    const device half*           x_rot_u [[buffer(6)]],
    device float*                part_gu [[buffer(7)]],
    constant Tfq6MoeArgs&        a       [[buffer(8)]],
    uint3 gid   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z >> 1u;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if (cnt != 1u) return;

    const uint is_up = gid.z & 1u;
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint sk = gid.y;
    const uint n_rb = a.N >> 7u, n_bc = a.K >> 7u;
    if (rb >= n_rb) return;

    const uint e = slots[3u * slot];
    const uint pos = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];

    const uint r2 = is_up ? uint(desc.u_r2) : uint(desc.g_r2);
    const ulong w_off = is_up ? desc.u_w_off : desc.g_w_off;
    const uint sc_off = is_up ? desc.u_sc_off : desc.g_sc_off;

    const uint ks = max(1u, a.ks_gu);
    const uint bc_per = (n_bc + ks - 1u) / ks;
    const uint bc0 = sk * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);

    const device half* X_buf = (is_up && ((desc.flags & 1u) == 0u)) ? x_rot_u : x_rot_g;
    const device half* X_e = X_buf + ulong(pos) * ulong(a.K);

    const float acc = tfq6_dispatch_m1(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
    if ((lane & 1u) == 0u) {
        const uint row_in_tile = uint(lane) >> 1u;
        part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(pos)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + tr8 * 16u + row_in_tile] = acc;
    }
}

// KERNEL 2B: Multi-Token `cnt >= 2` Gate/Up (2..4 tokens per 1x weight load!) Grid: (N/16, ks_gu, 2 * max_slots)
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_gu_1sg_multi(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           x_rot_g [[buffer(5)]],
    const device half*           x_rot_u [[buffer(6)]],
    device float*                part_gu [[buffer(7)]],
    constant Tfq6MoeArgs&        a       [[buffer(8)]],
    uint3 gid   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z >> 1u;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if (cnt < 2u) return;

    const uint is_up = gid.z & 1u;
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint sk = gid.y;
    const uint n_rb = a.N >> 7u, n_bc = a.K >> 7u;
    if (rb >= n_rb) return;

    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];

    const uint r2 = is_up ? uint(desc.u_r2) : uint(desc.g_r2);
    const ulong w_off = is_up ? desc.u_w_off : desc.g_w_off;
    const uint sc_off = is_up ? desc.u_sc_off : desc.g_sc_off;

    const uint ks = max(1u, a.ks_gu);
    const uint bc_per = (n_bc + ks - 1u) / ks;
    const uint bc0 = sk * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);

    const device half* X_buf = (is_up && ((desc.flags & 1u) == 0u)) ? x_rot_u : x_rot_g;
    const uint r_out = tr8 * 16u + (uint(lane) >> 1u);

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint n_tok = min(4u, cnt - c0);
        const device half* X0 = X_buf + ulong(start + c0) * ulong(a.K);
        const device half* X1 = X_buf + ulong(start + c0 + min(1u, n_tok - 1u)) * ulong(a.K);
        const device half* X2 = X_buf + ulong(start + c0 + min(2u, n_tok - 1u)) * ulong(a.K);
        const device half* X3 = X_buf + ulong(start + c0 + min(3u, n_tok - 1u)) * ulong(a.K);
        const float4 acc = tfq6_dispatch_multi(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        if ((lane & 1u) == 0u) {
            part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(start + c0)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.x;
            if (n_tok > 1u) part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(start + c0 + 1u)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.y;
            if (n_tok > 2u) part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(start + c0 + 2u)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.z;
            if (n_tok > 3u) part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(start + c0 + 3u)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.w;
        }
    }
}

// KERNEL 3: Fused Split-K Reduce + In-Register FWHT-128 (*sv) + Clamped SwiGLU * route_weight + BF16 round + (*su
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_gu_reduce_swiglu_prep_dn(
    const device float*          part_gu [[buffer(0)]],
    const device uint*           pairs   [[buffer(1)]],
    const device uint*           ids     [[buffer(2)]],
    const device float*          weights [[buffer(3)]],
    const device Tfq6ExpertDesc* descs   [[buffer(4)]],
    const device half*           su_sv   [[buffer(5)]],
    device half*                 act_rot [[buffer(6)]],
    constant Tfq6MoeArgs&        a       [[buffer(7)]],
    uint3  gid  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x;
    const uint pos = gid.y;
    const uint n_rb = a.N >> 7u;
    if (rb >= n_rb || pos >= a.n_pairs) return;

    const uint p = pairs[pos];
    const uint e = ids[p];
    const float rw = weights[p];
    const Tfq6ExpertDesc d = descs[e];
    const uint ks = max(1u, a.ks_gu);

    const ulong g_base = (ulong(pos) * ulong(n_rb) + ulong(rb)) * ulong(ks) * 128ul;
    const ulong u_base = ((ulong(a.n_pairs) + ulong(pos)) * ulong(n_rb) + ulong(rb)) * ulong(ks) * 128ul;
    float4 vg = float4(0.0f), vu = float4(0.0f);
    for (uint s = 0u; s < ks; ++s) {
        const device float* gp = part_gu + g_base + ulong(s) * 128ul;
        const device float* up = part_gu + u_base + ulong(s) * 128ul;
        vg += float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
        vu += float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
    }
    tfq6_fwht128_simd4(vg, lane, TFQ6_FWHT_SCALE);
    tfq6_fwht128_simd4(vu, lane, TFQ6_FWHT_SCALE);

    const uint r0 = rb * 128u;
    if (d.g_sv_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.g_sv_off + r0;
        vg *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    if (d.u_sv_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.u_sv_off + r0;
        vu *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }

    if (a.swiglu_lim > 0.0f) {
        vg = min(vg, float4(a.swiglu_lim));
        vu = clamp(vu, float4(-a.swiglu_lim), float4(a.swiglu_lim));
    }
    float4 silu = vg / (1.0f + exp(-vg));
    float4 act = silu * vu * rw;
    act = float4(float(bfloat(act.x)), float(bfloat(act.y)), float(bfloat(act.z)), float(bfloat(act.w)));

    if (d.d_su_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.d_su_off + r0;
        act *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    if ((d.flags & 8u) != 0u) tfq6_prep_a8_simd4(act, lane);
    else tfq6_fwht128_simd4(act, lane, TFQ6_FWHT_SCALE_Q4);
    device half* dst = act_rot + ulong(pos) * ulong(a.N) + r0;
    dst[lane]       = half(clamp(act.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(act.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(act.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(act.w, -65504.0f, 65504.0f));
}

// KERNEL 4A: Ultra-Lean `cnt == 1` Down (ZERO multi-token register bloat!) Grid: (K/16, ks_dn, max_slots), TG: (3
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_down_1sg_m1(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           act_rot [[buffer(5)]],
    device float*                part_dn [[buffer(6)]],
    constant Tfq6MoeArgs&        a       [[buffer(7)]],
    uint3 gid   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if (cnt != 1u) return;

    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint sk = gid.y;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;

    const uint e = slots[3u * slot];
    const uint pos = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];

    const uint ks = max(1u, a.ks_dn);
    const uint bc_per = (n_bc + ks - 1u) / ks;
    const uint bc0 = sk * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);

    const device half* X_e = act_rot + ulong(pos) * ulong(a.N);
    const float acc = tfq6_dispatch_m1(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
    if ((lane & 1u) == 0u) {
        const uint row_in_tile = uint(lane) >> 1u;
        part_dn[((ulong(pos) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + tr8 * 16u + row_in_tile] = acc;
    }
}

// KERNEL 4B: Multi-Token `cnt >= 2` Down (2..4 tokens per 1x weight load!) Grid: (K/16, ks_dn, max_slots), TG: (3
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_down_1sg_multi(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           act_rot [[buffer(5)]],
    device float*                part_dn [[buffer(6)]],
    constant Tfq6MoeArgs&        a       [[buffer(7)]],
    uint3 gid   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if (cnt < 2u) return;

    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint sk = gid.y;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;

    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];

    const uint ks = max(1u, a.ks_dn);
    const uint bc_per = (n_bc + ks - 1u) / ks;
    const uint bc0 = sk * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const uint r_out = tr8 * 16u + (uint(lane) >> 1u);

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint n_tok = min(4u, cnt - c0);
        const device half* X0 = act_rot + ulong(start + c0) * ulong(a.N);
        const device half* X1 = act_rot + ulong(start + c0 + min(1u, n_tok - 1u)) * ulong(a.N);
        const device half* X2 = act_rot + ulong(start + c0 + min(2u, n_tok - 1u)) * ulong(a.N);
        const device half* X3 = act_rot + ulong(start + c0 + min(3u, n_tok - 1u)) * ulong(a.N);
        const float4 acc = tfq6_dispatch_multi(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
        if ((lane & 1u) == 0u) {
            part_dn[((ulong(start + c0) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.x;
            if (n_tok > 1u) part_dn[((ulong(start + c0 + 1u) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.y;
            if (n_tok > 2u) part_dn[((ulong(start + c0 + 2u) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.z;
            if (n_tok > 3u) part_dn[((ulong(start + c0 + 3u) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc.w;
        }
    }
}

// KERNEL 5: Batched 8-rb/TG Down Reduce + In-Register FWHT-128 (*sv_d) -> eout Grid: ((K/128 + 7)/8, n_pairs, 1)
[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_down_reduce_out(
    const device float*          part_dn [[buffer(0)]],
    const device uint*           pairs   [[buffer(1)]],
    const device uint*           ids     [[buffer(2)]],
    const device Tfq6ExpertDesc* descs   [[buffer(3)]],
    const device half*           su_sv   [[buffer(4)]],
    device bfloat*               eout    [[buffer(5)]],
    constant Tfq6MoeArgs&        a       [[buffer(6)]],
    uint3  gid  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x;
    const uint pos = gid.y;
    const uint n_rb = a.K >> 7u;
    if (rb >= n_rb || pos >= a.n_pairs) return;

    const uint p = pairs[pos];
    const uint e = ids[p];
    const Tfq6ExpertDesc d = descs[e];
    const uint ks = max(1u, a.ks_dn);

    const ulong base = (ulong(pos) * ulong(n_rb) + ulong(rb)) * ulong(ks) * 128ul;
    float4 v = float4(0.0f);
    for (uint s = 0u; s < ks; ++s) {
        const device float* sp = part_dn + base + ulong(s) * 128ul;
        v += float4(sp[lane], sp[lane + 32u], sp[lane + 64u], sp[lane + 96u]);
    }
    tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
    const uint r0 = rb * 128u;
    if (d.d_sv_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.d_sv_off + r0;
        v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    device bfloat* dst = eout + ulong(pos) * ulong(a.K) + r0;
    dst[lane]       = bfloat(v.x);
    dst[lane + 32u] = bfloat(v.y);
    dst[lane + 64u] = bfloat(v.z);
    dst[lane + 96u] = bfloat(v.w);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tfq6_dsv41_down_8sg_nobar_m1(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           act_rot [[buffer(5)]],
    const device half*           su_sv   [[buffer(6)]],
    device bfloat*               eout    [[buffer(7)]],
    constant Tfq6MoeArgs&        a       [[buffer(8)]],
    uint3  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z;
    if (slot >= nslots[0]) return;
    if (slots[3u * slot + 2u] != 1u) return;
    const uint rb = gid.x;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint pos = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];
    const device half* X_e = act_rot + ulong(pos) * ulong(a.N);
    threadgroup float y_sh[128];
    const float acc = tfq6_dispatch_m1(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, uint(sg), n_bc, 0u, n_bc, X_e, lane);
    if ((lane & 1u) == 0u) y_sh[uint(sg) * 16u + (uint(lane) >> 1u)] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = float4(y_sh[lane], y_sh[lane + 32u], y_sh[lane + 64u], y_sh[lane + 96u]);
        tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
        const uint r0 = rb * 128u;
        if (desc.d_sv_off != TFQ6_NO_VEC) {
            const device half* sp = su_sv + desc.d_sv_off + r0;
            v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
        }
        device bfloat* dst = eout + ulong(pos) * ulong(a.K) + r0;
        dst[lane]       = bfloat(v.x);
        dst[lane + 32u] = bfloat(v.y);
        dst[lane + 64u] = bfloat(v.z);
        dst[lane + 96u] = bfloat(v.w);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tfq6_dsv41_down_8sg_nobar_multi(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           act_rot [[buffer(5)]],
    const device half*           su_sv   [[buffer(6)]],
    device bfloat*               eout    [[buffer(7)]],
    constant Tfq6MoeArgs&        a       [[buffer(8)]],
    uint3  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if (cnt < 2u) return;
    const uint rb = gid.x;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint r_out = uint(sg) * 16u + (uint(lane) >> 1u);
    const uint r0 = rb * 128u;
    threadgroup float y_sh[512];
    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint n_tok = min(4u, cnt - c0);
        const device half* X0 = act_rot + ulong(start + c0) * ulong(a.N);
        const device half* X1 = act_rot + ulong(start + c0 + min(1u, n_tok - 1u)) * ulong(a.N);
        const device half* X2 = act_rot + ulong(start + c0 + min(2u, n_tok - 1u)) * ulong(a.N);
        const device half* X3 = act_rot + ulong(start + c0 + min(3u, n_tok - 1u)) * ulong(a.N);
        const float4 acc = tfq6_dispatch_multi(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, uint(sg), n_bc, 0u, n_bc, X0, X1, X2, X3, n_tok, lane);
        if ((lane & 1u) == 0u) {
            y_sh[r_out] = acc.x;
            if (n_tok > 1u) y_sh[128u + r_out] = acc.y;
            if (n_tok > 2u) y_sh[256u + r_out] = acc.z;
            if (n_tok > 3u) y_sh[384u + r_out] = acc.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (uint(sg) < n_tok) {
            const uint off = uint(sg) * 128u;
            float4 v = float4(y_sh[off + lane], y_sh[off + lane + 32u], y_sh[off + lane + 64u], y_sh[off + lane + 96u]);
            tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
            if (desc.d_sv_off != TFQ6_NO_VEC) {
                const device half* sp = su_sv + desc.d_sv_off + r0;
                v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
            }
            device bfloat* dst = eout + ulong(start + c0 + uint(sg)) * ulong(a.K) + r0;
            dst[lane]       = bfloat(v.x);
            dst[lane + 32u] = bfloat(v.y);
            dst[lane + 64u] = bfloat(v.z);
            dst[lane + 96u] = bfloat(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
