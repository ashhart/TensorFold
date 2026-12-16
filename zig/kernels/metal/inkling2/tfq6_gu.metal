
// Inkling 2 Mini TFQ6 A8 routed MoE: gate + up -> softcapped SwiGLU -> BF16 act [slot, n], after the shared kernels.
struct Ink2Tfq6GuParams {
    Tfq6MoeParams p;
    float gate_cap;
    float up_cap;
    uint pad0;
    uint pad1;
};

inline float ink2_tfq6_cap(float x, float cap) {
    return cap * metal::precise::tanh(metal::precise::divide(x, cap));
}

// The Inkling expert activation of experts.metal:ink2_act(): both sums round to BF16, the product rounds once.
inline float ink2_tfq6_act(float g, float u, float gate_cap, float up_cap) {
    const float gate = float(bfloat(g));
    const float up = float(bfloat(u));
    const float left = ink2_tfq6_cap(gate, gate_cap) * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gate));
    return float(bfloat(left * ink2_tfq6_cap(up, up_cap)));
}

// Grid (tiles, n / 128), 256 threads: the gate pass keeps its sums in sm_g while the up pass reuses the shared tile.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_tfq6_gu_softcap_a8(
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
    constant Ink2Tfq6GuParams& G            [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    constant Tfq6MoeParams& P = G.p;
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

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    threadgroup float  sm_g[TFQ6_MOE_TILE_BM * 128u];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_a8_proj_pass(W_rb_g, sc_g, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, r2_g, X, true, sm_slots, tg, sm_a, sm_xsc, sm_g, P, tl.nb, sg, lane);
    tfq6_moe_a8_proj_pass(W_rb_u, sc_u, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, r2_u, X, true, sm_slots, tg, sm_a, sm_xsc, tg.out_gu[0], P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* yg = sm_g + rl * 128u;
        const threadgroup float* yu = tg.out_gu[0] + rl * 128u;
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
            ink2_tfq6_act(gv.x, uv.x, G.gate_cap, G.up_cap),
            ink2_tfq6_act(gv.y, uv.y, G.gate_cap, G.up_cap),
            ink2_tfq6_act(gv.z, uv.z, G.gate_cap, G.up_cap),
            ink2_tfq6_act(gv.w, uv.w, G.gate_cap, G.up_cap)
        );
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, act, 0u);
    }
}
