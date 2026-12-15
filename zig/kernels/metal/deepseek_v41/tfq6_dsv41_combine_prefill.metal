


// Fused down reduce, 8-group routed combine, shared add and hc_post: down_reduce_out then o_combpost in one.
struct Tfq6CombArgs {
    uint K;
    uint rows;
    uint topk;
    uint per_group;
    uint n_pairs;
    uint ks_dn;
};

[[kernel, max_total_threads_per_threadgroup(192)]] void tfq6_dsv41_down_reduce_combpost(
    const device float*          part_dn [[buffer(0)]],
    const device uint*           where   [[buffer(1)]],
    const device uint*           ids     [[buffer(2)]],
    const device Tfq6ExpertDesc* descs   [[buffer(3)]],
    const device half*           su_sv   [[buffer(4)]],
    const device bfloat*         sh      [[buffer(5)]],
    const device bfloat*         res_buf [[buffer(6)]],
    const device float*          post    [[buffer(7)]],
    const device float*          comb    [[buffer(8)]],
    device bfloat*               y_out   [[buffer(9)]],
    constant Tfq6CombArgs&       a       [[buffer(10)]],
    uint2  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x;
    const uint r  = gid.y;
    const uint n_rb = a.K >> 7u;
    if (rb >= n_rb || r >= a.rows) return;

    threadgroup float4 sh_val[6][32];
    threadgroup uchar  sh_grp[6];

    const uint r0 = rb * 128u;
    const uint ks = max(1u, a.ks_dn);

    if (uint(sg) < a.topk) {
        const uint k = uint(sg);
        const uint pos = where[r * a.topk + k];
        if (pos != 0xFFFFFFFFu) {
            const uint e = ids[r * a.topk + k];
            const Tfq6ExpertDesc d = descs[e];
            const ulong base = (ulong(pos) * ulong(n_rb) + ulong(rb)) * ulong(ks) * 128ul;
            float4 v = float4(0.0f);
            if (ks == 1u) {
                const device float* sp = part_dn + base;
                v = float4(sp[lane], sp[lane + 32u], sp[lane + 64u], sp[lane + 96u]);
            } else {
                for (uint s = 0u; s < ks; ++s) {
                    const device float* sp = part_dn + base + ulong(s) * 128ul;
                    v += float4(sp[lane], sp[lane + 32u], sp[lane + 64u], sp[lane + 96u]);
                }
            }
            tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
            if (d.d_sv_off != TFQ6_NO_VEC) {
                const device half* sv = su_sv + d.d_sv_off + r0;
                v *= float4(float(sv[lane]), float(sv[lane + 32u]), float(sv[lane + 64u]), float(sv[lane + 96u]));
            }
            sh_val[sg][lane] = float4(bfloat4(v));
            if (lane == 0u) sh_grp[sg] = uchar(e / a.per_group);
        } else {
            if (lane == 0u) sh_grp[sg] = 0xFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float4 grp[8];
    TF_UNROLL for (uint g = 0u; g < 8u; ++g) grp[g] = float4(0.0f);
    for (uint k = 0u; k < a.topk; ++k) {
        const uchar gi = sh_grp[k];
        if (gi < 8u) grp[gi] += sh_val[k][lane];
    }

    // Exact canonical 8-group binary tree reduction
    const float4 p01 = grp[0] + grp[1];
    const float4 p23 = grp[2] + grp[3];
    const float4 p45 = grp[4] + grp[5];
    const float4 p67 = grp[6] + grp[7];
    const float4 routed = (p01 + p23) + (p45 + p67);

    const device float* c = comb + r * 16u;
    const float po0 = post[r * 4u + 0u];
    const float po1 = post[r * 4u + 1u];
    const float po2 = post[r * 4u + 2u];
    const float po3 = post[r * 4u + 3u];
    const ulong row4_base = ulong(r) * 4ul * ulong(a.K);

    TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const uint h = r0 + lane + 32u * j;
        const float b = float(bfloat(routed[j] + float(sh[ulong(r) * ulong(a.K) + h])));
        const device bfloat* rp = res_buf + row4_base + h;
        const float r_0 = float(rp[0]);
        const float r_1 = float(rp[a.K]);
        const float r_2 = float(rp[2u * a.K]);
        const float r_3 = float(rp[3u * a.K]);
        const float mm0 = ((c[0] * r_0 + c[4] * r_1) + c[8]  * r_2) + c[12] * r_3;
        const float mm1 = ((c[1] * r_0 + c[5] * r_1) + c[9]  * r_2) + c[13] * r_3;
        const float mm2 = ((c[2] * r_0 + c[6] * r_1) + c[10] * r_2) + c[14] * r_3;
        const float mm3 = ((c[3] * r_0 + c[7] * r_1) + c[11] * r_2) + c[15] * r_3;
        device bfloat* yp = y_out + row4_base + h;
        yp[0]        = bfloat(po0 * b + mm0);
        yp[a.K]      = bfloat(po1 * b + mm1);
        yp[2u * a.K] = bfloat(po2 * b + mm2);
        yp[3u * a.K] = bfloat(po3 * b + mm3);
    }
}


// Metal 4 NAX int8 grouped MoE prefill: 64-token tiles, fused gate/up/SwiGLU/act_quant, then down.
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint TFQ6_PF_MT = 64u;

struct Tfq6PfArgs {
    uint  K;
    uint  N;
    uint  topk;
    uint  n_pairs;
    uint  max_tiles;
    float swiglu_lim;
    uint  pad0;
    uint  pad1;
};

[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_pf_tiles(
    const device uint* slots  [[buffer(0)]],
    const device uint* nslots [[buffer(1)]],
    device uint4*      tiles  [[buffer(2)]],
    uint t                    [[thread_index_in_threadgroup]]
) {
    if (t != 0u) return;
    uint n = 0u;
    const uint ns = nslots[0];
    for (uint s = 0u; s < ns; ++s) {
        const uint e = slots[3u * s];
        const uint start = slots[3u * s + 1u];
        const uint cnt = slots[3u * s + 2u];
        for (uint r = 0u; r < cnt; r += TFQ6_PF_MT) {
            tiles[1u + n] = uint4(e, start + r, min(TFQ6_PF_MT, cnt - r), 0u);
            ++n;
        }
    }
    tiles[0] = uint4(n, 0u, 0u, 0u);
}

template <uint R2>
inline void tfq6_pf_decode_blk_t(
    const device uint* words,
    ulong w_off,
    uint rb, uint bc, uint n_bc,
    ushort sg, ushort lane,
    threadgroup int8_t* sm_b
) {
    constexpr uint TW = 4u * R2;
    const Tfq6LaneConst lc = tfq6_make_lane_const<R2>(lane);
    const device uint* wblk = words + w_off + ((ulong(rb) * ulong(n_bc) + ulong(bc)) * 64ul + ulong(sg)) * ulong(TW);
    const uint row = uint(sg) * 16u + (uint(lane) >> 1);
    const uint col8 = (uint(lane) & 1u) * 8u;
    threadgroup int8_t* brow = sm_b + row * 128u + col8;
    TF_UNROLL2 for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
        const uint2 pk = tfq6_decode_adj_u2_t<R2>(wblk + ulong(tc8) * (8ul * ulong(TW)), lc);
        *reinterpret_cast<threadgroup uint2*>(brow + tc8 * 16u) = pk;
    }
}

inline void tfq6_pf_decode_blk(
    uint r2,
    const device uint* words,
    ulong w_off,
    uint rb, uint bc, uint n_bc,
    ushort sg, ushort lane,
    threadgroup int8_t* sm_b
) {
    switch (r2) {
        case 7u:  tfq6_pf_decode_blk_t<7u> (words, w_off, rb, bc, n_bc, sg, lane, sm_b); return;
        case 8u:  tfq6_pf_decode_blk_t<8u> (words, w_off, rb, bc, n_bc, sg, lane, sm_b); return;
        case 9u:  tfq6_pf_decode_blk_t<9u> (words, w_off, rb, bc, n_bc, sg, lane, sm_b); return;
        case 10u: tfq6_pf_decode_blk_t<10u>(words, w_off, rb, bc, n_bc, sg, lane, sm_b); return;
        case 11u: tfq6_pf_decode_blk_t<11u>(words, w_off, rb, bc, n_bc, sg, lane, sm_b); return;
        case 12u: tfq6_pf_decode_blk_t<12u>(words, w_off, rb, bc, n_bc, sg, lane, sm_b); return;
        default: {
            const uint tw = 4u * r2;
            const device uint* wblk = words + w_off + ((ulong(rb) * ulong(n_bc) + ulong(bc)) * 64ul + ulong(sg)) * ulong(tw);
            const uint row = uint(sg) * 16u + (uint(lane) >> 1);
            const uint col8 = (uint(lane) & 1u) * 8u;
            threadgroup int8_t* brow = sm_b + row * 128u + col8;
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const uint2 pk = tfq6_decode_low_dyn(wblk + ulong(tc8) * (8ul * ulong(tw)), r2, lane);
                *reinterpret_cast<threadgroup uint2*>(brow + tc8 * 16u) = pk;
            }
            return;
        }
    }
}

inline void tfq6_pf_quant128_i8_su(
    const device bfloat* row_ptr,
    float4 su4,
    uint c0,
    ushort lane,
    threadgroup int8_t* dst,
    thread float& sc_out
) {
    const device bfloat* rp = row_ptr + c0;
    float4 vx = float4(float(rp[lane]), float(rp[lane + 32u]), float(rp[lane + 64u]), float(rp[lane + 96u])) * su4;
    tfq6_fwht128_simd4(vx, lane, TFQ6_FWHT_SCALE);
    const float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
    sc_out = sc;
}

// Fused gate, up, SwiGLU and down prep: two matmul2d(32,128,128) a weight decode, 25.3 KB of threadgroup memory.
[[kernel, max_total_threads_per_threadgroup(256)]] void tfq6_dsv41_pf_gu_nax(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device half*           su_sv   [[buffer(2)]],
    const device Tfq6ExpertDesc* descs   [[buffer(3)]],
    const device uint4*          tiles   [[buffer(4)]],
    const device uint*           pairs   [[buffer(5)]],
    const device float*          weights [[buffer(6)]],
    const device bfloat*         X       [[buffer(7)]],
    device int8_t*               act_q   [[buffer(8)]],
    device float*                act_sc  [[buffer(9)]],
    constant Tfq6PfArgs&         a       [[buffer(10)]],
    uint2  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    const uint n_tiles = tiles[0].x;
    const uint tid_tile = gid.y;
    const uint rb = gid.x;
    const uint n_rb = a.N >> 7u;
    if (tid_tile >= n_tiles || rb >= n_rb) return;

    const uint4 tl = tiles[1u + tid_tile];
    const uint e = tl.x;
    const uint tile_start = tl.y;
    const uint nb = tl.z;
    const bool has_hi = (nb > 32u);
    const Tfq6ExpertDesc d = descs[e];
    const uint n_bc = a.K >> 7u;

    threadgroup int8_t sm_a[64u * 128u];
    threadgroup uint   sm_row[64u];
    threadgroup float  sm_rw[64u];
    threadgroup float  sm_xsc[64u];
    union Tfq6PfGuSm {
        int8_t  b[128u * 128u];
        int32_t c[32u * 128u];
    };
    threadgroup Tfq6PfGuSm sm;

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid < 64u) {
        if (tid < nb) {
            const uint p = pairs[tile_start + tid];
            sm_row[tid] = p / a.topk;
            sm_rw[tid] = weights[p];
        } else {
            sm_row[tid] = 0u;
            sm_rw[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_g_su = (d.g_su_off != TFQ6_NO_VEC);
    const bool has_u_su = (d.u_su_off != TFQ6_NO_VEC);
    const bool shared_su = ((d.flags & 1u) != 0u);
    const device half* g_su = has_g_su ? (su_sv + d.g_su_off) : su_sv;
    const device half* u_su = has_u_su ? (su_sv + d.u_su_off) : su_sv;
    const device half* g_sc_row = scales + ulong(d.g_sc_off) + ulong(rb) * ulong(n_bc);
    const device half* u_sc_row = scales + ulong(d.u_sc_off) + ulong(rb) * ulong(n_bc);
    const float g_unit = TFQ6_UNIT_TBL[d.g_r2];
    const float u_unit = TFQ6_UNIT_TBL[d.u_r2];

    constexpr auto mdesc = matmul2d_descriptor(
        32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t,  dextents<int32_t, 2>, tensor_inline> tA0(sm_a,             dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t,  dextents<int32_t, 2>, tensor_inline> tA1(sm_a + 32u*128u,  dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t,  dextents<int32_t, 2>, tensor_inline> tB (sm.b,             dextents<int32_t, 2>(128, 128));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC (sm.c,             dextents<int32_t, 2>(128, 32));

    float4 acc_g[8];
    float4 acc_u[8];
    TF_UNROLL for (uint k = 0u; k < 8u; ++k) { acc_g[k] = float4(0.0f); acc_u[k] = float4(0.0f); }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const uint c0 = bc * 128u;
        float4 g_su4 = float4(1.0f);
        if (has_g_su) {
            const device half* sp = g_su + c0;
            g_su4 = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
        }
        const uint n_chunks = has_hi ? 8u : 4u;
        for (uint k = 0u; k < n_chunks; ++k) {
            const uint m = uint(sg) + k * 8u;
            threadgroup int8_t* dst = sm_a + m * 128u;
            if (m < nb) {
                float sc_v;
                tfq6_pf_quant128_i8_su(X + ulong(sm_row[m]) * ulong(a.K), g_su4, c0, lane, dst, sc_v);
                if (lane == 0u) sm_xsc[m] = sc_v;
            } else {
                reinterpret_cast<threadgroup uint*>(dst)[lane] = 0u;
                if (lane == 0u) sm_xsc[m] = 0.0f;
            }
        }
        tfq6_pf_decode_blk(d.g_r2, words, d.g_w_off, rb, bc, n_bc, sg, lane, sm.b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cg0 = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
        op.run(tA0, tB, cg0);
        auto cg1 = op.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), int32_t>();
        if (has_hi) op.run(tA1, tB, cg1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_wsc = float(g_sc_row[bc]) * g_unit;
        cg0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
            const uint m = uint(sg) + k * 8u;
            if (m < nb) {
                const threadgroup int32_t* cp = sm.c + m * 128u;
                const float4 cv = float4(float(cp[lane]), float(cp[lane + 32u]), float(cp[lane + 64u]), float(cp[lane + 96u]));
                acc_g[k] = fma(cv, float4(g_wsc * sm_xsc[m]), acc_g[k]);
            }
        }
        if (has_hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cg1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
                const uint m = 32u + uint(sg) + k * 8u;
                if (m < nb) {
                    const threadgroup int32_t* cp = sm.c + (uint(sg) + k * 8u) * 128u;
                    const float4 cv = float4(float(cp[lane]), float(cp[lane + 32u]), float(cp[lane + 64u]), float(cp[lane + 96u]));
                    acc_g[4u + k] = fma(cv, float4(g_wsc * sm_xsc[m]), acc_g[4u + k]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!shared_su) {
            float4 u_su4 = float4(1.0f);
            if (has_u_su) {
                const device half* sp = u_su + c0;
                u_su4 = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
            }
            for (uint k = 0u; k < n_chunks; ++k) {
                const uint m = uint(sg) + k * 8u;
                if (m < nb) {
                    float sc_v;
                    tfq6_pf_quant128_i8_su(X + ulong(sm_row[m]) * ulong(a.K), u_su4, c0, lane, sm_a + m * 128u, sc_v);
                    if (lane == 0u) sm_xsc[m] = sc_v;
                }
            }
        }
        tfq6_pf_decode_blk(d.u_r2, words, d.u_w_off, rb, bc, n_bc, sg, lane, sm.b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cu0 = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
        op.run(tA0, tB, cu0);
        auto cu1 = op.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), int32_t>();
        if (has_hi) op.run(tA1, tB, cu1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float u_wsc = float(u_sc_row[bc]) * u_unit;
        cu0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
            const uint m = uint(sg) + k * 8u;
            if (m < nb) {
                const threadgroup int32_t* cp = sm.c + m * 128u;
                const float4 cv = float4(float(cp[lane]), float(cp[lane + 32u]), float(cp[lane + 64u]), float(cp[lane + 96u]));
                acc_u[k] = fma(cv, float4(u_wsc * sm_xsc[m]), acc_u[k]);
            }
        }
        if (has_hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cu1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
                const uint m = 32u + uint(sg) + k * 8u;
                if (m < nb) {
                    const threadgroup int32_t* cp = sm.c + (uint(sg) + k * 8u) * 128u;
                    const float4 cv = float4(float(cp[lane]), float(cp[lane + 32u]), float(cp[lane + 64u]), float(cp[lane + 96u]));
                    acc_u[4u + k] = fma(cv, float4(u_wsc * sm_xsc[m]), acc_u[4u + k]);
                }
            }
        }
        if (bc + 1u < n_bc) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint r0 = rb * 128u;
    float4 g_sv4 = float4(1.0f), u_sv4 = float4(1.0f), d_su4 = float4(1.0f);
    if (d.g_sv_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.g_sv_off + r0;
        g_sv4 = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    if (d.u_sv_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.u_sv_off + r0;
        u_sv4 = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    if (d.d_su_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.d_su_off + r0;
        d_su4 = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }

    const uint n_chunks = has_hi ? 8u : 4u;
    for (uint k = 0u; k < n_chunks; ++k) {
        const uint m = uint(sg) + k * 8u;
        if (m >= nb) continue;
        float4 vg = acc_g[k];
        float4 vu = acc_u[k];
        tfq6_fwht128_simd4(vg, lane, TFQ6_FWHT_SCALE);
        tfq6_fwht128_simd4(vu, lane, TFQ6_FWHT_SCALE);
        vg *= g_sv4;
        vu *= u_sv4;
        if (a.swiglu_lim > 0.0f) {
            vg = min(vg, float4(a.swiglu_lim));
            vu = clamp(vu, float4(-a.swiglu_lim), float4(a.swiglu_lim));
        }
        float4 act = (vg / (1.0f + exp(-vg))) * vu * sm_rw[m];
        act = float4(float(bfloat(act.x)), float(bfloat(act.y)), float(bfloat(act.z)), float(bfloat(act.w)));
        act *= d_su4;
        tfq6_fwht128_simd4(act, lane, TFQ6_FWHT_SCALE);
        const float amax = simd_max(max(max(fabs(act.x), fabs(act.y)), max(fabs(act.z), fabs(act.w))));
        const float asc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_asc = (amax > 0.0f) ? (1.0f / asc) : 0.0f;
        const ulong pos = ulong(tile_start + m);
        device int8_t* qdst = act_q + pos * ulong(a.N) + r0;
        qdst[lane]       = int8_t(clamp(rint(act.x * inv_asc), -127.0f, 127.0f));
        qdst[lane + 32u] = int8_t(clamp(rint(act.y * inv_asc), -127.0f, 127.0f));
        qdst[lane + 64u] = int8_t(clamp(rint(act.z * inv_asc), -127.0f, 127.0f));
        qdst[lane + 96u] = int8_t(clamp(rint(act.w * inv_asc), -127.0f, 127.0f));
        if (lane == 0u) act_sc[pos * ulong(n_rb) + rb] = asc;
    }
}

// Down projection: two matmul2d(32,128,128) a weight decode.
[[kernel, max_total_threads_per_threadgroup(256)]] void tfq6_dsv41_pf_down_nax(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device half*           su_sv   [[buffer(2)]],
    const device Tfq6ExpertDesc* descs   [[buffer(3)]],
    const device uint4*          tiles   [[buffer(4)]],
    const device int8_t*         act_q   [[buffer(5)]],
    const device float*          act_sc  [[buffer(6)]],
    device bfloat*               eout    [[buffer(7)]],
    constant Tfq6PfArgs&         a       [[buffer(8)]],
    uint2  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    const uint n_tiles = tiles[0].x;
    const uint tid_tile = gid.y;
    const uint rb = gid.x;
    const uint n_rb = a.K >> 7u;
    if (tid_tile >= n_tiles || rb >= n_rb) return;

    const uint4 tl = tiles[1u + tid_tile];
    const uint e = tl.x;
    const uint tile_start = tl.y;
    const uint nb = tl.z;
    const bool has_hi = (nb > 32u);
    const Tfq6ExpertDesc d = descs[e];
    const uint n_bc = a.N >> 7u;

    threadgroup int8_t sm_a[64u * 128u];
    threadgroup float  sm_xsc[64u];
    union Tfq6PfDnSm {
        int8_t  b[128u * 128u];
        int32_t c[32u * 128u];
    };
    threadgroup Tfq6PfDnSm sm;

    const device half* d_sc_row = scales + ulong(d.d_sc_off) + ulong(rb) * ulong(n_bc);
    const float d_unit = TFQ6_UNIT_TBL[d.d_r2];

    constexpr auto mdesc = matmul2d_descriptor(
        32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t,  dextents<int32_t, 2>, tensor_inline> tA0(sm_a,             dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t,  dextents<int32_t, 2>, tensor_inline> tA1(sm_a + 32u*128u,  dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t,  dextents<int32_t, 2>, tensor_inline> tB (sm.b,             dextents<int32_t, 2>(128, 128));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC (sm.c,             dextents<int32_t, 2>(128, 32));

    float4 acc[8];
    TF_UNROLL for (uint k = 0u; k < 8u; ++k) acc[k] = float4(0.0f);

    const uint n_chunks = has_hi ? 8u : 4u;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        for (uint k = 0u; k < n_chunks; ++k) {
            const uint m = uint(sg) + k * 8u;
            threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(sm_a + m * 128u);
            if (m < nb) {
                const ulong pos = ulong(tile_start + m);
                dst[lane] = reinterpret_cast<const device uint*>(act_q + pos * ulong(a.N) + bc * 128u)[lane];
                if (lane == 0u) sm_xsc[m] = act_sc[pos * ulong(n_bc) + bc];
            } else {
                dst[lane] = 0u;
                if (lane == 0u) sm_xsc[m] = 0.0f;
            }
        }
        tfq6_pf_decode_blk(d.d_r2, words, d.d_w_off, rb, bc, n_bc, sg, lane, sm.b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cd0 = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
        op.run(tA0, tB, cd0);
        auto cd1 = op.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), int32_t>();
        if (has_hi) op.run(tA1, tB, cd1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float d_wsc = float(d_sc_row[bc]) * d_unit;
        cd0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
            const uint m = uint(sg) + k * 8u;
            if (m < nb) {
                const threadgroup int32_t* cp = sm.c + m * 128u;
                const float4 cv = float4(float(cp[lane]), float(cp[lane + 32u]), float(cp[lane + 64u]), float(cp[lane + 96u]));
                acc[k] = fma(cv, float4(d_wsc * sm_xsc[m]), acc[k]);
            }
        }
        if (has_hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cd1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
                const uint m = 32u + uint(sg) + k * 8u;
                if (m < nb) {
                    const threadgroup int32_t* cp = sm.c + (uint(sg) + k * 8u) * 128u;
                    const float4 cv = float4(float(cp[lane]), float(cp[lane + 32u]), float(cp[lane + 64u]), float(cp[lane + 96u]));
                    acc[4u + k] = fma(cv, float4(d_wsc * sm_xsc[m]), acc[4u + k]);
                }
            }
        }
        if (bc + 1u < n_bc) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint r0 = rb * 128u;
    float4 d_sv4 = float4(1.0f);
    if (d.d_sv_off != TFQ6_NO_VEC) {
        const device half* sp = su_sv + d.d_sv_off + r0;
        d_sv4 = float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    for (uint k = 0u; k < n_chunks; ++k) {
        const uint m = uint(sg) + k * 8u;
        if (m >= nb) continue;
        float4 v = acc[k];
        tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
        v *= d_sv4;
        device bfloat* dst = eout + ulong(tile_start + m) * ulong(a.K) + r0;
        dst[lane]       = bfloat(v.x);
        dst[lane + 32u] = bfloat(v.y);
        dst[lane + 64u] = bfloat(v.z);
        dst[lane + 96u] = bfloat(v.w);
    }
}
#endif
