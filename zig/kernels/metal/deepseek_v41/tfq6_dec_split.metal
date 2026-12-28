// WAVE 8D TURBO: Split Lean m1 / multi In-TG GU & tr8-per-TG Split-K DOWN Zero multi-token register bloat on cnt=

// Wave 14: Dedicated M==3 (`cnt == 2 or 3`) Core (ZERO n_tok==4 register bloat!)
template <uint R2>
inline float3 tfq6_dot_m23_t(
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X0, const device half* X1, const device half* X2,
    uint n_tok,
    ushort lane
) {
    if (n_tok == 2u) {
        const float2 a2 = tfq6_dot_m2_t<R2>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
        return float3(a2.x, a2.y, 0.0f);
    }
    constexpr uint TW = 4u * R2;
    const float UNIT4 = TFQ6_UNIT_TBL[R2] * 4.0f;
    const Tfq6LaneConst lc = tfq6_make_lane_const<R2>(lane);
    const device uint* W_rb = words + w_off + ulong(rb) * ulong(n_bc) * (64ul * ulong(TW));
    const device half* sc_row = scales + ulong(sc_off) + ulong(rb) * ulong(n_bc);
    const uint col8 = (uint(lane) & 1u) * 8u;
    float3 acc = float3(0.0f);
    for (uint bc = bc0; bc < bc1; ++bc) {
        const device uint* wblk = W_rb + (ulong(bc) * 64ul + ulong(tr8)) * ulong(TW);
        const uint xoff = bc * 128u + col8;
        TFQ6_SUM4 h0 = TFQ6_SUM4(0.0h), h1 = TFQ6_SUM4(0.0h), h2 = TFQ6_SUM4(0.0h);
        TF_UNROLL2 for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint2 pk = tfq6_decode_adj_u2_t<R2>(wblk + ulong(tc8) * (8ul * ulong(TW)), lc);
            const half4 w0 = half4(as_type<char4>(pk.x));
            const half4 w1 = half4(as_type<char4>(pk.y));
            const uint co = xoff + tc8 * 16u;
            const ulong2 xv0 = *reinterpret_cast<const device ulong2*>(X0 + co);
            const ulong2 xv1 = *reinterpret_cast<const device ulong2*>(X1 + co);
            const ulong2 xv2 = *reinterpret_cast<const device ulong2*>(X2 + co);
            h0 = fma(w1, as_type<half4>(xv0.y), fma(w0, as_type<half4>(xv0.x), h0));
            h1 = fma(w1, as_type<half4>(xv1.y), fma(w0, as_type<half4>(xv1.x), h1));
            h2 = fma(w1, as_type<half4>(xv2.y), fma(w0, as_type<half4>(xv2.x), h2));
        }
        const float su_sc = float(sc_row[bc]) * UNIT4;
        acc.x = fma((float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), su_sc, acc.x);
        acc.y = fma((float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), su_sc, acc.y);
        acc.z = fma((float(h2.x) + float(h2.y)) + (float(h2.z) + float(h2.w)), su_sc, acc.z);
    }
    return acc + simd_shuffle_xor(acc, 1);
}

inline float3 tfq6_dispatch_m23(
    uint r2,
    const device uint* words,
    const device half* scales,
    ulong w_off, uint sc_off,
    uint rb, uint tr8, uint n_bc, uint bc0, uint bc1,
    const device half* X0, const device half* X1, const device half* X2,
    uint n_tok,
    ushort lane
) {
    switch (r2) {
        case 7u:  return tfq6_dot_m23_t<7u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, n_tok, lane);
        case 8u:  return tfq6_dot_m23_t<8u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, n_tok, lane);
        case 9u:  return tfq6_dot_m23_t<9u> (words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, n_tok, lane);
        case 10u: return tfq6_dot_m23_t<10u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, n_tok, lane);
        case 11u: return tfq6_dot_m23_t<11u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, n_tok, lane);
        case 12u: return tfq6_dot_m23_t<12u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, n_tok, lane);
        default: {
            const float4 a4 = tfq6_dispatch_multi(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X0, n_tok, lane);
            return float3(a4.x, a4.y, a4.z);
        }
    }
}

template <uint KS, int MODE>
[[kernel, max_total_threads_per_threadgroup(32 * KS)]] void tfq6_dsv41_gu_intg_split(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           x_rot_g [[buffer(5)]],
    const device half*           x_rot_u [[buffer(6)]],
    device float*                part_gu [[buffer(7)]],
    constant Tfq6MoeArgs&        a       [[buffer(8)]],
    uint3  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z >> 1u;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if constexpr (MODE == 1) { if (cnt != 1u) return; }
    if constexpr (MODE == 2) { if (cnt != 2u) return; }
    if constexpr (MODE == 3) { if (cnt < 2u) return; }
    if constexpr (MODE == 4) { if (cnt < 2u) return; }
    const uint is_up = gid.z & 1u;
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint n_rb = a.N >> 7u, n_bc = a.K >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint r2 = is_up ? uint(desc.u_r2) : uint(desc.g_r2);
    const ulong w_off = is_up ? desc.u_w_off : desc.g_w_off;
    const uint sc_off = is_up ? desc.u_sc_off : desc.g_sc_off;
    const uint bc_per = (n_bc + KS - 1u) / KS;
    const uint bc0 = uint(sg) * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const device half* X_buf = (is_up && ((desc.flags & 1u) == 0u)) ? x_rot_u : x_rot_g;
    const uint row_in_tile = uint(lane) >> 1u;

    if constexpr (MODE == 1) {
        threadgroup float sh[KS][16];
        const float acc = (bc0 < bc1)
            ? tfq6_dispatch_m1(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_buf + ulong(start) * ulong(a.K), lane)
            : 0.0f;
        if ((lane & 1u) == 0u) sh[sg][row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (lane & 1u) == 0u) {
            float tot = sh[0][row_in_tile];
            TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh[s][row_in_tile];
            part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot;
        }
    } else if constexpr (MODE == 2) {
        threadgroup float2 sh2[KS][16];
        const float2 acc = (bc0 < bc1)
            ? tfq6_dispatch_m2(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1,
                               X_buf + ulong(start) * ulong(a.K), X_buf + ulong(start + 1u) * ulong(a.K), lane)
            : float2(0.0f);
        if ((lane & 1u) == 0u) sh2[sg][row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (lane & 1u) == 0u) {
            float2 tot = sh2[0][row_in_tile];
            TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh2[s][row_in_tile];
            part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.x;
            part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start + 1u)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.y;
        }
    } else if constexpr (MODE == 4) {
        threadgroup float3 sh3[KS][16];
        const device half* X0 = X_buf + ulong(start) * ulong(a.K);
        const device half* X1 = X_buf + ulong(start + 1u) * ulong(a.K);
        const device half* X2 = (cnt > 2u) ? (X_buf + ulong(start + 2u) * ulong(a.K)) : X0;
        const float3 acc = (bc0 < bc1)
            ? tfq6_dispatch_m23(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, cnt, lane)
            : float3(0.0f);
        if ((lane & 1u) == 0u) sh3[sg][row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (lane & 1u) == 0u) {
            float3 tot = sh3[0][row_in_tile];
            TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh3[s][row_in_tile];
            part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.x;
            part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start + 1u)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.y;
            if (cnt > 2u) part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start + 2u)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.z;
        }
    } else {
        threadgroup float4 sh4[KS][16];
        for (uint j0 = 0u; j0 < cnt; j0 += 4u) {
            const uint n_tok = min(4u, cnt - j0);
            const device half* X0 = X_buf + ulong(start + j0) * ulong(a.K);
            const device half* X1 = (n_tok > 1u) ? (X_buf + ulong(start + j0 + 1u) * ulong(a.K)) : X0;
            const device half* X2 = (n_tok > 2u) ? (X_buf + ulong(start + j0 + 2u) * ulong(a.K)) : X0;
            const device half* X3 = (n_tok > 3u) ? (X_buf + ulong(start + j0 + 3u) * ulong(a.K)) : X0;
            const float4 acc = (bc0 < bc1)
                ? tfq6_dispatch_multi(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane)
                : float4(0.0f);
            if ((lane & 1u) == 0u) sh4[sg][row_in_tile] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && (lane & 1u) == 0u) {
                float4 tot = sh4[0][row_in_tile];
                TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh4[s][row_in_tile];
                for (uint k = 0u; k < n_tok; ++k) {
                    part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start + j0 + k)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot[k];
                }
            }
            if (j0 + 4u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint KS, int MODE>
[[kernel, max_total_threads_per_threadgroup(32 * KS)]] void tfq6_dsv41_down_tr8_intg(
    const device uint*           words   [[buffer(0)]],
    const device half*           scales  [[buffer(1)]],
    const device Tfq6ExpertDesc* descs   [[buffer(2)]],
    const device uint*           slots   [[buffer(3)]],
    const device uint*           nslots  [[buffer(4)]],
    const device half*           act_rot [[buffer(5)]],
    device float*                part_dn [[buffer(6)]],
    constant Tfq6MoeArgs&        a       [[buffer(7)]],
    uint3  gid  [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.z;
    if (slot >= nslots[0]) return;
    const uint cnt = slots[3u * slot + 2u];
    if constexpr (MODE == 1) { if (cnt != 1u) return; }
    if constexpr (MODE == 2) { if (cnt != 2u) return; }
    if constexpr (MODE == 3) { if (cnt < 2u) return; }
    if constexpr (MODE == 4) { if (cnt < 2u) return; }
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint bc_per = (n_bc + KS - 1u) / KS;
    const uint bc0 = uint(sg) * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const uint row_in_tile = uint(lane) >> 1u;

    if constexpr (MODE == 1) {
        threadgroup float sh[KS][16];
        const float acc = (bc0 < bc1)
            ? tfq6_dispatch_m1(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, act_rot + ulong(start) * ulong(a.N), lane)
            : 0.0f;
        if ((lane & 1u) == 0u) sh[sg][row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (lane & 1u) == 0u) {
            float tot = sh[0][row_in_tile];
            TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh[s][row_in_tile];
            part_dn[(ulong(start) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot;
        }
    } else if constexpr (MODE == 2) {
        threadgroup float2 sh2[KS][16];
        const float2 acc = (bc0 < bc1)
            ? tfq6_dispatch_m2(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1,
                               act_rot + ulong(start) * ulong(a.N), act_rot + ulong(start + 1u) * ulong(a.N), lane)
            : float2(0.0f);
        if ((lane & 1u) == 0u) sh2[sg][row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (lane & 1u) == 0u) {
            float2 tot = sh2[0][row_in_tile];
            TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh2[s][row_in_tile];
            part_dn[(ulong(start) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.x;
            part_dn[(ulong(start + 1u) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.y;
        }
    } else if constexpr (MODE == 4) {
        threadgroup float3 sh3[KS][16];
        const device half* X0 = act_rot + ulong(start) * ulong(a.N);
        const device half* X1 = act_rot + ulong(start + 1u) * ulong(a.N);
        const device half* X2 = (cnt > 2u) ? (act_rot + ulong(start + 2u) * ulong(a.N)) : X0;
        const float3 acc = (bc0 < bc1)
            ? tfq6_dispatch_m23(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, cnt, lane)
            : float3(0.0f);
        if ((lane & 1u) == 0u) sh3[sg][row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (lane & 1u) == 0u) {
            float3 tot = sh3[0][row_in_tile];
            TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh3[s][row_in_tile];
            part_dn[(ulong(start) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.x;
            part_dn[(ulong(start + 1u) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.y;
            if (cnt > 2u) part_dn[(ulong(start + 2u) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot.z;
        }
    } else {
        threadgroup float4 sh4[KS][16];
        for (uint j0 = 0u; j0 < cnt; j0 += 4u) {
            const uint n_tok = min(4u, cnt - j0);
            const device half* X0 = act_rot + ulong(start + j0) * ulong(a.N);
            const device half* X1 = (n_tok > 1u) ? (act_rot + ulong(start + j0 + 1u) * ulong(a.N)) : X0;
            const device half* X2 = (n_tok > 2u) ? (act_rot + ulong(start + j0 + 2u) * ulong(a.N)) : X0;
            const device half* X3 = (n_tok > 3u) ? (act_rot + ulong(start + j0 + 3u) * ulong(a.N)) : X0;
            const float4 acc = (bc0 < bc1)
                ? tfq6_dispatch_multi(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane)
                : float4(0.0f);
            if ((lane & 1u) == 0u) sh4[sg][row_in_tile] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && (lane & 1u) == 0u) {
                float4 tot = sh4[0][row_in_tile];
                TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh4[s][row_in_tile];
                for (uint k = 0u; k < n_tok; ++k) {
                    part_dn[(ulong(start + j0 + k) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot[k];
                }
            }
            if (j0 + 4u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("tfq6_dsv41_gu_8sg_ks8_m1")]]    [[kernel]] decltype(tfq6_dsv41_gu_intg_split<8u, 1>) tfq6_dsv41_gu_intg_split<8u, 1>;
template [[host_name("tfq6_dsv41_gu_8sg_ks8_m2")]]    [[kernel]] decltype(tfq6_dsv41_gu_intg_split<8u, 2>) tfq6_dsv41_gu_intg_split<8u, 2>;
template [[host_name("tfq6_dsv41_gu_8sg_ks8_m23")]]   [[kernel]] decltype(tfq6_dsv41_gu_intg_split<8u, 4>) tfq6_dsv41_gu_intg_split<8u, 4>;
template [[host_name("tfq6_dsv41_gu_8sg_ks8_mu")]]    [[kernel]] decltype(tfq6_dsv41_gu_intg_split<8u, 3>) tfq6_dsv41_gu_intg_split<8u, 3>;
template [[host_name("tfq6_dsv41_down_tr8_ks3_m1")]]  [[kernel]] decltype(tfq6_dsv41_down_tr8_intg<3u, 1>) tfq6_dsv41_down_tr8_intg<3u, 1>;
template [[host_name("tfq6_dsv41_down_tr8_ks3_mu")]]  [[kernel]] decltype(tfq6_dsv41_down_tr8_intg<3u, 3>) tfq6_dsv41_down_tr8_intg<3u, 3>;
template [[host_name("tfq6_dsv41_down_tr8_ks6_m1")]]  [[kernel]] decltype(tfq6_dsv41_down_tr8_intg<6u, 1>) tfq6_dsv41_down_tr8_intg<6u, 1>;
template [[host_name("tfq6_dsv41_down_tr8_ks6_m2")]]  [[kernel]] decltype(tfq6_dsv41_down_tr8_intg<6u, 2>) tfq6_dsv41_down_tr8_intg<6u, 2>;
template [[host_name("tfq6_dsv41_down_tr8_ks6_m23")]] [[kernel]] decltype(tfq6_dsv41_down_tr8_intg<6u, 4>) tfq6_dsv41_down_tr8_intg<6u, 4>;
template [[host_name("tfq6_dsv41_down_tr8_ks6_mu")]]  [[kernel]] decltype(tfq6_dsv41_down_tr8_intg<6u, 3>) tfq6_dsv41_down_tr8_intg<6u, 3>;



// Fused TFQ down-reduce (FWHT-128 + d_sv), routed combine, shared expert add, and HC post.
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
