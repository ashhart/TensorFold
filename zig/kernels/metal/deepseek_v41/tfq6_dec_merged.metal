// Merged split-K TFQ decode kernels (packed_uint2 + grid and in-threadgroup split-K).
template <uint KS>
[[kernel, max_total_threads_per_threadgroup(32 * KS)]] void tfq6_dsv41_gu_intg_merged(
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
    const uint is_up = gid.z & 1u;
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint n_rb = a.N >> 7u, n_bc = a.K >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint r2 = is_up ? uint(desc.u_r2) : uint(desc.g_r2);
    const ulong w_off = is_up ? desc.u_w_off : desc.g_w_off;
    const uint sc_off = is_up ? desc.u_sc_off : desc.g_sc_off;
    const uint bc_per = (n_bc + KS - 1u) / KS;
    const uint bc0 = uint(sg) * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const device half* X_buf = (is_up && ((desc.flags & 1u) == 0u)) ? x_rot_u : x_rot_g;
    const uint row_in_tile = uint(lane) >> 1u;
    threadgroup float sh[KS][16];

    if (cnt == 1u) {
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
        return;
    }
    for (uint j0 = 0u; j0 < cnt; j0 += 4u) {
        const uint n_tok = min(4u, cnt - j0);
        const device half* X0 = X_buf + ulong(start + j0) * ulong(a.K);
        const device half* X1 = (n_tok > 1u) ? (X_buf + ulong(start + j0 + 1u) * ulong(a.K)) : X0;
        const device half* X2 = (n_tok > 2u) ? (X_buf + ulong(start + j0 + 2u) * ulong(a.K)) : X0;
        const device half* X3 = (n_tok > 3u) ? (X_buf + ulong(start + j0 + 3u) * ulong(a.K)) : X0;
        const float4 acc = (bc0 < bc1)
            ? tfq6_dispatch_multi(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane)
            : float4(0.0f);
        for (uint k = 0u; k < n_tok; ++k) {
            if ((lane & 1u) == 0u) sh[sg][row_in_tile] = acc[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && (lane & 1u) == 0u) {
                float tot = sh[0][row_in_tile];
                TF_UNROLL for (uint s = 1u; s < KS; ++s) tot += sh[s][row_in_tile];
                part_gu[((ulong(is_up) * ulong(a.n_pairs) + ulong(start + j0 + k)) * ulong(n_rb) + ulong(rb)) * 128ul + tr8 * 16u + row_in_tile] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("tfq6_dsv41_gu_8sg_ks8")]] [[kernel]] decltype(tfq6_dsv41_gu_intg_merged<8u>) tfq6_dsv41_gu_intg_merged<8u>;

[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_gu_1sg_gks_merged(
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
    const uint is_up = gid.z & 1u;
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint sk = gid.y;
    const uint n_rb = a.N >> 7u, n_bc = a.K >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint r2 = is_up ? uint(desc.u_r2) : uint(desc.g_r2);
    const ulong w_off = is_up ? desc.u_w_off : desc.g_w_off;
    const uint sc_off = is_up ? desc.u_sc_off : desc.g_sc_off;
    const uint ks = max(1u, a.ks_gu);
    const uint bc_per = (n_bc + ks - 1u) / ks;
    const uint bc0 = sk * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const device half* X_buf = (is_up && ((desc.flags & 1u) == 0u)) ? x_rot_u : x_rot_g;
    const uint row_in_tile = uint(lane) >> 1u;

    if (cnt == 1u) {
        const float acc = (bc0 < bc1)
            ? tfq6_dispatch_m1(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_buf + ulong(start) * ulong(a.K), lane)
            : 0.0f;
        if ((lane & 1u) == 0u) {
            part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(start)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + tr8 * 16u + row_in_tile] = acc;
        }
        return;
    }
    for (uint j0 = 0u; j0 < cnt; j0 += 4u) {
        const uint n_tok = min(4u, cnt - j0);
        const device half* X0 = X_buf + ulong(start + j0) * ulong(a.K);
        const device half* X1 = (n_tok > 1u) ? (X_buf + ulong(start + j0 + 1u) * ulong(a.K)) : X0;
        const device half* X2 = (n_tok > 2u) ? (X_buf + ulong(start + j0 + 2u) * ulong(a.K)) : X0;
        const device half* X3 = (n_tok > 3u) ? (X_buf + ulong(start + j0 + 3u) * ulong(a.K)) : X0;
        const float4 acc = (bc0 < bc1)
            ? tfq6_dispatch_multi(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane)
            : float4(0.0f);
        if ((lane & 1u) == 0u) {
            for (uint k = 0u; k < n_tok; ++k) {
                part_gu[(((ulong(is_up) * ulong(a.n_pairs) + ulong(start + j0 + k)) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + tr8 * 16u + row_in_tile] = acc[k];
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tfq6_dsv41_down_1sg_gks_merged(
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
    const uint tile_r = gid.x;
    const uint rb = tile_r >> 3u, tr8 = tile_r & 7u;
    const uint sk = gid.y;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint ks = max(1u, a.ks_dn);
    const uint bc_per = (n_bc + ks - 1u) / ks;
    const uint bc0 = sk * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const uint r_out = tr8 * 16u + (uint(lane) >> 1u);

    if (cnt == 1u) {
        const float acc = (bc0 < bc1)
            ? tfq6_dispatch_m1(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, act_rot + ulong(start) * ulong(a.N), lane)
            : 0.0f;
        if ((lane & 1u) == 0u) {
            part_dn[((ulong(start) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc;
        }
        return;
    }
    for (uint j0 = 0u; j0 < cnt; j0 += 4u) {
        const uint n_tok = min(4u, cnt - j0);
        const device half* X0 = act_rot + ulong(start + j0) * ulong(a.N);
        const device half* X1 = (n_tok > 1u) ? (act_rot + ulong(start + j0 + 1u) * ulong(a.N)) : X0;
        const device half* X2 = (n_tok > 2u) ? (act_rot + ulong(start + j0 + 2u) * ulong(a.N)) : X0;
        const device half* X3 = (n_tok > 3u) ? (act_rot + ulong(start + j0 + 3u) * ulong(a.N)) : X0;
        const float4 acc = (bc0 < bc1)
            ? tfq6_dispatch_multi(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane)
            : float4(0.0f);
        if ((lane & 1u) == 0u) {
            for (uint k = 0u; k < n_tok; ++k) {
                part_dn[((ulong(start + j0 + k) * ulong(n_rb) + ulong(rb)) * ulong(ks) + ulong(sk)) * 128ul + r_out] = acc[k];
            }
        }
    }
}

template <uint KS>
[[kernel, max_total_threads_per_threadgroup(256 * KS)]] void tfq6_dsv41_down_ks_fused(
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
    const uint rb = gid.x;
    const uint n_rb = a.K >> 7u, n_bc = a.N >> 7u;
    if (rb >= n_rb) return;
    const uint e = slots[3u * slot];
    const uint start = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq6ExpertDesc desc = descs[e];
    const uint tr8 = uint(sg) & 7u;
    const uint ks_id = uint(sg) >> 3u;
    const uint bc_per = (n_bc + KS - 1u) / KS;
    const uint bc0 = ks_id * bc_per;
    const uint bc1 = min(bc0 + bc_per, n_bc);
    const uint r0 = rb * 128u;
    threadgroup float y_sh[KS][128];

    if (cnt == 1u) {
        const float acc = (bc0 < bc1)
            ? tfq6_dispatch_m1(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, act_rot + ulong(start) * ulong(a.N), lane)
            : 0.0f;
        if ((lane & 1u) == 0u) y_sh[ks_id][tr8 * 16u + (uint(lane) >> 1u)] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 v = float4(y_sh[0][lane], y_sh[0][lane + 32u], y_sh[0][lane + 64u], y_sh[0][lane + 96u]);
            TF_UNROLL for (uint s = 1u; s < KS; ++s) {
                v += float4(y_sh[s][lane], y_sh[s][lane + 32u], y_sh[s][lane + 64u], y_sh[s][lane + 96u]);
            }
            tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
            if (desc.d_sv_off != TFQ6_NO_VEC) {
                const device half* sp = su_sv + desc.d_sv_off + r0;
                v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
            }
            device bfloat* dst = eout + ulong(start) * ulong(a.K) + r0;
            dst[lane]       = bfloat(v.x);
            dst[lane + 32u] = bfloat(v.y);
            dst[lane + 64u] = bfloat(v.z);
            dst[lane + 96u] = bfloat(v.w);
        }
        return;
    }
    for (uint j0 = 0u; j0 < cnt; j0 += 4u) {
        const uint n_tok = min(4u, cnt - j0);
        const device half* X0 = act_rot + ulong(start + j0) * ulong(a.N);
        const device half* X1 = (n_tok > 1u) ? (act_rot + ulong(start + j0 + 1u) * ulong(a.N)) : X0;
        const device half* X2 = (n_tok > 2u) ? (act_rot + ulong(start + j0 + 2u) * ulong(a.N)) : X0;
        const device half* X3 = (n_tok > 3u) ? (act_rot + ulong(start + j0 + 3u) * ulong(a.N)) : X0;
        const float4 acc = (bc0 < bc1)
            ? tfq6_dispatch_multi(uint(desc.d_r2), words, scales, desc.d_w_off, desc.d_sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane)
            : float4(0.0f);
        for (uint k = 0u; k < n_tok; ++k) {
            if ((lane & 1u) == 0u) y_sh[ks_id][tr8 * 16u + (uint(lane) >> 1u)] = acc[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float4 v = float4(y_sh[0][lane], y_sh[0][lane + 32u], y_sh[0][lane + 64u], y_sh[0][lane + 96u]);
                TF_UNROLL for (uint s = 1u; s < KS; ++s) {
                    v += float4(y_sh[s][lane], y_sh[s][lane + 32u], y_sh[s][lane + 64u], y_sh[s][lane + 96u]);
                }
                tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
                if (desc.d_sv_off != TFQ6_NO_VEC) {
                    const device half* sp = su_sv + desc.d_sv_off + r0;
                    v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
                }
                device bfloat* dst = eout + ulong(start + j0 + k) * ulong(a.K) + r0;
                dst[lane]       = bfloat(v.x);
                dst[lane + 32u] = bfloat(v.y);
                dst[lane + 64u] = bfloat(v.z);
                dst[lane + 96u] = bfloat(v.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("tfq6_dsv41_down_8sg_ks1")]]  [[kernel]] decltype(tfq6_dsv41_down_ks_fused<1u>) tfq6_dsv41_down_ks_fused<1u>;
template [[host_name("tfq6_dsv41_down_16sg_ks2")]] [[kernel]] decltype(tfq6_dsv41_down_ks_fused<2u>) tfq6_dsv41_down_ks_fused<2u>;
template [[host_name("tfq6_dsv41_down_24sg_ks3")]] [[kernel]] decltype(tfq6_dsv41_down_ks_fused<3u>) tfq6_dsv41_down_ks_fused<3u>;
