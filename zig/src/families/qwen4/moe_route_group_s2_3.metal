// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
kernel void q4_router_bucket_fused_split_bf16(
    device const ushort* x                    [[buffer(0)]],
    device const ushort* w_router             [[buffer(1)]],
    device const ushort* w_shared             [[buffer(2)]],
    coherent(device) device bfloat* logits    [[buffer(3)]],
    device bfloat* shared_gate                [[buffer(4)]],
    device int* picks                         [[buffer(5)]],
    device bfloat* weights                    [[buffer(6)]],
    device atomic_uint* done_cnt              [[buffer(7)]],
    device Q4BucketTile* tiles                [[buffer(8)]],
    device uint* bucket_slots                 [[buffer(9)]],
    constant Q4FusedRouterP& p                [[buffer(10)]],
    device uint* ind_args                     [[buffer(11)]],
    uint lid                                  [[thread_index_in_threadgroup]],
    uint2 gid                                 [[threadgroup_position_in_grid]]) {
    const uint col = gid.x;
    const uint nr = p.rows;
    if (nr < 5u || nr > 8u || col > p.width || p.top != uint(q4_top) || p.width != 256u) return;
    const bool is_shared = (col == p.width);
    const uint k_u = p.k;
    device const ushort* wcol = is_shared ? w_shared : (w_router + ulong(col) * k_u);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const ushort4 w0 = reinterpret_cast<device const ushort4*>(wcol + k0)[0];
        const ushort4 w1 = reinterpret_cast<device const ushort4*>(wcol + k0)[1];
        const float4 wf0 = float4(q4_bf16_bits(w0.x), q4_bf16_bits(w0.y), q4_bf16_bits(w0.z), q4_bf16_bits(w0.w));
        const float4 wf1 = float4(q4_bf16_bits(w1.x), q4_bf16_bits(w1.y), q4_bf16_bits(w1.z), q4_bf16_bits(w1.w));
        for (uint r = 0u; r < nr; ++r) {
            device const ushort* xrow = x + ulong(r) * k_u + k0;
            const ushort4 x0 = reinterpret_cast<device const ushort4*>(xrow)[0];
            const ushort4 x1 = reinterpret_cast<device const ushort4*>(xrow)[1];
            acc[r] = fma(q4_bf16_bits(x0.x), wf0.x, acc[r]);
            acc[r] = fma(q4_bf16_bits(x0.y), wf0.y, acc[r]);
            acc[r] = fma(q4_bf16_bits(x0.z), wf0.z, acc[r]);
            acc[r] = fma(q4_bf16_bits(x0.w), wf0.w, acc[r]);
            acc[r] = fma(q4_bf16_bits(x1.x), wf1.x, acc[r]);
            acc[r] = fma(q4_bf16_bits(x1.y), wf1.y, acc[r]);
            acc[r] = fma(q4_bf16_bits(x1.z), wf1.z, acc[r]);
            acc[r] = fma(q4_bf16_bits(x1.w), wf1.w, acc[r]);
        }
    }
    const uint lane = lid & 31u, sg = lid >> 5;
    threadgroup float sm[8][8];
    for (uint r = 0u; r < nr; ++r) {
        const float s_acc = simd_sum(acc[r]);
        if (lane == 0u) sm[r][sg] = s_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < nr) {
        const float v = sm[lid][0] + sm[lid][1] + sm[lid][2] + sm[lid][3] + sm[lid][4] + sm[lid][5] + sm[lid][6] + sm[lid][7];
        if (is_shared) {
            shared_gate[lid] = bfloat(v);
        } else {
            logits[ulong(lid) * 256u + col] = bfloat(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint is_last;
    if (lid == 0u) {
        if (is_shared) {
            is_last = 0u;
        } else {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint prev = atomic_fetch_add_explicit(done_cnt, 1u, memory_order_relaxed);
            is_last = (prev == 255u) ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (lid == 0u) atomic_store_explicit(done_cnt, 0u, memory_order_relaxed);
    const uint total = nr * uint(q4_top);
    threadgroup uint slot_exp[64];
    threadgroup atomic_uint cnt_e[256];
    threadgroup atomic_uint cur_e[256];
    threadgroup uint slot_base[256];
    threadgroup uint w_c[8];
    threadgroup uint w_n1[8];
    threadgroup uint w_nm[8];
    threadgroup uint tot_rt_n1;
    threadgroup uint tot_rt_nm;
    atomic_store_explicit(&cnt_e[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cur_e[lid], 0u, memory_order_relaxed);
    if (sg < nr) {
        int my_id = 0;
        q4_route_warp_row_coh(logits, picks, weights, 256u, sg, lane, my_id);
        if (lane < uint(q4_top)) slot_exp[sg * uint(q4_top) + lane] = uint(my_id);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < 256u) atomic_fetch_add_explicit(&cnt_e[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&cnt_e[lid], memory_order_relaxed);
    const uint nt = (c + 3u) >> 2;
    const uint n1_e = ((c & 3u) == 1u) ? 1u : 0u;
    const uint nm_e = nt - n1_e;
    const uint c_wp = simd_prefix_exclusive_sum(c);
    const uint n1_wp = simd_prefix_exclusive_sum(n1_e);
    const uint nm_wp = simd_prefix_exclusive_sum(nm_e);
    if (lane == 31u) {
        w_c[sg] = c_wp + c;
        w_n1[sg] = n1_wp + n1_e;
        w_nm[sg] = nm_wp + nm_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint sc = 0u, sn1 = 0u, snm = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            const uint vc = w_c[i], v1 = w_n1[i], vm = w_nm[i];
            w_c[i] = sc; w_n1[i] = sn1; w_nm[i] = snm;
            sc += vc; sn1 += v1; snm += vm;
        }
        tot_rt_n1 = sn1;
        tot_rt_nm = snm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_sbase = w_c[sg] + c_wp;
    const uint my_1base = w_n1[sg] + n1_wp;
    const uint my_mbase = w_nm[sg] + nm_wp;
    slot_base[lid] = my_sbase;
    for (uint t = 0u; t < nm_e; ++t) {
        const uint off = t * 4u;
        const uint nb = min(4u, c - off);
        tiles[128u + my_mbase + t] = { lid, my_sbase + off, nb, 0u };
    }
    if (n1_e != 0u) {
        tiles[my_1base] = { lid, my_sbase + nm_e * 4u, 1u, 0u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < 256u) {
            const uint pos = atomic_fetch_add_explicit(&cur_e[e], 1u, memory_order_relaxed);
            bucket_slots[slot_base[e] + pos] = lid;
        }
    }
    const uint n_sh = (nr + 3u) >> 2;
    const uint rt_n1 = tot_rt_n1;
    const uint rt_nm = tot_rt_nm;
    if (lid < n_sh) {
        const uint r0 = lid * 4u;
        const uint nb = min(4u, nr - r0);
        if (nb == 1u) {
            tiles[rt_n1] = { 256u, total, 1u, r0 };
        } else {
            tiles[128u + rt_nm + lid] = { 256u, total, nb, r0 };
        }
    }
    const uint sh_n1 = ((nr & 3u) == 1u) ? 1u : 0u;
    const uint sh_nm = n_sh - sh_n1;
    const uint tot_n1 = rt_n1 + sh_n1;
    const uint tot_nm = rt_nm + sh_nm;
    if (lid == 0u) {
        ind_args[0] = 16u;  ind_args[1] = 1u;     ind_args[2] = tot_n1 * 2u; ind_args[3] = 0u;
        ind_args[4] = 16u;  ind_args[5] = 2u;     ind_args[6] = tot_nm * 2u; ind_args[7] = 0u;
        ind_args[8] = 16u;  ind_args[9] = tot_n1; ind_args[10] = 1u;         ind_args[11] = 0u;
        ind_args[12] = 16u; ind_args[13] = tot_nm; ind_args[14] = 1u;        ind_args[15] = 0u;
    }
}
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_router_gemm_128t_bf16(
    device const bfloat4* x          [[buffer(0)]],
    device const bfloat4* w_router   [[buffer(1)]],
    device const bfloat4* w_shared   [[buffer(2)]],
    device bfloat* logits            [[buffer(3)]],
    device bfloat* shared_gate       [[buffer(4)]],
    constant Q4FusedRouterP& p       [[buffer(5)]],
    uint lid                         [[thread_index_in_threadgroup]],
    uint2 gid                        [[threadgroup_position_in_grid]]
) {
    const uint col = gid.x;
    const uint nr = p.rows;
    if (nr == 0u || nr > 8u || col > p.width) return;
    const bool is_shared = (col == p.width);
    const uint k4 = p.k >> 2;
    device const bfloat4* wcol = is_shared ? w_shared : (w_router + ulong(col) * k4);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i4 = lid * 4u; i4 < k4; i4 += 512u) {
        const float4 wf0 = float4(wcol[i4]);
        const float4 wf1 = float4(wcol[i4 + 1u]);
        const float4 wf2 = float4(wcol[i4 + 2u]);
        const float4 wf3 = float4(wcol[i4 + 3u]);
        for (uint r = 0u; r < nr; ++r) {
            device const bfloat4* xr = x + ulong(r) * k4 + i4;
            const float4 x0 = float4(xr[0]);
            const float4 x1 = float4(xr[1]);
            const float4 x2 = float4(xr[2]);
            const float4 x3 = float4(xr[3]);
            acc[r] = fma(x0.x, wf0.x, fma(x0.y, wf0.y, fma(x0.z, wf0.z, fma(x0.w, wf0.w,
                     fma(x1.x, wf1.x, fma(x1.y, wf1.y, fma(x1.z, wf1.z, fma(x1.w, wf1.w,
                     fma(x2.x, wf2.x, fma(x2.y, wf2.y, fma(x2.z, wf2.z, fma(x2.w, wf2.w,
                     fma(x3.x, wf3.x, fma(x3.y, wf3.y, fma(x3.z, wf3.z, fma(x3.w, wf3.w, acc[r]))))))))))))))));
        }
    }
    const uint lane = lid & 31u, sg = lid >> 5;
    threadgroup float sm[8][4];
    for (uint r = 0u; r < nr; ++r) {
        const float s_acc = simd_sum(acc[r]);
        if (lane == 0u) sm[r][sg] = s_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < nr) {
        const float v = (sm[lid][0] + sm[lid][1]) + (sm[lid][2] + sm[lid][3]);
        if (is_shared) {
            shared_gate[lid] = bfloat(v);
        } else {
            logits[ulong(lid) * p.width + col] = bfloat(v);
        }
    }
}
#endif
[[max_total_threads_per_threadgroup(512)]]
kernel void q4_route_bucket_wide_split3(
    device const bfloat *logits [[buffer(0)]],
    device int *picks [[buffer(1)]],
    device bfloat *weights [[buffer(2)]],
    device Q4BucketTile *tiles [[buffer(3)]],
    device uint *bucket_slots [[buffer(4)]],
    constant Route &g [[buffer(5)]],
    device uint *ind_args [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint rows = g.rows;
    if (rows < 5u || rows > 16u || g.top != uint(q4_top) || g.width > 256u) return;
    const uint total = rows * uint(q4_top);
    threadgroup uint slot_exp[128];
    threadgroup atomic_uint cnt[256];
    threadgroup atomic_uint cur[256];
    threadgroup uint slot_base[256];
    threadgroup uint w_c[8];
    threadgroup uint w_n1[8];
    threadgroup uint w_nm[8];
    threadgroup uint w_nb[8];
    threadgroup uint tot_rt_n1;
    threadgroup uint tot_rt_nm;
    threadgroup uint tot_rt_nb;
    if (lid < 256u) {
        atomic_store_explicit(&cnt[lid], 0u, memory_order_relaxed);
        atomic_store_explicit(&cur[lid], 0u, memory_order_relaxed);
    }
    if (sg < rows) {
        int my_id = 0;
        q4_route_warp_row(logits, picks, weights, g.width, sg, lane, my_id);
        if (lane < uint(q4_top)) {
            slot_exp[sg * uint(q4_top) + lane] = uint(my_id);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < g.width) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = 0u, n1_e = 0u, nm_e = 0u, nb_e = 0u, c_wp = 0u, n1_wp = 0u, nm_wp = 0u, nb_wp = 0u;
    if (lid < 256u) {
        c = (lid < g.width) ? atomic_load_explicit(&cnt[lid], memory_order_relaxed) : 0u;
        const uint full8 = c >> 3;
        const uint rem = c & 7u;
        nb_e = full8 + (rem >= 5u ? 1u : 0u);
        nm_e = (rem >= 2u && rem <= 4u) ? 1u : 0u;
        n1_e = (rem == 1u) ? 1u : 0u;
        c_wp = simd_prefix_exclusive_sum(c);
        n1_wp = simd_prefix_exclusive_sum(n1_e);
        nm_wp = simd_prefix_exclusive_sum(nm_e);
        nb_wp = simd_prefix_exclusive_sum(nb_e);
        if (lane == 31u) {
            w_c[sg] = c_wp + c;
            w_n1[sg] = n1_wp + n1_e;
            w_nm[sg] = nm_wp + nm_e;
            w_nb[sg] = nb_wp + nb_e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint sc = 0u, sn1 = 0u, snm = 0u, snb = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            const uint vc = w_c[i], v1 = w_n1[i], vm = w_nm[i], vb = w_nb[i];
            w_c[i] = sc; w_n1[i] = sn1; w_nm[i] = snm; w_nb[i] = snb;
            sc += vc; sn1 += v1; snm += vm; snb += vb;
        }
        tot_rt_n1 = sn1;
        tot_rt_nm = snm;
        tot_rt_nb = snb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 256u) {
        const uint my_sbase = w_c[sg] + c_wp;
        slot_base[lid] = my_sbase;
        const uint full8 = c >> 3;
        const uint rem = c & 7u;
        uint bpos = w_nb[sg] + nb_wp;
        for (uint t = 0u; t < full8; ++t) {
            tiles[192u + bpos + t] = { lid, my_sbase + t * 8u, 8u, 0u };
        }
        const uint roff = my_sbase + full8 * 8u;
        if (rem == 1u) {
            tiles[w_n1[sg] + n1_wp] = { lid, roff, 1u, 0u };
        } else if (rem >= 2u && rem <= 4u) {
            tiles[128u + w_nm[sg] + nm_wp] = { lid, roff, rem, 0u };
        } else if (rem >= 5u) {
            tiles[192u + bpos + full8] = { lid, roff, rem, 0u };
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < g.width) {
            const uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            bucket_slots[slot_base[e] + pos] = lid;
        }
    }
    if (lid == 0u) {
        uint tot_n1 = tot_rt_n1;
        uint tot_nm = tot_rt_nm;
        uint tot_nb = tot_rt_nb;
        const uint sh_full8 = rows >> 3;
        const uint sh_rem = rows & 7u;
        for (uint t = 0u; t < sh_full8; ++t) {
            tiles[192u + tot_nb] = { g.width, total + t * 8u, 8u, t * 8u };
            tot_nb++;
        }
        const uint sh_r0 = sh_full8 * 8u;
        if (sh_rem == 1u) {
            tiles[tot_n1] = { g.width, total + sh_r0, 1u, sh_r0 };
            tot_n1++;
        } else if (sh_rem >= 2u && sh_rem <= 4u) {
            tiles[128u + tot_nm] = { g.width, total + sh_r0, sh_rem, sh_r0 };
            tot_nm++;
        } else if (sh_rem >= 5u) {
            tiles[192u + tot_nb] = { g.width, total + sh_r0, sh_rem, sh_r0 };
            tot_nb++;
        }
        ind_args[0]  = 16u; ind_args[1]  = 1u;     ind_args[2]  = tot_n1 * 2u; ind_args[3]  = 0u;
        ind_args[4]  = 16u; ind_args[5]  = 2u;     ind_args[6]  = tot_nm * 2u; ind_args[7]  = 0u;
        ind_args[8]  = 16u; ind_args[9]  = 2u;     ind_args[10] = tot_nb * 2u; ind_args[11] = 0u;
        ind_args[12] = 16u; ind_args[13] = tot_n1; ind_args[14] = 1u;          ind_args[15] = 0u;
        ind_args[16] = 16u; ind_args[17] = tot_nm; ind_args[18] = 1u;          ind_args[19] = 0u;
        ind_args[20] = 16u; ind_args[21] = tot_nb; ind_args[22] = 1u;          ind_args[23] = 0u;
        ind_args[24] = 4u;  ind_args[25] = tot_n1; ind_args[26] = 1u;          ind_args[27] = 0u;
        ind_args[28] = 4u;  ind_args[29] = tot_nm; ind_args[30] = 1u;          ind_args[31] = 0u;
        ind_args[32] = 4u;  ind_args[33] = tot_nb; ind_args[34] = 1u;          ind_args[35] = 0u;
    }
}
