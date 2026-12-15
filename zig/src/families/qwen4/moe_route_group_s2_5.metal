// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
template <uint MAX_R, bool INC_SHARED>
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_router_bucket_fused_nax16_tpl(
    device const bfloat* x                    [[buffer(0)]],
    device const bfloat* w_router             [[buffer(1)]],
    device const bfloat* w_shared             [[buffer(2)]],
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
    if (nr < 2u || nr > MAX_R || col > p.width || p.top != uint(q4_top) || p.width != 256u) return;
    const bool is_shared = (col == p.width);
    const uint k_u = p.k;
    const uint k4 = k_u >> 2;
    device const bfloat4* wcol4 = reinterpret_cast<device const bfloat4*>(is_shared ? w_shared : (w_router + ulong(col) * k_u));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    float acc[MAX_R];
    #pragma unroll
    for (uint r = 0u; r < MAX_R; ++r) acc[r] = 0.0f;
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const uint i4 = k0 >> 2;
        const float4 wf0 = float4(wcol4[i4]);
        const float4 wf1 = float4(wcol4[i4 + 1u]);
        #pragma unroll
        for (uint r = 0u; r < MAX_R; ++r) {
            const uint rr = (r < nr) ? r : (nr - 1u);
            const ulong xo = ulong(rr) * k4 + i4;
            acc[r] += dot(float4(x4[xo]), wf0) + dot(float4(x4[xo + 1u]), wf1);
        }
    }
    const uint lane = lid & 31u, sg = lid >> 5;
    threadgroup float sm[MAX_R][8];
    #pragma unroll
    for (uint r = 0u; r < MAX_R; ++r) {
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
    threadgroup uint slot_exp[128];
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
    for (uint r = sg; r < nr; r += 8u) {
        int my_id = 0;
        q4_route_warp_row_coh(logits, picks, weights, 256u, r, lane, my_id);
        if (lane < uint(q4_top)) {
            slot_exp[r * uint(q4_top) + lane] = uint(my_id);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < 256u) atomic_fetch_add_explicit(&cnt_e[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&cnt_e[lid], memory_order_relaxed);
    const uint n1_e = (c == 1u) ? 1u : 0u;
    const uint nm_e = (c >= 2u) ? 1u : 0u;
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
    slot_base[lid] = my_sbase;
    if (n1_e != 0u) {
        tiles[w_n1[sg] + n1_wp] = { lid, my_sbase, 1u, 0u };
    } else if (nm_e != 0u) {
        tiles[128u + w_nm[sg] + nm_wp] = { lid, my_sbase, c, 0u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < 256u) {
            const uint pos = atomic_fetch_add_explicit(&cur_e[e], 1u, memory_order_relaxed);
            bucket_slots[slot_base[e] + pos] = lid;
        }
    }
    if (lid == 0u) {
        const uint tot_n1 = tot_rt_n1;
        uint tot_nm = tot_rt_nm;
        if constexpr (INC_SHARED) {
            tiles[128u + tot_nm] = { 256u, total, nr, 0u };
            tot_nm++;
        }
        ind_args[0]  = 16u; ind_args[1]  = 1u;     ind_args[2]  = tot_n1 * 2u; ind_args[3]  = 0u;
        ind_args[4]  = 16u; ind_args[5]  = 2u;     ind_args[6]  = tot_nm * 2u; ind_args[7]  = 0u;
        ind_args[8]  = 16u; ind_args[9]  = 4u;     ind_args[10] = tot_nm * 2u; ind_args[11] = 0u;
        ind_args[12] = 16u; ind_args[13] = 1u;     ind_args[14] = tot_nm * 2u; ind_args[15] = 0u;
        ind_args[16] = 16u; ind_args[17] = tot_n1; ind_args[18] = 1u;          ind_args[19] = 0u;
        ind_args[20] = 16u; ind_args[21] = tot_nm; ind_args[22] = 1u;          ind_args[23] = 0u;
        ind_args[24] = 4u;  ind_args[25] = 16u;    ind_args[26] = tot_n1;      ind_args[27] = 0u;
        ind_args[28] = 4u;  ind_args[29] = 16u;    ind_args[30] = tot_nm;      ind_args[31] = 0u;
        ind_args[32] = 16u; ind_args[33] = 2u;     ind_args[34] = tot_n1 * 2u; ind_args[35] = 0u;
        ind_args[36] = 16u; ind_args[37] = 4u;     ind_args[38] = tot_n1 * 2u; ind_args[39] = 0u;
    }
}
template [[host_name("q4_router_bucket_fused_nax16_m8_bf16")]]     kernel void q4_router_bucket_fused_nax16_tpl<8, true>(device const bfloat*, device const bfloat*, device const bfloat*, coherent(device) device bfloat*, device bfloat*, device int*, device bfloat*, device atomic_uint*, device Q4BucketTile*, device uint*, constant Q4FusedRouterP&, device uint*, uint, uint2);
template [[host_name("q4_router_bucket_fused_nax16_m16_bf16")]]    kernel void q4_router_bucket_fused_nax16_tpl<16, true>(device const bfloat*, device const bfloat*, device const bfloat*, coherent(device) device bfloat*, device bfloat*, device int*, device bfloat*, device atomic_uint*, device Q4BucketTile*, device uint*, constant Q4FusedRouterP&, device uint*, uint, uint2);
template [[host_name("q4_router_bucket_fused_nax16_rt_m8_bf16")]]  kernel void q4_router_bucket_fused_nax16_tpl<8, false>(device const bfloat*, device const bfloat*, device const bfloat*, coherent(device) device bfloat*, device bfloat*, device int*, device bfloat*, device atomic_uint*, device Q4BucketTile*, device uint*, constant Q4FusedRouterP&, device uint*, uint, uint2);
template [[host_name("q4_router_bucket_fused_nax16_rt_m16_bf16")]] kernel void q4_router_bucket_fused_nax16_tpl<16, false>(device const bfloat*, device const bfloat*, device const bfloat*, coherent(device) device bfloat*, device bfloat*, device int*, device bfloat*, device atomic_uint*, device Q4BucketTile*, device uint*, constant Q4FusedRouterP&, device uint*, uint, uint2);
