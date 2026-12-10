// Metal 3.2+ fused BF16 router + warp route + split bucket kernels.

#if __METAL_VERSION__ >= 320

struct Q4FusedRouterP {
    uint rows;
    uint k;
    uint width;
    uint top;
};

inline float q4_bf16_bits(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline void q4_route_warp_row_coh(
    coherent(device) device const bfloat *logits, device int *picks, device bfloat *weights,
    uint width, uint row, uint lane, thread int& out_id
) {
    coherent(device) device const bfloat *lrow = logits + ulong(row) * width;
    uint k0 = (lane < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane]), lane) : 0u;
    uint k1 = (lane + 32u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 32u]), lane + 32u) : 0u;
    uint k2 = (lane + 64u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 64u]), lane + 64u) : 0u;
    uint k3 = (lane + 96u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 96u]), lane + 96u) : 0u;
    uint k4 = (lane + 128u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 128u]), lane + 128u) : 0u;
    uint k5 = (lane + 160u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 160u]), lane + 160u) : 0u;
    uint k6 = (lane + 192u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 192u]), lane + 192u) : 0u;
    uint k7 = (lane + 224u < width) ? q4_bf16_ordered_key(as_type<ushort>(lrow[lane + 224u]), lane + 224u) : 0u;

    int my_id = 0;
    for (uint k = 0u; k < uint(q4_top); ++k) {
        const uint lk = max(max(max(k0, k1), max(k2, k3)), max(max(k4, k5), max(k6, k7)));
        const uint best = simd_max(lk);
        const uint bid = 255u - (best & 0xffu);
        if (lane == k) my_id = int(bid);
        if ((bid & 31u) == lane) {
            const uint bank = bid >> 5;
            if (bank == 0u) k0 = 0u;
            else if (bank == 1u) k1 = 0u;
            else if (bank == 2u) k2 = 0u;
            else if (bank == 3u) k3 = 0u;
            else if (bank == 4u) k4 = 0u;
            else if (bank == 5u) k5 = 0u;
            else if (bank == 6u) k6 = 0u;
            else k7 = 0u;
        }
    }
    out_id = my_id;
    const float my_val = (lane < uint(q4_top)) ? float(lrow[my_id]) : 0.0f;
    const float hi = simd_broadcast(my_val, 0);
    const float my_exp = (lane < uint(q4_top)) ? precise::exp(my_val - hi) : 0.0f;
    float sum = 0.0f;
    for (uint k = 0u; k < uint(q4_top); ++k) sum += simd_shuffle(my_exp, ushort(k));
    if (lane < uint(q4_top)) {
        picks[ulong(row) * q4_top + lane] = my_id;
        weights[ulong(row) * q4_top + lane] = bfloat(my_exp / sum);
    }
}


[[max_total_threads_per_threadgroup(256)]]
kernel void q4_router_route_fused_32tg_bf16(
    device const ushort* x                    [[buffer(0)]],
    device const ushort* w_router             [[buffer(1)]],
    device const ushort* w_shared             [[buffer(2)]],
    coherent(device) device bfloat* logits    [[buffer(3)]],
    device bfloat* shared_gate                [[buffer(4)]],
    device int* picks                         [[buffer(5)]],
    device bfloat* weights                    [[buffer(6)]],
    device atomic_uint* done_cnt              [[buffer(7)]],
    constant Q4FusedRouterP& p                [[buffer(8)]],
    uint lid                                  [[thread_index_in_threadgroup]],
    uint2 gid                                 [[threadgroup_position_in_grid]]) {
    if (p.rows != 1u || p.width != 256u || p.top != uint(q4_top) || gid.x >= 32u) return;
    const uint col0 = gid.x * 8u;
    const uint k_u = p.k;
    const uint lane = lid & 31u, sg = lid >> 5;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float sh_acc = 0.0f;
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const ushort4 x0 = reinterpret_cast<device const ushort4*>(x + k0)[0];
        const ushort4 x1 = reinterpret_cast<device const ushort4*>(x + k0)[1];
        const float4 xf0 = float4(q4_bf16_bits(x0.x), q4_bf16_bits(x0.y), q4_bf16_bits(x0.z), q4_bf16_bits(x0.w));
        const float4 xf1 = float4(q4_bf16_bits(x1.x), q4_bf16_bits(x1.y), q4_bf16_bits(x1.z), q4_bf16_bits(x1.w));
        for (uint c = 0u; c < 8u; ++c) {
            device const ushort* wc = w_router + ulong(col0 + c) * k_u + k0;
            const ushort4 w0 = reinterpret_cast<device const ushort4*>(wc)[0];
            const ushort4 w1 = reinterpret_cast<device const ushort4*>(wc)[1];
            acc[c] = fma(xf0.x, q4_bf16_bits(w0.x), acc[c]);
            acc[c] = fma(xf0.y, q4_bf16_bits(w0.y), acc[c]);
            acc[c] = fma(xf0.z, q4_bf16_bits(w0.z), acc[c]);
            acc[c] = fma(xf0.w, q4_bf16_bits(w0.w), acc[c]);
            acc[c] = fma(xf1.x, q4_bf16_bits(w1.x), acc[c]);
            acc[c] = fma(xf1.y, q4_bf16_bits(w1.y), acc[c]);
            acc[c] = fma(xf1.z, q4_bf16_bits(w1.z), acc[c]);
            acc[c] = fma(xf1.w, q4_bf16_bits(w1.w), acc[c]);
        }
        if (gid.x == 0u) {
            const ushort4 w0 = reinterpret_cast<device const ushort4*>(w_shared + k0)[0];
            const ushort4 w1 = reinterpret_cast<device const ushort4*>(w_shared + k0)[1];
            sh_acc = fma(xf0.x, q4_bf16_bits(w0.x), sh_acc);
            sh_acc = fma(xf0.y, q4_bf16_bits(w0.y), sh_acc);
            sh_acc = fma(xf0.z, q4_bf16_bits(w0.z), sh_acc);
            sh_acc = fma(xf0.w, q4_bf16_bits(w0.w), sh_acc);
            sh_acc = fma(xf1.x, q4_bf16_bits(w1.x), sh_acc);
            sh_acc = fma(xf1.y, q4_bf16_bits(w1.y), sh_acc);
            sh_acc = fma(xf1.z, q4_bf16_bits(w1.z), sh_acc);
            sh_acc = fma(xf1.w, q4_bf16_bits(w1.w), sh_acc);
        }
    }
    threadgroup float sm[9][8];
    for (uint c = 0u; c < 8u; ++c) {
        const float s = simd_sum(acc[c]);
        if (lane == 0u) sm[c][sg] = s;
    }
    if (gid.x == 0u) {
        const float s = simd_sum(sh_acc);
        if (lane == 0u) sm[8][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 8u) {
        const float v = sm[lid][0] + sm[lid][1] + sm[lid][2] + sm[lid][3] + sm[lid][4] + sm[lid][5] + sm[lid][6] + sm[lid][7];
        logits[col0 + lid] = bfloat(v);
    }
    if (gid.x == 0u && lid == 8u) {
        const float v = sm[8][0] + sm[8][1] + sm[8][2] + sm[8][3] + sm[8][4] + sm[8][5] + sm[8][6] + sm[8][7];
        shared_gate[0] = bfloat(v);
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last;
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(done_cnt, 1u, memory_order_relaxed);
        is_last = (prev == 31u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u || sg != 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (lane == 0u) atomic_store_explicit(done_cnt, 0u, memory_order_relaxed);
    int my_id = 0;
    q4_route_warp_row_coh(logits, picks, weights, 256u, 0u, lane, my_id);
}

[[max_total_threads_per_threadgroup(256)]]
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
    if (nr < 2u || nr > 8u || col > p.width || p.top != uint(q4_top) || p.width != 256u) return;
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

template <uint MAX_R>
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_router_bucket_fused_split3_tpl(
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
    if (nr < 5u || nr > MAX_R || col > p.width || p.top != uint(q4_top) || p.width != 256u) return;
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
    threadgroup uint w_nb[8];
    threadgroup uint tot_rt_n1;
    threadgroup uint tot_rt_nm;
    threadgroup uint tot_rt_nb;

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
    const uint full8 = c >> 3;
    const uint rem = c & 7u;
    const uint nb_e = full8 + (rem >= 5u ? 1u : 0u);
    const uint nm_e = (rem >= 2u && rem <= 4u) ? 1u : 0u;
    const uint n1_e = (rem == 1u) ? 1u : 0u;
    const uint c_wp = simd_prefix_exclusive_sum(c);
    const uint n1_wp = simd_prefix_exclusive_sum(n1_e);
    const uint nm_wp = simd_prefix_exclusive_sum(nm_e);
    const uint nb_wp = simd_prefix_exclusive_sum(nb_e);
    if (lane == 31u) {
        w_c[sg] = c_wp + c;
        w_n1[sg] = n1_wp + n1_e;
        w_nm[sg] = nm_wp + nm_e;
        w_nb[sg] = nb_wp + nb_e;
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

    const uint my_sbase = w_c[sg] + c_wp;
    slot_base[lid] = my_sbase;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < 256u) {
            const uint pos = atomic_fetch_add_explicit(&cur_e[e], 1u, memory_order_relaxed);
            bucket_slots[slot_base[e] + pos] = lid;
        }
    }
    if (lid == 0u) {
        uint tot_n1 = tot_rt_n1;
        uint tot_nm = tot_rt_nm;
        uint tot_nb = tot_rt_nb;
        const uint sh_full8 = nr >> 3;
        const uint sh_rem = nr & 7u;
        for (uint t = 0u; t < sh_full8; ++t) {
            tiles[192u + tot_nb] = { 256u, total + t * 8u, 8u, t * 8u };
            tot_nb++;
        }
        const uint sh_r0 = sh_full8 * 8u;
        if (sh_rem == 1u) {
            tiles[tot_n1] = { 256u, total + sh_r0, 1u, sh_r0 };
            tot_n1++;
        } else if (sh_rem >= 2u && sh_rem <= 4u) {
            tiles[128u + tot_nm] = { 256u, total + sh_r0, sh_rem, sh_r0 };
            tot_nm++;
        } else if (sh_rem >= 5u) {
            tiles[192u + tot_nb] = { 256u, total + sh_r0, sh_rem, sh_r0 };
            tot_nb++;
        }
        ind_args[0]  = 16u; ind_args[1]  = 1u;     ind_args[2]  = tot_n1 * 2u; ind_args[3]  = 0u;
        ind_args[4]  = 16u; ind_args[5]  = 2u;     ind_args[6]  = tot_nm * 2u; ind_args[7]  = 0u;
        ind_args[8]  = 16u; ind_args[9]  = 2u;     ind_args[10] = tot_nb * 2u; ind_args[11] = 0u;
        ind_args[12] = 16u; ind_args[13] = tot_n1; ind_args[14] = 1u;          ind_args[15] = 0u;
        ind_args[16] = 16u; ind_args[17] = tot_nm; ind_args[18] = 1u;          ind_args[19] = 0u;
        ind_args[20] = 16u; ind_args[21] = tot_nb; ind_args[22] = 1u;          ind_args[23] = 0u;
    }
}

template [[host_name("q4_router_bucket_fused_split3_m16_bf16")]] kernel void q4_router_bucket_fused_split3_tpl<16>(device const bfloat*, device const bfloat*, device const bfloat*, coherent(device) device bfloat*, device bfloat*, device int*, device bfloat*, device atomic_uint*, device Q4BucketTile*, device uint*, constant Q4FusedRouterP&, device uint*, uint, uint2);

#endif
