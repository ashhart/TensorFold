// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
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
kernel void q4_router_route_fused_bf16(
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
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.rows || col > p.width) return;
    const bool is_shared = (col == p.width);
    const uint k_u = p.k;
    device const ushort* xrow = x + ulong(row) * k_u;
    device const ushort* wcol = is_shared ? w_shared : (w_router + ulong(col) * k_u);
    float acc = 0.0f;
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const ushort4 x0 = reinterpret_cast<device const ushort4*>(xrow + k0)[0];
        const ushort4 x1 = reinterpret_cast<device const ushort4*>(xrow + k0)[1];
        const ushort4 w0 = reinterpret_cast<device const ushort4*>(wcol + k0)[0];
        const ushort4 w1 = reinterpret_cast<device const ushort4*>(wcol + k0)[1];
        acc = fma(q4_bf16_bits(x0.x), q4_bf16_bits(w0.x), acc);
        acc = fma(q4_bf16_bits(x0.y), q4_bf16_bits(w0.y), acc);
        acc = fma(q4_bf16_bits(x0.z), q4_bf16_bits(w0.z), acc);
        acc = fma(q4_bf16_bits(x0.w), q4_bf16_bits(w0.w), acc);
        acc = fma(q4_bf16_bits(x1.x), q4_bf16_bits(w1.x), acc);
        acc = fma(q4_bf16_bits(x1.y), q4_bf16_bits(w1.y), acc);
        acc = fma(q4_bf16_bits(x1.z), q4_bf16_bits(w1.z), acc);
        acc = fma(q4_bf16_bits(x1.w), q4_bf16_bits(w1.w), acc);
    }
    const uint lane = lid & 31u, sg = lid >> 5;
    const float s_acc = simd_sum(acc);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = s_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint is_last;
    if (sg == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) {
            if (is_shared) {
                shared_gate[row] = bfloat(v);
                is_last = 0u;
            } else {
                logits[ulong(row) * p.width + col] = bfloat(v);
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                const uint prev = atomic_fetch_add_explicit(done_cnt + row, 1u, memory_order_relaxed);
                is_last = (prev == p.width - 1u) ? 1u : 0u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u || sg != 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (lane == 0u) atomic_store_explicit(done_cnt + row, 0u, memory_order_relaxed);
    int my_id = 0;
    q4_route_warp_row_coh(logits, picks, weights, p.width, row, lane, my_id);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_router_bucket_fused_bf16(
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
    if (nr < 2u || nr > 8u || col > p.width || p.top != uint(q4_top) || p.width > 256u) return;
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
            logits[ulong(lid) * p.width + col] = bfloat(v);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint is_last;
    if (lid == 0u) {
        if (is_shared) {
            is_last = 0u;
        } else {
            const uint prev = atomic_fetch_add_explicit(done_cnt, 1u, memory_order_relaxed);
            is_last = (prev == p.width - 1u) ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (lid == 0u) atomic_store_explicit(done_cnt, 0u, memory_order_relaxed);
    const uint total = nr * uint(q4_top);
    if (nr <= 4u) {
        threadgroup int tg_picks[32];
        if (sg < nr) {
            int my_id = 0;
            q4_route_warp_row_coh(logits, picks, weights, p.width, sg, lane, my_id);
            if (lane < uint(q4_top)) tg_picks[sg * uint(q4_top) + lane] = my_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint my_e = (lane < total) ? uint(tg_picks[lane]) : 0xFFFFFFFFu;
            uint first_s = lane, before = 0u, cnt = 0u;
            if (lane < total) {
                for (uint o = 0u; o < total; ++o) {
                    if (uint(tg_picks[o]) == my_e) {
                        if (o < first_s) first_s = o;
                        if (o < lane) before++;
                        cnt++;
                    }
                }
            }
            const bool is_leader = (lane < total) && (first_s == lane);
            const uint tile_idx = simd_prefix_exclusive_sum(uint(is_leader));
            const uint nt = simd_sum(uint(is_leader));
            const uint tile_off = simd_prefix_exclusive_sum(is_leader ? cnt : 0u);
            const uint my_off = simd_shuffle(tile_off, ushort(first_s));
            if (is_leader) tiles[tile_idx] = { my_e, tile_off, cnt, 0u };
            if (lane < total) bucket_slots[my_off + before] = lane;
            if (lane == 0u) {
                tiles[nt] = { p.width, total, nr, 0u };
                if (total == 32u && nt < 32u) tiles[32] = { 0u, 0u, 0u, 0u };
                const uint used = nt + 1u;
                ind_args[0] = 16u; ind_args[1] = 4u; ind_args[2] = used * 2u; ind_args[3] = 0u;
                ind_args[4] = 16u; ind_args[5] = used; ind_args[6] = 1u; ind_args[7] = 0u;
                ind_args[8] = 16u; ind_args[9] = 2u; ind_args[10] = used * 2u; ind_args[11] = 0u;
            }
            if (lane > nt && lane <= total) tiles[lane] = { 0u, 0u, 0u, 0u };
        }
        return;
    }
    threadgroup uint slot_exp[64];
    threadgroup atomic_uint cnt_e[256];
    threadgroup atomic_uint cur_e[256];
    threadgroup uint slot_base[256];
    threadgroup uint w_c[8];
    threadgroup uint w_nt[8];
    threadgroup uint tot_rt_tiles;
    atomic_store_explicit(&cnt_e[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cur_e[lid], 0u, memory_order_relaxed);
    if (sg < nr) {
        int my_id = 0;
        q4_route_warp_row_coh(logits, picks, weights, p.width, sg, lane, my_id);
        if (lane < uint(q4_top)) slot_exp[sg * uint(q4_top) + lane] = uint(my_id);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < p.width) atomic_fetch_add_explicit(&cnt_e[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = (lid < p.width) ? atomic_load_explicit(&cnt_e[lid], memory_order_relaxed) : 0u;
    const uint nt = (c + 3u) >> 2;
    const uint c_wp = simd_prefix_exclusive_sum(c);
    const uint nt_wp = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) {
        w_c[sg] = c_wp + c;
        w_nt[sg] = nt_wp + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint sc = 0u, snt = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            const uint vc = w_c[i], vnt = w_nt[i];
            w_c[i] = sc; w_nt[i] = snt;
            sc += vc; snt += vnt;
        }
        tot_rt_tiles = snt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_sbase = w_c[sg] + c_wp;
    const uint my_tbase = w_nt[sg] + nt_wp;
    slot_base[lid] = my_sbase;
    for (uint t = 0u; t < nt; ++t) {
        const uint off = t * 4u;
        const uint nb = min(4u, c - off);
        tiles[my_tbase + t] = { lid, my_sbase + off, nb, 0u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < p.width) {
            const uint pos = atomic_fetch_add_explicit(&cur_e[e], 1u, memory_order_relaxed);
            bucket_slots[slot_base[e] + pos] = lid;
        }
    }
    const uint n_sh = (nr + 3u) >> 2;
    const uint rt_n = tot_rt_tiles;
    if (lid < n_sh) {
        const uint r0 = lid * 4u;
        const uint nb = min(4u, nr - r0);
        tiles[rt_n + lid] = { p.width, total, nb, r0 };
    }
    const uint used = rt_n + n_sh;
    const uint max_jobs = total + n_sh;
    if (lid >= used && lid < max_jobs) tiles[lid] = { 0u, 0u, 0u, 0u };
    if (lid == 0u) {
        ind_args[0] = 16u; ind_args[1] = 4u; ind_args[2] = used * 2u; ind_args[3] = 0u;
        ind_args[4] = 16u; ind_args[5] = used; ind_args[6] = 1u; ind_args[7] = 0u;
        ind_args[8] = 16u; ind_args[9] = 2u; ind_args[10] = used * 2u; ind_args[11] = 0u;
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
