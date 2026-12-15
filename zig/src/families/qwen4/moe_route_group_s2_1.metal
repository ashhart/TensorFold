// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
inline uint q4_bf16_ordered_key(ushort bits, uint idx) {
    if ((bits & 0x7fffu) > 0x7f80u) return (0x10000u << 8) | (255u - idx);
    if (bits == 0x8000u) bits = 0u;
    const uint ord = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
    return (ord << 8) | (255u - idx);
}
inline void q4_route_warp_row(
    device const bfloat *logits, device int *picks, device bfloat *weights,
    uint width, uint row, uint lane, thread int& out_id
) {
    device const ushort *src = reinterpret_cast<device const ushort*>(logits) + ulong(row) * width;
    uint k0 = (lane < width) ? q4_bf16_ordered_key(src[lane], lane) : 0u;
    uint k1 = (lane + 32u < width) ? q4_bf16_ordered_key(src[lane + 32u], lane + 32u) : 0u;
    uint k2 = (lane + 64u < width) ? q4_bf16_ordered_key(src[lane + 64u], lane + 64u) : 0u;
    uint k3 = (lane + 96u < width) ? q4_bf16_ordered_key(src[lane + 96u], lane + 96u) : 0u;
    uint k4 = (lane + 128u < width) ? q4_bf16_ordered_key(src[lane + 128u], lane + 128u) : 0u;
    uint k5 = (lane + 160u < width) ? q4_bf16_ordered_key(src[lane + 160u], lane + 160u) : 0u;
    uint k6 = (lane + 192u < width) ? q4_bf16_ordered_key(src[lane + 192u], lane + 192u) : 0u;
    uint k7 = (lane + 224u < width) ? q4_bf16_ordered_key(src[lane + 224u], lane + 224u) : 0u;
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
    device const bfloat *lrow = logits + ulong(row) * width;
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
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void q4_route_warp(device const bfloat *logits [[buffer(0)]], device int *picks [[buffer(1)]],
                              device bfloat *weights [[buffer(2)]], constant Route &g [[buffer(3)]],
                              uint lane [[thread_index_in_simdgroup]], uint3 at [[threadgroup_position_in_grid]]) {
    const uint row = at.x;
    const ulong slots = ulong(g.rows) * q4_top;
    if (row >= g.rows || g.top != q4_top || g.width < g.top || g.width > 256u ||
        ulong(g.width) * g.rows != g.logits || slots != g.picks || slots != g.weights) return;
    int my_id = 0;
    q4_route_warp_row(logits, picks, weights, g.width, row, lane, my_id);
}
struct Q4BucketTile { uint expert, off, nb, pad0; };
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void q4_route_bucket_few(
    device const bfloat *logits [[buffer(0)]],
    device int *picks [[buffer(1)]],
    device bfloat *weights [[buffer(2)]],
    device Q4BucketTile *tiles [[buffer(3)]],
    device uint *bucket_slots [[buffer(4)]],
    constant Route &g [[buffer(5)]],
    device uint *ind_args [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rows = g.rows;
    if (rows == 0u || rows > 4u || g.top != q4_top || g.width < g.top || g.width > 256u) return;
    threadgroup int tg_picks[32];
    if (sg < rows) {
        int my_id = 0;
        q4_route_warp_row(logits, picks, weights, g.width, sg, lane, my_id);
        if (lane < uint(q4_top)) tg_picks[sg * uint(q4_top) + lane] = my_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint total = rows * uint(q4_top);
        const uint my_e = (lane < total) ? uint(tg_picks[lane]) : 0xFFFFFFFFu;
        uint first_s = lane;
        uint before = 0u;
        uint cnt = 0u;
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
        if (is_leader) {
            tiles[tile_idx] = { my_e, tile_off, cnt, 0u };
        }
        if (lane < total) {
            bucket_slots[my_off + before] = lane;
        }
        if (lane == 0u) {
            tiles[nt] = { g.width, total, rows, 0u };
            if (total == 32u && nt < 32u) tiles[32] = { 0u, 0u, 0u, 0u };
            const uint used = nt + 1u;
            ind_args[0] = 16u; ind_args[1] = 4u; ind_args[2] = used * 2u; ind_args[3] = 0u;
            ind_args[4] = 16u; ind_args[5] = used; ind_args[6] = 1u; ind_args[7] = 0u;
            ind_args[8] = 16u; ind_args[9] = 2u; ind_args[10] = used * 2u; ind_args[11] = 0u;
        }
        if (lane > nt && lane <= total) {
            tiles[lane] = { 0u, 0u, 0u, 0u };
        }
    }
}
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void q4_route_bucket_wide(
    device const bfloat *logits [[buffer(0)]],
    device int *picks [[buffer(1)]],
    device bfloat *weights [[buffer(2)]],
    device Q4BucketTile *tiles [[buffer(3)]],
    device uint *bucket_slots [[buffer(4)]],
    constant Route &g [[buffer(5)]],
    device uint *ind_args [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rows = g.rows;
    if (rows == 0u || rows > 16u || g.top != q4_top || g.width < g.top || g.width > 256u) return;
    const uint total = rows * uint(q4_top);
    threadgroup uint slot_exp[128];
    threadgroup atomic_uint cnt[256];
    threadgroup atomic_uint cur[256];
    threadgroup uint slot_base[256];
    threadgroup uint w_c[8];
    threadgroup uint w_nt[8];
    threadgroup uint tot_rt_tiles;
    if (lid < 256u) {
        atomic_store_explicit(&cnt[lid], 0u, memory_order_relaxed);
        atomic_store_explicit(&cur[lid], 0u, memory_order_relaxed);
    }
    if (sg < rows) {
        int my_id = 0;
        q4_route_warp_row(logits, picks, weights, g.width, sg, lane, my_id);
        if (lane < uint(q4_top)) slot_exp[sg * uint(q4_top) + lane] = uint(my_id);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < g.width) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = 0u, nt = 0u, c_wp = 0u, nt_wp = 0u;
    if (lid < 256u) {
        c = (lid < g.width) ? atomic_load_explicit(&cnt[lid], memory_order_relaxed) : 0u;
        nt = (c + 3u) >> 2;
        c_wp = simd_prefix_exclusive_sum(c);
        nt_wp = simd_prefix_exclusive_sum(nt);
        if (lane == 31u) {
            w_c[sg] = c_wp + c;
            w_nt[sg] = nt_wp + nt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint sc = 0u, snt = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            const uint vc = w_c[i], vnt = w_nt[i];
            w_c[i] = sc;
            w_nt[i] = snt;
            sc += vc;
            snt += vnt;
        }
        tot_rt_tiles = snt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 256u) {
        const uint my_sbase = w_c[sg] + c_wp;
        const uint my_tbase = w_nt[sg] + nt_wp;
        slot_base[lid] = my_sbase;
        for (uint t = 0u; t < nt; ++t) {
            const uint off = t * 4u;
            const uint nb = min(4u, c - off);
            tiles[my_tbase + t] = { lid, my_sbase + off, nb, 0u };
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
    const uint n_sh = (rows + 3u) >> 2;
    const uint rt_n = tot_rt_tiles;
    if (lid < n_sh) {
        const uint r0 = lid * 4u;
        const uint nb = min(4u, rows - r0);
        tiles[rt_n + lid] = { g.width, total, nb, r0 };
    }
    const uint used = rt_n + n_sh;
    const uint max_jobs = total + n_sh;
    if (lid >= used && lid < max_jobs) {
        tiles[lid] = { 0u, 0u, 0u, 0u };
    }
    if (lid == 0u) {
        ind_args[0] = 16u; ind_args[1] = 4u; ind_args[2] = used * 2u; ind_args[3] = 0u;
        ind_args[4] = 16u; ind_args[5] = used; ind_args[6] = 1u; ind_args[7] = 0u;
        ind_args[8] = 16u; ind_args[9] = 2u; ind_args[10] = used * 2u; ind_args[11] = 0u;
    }
}
[[max_total_threads_per_threadgroup(512)]]
kernel void q4_route_bucket_wide_split(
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
    threadgroup uint tot_rt_n1;
    threadgroup uint tot_rt_nm;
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
    uint c = 0u, nt = 0u, n1_e = 0u, nm_e = 0u, c_wp = 0u, n1_wp = 0u, nm_wp = 0u;
    if (lid < 256u) {
        c = (lid < g.width) ? atomic_load_explicit(&cnt[lid], memory_order_relaxed) : 0u;
        nt = (c + 3u) >> 2;
        n1_e = ((c & 3u) == 1u) ? 1u : 0u;
        nm_e = nt - n1_e;
        c_wp = simd_prefix_exclusive_sum(c);
        n1_wp = simd_prefix_exclusive_sum(n1_e);
        nm_wp = simd_prefix_exclusive_sum(nm_e);
        if (lane == 31u) {
            w_c[sg] = c_wp + c;
            w_n1[sg] = n1_wp + n1_e;
            w_nm[sg] = nm_wp + nm_e;
        }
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
    if (lid < 256u) {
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
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < total) {
        const uint e = slot_exp[lid];
        if (e < g.width) {
            const uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            bucket_slots[slot_base[e] + pos] = lid;
        }
    }
    const uint n_sh = (rows + 3u) >> 2;
    const uint rt_n1 = tot_rt_n1;
    const uint rt_nm = tot_rt_nm;
    if (lid < n_sh) {
        const uint r0 = lid * 4u;
        const uint nb = min(4u, rows - r0);
        if (nb == 1u) {
            tiles[rt_n1] = { g.width, total, 1u, r0 };
        } else {
            tiles[128u + rt_nm + lid] = { g.width, total, nb, r0 };
        }
    }
    const uint sh_n1 = ((rows & 3u) == 1u) ? 1u : 0u;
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
