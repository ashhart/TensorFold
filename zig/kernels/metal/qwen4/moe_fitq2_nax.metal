// Metal 4 NAX bucketed and fused 1-row FITQ 2.0 MoE kernels (appended to fitq2_nax_common.metal).

// Groups active (row, slot) pairs by expert id into NAX buckets (bmax = 8/16/32/64).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_fitq2_bucket(
    const device int* picks [[buffer(0)]],
    device Qwen4Fitq2Bucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* bucket_count [[buffer(3)]],
    device uint* pair_to_slot [[buffer(4)]],
    constant Qwen4Fitq2NaxArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint sg_cnt[8], sg_bkt[8];
    const uint ne = min(a.num_experts, 512u);
    const uint pairs = a.rows * a.top_k;
    for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = picks[p];
        if (e >= 0 && uint(e) < ne) atomic_fetch_add_explicit(&counts[uint(e)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e0 = tid, e1 = tid + 256u;
    const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
    const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
    const uint c_sum = c0 + c1;
    const uint bmax = (a.rows >= 1024u) ? 64u : ((a.rows >= 32u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
    const uint bsh = (a.rows >= 1024u) ? 6u : ((a.rows >= 32u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
    const uint nb0 = (c0 + bmax - 1u) >> bsh, nb1 = (c1 + bmax - 1u) >> bsh;
    const uint nb_sum = nb0 + nb1;
    const uint pc = simd_prefix_exclusive_sum(c_sum);
    const uint pb = simd_prefix_exclusive_sum(nb_sum);
    if (lane == 31u) { sg_cnt[sg] = pc + c_sum; sg_bkt[sg] = pb + nb_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
        sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
        const uint pb_sg = simd_prefix_exclusive_sum(tb);
        sg_bkt[lane] = pb_sg;
        if (lane == 7u) bucket_count[0] = pb_sg + tb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off0 = sg_cnt[sg] + pc, bo0 = sg_bkt[sg] + pb;
    if (e0 < ne) {
        atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
        uint rem = c0, cur = off0, bi = bo0;
        while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
    }
    if (e1 < ne) {
        const uint off1 = off0 + c0;
        atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
        uint rem = c1, cur = off1, bi = bo0 + nb0;
        while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = picks[p];
        if (e >= 0 && uint(e) < ne) {
            const uint slot = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
            bucket_pairs[slot] = p;
            pair_to_slot[p] = slot;
        }
    }
}

// Fused 1-TG router + bucketer for rows<=64, experts<=256, pairs<=512.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_fitq2_route_bucket(
    const device bfloat* logits [[buffer(0)]], device int* picks [[buffer(1)]], device bfloat* weights [[buffer(2)]],
    device Qwen4Fitq2Bucket* buckets [[buffer(3)]], device uint* bucket_pairs [[buffer(4)]],
    device uint* bucket_count [[buffer(5)]], device uint* pair_to_slot [[buffer(6)]],
    constant Qwen4Fitq2NaxArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256], cursors[256];
    threadgroup int tg_picks[512];
    threadgroup uint sg_cnt[8], sg_bkt[8];
    const uint ne = min(a.num_experts, 256u);
    if (tid < ne) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.top_k > 0u && a.top_k <= 8u && a.rows * a.top_k <= 512u && ne >= a.top_k) {
        constexpr ushort net[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {1, 2}, {5, 6},
                                       {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2}, {3, 4}, {5, 6}};
        for (uint row = sg; row < a.rows; row += 8u) {
            const device bfloat* row_logits = logits + ulong(row) * a.num_experts;
            float lv[8]; int lid[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint idx = lane + j * 32u;
                lid[j] = idx < ne ? int(idx) : -1;
                lv[j] = idx < ne ? float(row_logits[idx]) : -INFINITY;
            }
            #pragma unroll
            for (ushort c = 0u; c < 19u; ++c) {
                const ushort x = net[c][0], y = net[c][1];
                if (q4_fq2_route_better(lv[y], lid[y], lv[x], lid[x])) {
                    const float tv = lv[x]; const int ti = lid[x];
                    lv[x] = lv[y]; lid[x] = lid[y]; lv[y] = tv; lid[y] = ti;
                }
            }
            int out_ids[8]; float out_vals[8];
            for (uint k = 0u; k < a.top_k; ++k) {
                float best_v = lv[0]; int best_id = lid[0];
                #pragma unroll
                for (ushort off = 16u; off > 0u; off >>= 1) {
                    const float ov = simd_shuffle_xor(best_v, off);
                    const int oid = simd_shuffle_xor(best_id, off);
                    if (q4_fq2_route_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; }
                }
                out_ids[k] = best_id; out_vals[k] = best_v;
                if (lid[0] == best_id) {
                    #pragma unroll
                    for (uint j = 0u; j < 7u; ++j) { lv[j] = lv[j + 1u]; lid[j] = lid[j + 1u]; }
                    lv[7] = -INFINITY; lid[7] = -1;
                }
            }
            if (lane == 0u) {
                const float hi = out_vals[0];
                float sum = 0.0f;
                for (uint k = 0u; k < a.top_k; ++k) { out_vals[k] = precise::exp(out_vals[k] - hi); sum += out_vals[k]; }
                const uint base = row * a.top_k;
                for (uint k = 0u; k < a.top_k; ++k) {
                    const int id = out_ids[k];
                    picks[base + k] = id;
                    weights[base + k] = bfloat(out_vals[k] / sum);
                    tg_picks[base + k] = id;
                    if (id >= 0 && uint(id) < ne) atomic_fetch_add_explicit(&counts[uint(id)], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bmax = (a.rows >= 1024u) ? 64u : ((a.rows >= 32u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
    const uint bsh = (a.rows >= 1024u) ? 6u : ((a.rows >= 32u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
    const uint c0 = tid < ne ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    const uint nb0 = (c0 + bmax - 1u) >> bsh;
    const uint pc = simd_prefix_exclusive_sum(c0);
    const uint pb = simd_prefix_exclusive_sum(nb0);
    if (lane == 31u) { sg_cnt[sg] = pc + c0; sg_bkt[sg] = pb + nb0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
        sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
        const uint pb_sg = simd_prefix_exclusive_sum(tb);
        sg_bkt[lane] = pb_sg;
        if (lane == 7u) bucket_count[0] = pb_sg + tb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ne && c0 > 0u) {
        const uint off0 = sg_cnt[sg] + pc;
        atomic_store_explicit(&cursors[tid], off0, memory_order_relaxed);
        uint rem = c0, cur = off0, bi = sg_bkt[sg] + pb;
        while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { tid, cur, take, 0u }; cur += take; rem -= take; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pairs = a.rows * a.top_k;
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = tg_picks[p];
        if (e >= 0 && uint(e) < ne) {
            const uint slot = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
            bucket_pairs[slot] = p;
            pair_to_slot[p] = slot;
        }
    }
}

// Fused 1-row router + single shared sign_in + H128 -> half x_rot (grid [hidden/128, 1, 1], 32 threads).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_moe_fitq2_route_rot_gu_r1(
    const device bfloat* logits [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device Qwen4Fitq2NaxExpert* desc_g [[buffer(2)]],
    device int* picks [[buffer(3)]],
    device bfloat* weights [[buffer(4)]],
    device half* x_rot [[buffer(5)]],
    constant Qwen4Fitq2NaxArgs& a [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint base = tg_x * 128u;
    const device uint* sin_p = desc_g[0].sign_in;
    float v[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = base + uint(lane) + 32u * j;
        v[j] = float(x[c]) * q4_fq2_sign(sin_p, c);
    }
    q4_fq2_hadamard128(v, lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        x_rot[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j] * 0.08838834764831845f);
    }
    if (tg_x != 0u) return;
    const uint ne = min(a.num_experts, 256u);
    constexpr ushort net[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {1, 2}, {5, 6},
                                   {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2}, {3, 4}, {5, 6}};
    float lv[8]; int lid[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = uint(lane) + j * 32u;
        lid[j] = idx < ne ? int(idx) : -1;
        lv[j] = idx < ne ? float(logits[idx]) : -INFINITY;
    }
    #pragma unroll
    for (ushort c = 0u; c < 19u; ++c) {
        const ushort p = net[c][0], q = net[c][1];
        if (q4_fq2_route_better(lv[q], lid[q], lv[p], lid[p])) {
            const float tv = lv[p]; const int ti = lid[p];
            lv[p] = lv[q]; lid[p] = lid[q]; lv[q] = tv; lid[q] = ti;
        }
    }
    int out_ids[8]; float out_vals[8];
    for (uint k = 0u; k < a.top_k; ++k) {
        float best_v = lv[0]; int best_id = lid[0];
        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int oid = simd_shuffle_xor(best_id, off);
            if (q4_fq2_route_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; }
        }
        out_ids[k] = best_id; out_vals[k] = best_v;
        if (lid[0] == best_id) {
            #pragma unroll
            for (uint j = 0u; j < 7u; ++j) { lv[j] = lv[j + 1u]; lid[j] = lid[j + 1u]; }
            lv[7] = -INFINITY; lid[7] = -1;
        }
    }
    if (lane == 0u) {
        const float hi = out_vals[0];
        float sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) { out_vals[k] = precise::exp(out_vals[k] - hi); sum += out_vals[k]; }
        for (uint k = 0u; k < a.top_k; ++k) {
            picks[k] = out_ids[k];
            weights[k] = bfloat(out_vals[k] / sum);
        }
    }
}

// Standalone BF16 -> sign_in + H128 -> half x_rot for rows tokens (shared sign_in across experts).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_fitq2_rot_gu_in(
    const device bfloat* x [[buffer(0)]],
    const device Qwen4Fitq2NaxExpert* desc_g [[buffer(1)]],
    device half* x_rot [[buffer(2)]],
    constant Qwen4Fitq2NaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y, blk = tg.x * 4u + uint(sg), base = blk * 128u;
    if (row >= a.rows || base >= a.hidden) return;
    const device uint* sin_p = desc_g[0].sign_in;
    const device bfloat* xr = x + ulong(row) * a.hidden;
    device half* yd = x_rot + ulong(row) * a.hidden;
    float v[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = base + uint(lane) + 32u * j;
        v[j] = float(xr[c]) * q4_fq2_sign(sin_p, c);
    }
    q4_fq2_hadamard128(v, lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        yd[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j] * 0.08838834764831845f);
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// 1-row Split-K register-shuffle GEMV body (0 weight TG SRAM, 0 K-loop barriers).
template <uint SK, uint FIXED_CODE>
inline void q4_fq2_nax_m1_body(
    const device half* X, const device Qwen4Fitq2NaxExpert* desc, const device int* picks,
    coherent(device) device float* sums, uint k_dim, uint n_dim, uint num_experts,
    uint tg_x, uint slot, bool shared_x, ushort sg, ushort lane, threadgroup float* part
) {
    const int e_i = picks[slot];
    if (e_i < 0 || uint(e_i) >= num_experts) {
        if (sg == 0u) sums[ulong(slot) * n_dim + 32u * tg_x + uint(lane)] = 0.0f;
        return;
    }
    const device Qwen4Fitq2NaxExpert* d = desc + uint(e_i);
    const uint w0 = 32u * tg_x, k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK, kt1 = (k_tiles * (uint(sg) + 1u)) / SK, steps = kt1 - kt0;
    const device uint* r0 = d->payload + ulong(tg_x) * d->tile_n_stride + ulong(kt0) * ulong(2u * d->words);
    const device half* x0 = X + (shared_x ? 0ul : ulong(slot) * k_dim) + 16u * kt0;
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FIXED_CODE == 1u) {
        q4_fq2_gemv_m1_low4(d->code, r0, x0, steps, lane, acc0, acc1);
    } else if constexpr (FIXED_CODE != 0u) {
        q4_fq2_gemv_m1_kloop<FIXED_CODE>(r0, x0, steps, lane, acc0, acc1);
    } else {
        q4_fq2_gemv_m1_dispatch(d->code, d->words, r0, x0, steps, lane, acc0, acc1);
    }
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    if ((lane & 1u) == 0u) {
        const uint b = uint(sg) * 32u + (uint(lane) >> 1u);
        part[b] = acc0;
        part[b + 16u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = part[lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
        sums[ulong(slot) * n_dim + w0 + lane] = v;
    }
}

template <uint FIXED_CODE>
inline void q4_fq2_gu_swiglu_m1_impl(
    const device half* x_rot, const device Qwen4Fitq2NaxExpert* desc_g, const device Qwen4Fitq2NaxExpert* desc_u,
    const device Qwen4Fitq2NaxExpert* desc_d, const device int* picks,
    coherent(device) device float* sums_g, coherent(device) device float* sums_u,
    device half* act_rot, device atomic_uint* cnt, constant Qwen4Fitq2NaxArgs& a,
    uint3 tg, ushort sg, ushort lane, uint tid,
    threadgroup float* part, threadgroup float* tmp, threadgroup uint* flag
) {
    const uint slot = tg.y, block = tg.x >> 2u, blocks = a.moe_inter >> 7u;
    if (tg.z == 0u) q4_fq2_nax_m1_body<8u, FIXED_CODE>(x_rot, desc_g, picks, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.x, slot, true, sg, lane, part);
    else q4_fq2_nax_m1_body<8u, FIXED_CODE>(x_rot, desc_u, picks, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.x, slot, true, sg, lane, part);
    if (!q4_fq2_last_tg(cnt + slot * blocks + block, 8u, tid, flag)) return;
    const int e_i = picks[slot];
    if (e_i < 0 || uint(e_i) >= a.num_experts) return;
    const uint e = uint(e_i), base = block * 128u;
    if (sg == 0u) {
        const device Qwen4Fitq2NaxExpert* dg = desc_g + e;
        const coherent(device) device float* pg = sums_g + ulong(slot) * a.moe_inter;
        float vg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) { const uint n = base + uint(lane) + 32u * j; vg[j] = (pg[n] * dg->unit) * dg->s_row[n]; }
        q4_fq2_hadamard128(vg, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            const float gv = float(bfloat((vg[j] * 0.08838834764831845f) * q4_fq2_sign(dg->sign_out, n)));
            const float ex = precise::exp(-abs(gv));
            tmp[c] = float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex)));
        }
    } else if (sg == 1u) {
        const device Qwen4Fitq2NaxExpert* du = desc_u + e;
        const coherent(device) device float* pu = sums_u + ulong(slot) * a.moe_inter;
        float vu[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) { const uint n = base + uint(lane) + 32u * j; vu[j] = (pu[n] * du->unit) * du->s_row[n]; }
        q4_fq2_hadamard128(vu, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            tmp[128u + c] = float(bfloat((vu[j] * 0.08838834764831845f) * q4_fq2_sign(du->sign_out, n)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const device Qwen4Fitq2NaxExpert* dd = desc_d + e;
        float dv[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            dv[j] = float(bfloat(tmp[c] * tmp[128u + c])) * q4_fq2_sign(dd->sign_in, n);
        }
        q4_fq2_hadamard128(dv, lane);
        device half* dst = act_rot + ulong(slot) * a.moe_inter;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) dst[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(dv[j] * 0.08838834764831845f);
    }
}

template <uint FIXED_CODE>
inline void q4_fq2_down_comb_m1_impl(
    const device half* act_rot, const device Qwen4Fitq2NaxExpert* desc_d, const device int* picks,
    const device bfloat* weights, const device bfloat* shared_out, const device bfloat* shared_gate,
    coherent(device) device float* sums_d, device bfloat* out, device atomic_uint* cnt,
    constant Qwen4Fitq2NaxArgs& a, uint2 tg, ushort sg, ushort lane, uint tid,
    threadgroup float* part, threadgroup float* slot_vals, threadgroup uint* flag
) {
    q4_fq2_nax_m1_body<4u, FIXED_CODE>(act_rot, desc_d, picks, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.x, tg.y, false, sg, lane, part);
    const uint block = tg.x >> 2u;
    if (!q4_fq2_last_tg(cnt + block, 4u * a.top_k, tid, flag)) return;
    const uint base = block * 128u, chunks = (a.top_k + 7u) >> 3u;
    float acc_hi = 0.0f;
    for (uint ch = 0u; ch < chunks; ++ch) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint sc = sub * 4u + uint(sg), s = ch * 8u + sc;
            if (s < a.top_k) {
                const int e_i = picks[s];
                if (e_i >= 0 && uint(e_i) < a.num_experts) {
                    const device Qwen4Fitq2NaxExpert* dd = desc_d + uint(e_i);
                    const coherent(device) device float* sr = sums_d + ulong(s) * a.hidden;
                    float v[4];
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { const uint col = base + uint(lane) + 32u * j; v[j] = (sr[col] * dd->unit) * dd->s_row[col]; }
                    q4_fq2_hadamard128(v, lane);
                    const float w = float(weights[s]);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint c = uint(lane) + 32u * j, col = base + c;
                        const float val = (v[j] * 0.08838834764831845f) * q4_fq2_sign(dd->sign_out, col);
                        slot_vals[sc * 128u + c] = float(bfloat(float(bfloat(val)) * w));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) slot_vals[sc * 128u + uint(lane) + 32u * j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint take = min(8u, a.top_k - ch * 8u);
        float acc = (ch == 0u) ? 0.0f : acc_hi;
        for (uint i = 0u; i < take; ++i) acc += slot_vals[i * 128u + tid];
        acc_hi = acc;
        if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if ((a.flags & 1u) != 0u) {
        const bfloat g = bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[0]))));
        const bfloat gated = bfloat(float(shared_out[base + tid]) * float(g));
        out[base + tid] = bfloat(float(bfloat(acc_hi)) + float(gated));
    } else {
        out[base + tid] = bfloat(acc_hi);
    }
}

#define Q4_FQ2_R1_GU_KERNEL(NAME, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot [[buffer(0)]], const device Qwen4Fitq2NaxExpert* desc_g [[buffer(1)]], \
    const device Qwen4Fitq2NaxExpert* desc_u [[buffer(2)]], const device Qwen4Fitq2NaxExpert* desc_d [[buffer(3)]], \
    const device int* picks [[buffer(4)]], coherent(device) device float* sums_g [[buffer(5)]], \
    coherent(device) device float* sums_u [[buffer(6)]], device half* act_rot [[buffer(7)]], \
    device atomic_uint* cnt [[buffer(8)]], constant Qwen4Fitq2NaxArgs& a [[buffer(9)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { float part[256u]; float tmp[256u]; } sm; \
    threadgroup uint flag; \
    q4_fq2_gu_swiglu_m1_impl<FIXED_CODE>(x_rot, desc_g, desc_u, desc_d, picks, sums_g, sums_u, act_rot, cnt, a, tg, sg, lane, tid, sm.part, sm.tmp, &flag); \
}

#define Q4_FQ2_R1_DN_KERNEL(NAME, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Fitq2NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device bfloat* weights [[buffer(3)]], \
    const device bfloat* shared_out [[buffer(4)]], const device bfloat* shared_gate [[buffer(5)]], \
    coherent(device) device float* sums_d [[buffer(6)]], device bfloat* out [[buffer(7)]], \
    device atomic_uint* cnt [[buffer(8)]], constant Qwen4Fitq2NaxArgs& a [[buffer(9)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { float part[128u]; float slot_vals[8u * 128u]; } sm; \
    threadgroup uint flag; \
    q4_fq2_down_comb_m1_impl<FIXED_CODE>(act_rot, desc_d, picks, weights, shared_out, shared_gate, sums_d, out, cnt, a, tg, sg, lane, tid, sm.part, sm.slot_vals, &flag); \
}

Q4_FQ2_R1_GU_KERNEL(qwen4_moe_fitq2_nax_gu_swiglu_m1, 0u)
Q4_FQ2_R1_GU_KERNEL(qwen4_moe_fitq2_nax_gu_swiglu_m1_low4, 1u)
Q4_FQ2_R1_GU_KERNEL(qwen4_moe_fitq2_nax_gu_swiglu_m1_fq4, 10u)
Q4_FQ2_R1_DN_KERNEL(qwen4_moe_fitq2_nax_down_comb_m1, 0u)
Q4_FQ2_R1_DN_KERNEL(qwen4_moe_fitq2_nax_down_comb_m1_low4, 1u)
Q4_FQ2_R1_DN_KERNEL(qwen4_moe_fitq2_nax_down_comb_m1_fq4, 10u)
#undef Q4_FQ2_R1_GU_KERNEL
#undef Q4_FQ2_R1_DN_KERNEL
#endif
