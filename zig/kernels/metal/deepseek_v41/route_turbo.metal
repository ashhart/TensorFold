// DeepSeek V4.1 0-ULP 256-thread parallel-softplus router gate+plan kernel (appended to route.metal).
#if TF_DSV41_E <= 512

struct Dsv41PlanTgTurbo {
    uint ids[64 * TF_DSV41_TOPK];
    atomic_uint count[TF_DSV41_E], cursor[TF_DSV41_E];
    uint start[TF_DSV41_E], part_n[8], part_s[8];
};

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_route_gate_plan_turbo(
    device float* LOGITS [[buffer(0)]], const device float* BIAS [[buffer(1)]],
    const device float* BIAS_VL [[buffer(2)]], const device uchar* IMAGE [[buffer(3)]],
    constant Dsv41PlanArgs& a [[buffer(4)]], device int* PICK [[buffer(5)]], device float* WTS [[buffer(6)]],
    device uint* slots [[buffer(7)]], device uint* nslots [[buffer(8)]], device uint* pairs [[buffer(9)]],
    device uint* where [[buffer(10)]], const device bfloat* X [[buffer(11)]], const device bfloat* GW [[buffer(12)]],
    constant Dsv41GateArgs& ga [[buffer(13)]], device atomic_uint* SYNC [[buffer(14)]],
    uint g [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Dsv41PlanTgTurbo m;
    threadgroup uint last[1];
    const uint col_groups = (TF_DSV41_E + 7u) / 8u;
    const uint col = (g % col_groups) * 8u + sg, k = ga.k;
    const int rlo = int((g / col_groups) * ga.rows_group), rhi = min(a.rows, rlo + int(ga.rows_group));
    if (col < uint(TF_DSV41_E) && k > 0u) {
        const device bfloat* w = GW + ulong(col) * k;
        for (int r0 = rlo; r0 < rhi; r0 += 8) {
            const int rn = min(8, rhi - r0);
            if (rn == 1) {
                const device bfloat* x = X + ulong(r0) * k;
                float acc = 0.0f;
                uint i = lane;
                for (; i + 32u * 7u < k; i += 32u * 8u) {
                    if (TF_GCTL == 2 && i + 32u * 8u >= k) break;
                    float wv[8], xv[8];
                    #pragma unroll
                    for (uint u = 0; u < 8u; ++u) wv[u] = float(w[i + 32u * u]);
                    #pragma unroll
                    for (uint u = 0; u < 8u; ++u) xv[u] = tf_dsv41_gx(x[i + 32u * u]);
                    #pragma unroll
                    for (uint u = 0; u < 8u; ++u) acc = tf_dsv41_gstep(acc, xv[u], wv[u]);
                }
                for (; i < k; i += 32u) {
                    if (TF_GCTL == 2 && i - lane + 32u >= k) break;
                    acc = tf_dsv41_gstep(acc, tf_dsv41_gx(x[i]), float(w[i]));
                }
                for (ushort q = 1; q < 32; q *= 2) acc += simd_shuffle_xor(acc, q);
                if (lane == 0u) {
                    const float sv = metal::precise::sqrt(tf_dsv41_softplus(acc));
                    atomic_store_explicit((device atomic_uint*)(LOGITS + size_t(r0) * TF_DSV41_E + col),
                                          as_type<uint>(sv), memory_order_relaxed);
                }
                continue;
            }
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            uint i = lane;
            for (; i + 32u * 7u < k; i += 32u * 8u) {
                if (TF_GCTL == 2 && i + 32u * 8u >= k) break;
                float wv[8];
                #pragma unroll
                for (uint u = 0; u < 8u; ++u) wv[u] = float(w[i + 32u * u]);
                for (int r = 0; r < 8; ++r) {
                    if (r >= rn) break;
                    const device bfloat* x = X + ulong(r0 + r) * k;
                    float xv[8];
                    #pragma unroll
                    for (uint u = 0; u < 8u; ++u) xv[u] = tf_dsv41_gx(x[i + 32u * u]);
                    #pragma unroll
                    for (uint u = 0; u < 8u; ++u) acc[r] = tf_dsv41_gstep(acc[r], xv[u], wv[u]);
                }
            }
            for (; i < k; i += 32u) {
                if (TF_GCTL == 2 && i - lane + 32u >= k) break;
                const float wv = float(w[i]);
                for (int r = 0; r < rn; ++r) acc[r] = tf_dsv41_gstep(acc[r], tf_dsv41_gx(X[ulong(r0 + r) * k + i]), wv);
            }
            for (int r = 0; r < rn; ++r) {
                float v = acc[r];
                for (ushort q = 1; q < 32; q *= 2) v += simd_shuffle_xor(v, q);
                if (lane == 0u) {
                    const float sv = metal::precise::sqrt(tf_dsv41_softplus(v));
                    atomic_store_explicit((device atomic_uint*)(LOGITS + size_t(r0 + r) * TF_DSV41_E + col),
                                          as_type<uint>(sv), memory_order_relaxed);
                }
            }
        }
        if (TF_GCTL == 4 && col == 0u && lane == 0u) LOGITS[size_t(a.rows) * TF_DSV41_E] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint done = atomic_fetch_add_explicit(SYNC, 1u, memory_order_relaxed);
        last[0] = done == ng - 1u ? 1u : 0u;
        if (last[0] != 0u) atomic_store_explicit(SYNC, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last[0] == 0u || a.topk > TF_DSV41_TOPK) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const int topk = a.topk;
    const int nrows = min(a.rows, 64);
    for (int r = int(sg); r < nrows; r += 8) {
        const device float* bias = IMAGE[r] != 0 ? BIAS_VL : BIAS;
        float s[TF_DSV41_PER], key[TF_DSV41_PER];
        int eid[TF_DSV41_PER];
        for (int j = 0; j < TF_DSV41_PER; ++j) {
            const int e = j * 32 + int(lane);
            if (e < TF_DSV41_E) {
                const float raw = as_type<float>(atomic_load_explicit((const device atomic_uint*)(LOGITS + size_t(r) * TF_DSV41_E + e), memory_order_relaxed));
#if defined(TF_ROUTE_GIVEN_LOGITS)
                const float sv = (k > 0u) ? raw : metal::precise::sqrt(tf_dsv41_softplus(raw));
#else
                const float sv = raw;
#endif
                s[j] = sv;
                const float ch = sv + bias[e];
                const bool nanw = TF_CTL == 2 && ch != ch;
                if (ch == ch || nanw) {
                    key[j] = nanw ? INFINITY : ch;
                    eid[j] = e;
                } else {
                    key[j] = -INFINITY;
                    eid[j] = -1;
                }
            } else {
                s[j] = 0.0f;
                key[j] = -INFINITY;
                eid[j] = -1;
            }
        }
        float w[TF_DSV41_TOPK];
        for (int k0 = 0; k0 < topk; ++k0) {
            float bk = -INFINITY;
            int bi = TF_DSV41_E;
            for (int j = 0; j < TF_DSV41_PER; ++j) {
                if (eid[j] >= 0 && (bi >= TF_DSV41_E || tf_dsv41_before(key[j], eid[j], bk, bi))) {
                    bk = key[j];
                    bi = eid[j];
                }
            }
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ok = simd_shuffle_xor(bk, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (oi < TF_DSV41_E && (bi >= TF_DSV41_E || tf_dsv41_before(ok, oi, bk, bi))) {
                    bk = ok;
                    bi = oi;
                }
            }
            float mine = 0.0f;
            if (bi < TF_DSV41_E) {
                for (int j = 0; j < TF_DSV41_PER; ++j) {
                    if (eid[j] == bi) {
                        mine = s[j];
                        eid[j] = -1;
                        key[j] = -INFINITY;
                    }
                }
            }
            w[k0] = (bi < TF_DSV41_E) ? simd_shuffle(mine, ushort(bi & 31)) : 0.0f;
            if (lane == 0u) {
                const int pid = (bi < TF_DSV41_E) ? bi : -1;
                PICK[size_t(r) * a.topk + k0] = pid;
                m.ids[r * topk + k0] = uint(pid);
            }
        }
        if (lane == 0u) {
            float total = w[0];
            for (int k0 = 1; k0 < topk; ++k0) total = total + w[k0];
            for (int k0 = 0; k0 < topk; ++k0) WTS[size_t(r) * a.topk + k0] = (w[k0] / (total + a.eps)) * a.scale;
            if (TF_CTL == 3) WTS[size_t(r) * a.topk] += bias[0];
            if (TF_CTL == 4 && r == a.rows - 1) WTS[size_t(r) * a.topk + a.topk] = 1.0f;
        }
    }
    const uint np = uint(nrows * topk), nt = 256u;
    for (uint x = t; x < uint(TF_DSV41_E); x += nt) {
        atomic_store_explicit(&m.count[x], 0u, memory_order_relaxed);
        atomic_store_explicit(&m.cursor[x], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < np; p += nt) {
        const uint x = m.ids[p];
        if (x < uint(TF_DSV41_E)) atomic_fetch_add_explicit(&m.count[x], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint run_n = 0u, run_s = 0u;
    for (uint b0 = 0u; b0 < uint(TF_DSV41_E); b0 += nt) {
        const uint x = b0 + t;
        const uint n = x < uint(TF_DSV41_E) ? atomic_load_explicit(&m.count[x], memory_order_relaxed) : 0u;
        const uint before_n = simd_prefix_exclusive_sum(n);
        const uint before_s = simd_prefix_exclusive_sum(n > 0u ? 1u : 0u);
        if (lane == 31u) {
            m.part_n[sg] = before_n + n;
            m.part_s[sg] = before_s + (n > 0u ? 1u : 0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base_n = run_n, base_s = run_s;
        for (uint q = 0u; q < sg; ++q) {
            base_n += m.part_n[q];
            base_s += m.part_s[q];
        }
        if (x < uint(TF_DSV41_E)) {
            m.start[x] = base_n + before_n;
            if (n > 0u) {
                slots[3u * (base_s + before_s)] = x;
                slots[3u * (base_s + before_s) + 1u] = base_n + before_n;
                slots[3u * (base_s + before_s) + 2u] = n;
            }
        }
        for (uint q = 0u; q < 8u; ++q) {
            run_n += m.part_n[q];
            run_s += m.part_s[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) nslots[0] = run_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < np; p += nt) {
        const uint x = m.ids[p];
        uint pos = TF_DSV41_NOWHERE;
        if (x < uint(TF_DSV41_E)) {
            pos = m.start[x] + atomic_fetch_add_explicit(&m.cursor[x], 1u, memory_order_relaxed);
            pairs[pos] = p;
        }
        where[p] = pos;
    }
}
#endif
