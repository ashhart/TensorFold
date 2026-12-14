
// q4_route's picks and weights from one threadgroup: each expert counts the experts q4_route's order puts before it.
[[max_total_threads_per_threadgroup(1024)]]
[[kernel]] void q4_route_group(device const bfloat *logits [[buffer(0)]], device int *picks [[buffer(1)]],
                               device bfloat *weights [[buffer(2)]], constant Route &g [[buffer(3)]], Q4_REPEAT_ARG
                               uint tid [[thread_index_in_threadgroup]], uint3 at [[threadgroup_position_in_grid]],
                               uint3 groups [[threadgroups_per_grid]], uint3 size [[threads_per_threadgroup]]) {
    threadgroup float vals[256];
    threadgroup uint part[1024];
    threadgroup float chosen[q4_top];
    const uint row = at.x, id = tid >> 2, piece = tid & 3u, span = (g.width + 3u) / 4u;
    const ulong slots = ulong(g.rows) * q4_top;
    // Only one 1024-thread group a row writes; Q4_MOE_FAULT plants q4_route's contract controls.
    if (row >= g.rows || g.top != q4_top || g.width < g.top || g.width > 256u || ulong(g.width) * g.rows != g.logits ||
        slots != g.picks || slots != g.weights || groups.x != g.rows || groups.y != 1u || groups.z != 1u || size.x != 1024u ||
        size.y != 1u || size.z != 1u) return;
    const bool live = id < g.width;
    if (live && piece == 0u) vals[id] = float(logits[ulong(row) * g.width + id]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = live ? vals[id] : 0.0f;
    if (live) {
        const bool vn = isnan(v);
        uint before = 0u;
        const uint end = min(g.width, (piece + 1u) * span);
        for (uint j = piece * span; j < end; ++j) {
            const float u = vals[j];
            const bool un = isnan(u);
            const bool theirs = u > v || (un && !vn);
            const bool mine = v > u || (vn && !un);
            before += uint(j != id && (theirs || (!mine && j < id)));
        }
        part[tid] = before;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live && piece == 0u) {
        const uint place = part[tid] + part[tid + 1u] + part[tid + 2u] + part[tid + 3u];
        if (place < uint(q4_top)) {
            if (Q4_MOE_FAULT != 3 || place != uint(q4_top - 1)) picks[ulong(row) * q4_top + place] = int(id);
#if Q4_MOE_FAULT == 2
            picks[ulong(row) * q4_top + place] += repeat;
#endif
            chosen[place] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float values[q4_top];
        for (uint j = 0; j < q4_top; ++j) values[j] = chosen[j];
        float hi = values[0], sum = 0;
        for (uint j = 0; j < q4_top; ++j) {
            values[j] = precise::exp(values[j] - hi);
            sum += values[j];
            if (Q4_MOE_FAULT == 4) sum = float(bfloat(sum));
        }
        for (uint j = 0; j < q4_top; ++j) {
            if (Q4_MOE_FAULT == 3 && j == uint(q4_top - 1)) continue;
            weights[ulong(row) * q4_top + j] = bfloat(Q4_MOE_FAULT == 1 && !isfinite(sum) ? 0.0f : values[j] / sum);
        }
    }
}

// TF_QWEN4_EXPERT_BLOCKS_CHECK: keep a result's 16-bit words, then count the words another pass made differently.
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void q4_check_keep(device const ushort *from [[buffer(0)]], device ushort *to [[buffer(1)]],
                              constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) to[i] = from[i];
}
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void q4_check_count(device const ushort *a [[buffer(0)]], device const ushort *b [[buffer(1)]],
                               device atomic_uint *counts [[buffer(2)]], constant uint2 &p [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;
    if (i == 0u) atomic_fetch_add_explicit(counts + 2u * p.y + 1u, p.x, memory_order_relaxed);
    if (a[i] != b[i]) atomic_fetch_add_explicit(counts + 2u * p.y, 1u, memory_order_relaxed);
}
