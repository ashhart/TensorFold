// Recall complete index groups in logical token order, including the causal part of the current group.
#include <metal_stdlib>
using namespace metal;

struct Hy4RecallShape { uint rows, score_groups, group_budget; };
struct Hy4RecallRow { uint group_base, token; };

// One group's score for one row, over a whole simdgroup: 16 heads' relu dots by their weights.
inline float hy4_group_score(const device bfloat *query, const device bfloat *key, const device bfloat *weights, float head_scale, uint lane) {
    float cached[4];
    for (uint d = 0; d < 4; ++d) cached[d] = float(key[lane + d * 32]);
    float score = 0.0f;
    for (uint head = 0; head < 16; ++head) {
        const device bfloat *q = query + head * 128;
        float dot = 0.0f;
        for (uint d = 0; d < 4; ++d) dot = fma(float(q[lane + d * 32]), cached[d], dot);
        for (ushort d = 16; d > 0; d >>= 1) dot += simd_shuffle_xor(dot, d);
        const float w = float(weights[head]) * head_scale;
        score = fma(w, max(dot, 0.0f), score);
    }
    return score;
}

kernel void tf_hy4_group_scores(
    const device bfloat *query [[buffer(0)]],
    const device bfloat *keys [[buffer(1)]],
    const device bfloat *head_weights [[buffer(2)]],
    const device Hy4RecallRow *rows [[buffer(3)]],
    device float *scores [[buffer(4)]],
    constant Hy4RecallShape &a [[buffer(5)]],
    constant float &head_scale [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg.y, group = tg.x * 4 + simd;
    const Hy4RecallRow row = rows[r];
    const uint closed = row.token / 4;
    if (closed < a.group_budget || closed > a.score_groups || group >= closed) return;
    const device bfloat *key = keys + (ulong(row.group_base) + group) * 128;
    const float score = hy4_group_score(query + ulong(r) * 2048, key, head_weights + ulong(r) * 16, head_scale, lane);
    if (lane == 0) scores[ulong(r) * a.score_groups + group] = score;
}

inline uint hy4_order(float x) {
    const uint bits = as_type<uint>(x + 0.0f);
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

kernel void tf_hy4_recall_groups(
    const device float *scores [[buffer(0)]],
    const device Hy4RecallRow *rows [[buffer(1)]],
    device int *tokens [[buffer(2)]],
    device int *counts [[buffer(3)]],
    constant Hy4RecallShape &a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint picked[511], digit, next_need, included[8], equal[8], run_gt, run_eq;
    const uint position = rows[r].token, closed = position / 4, keep = min(closed, a.group_budget - 1);
    if (closed > a.score_groups) {
        if (t == 0) counts[r] = 0;
        return;
    }
    if (closed > keep) {
        const device float *row_scores = scores + ulong(r) * a.score_groups;
        uint prefix = 0, mask = 0, need = keep;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = t; i < closed; i += 256) {
                const uint k = hy4_order(row_scores[i]);
                if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                uint above = 0, b = 255;
                for (;;) {
                    const uint n = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (above + n >= need || b == 0) break;
                    above += n;
                    --b;
                }
                digit = b;
                next_need = need - above;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= digit << shift;
            mask |= 255u << shift;
            need = next_need;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0) run_gt = run_eq = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0; base < closed; base += 256) {
            const uint i = base + t, k = i < closed ? hy4_order(row_scores[i]) : 0u;
            const uint gt = i < closed && k > prefix ? 1u : 0u;
            const uint eq = i < closed && k == prefix ? 1u : 0u;
            const uint ix_gt = simd_prefix_exclusive_sum(gt), ix_eq = simd_prefix_exclusive_sum(eq);
            if (lane == 31) { included[simd] = ix_gt + gt; equal[simd] = ix_eq + eq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint prior_gt = run_gt + ix_gt, prior_eq = run_eq + ix_eq;
            for (uint j = 0; j < simd; ++j) { prior_gt += included[j]; prior_eq += equal[j]; }
            if (gt != 0 || (eq != 0 && prior_eq < need)) picked[prior_gt + min(prior_eq, need)] = i;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                for (uint j = 0; j < 8; ++j) { run_gt += included[j]; run_eq += equal[j]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint i = t; i < keep; i += 256) picked[i] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device int *out = tokens + ulong(r) * a.group_budget * 4;
    const uint count = keep * 4 + position % 4 + 1;
    for (uint i = t; i < count; i += 256) {
        const uint group = i / 4 < keep ? picked[i / 4] : closed;
        out[i] = int(group * 4 + i % 4);
    }
    if (t == 0) counts[r] = int(count);
}

// The order key of the `need`th largest of row's entries: all n of them, or the 32 under each of n live blocks.
template <bool Blocks>
inline uint2 hy4_nth(const device float *row, const threadgroup ushort *live, uint n, uint closed, uint need, uint t, uint lane, uint simd,
                     threadgroup atomic_uint *hist, threadgroup uint2 &shared) {
    uint prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = Blocks ? simd : t; j < n; j += Blocks ? 8 : 256) {
            const uint i = Blocks ? uint(live[j]) * 32 + lane : j;
            if (i >= closed) continue;
            const uint k = hy4_order(row[i]);
            if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint above = 0, b = 255;
            for (;;) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above + c >= need || b == 0) break;
                above += c;
                --b;
            }
            shared = uint2(b, need - above);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= shared.x << shift;
        mask |= 255u << shift;
        need = shared.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return uint2(prefix, need);
}

inline float hy4_from_order(uint k) { return as_type<float>((k & 0x80000000u) ? k ^ 0x80000000u : ~k); }

// Where simdgroup `simd`'s entries start when each counted `mine` of them.
inline uint hy4_place(uint mine, uint lane, uint simd, threadgroup uint *counts, thread uint &total) {
    if (lane == 0) counts[simd] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0;
    total = 0;
    for (uint j = 0; j < 8; ++j) { before += j < simd ? counts[j] : 0u; total += counts[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before;
}

// tf_hy4_recall_groups' lists from the tensor units' scores: clear losers go, the rest score exactly.
kernel void tf_hy4_recall_screened(
    const device bfloat *query [[buffer(0)]],
    const device bfloat *keys [[buffer(1)]],
    const device bfloat *head_weights [[buffer(2)]],
    const device Hy4RecallRow *rows [[buffer(3)]],
    device float *scores [[buffer(4)]],
    constant Hy4RecallShape &a [[buffer(5)]],
    constant float &head_scale [[buffer(6)]],
    constant float &key_bound [[buffer(7)]],
    const device float *tops [[buffer(8)]],
    device int *tokens [[buffer(9)]],
    device int *counts [[buffer(10)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint2 shared;
    threadgroup uint part[8], part_eq[8], picked[511];
    threadgroup float sizes[8];
    threadgroup ushort live[8196]; // 1M positions' blocks of 32 groups, and a verify window's
    const uint position = rows[r].token, closed = position / 4, keep = a.group_budget - 1, blocks = (closed + 31) / 32;
    if (closed < a.group_budget || closed > a.score_groups || blocks > 8196) {
        if (t == 0) counts[r] = 0;
        return;
    }
    device float *row = scores + ulong(r) * a.score_groups;
    const device float *top = tops + ulong(r) * ((a.score_groups + 31) / 32);
    const device bfloat *q = query + ulong(r) * 2048, *w = head_weights + ulong(r) * 16;
    // |q . k| <= |q||k|: 256 roundings of 2^-24 cover a score's sums; the last winner and a rival may each be off
    float size = 0.0f;
    for (uint head = simd * 2; head < simd * 2 + 2; ++head) {
        float4 v;
        for (uint d = 0; d < 4; ++d) v[d] = float(q[head * 128 + lane + d * 32]);
        size += abs(float(w[head])) * sqrt(simd_sum(dot(v, v)));
    }
    if (lane == 0) sizes[simd] = size;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    size = 0.0f;
    for (uint i = 0; i < 8; ++i) size += sizes[i];
    const float margin = size * abs(head_scale) * key_bound * (512.0f / 16777216.0f);
    // 511 blocks reach their 511th best top, so the 511th group is no lower: a block under it holds no winner
    float least = -INFINITY;
    if (blocks > keep) least = hy4_from_order(hy4_nth<false>(top, live, blocks, blocks, keep, t, lane, simd, hist, shared).x) - margin;
    const uint span = (blocks + 255) / 256 * 32, first = simd * span, end = min(first + span, blocks);
    uint mine = 0, n = 0;
    for (uint i = first + lane; i < end; i += 32) mine += top[i] < least ? 0u : 1u;
    uint at = hy4_place(simd_sum(mine), lane, simd, part, n);
    for (uint base = first; base < end; base += 32) {
        const uint i = base + lane, in = i < end && !(top[i] < least) ? 1u : 0u;
        const uint slot = at + simd_prefix_exclusive_sum(in);
        if (in != 0) live[slot] = ushort(i);
        at += simd_sum(in);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    least = hy4_from_order(hy4_nth<true>(row, live, n, closed, keep, t, lane, simd, hist, shared).x) - margin;
    for (uint j = simd; j < n; j += 8) {
        const uint base = uint(live[j]) * 32, i = base + lane;
        const bool out = i < closed && row[i] < least;
        if (out) row[i] = -INFINITY;
        for (uint left = simd_or(i < closed && !out ? 1u << lane : 0u); left != 0; left &= left - 1) {
            const uint g = ctz(left);
            const float exact = hy4_group_score(q, keys + (ulong(rows[r].group_base) + base + g) * 128, w, head_scale, lane);
            if (lane == g) row[i] = exact;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const uint2 cut = hy4_nth<true>(row, live, n, closed, keep, t, lane, simd, hist, shared);
    // in group order: every score above the cut, and the first of those at it
    const uint run = (n + 7) / 8, lo = min(simd * run, n), hi = min(lo + run, n);
    uint gts = 0, eqs = 0;
    for (uint j = lo; j < hi; ++j) {
        const uint i = uint(live[j]) * 32 + lane, k = i < closed ? hy4_order(row[i]) : 0u;
        gts += i < closed && k > cut.x ? 1u : 0u;
        eqs += i < closed && k == cut.x ? 1u : 0u;
    }
    uint ignored = 0;
    uint gt_at = hy4_place(simd_sum(gts), lane, simd, part, ignored), eq_at = hy4_place(simd_sum(eqs), lane, simd, part_eq, ignored);
    for (uint j = lo; j < hi; ++j) {
        const uint i = uint(live[j]) * 32 + lane, k = i < closed ? hy4_order(row[i]) : 0u;
        const uint gt = i < closed && k > cut.x ? 1u : 0u, eq = i < closed && k == cut.x ? 1u : 0u;
        const uint prior_gt = gt_at + simd_prefix_exclusive_sum(gt), prior_eq = eq_at + simd_prefix_exclusive_sum(eq);
        if (gt != 0 || (eq != 0 && prior_eq < cut.y)) picked[prior_gt + min(prior_eq, cut.y)] = i;
        gt_at += simd_sum(gt);
        eq_at += simd_sum(eq);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device int *out = tokens + ulong(r) * a.group_budget * 4;
    const uint count = keep * 4 + position % 4 + 1;
    for (uint i = t; i < count; i += 256) out[i] = int((i / 4 < keep ? picked[i / 4] : closed) * 4 + i % 4);
    if (t == 0) counts[r] = int(count);
}
