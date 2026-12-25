// Ling-3.3-flash BailingCSAIndexer (4-token weighted block pooling, LayerNorm, interleaved RoPE, ReLU-weight...
#include <metal_stdlib>
using namespace metal;

struct LingCsaRow {
    uint slot;
    uint pos;
};

struct LingCsaSeg {
    uint first;
    uint rows;
    uint slot;
    uint pad;
};

struct LingCsaArgs {
    device bfloat* mla_cache;    // [slots, slot_keys, 576]
    device bfloat* idx_k_cache;  // [slots, max_blocks, 128]
    device bfloat* idx_raw_k;    // [slots, 32, 128] (8-block ring, safe under draft rollback)
    device bfloat* idx_raw_g;    // [slots, 32, 128]
    device float* idx_raw_cs;    // [slots, 8, 64] (block-start cos/sin ring)
    uint slot_keys;
    uint max_blocks;
    uint rows;
    uint ratio;                  // 4
    uint budget;                 // 512 (index_topk / ratio)
    uint idx_heads;              // 32
    uint idx_dim;                // 128
    uint heads;                  // 64 MLA heads
    uint q_stride;               // 64 * 192
    uint max_scored_blocks;      // stride of scores buffer per row
    uint k_norm_layernorm;       // 1 = LayerNorm, 0 = RMSNorm
    uint weighted_pooling;       // 1 = wk_gate + wk_gate_ape softmax, 0 = mean
    float k_norm_eps;
    float mla_scale;
};

// Update per-slot raw 4-token buffer and finalize every completed 4-token block into idx_k_cache. Grid = (ns...
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_csa_update_keys(
    const device bfloat* wk_out [[buffer(0)]],       // [rows, 128]
    const device bfloat* wkg_out [[buffer(1)]],      // [rows, 128]
    const device float* wk_gate_ape [[buffer(2)]],   // [4, 128]
    const device float* k_norm_w [[buffer(3)]],      // [128]
    const device float* k_norm_b [[buffer(4)]],      // [128]
    const device LingCsaRow* mrows [[buffer(5)]],    // [rows]
    const device LingCsaSeg* segs [[buffer(6)]],     // [nseg]
    const device float* angles [[buffer(7)]],        // [rows, 64]
    constant LingCsaArgs& a [[buffer(8)]],
    uint seg_id [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_vals[128];
    threadgroup float tg_rot[64];
    threadgroup float tg_sum[4];

    const LingCsaSeg seg = segs[seg_id];
    const uint slot = seg.slot;
    const uint r = a.ratio; // 4
    device bfloat* rk_slot = a.idx_raw_k + ulong(slot) * 32u * 128u;
    device bfloat* rg_slot = a.idx_raw_g + ulong(slot) * 32u * 128u;
    device float* cs_slot_base = a.idx_raw_cs + ulong(slot) * 8u * 64u;
    device bfloat* kcache_slot = a.idx_k_cache + ulong(slot) * a.max_blocks * 128u;

    for (uint i = 0u; i < seg.rows; ++i) {
        const uint row = seg.first + i;
        const uint pos = mrows[row].pos;
        const uint lane_in_blk = pos % r;
        const uint blk = pos / r;
        const uint ring_blk = blk & 7u;
        const uint ring_base = ring_blk * r;
        device float* cs_slot = cs_slot_base + ring_blk * 64u;

        rk_slot[(ring_base + lane_in_blk) * 128u + d] = wk_out[ulong(row) * 128u + d];
        if (a.weighted_pooling != 0u) {
            rg_slot[(ring_base + lane_in_blk) * 128u + d] = wkg_out[ulong(row) * 128u + d];
        }
        if (lane_in_blk == 0u && d < 64u) {
            cs_slot[d] = angles[ulong(row) * 64u + d];
        }
        if (lane_in_blk == 0u) {
            threadgroup_barrier(mem_flags::mem_device);
        }

        if (lane_in_blk + 1u == r && blk < a.max_blocks) {
            float pooled = 0.0f;
            if (a.weighted_pooling != 0u) {
                float lg[4];
                float m = -INFINITY;
                for (uint j = 0u; j < 4u; ++j) {
                    lg[j] = float(rg_slot[(ring_base + j) * 128u + d]) + wk_gate_ape[j * 128u + d];
                    m = max(m, lg[j]);
                }
                float w0 = precise::exp(lg[0] - m);
                float w1 = precise::exp(lg[1] - m);
                float w2 = precise::exp(lg[2] - m);
                float w3 = precise::exp(lg[3] - m);
                float inv = 1.0f / (w0 + w1 + w2 + w3);
                pooled = float(rk_slot[(ring_base + 0u) * 128u + d]) * (w0 * inv)
                       + float(rk_slot[(ring_base + 1u) * 128u + d]) * (w1 * inv)
                       + float(rk_slot[(ring_base + 2u) * 128u + d]) * (w2 * inv)
                       + float(rk_slot[(ring_base + 3u) * 128u + d]) * (w3 * inv);
            } else {
                pooled = 0.25f * (float(rk_slot[(ring_base + 0u) * 128u + d]) + float(rk_slot[(ring_base + 1u) * 128u + d])
                                + float(rk_slot[(ring_base + 2u) * 128u + d]) + float(rk_slot[(ring_base + 3u) * 128u + d]));
            }
            // Match HF reference: k_norm(pooled.to(raw.dtype)).
            const float pv = float(bfloat(pooled));
            tg_vals[d] = pv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg = d >> 5u;
            const uint lane = d & 31u;
            float mean = 0.0f;
            if (a.k_norm_layernorm != 0u) {
                float ps = simd_sum(pv);
                if (lane == 0u) tg_sum[sg] = ps;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mean = (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) * (1.0f / 128.0f);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float diff = pv - mean;
            float vs = simd_sum(diff * diff);
            if (lane == 0u) tg_sum[sg] = vs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float var = (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) * (1.0f / 128.0f);
            const float rstd = rsqrt(var + a.k_norm_eps);
            const float normed = (a.k_norm_layernorm != 0u)
                ? (diff * rstd * k_norm_w[d] + k_norm_b[d])
                : (pv * rstd * k_norm_w[d]);
            const float nv = float(bfloat(normed));

            if (d < 64u) tg_rot[d] = nv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bfloat out_val = bfloat(nv);
            if (d < 64u) {
                const uint p = d >> 1u;
                const float x0 = tg_rot[2u * p];
                const float x1 = tg_rot[2u * p + 1u];
                const float c = cs_slot[2u * p];
                const float s = cs_slot[2u * p + 1u];
                out_val = ((d & 1u) == 0u) ? bfloat(fma(x0, c, -(x1 * s))) : bfloat(fma(x1, c, x0 * s));
            }
            kcache_slot[ulong(blk) * 128u + d] = out_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Apply leading-64-channel interleaved RoPE in place to indexer queries [rows, idx_heads, 128]. Grid = (idx_...
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_csa_rope_q(
    device bfloat* q_idx [[buffer(0)]],
    const device float* angles [[buffer(1)]],
    constant LingCsaArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x, row = tg.y;
    if (h >= a.idx_heads || row >= a.rows) return;
    device bfloat* z = q_idx + (ulong(row) * a.idx_heads + h) * 128u;
    const float x0 = float(z[2u * t]);
    const float x1 = float(z[2u * t + 1u]);
    const float c = angles[ulong(row) * 64u + 2u * t];
    const float s = angles[ulong(row) * 64u + 2u * t + 1u];
    z[2u * t] = bfloat(fma(x0, c, -(x1 * s)));
    z[2u * t + 1u] = bfloat(fma(x1, c, x0 * s));
}

// Score all complete blocks b in 0..n_complete-1 for each row that needs sparse selection. Grid = (ceil(max_...
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_csa_score(
    const device bfloat* q_idx [[buffer(0)]],        // [rows, idx_heads, 128]
    const device bfloat* w_idx [[buffer(1)]],        // [rows, idx_heads]
    const device LingCsaRow* mrows [[buffer(2)]],    // [rows]
    device float* scores [[buffer(3)]],              // [rows, max_scored_blocks]
    constant LingCsaArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y;
    const uint blk = tg.x * 4u + sg;
    if (row >= a.rows) return;
    const LingCsaRow mr = mrows[row];
    const uint n_complete = (mr.pos + 1u) / a.ratio;
    if (n_complete <= a.budget || blk >= n_complete) return;

    const device bfloat* kb = a.idx_k_cache + (ulong(mr.slot) * a.max_blocks + blk) * 128u + lane * 4u;
    const float4 kv = float4(float(kb[0]), float(kb[1]), float(kb[2]), float(kb[3]));
    const device bfloat* qr = q_idx + ulong(row) * a.idx_heads * 128u + lane * 4u;
    const device bfloat* wr = w_idx + ulong(row) * a.idx_heads;

    float total = 0.0f;
    for (uint h = 0u; h < a.idx_heads; ++h) {
        const device bfloat* qh = qr + ulong(h) * 128u;
        float p = float(qh[0]) * kv.x;
        p = fma(float(qh[1]), kv.y, p);
        p = fma(float(qh[2]), kv.z, p);
        p = fma(float(qh[3]), kv.w, p);
        const float dot = simd_sum(p);
        if (lane == 0u && dot > 0.0f) {
            total = fma(dot, float(wr[h]), total);
        }
    }
    if (lane == 0u) {
        scores[ulong(row) * a.max_scored_blocks + blk] = total;
    }
}

inline uint ling_csa_float_key(float v) {
    if (isnan(v)) return 0u;
    const uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Exact radix top-K (K = budget <= 512) block selector per row, sorted ascending for coalesced MLA reads. Gr...
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_csa_topk(
    const device float* scores [[buffer(0)]],        // [rows, max_scored_blocks]
    const device LingCsaRow* mrows [[buffer(1)]],    // [rows]
    device uint* top_blocks [[buffer(2)]],           // [rows, budget]
    device uint* top_counts [[buffer(3)]],           // [rows] (0 => full causal, else budget)
    constant LingCsaArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup uint prefix;
    threadgroup uint want_rem;
    threadgroup atomic_uint out_cnt;
    threadgroup uint sel[512];

    if (row >= a.rows) return;
    const uint n = (mrows[row].pos + 1u) / a.ratio;
    const uint k = a.budget;
    if (n <= k) {
        if (tid == 0u) top_counts[row] = 0u;
        return;
    }
    const device float* sc = scores + ulong(row) * a.max_scored_blocks;

    if (tid == 0u) {
        prefix = 0u;
        want_rem = k;
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-pass 8-bit MSB radix threshold finding (descending order of sortable u32 key).
    for (int pass = 3; pass >= 0; --pass) {
        const uint shift = uint(pass) * 8u;
        const uint mask = (pass == 3) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cur_pref = prefix;
        for (uint b = tid; b < n; b += 256u) {
            const uint key = ling_csa_float_key(sc[b]);
            if ((key & mask) == cur_pref) {
                const uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = want_rem;
            uint chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint cnt = atomic_load_explicit(&hist[bkt], memory_order_relaxed);
                if (rem <= cnt) {
                    chosen = uint(bkt);
                    break;
                }
                rem -= cnt;
            }
            prefix = cur_pref | (chosen << shift);
            want_rem = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = prefix;
    // Pass A: collect all strictly greater keys.
    for (uint b = tid; b < n; b += 256u) {
        if (ling_csa_float_key(sc[b]) > thresh) {
            const uint dst = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (dst < k) sel[dst] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B: deterministic tie-break on lowest block index b for keys == thresh.
    if (tid == 0u) {
        uint cur = atomic_load_explicit(&out_cnt, memory_order_relaxed);
        for (uint b = 0u; b < n && cur < k; ++b) {
            if (ling_csa_float_key(sc[b]) == thresh) {
                sel[cur++] = b;
            }
        }
        top_counts[row] = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort sel[0..511] ascending (pad unused tail if k < 512 with 0xFFFFFFFF).
    if (tid + 256u < 512u && tid + 256u >= k) sel[tid + 256u] = 0xFFFFFFFFu;
    if (tid >= k) sel[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= 512u; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const uint i = tid;
            const uint idx = (i / stride) * (stride * 2u) + (i % stride);
            const uint j = idx + stride;
            const bool asc = ((idx & size) == 0u);
            const uint a_v = sel[idx];
            const uint b_v = sel[j];
            if ((asc && a_v > b_v) || (!asc && a_v < b_v)) {
                sel[idx] = b_v;
                sel[j] = a_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device uint* out = top_blocks + ulong(row) * k;
    if (tid < k) out[tid] = sel[tid];
    if (tid + 256u < k) out[tid + 256u] = sel[tid + 256u];
}

// Sparse MLA attention over selected top_blocks (budget * 4 tokens) + trailing incomplete block (< 4 tokens)...
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_sparse_attend(
    const device bfloat* q [[buffer(0)]],            // [rows, q_stride]
    const device float* qlat [[buffer(1)]],          // [rows, heads, 512]
    const device LingCsaRow* mrows [[buffer(2)]],    // [rows]
    const device uint* top_blocks [[buffer(3)]],     // [rows, budget]
    const device uint* top_counts [[buffer(4)]],     // [rows]
    device float* olat [[buffer(5)]],                // [rows, heads, 512]
    constant LingCsaArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, KEY = 576u, NOPE = 128u, QD = 192u;
    threadgroup bfloat kbuf[4u * KEY]; // 4,608 B: 4 consecutive keys loaded cooperatively

    const uint row = tg.y;
    const uint hl = tg.x * 4u + sg;
    if (row >= a.rows) return;
    const bool live = hl < a.heads;
    const LingCsaRow mr = mrows[row];
    const uint total_vis = mr.pos + 1u;
    const uint sel_blks = top_counts[row];
    const bool sparse = (sel_blks > 0u);
    const uint n_complete = total_vis / a.ratio;
    const uint n_blks = sparse ? sel_blks : n_complete;
    const uint trail_start = n_complete * a.ratio;
    const uint trail_n = total_vis - trail_start;

    const device bfloat* keys = a.mla_cache + ulong(mr.slot) * ulong(a.slot_keys) * KEY;
    const device uint* row_blks = top_blocks + ulong(row) * a.budget;

    // Each lane holds 16 latent dims (lane*16..lane*16+15) and 2 rope dims (lane*2..lane*2+1).
    float qv[16], o[16];
    float qr0 = 0.0f, qr1 = 0.0f;
    if (live) {
        const device float* ql = qlat + (ulong(row) * a.heads + hl) * LAT + lane * 16u;
        const device bfloat* qr = q + ulong(row) * a.q_stride + hl * QD + NOPE + lane * 2u;
        for (uint j = 0u; j < 16u; ++j) { qv[j] = ql[j]; o[j] = 0.0f; }
        qr0 = float(qr[0]);
        qr1 = float(qr[1]);
    } else {
        for (uint j = 0u; j < 16u; ++j) { qv[j] = 0.0f; o[j] = 0.0f; }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const uint tid = sg * 32u + lane;

    // 1. Process all complete 4-token blocks (either selected top-K or all complete blocks).
    for (uint bi = 0u; bi < n_blks; ++bi) {
        const uint blk = sparse ? row_blks[bi] : bi;
        const ulong base_k = ulong(blk) * 4u * KEY;
        // 4 * 576 = 2304 bfloat = 576 uint2 (4 bf16 each); 128 threads -> 4.5 iterations.
        const device uint2* src = (const device uint2*)(keys + base_k);
        threadgroup uint2* dst = (threadgroup uint2*)kbuf;
        for (uint u = tid; u < 576u; u += 128u) dst[u] = src[u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live) {
            for (uint t = 0u; t < 4u; ++t) {
                const threadgroup bfloat* kt = kbuf + t * KEY;
                const threadgroup bfloat* kl = kt + lane * 16u;
                float dot = 0.0f;
                for (uint j = 0u; j < 16u; ++j) dot = fma(qv[j], float(kl[j]), dot);
                dot = fma(qr0, float(kt[LAT + lane * 2u]), dot);
                dot = fma(qr1, float(kt[LAT + lane * 2u + 1u]), dot);
                const float s = simd_sum(dot) * a.mla_scale;
                const float m_new = max(m_max, s);
                const float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - m_new);
                const float p = precise::exp(s - m_new);
                l_sum = fma(l_sum, alpha, p);
                for (uint j = 0u; j < 16u; ++j) o[j] = fma(o[j], alpha, p * float(kl[j]));
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Process the trailing incomplete block (0..3 tokens at [trail_start .. total_vis - 1]).
    if (trail_n > 0u) {
        const ulong base_k = ulong(trail_start) * KEY;
        const uint total_u2 = trail_n * (KEY / 4u);
        const device uint2* src = (const device uint2*)(keys + base_k);
        threadgroup uint2* dst = (threadgroup uint2*)kbuf;
        for (uint u = tid; u < total_u2; u += 128u) dst[u] = src[u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live) {
            for (uint t = 0u; t < trail_n; ++t) {
                const threadgroup bfloat* kt = kbuf + t * KEY;
                const threadgroup bfloat* kl = kt + lane * 16u;
                float dot = 0.0f;
                for (uint j = 0u; j < 16u; ++j) dot = fma(qv[j], float(kl[j]), dot);
                dot = fma(qr0, float(kt[LAT + lane * 2u]), dot);
                dot = fma(qr1, float(kt[LAT + lane * 2u + 1u]), dot);
                const float s = simd_sum(dot) * a.mla_scale;
                const float m_new = max(m_max, s);
                const float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - m_new);
                const float p = precise::exp(s - m_new);
                l_sum = fma(l_sum, alpha, p);
                for (uint j = 0u; j < 16u; ++j) o[j] = fma(o[j], alpha, p * float(kl[j]));
                m_max = m_new;
            }
        }
    }

    if (live) {
        const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device float* dst = olat + (ulong(row) * a.heads + hl) * LAT + lane * 16u;
        for (uint j = 0u; j < 16u; ++j) dst[j] = o[j] * inv;
    }
}
