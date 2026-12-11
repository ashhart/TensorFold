#include <metal_stdlib>
using namespace metal;

#define TF_QH 16
#define TF_KVH 2
#define TF_D 128

struct Q4D2Norm { uint rows, heads, dim; float eps; };
struct Q4D2Attention { uint rows, cap, kept, window, causal; float scale; ulong begin, end; };
struct Q4D2GatherTaps { uint count, tap_count, ring, hidden, start, use_rows, pad1, pad2; uint row_idx[16]; };

// Single-dispatch 256-thread simd_sum RMSNorm for DFlash2.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void tf_q4d2_rms_fast(
    device const bfloat* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    constant Q4D2Norm& a [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tpg [[threads_per_threadgroup]]
) {
    const uint h = gid.x;
    const uint row = gid.y;
    if (h >= a.heads || row >= a.rows) return;
    const size_t base = (size_t(row) * a.heads + h) * a.dim;
    float ss = 0.0f;
    for (uint d = lid; d < a.dim; d += tpg.x) {
        const float x = float(X[base + d]);
        ss = fma(x, x, ss);
    }
    const uint lane = lid & 31u;
    const uint sg = lid >> 5;
    const uint nsg = tpg.x >> 5;
    threadgroup float sm[8];
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < nsg; ++i) tot += sm[i];
    const float inv = 1.0f / precise::sqrt(tot / float(a.dim) + a.eps);
    for (uint d = lid; d < a.dim; d += tpg.x) {
        Y[base + d] = bfloat(float(X[base + d]) * inv * W[d]);
    }
}

// Single-dispatch warp-parallel online-softmax FlashAttention per (row, head).
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void tf_q4d2_attend_fast(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device const bfloat* k_ring [[buffer(3)]],
    device const bfloat* v_ring [[buffer(4)]],
    constant Q4D2Attention& a [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint h = gid.x;
    const uint row = gid.y;
    if (h >= TF_QH || row >= a.rows) return;
    const uint kh = h / (TF_QH / TF_KVH);
    const uint d0 = lane * 4u;
    const float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(Q + (size_t(row) * TF_QH + h) * TF_D + d0)) * a.scale;

    const uint j_start = (a.kept + row > a.window) ? (a.kept + row - a.window) : 0u;
    const uint j_end = a.causal ? (a.kept + row + 1u) : (a.kept + a.rows);

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint j = j_start; j < j_end; ++j) {
        const bool in_ring = (j < a.kept);
        const size_t slot = in_ring ? size_t((a.begin + j) % a.cap) : size_t(j - a.kept);
        const size_t at = (slot * TF_KVH + kh) * TF_D + d0;
        const float4 k4 = float4(*reinterpret_cast<device const bfloat4*>((in_ring ? k_ring : K) + at));
        const float dot = fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w)));
        const float score = simd_sum(dot);
        const float nm = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - nm);
        const float p = precise::exp(score - nm);
        l = fma(l, alpha, p);
        const float4 v4 = float4(*reinterpret_cast<device const bfloat4*>((in_ring ? v_ring : V) + at));
        acc = fma(acc, alpha, p * v4);
        m = nm;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    *reinterpret_cast<device bfloat4*>(Y + (size_t(row) * TF_QH + h) * TF_D + d0) = bfloat4(acc * inv_l);
}

// Vectorized uint4 tap gather inside the DFlash2 compute command buffer.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void tf_q4d2_gather_taps(
    device const uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant Q4D2GatherTaps& a [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint k = gid.x;
    const uint i = gid.y;
    if (k >= a.tap_count || i >= a.count) return;
    const uint row_u4 = a.hidden >> 3;
    const uint rel = (a.use_rows != 0u) ? a.row_idx[i] : i;
    const size_t src_row = (size_t(k) * a.ring + size_t((a.start + rel) % a.ring)) * row_u4;
    const size_t dst_row = (size_t(i) * a.tap_count + size_t(k)) * row_u4;
    for (uint d = lid; d < row_u4; d += 256u) {
        dst[dst_row + d] = src[src_row + d];
    }
}

// Split-KV 8-GQA-head threadgroup-tiled FlashAttention for long draft contexts.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void tf_q4d2_attend_split(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device const bfloat* k_ring [[buffer(3)]],
    device const bfloat* v_ring [[buffer(4)]],
    constant Q4D2Attention& a [[buffer(5)]],
    constant uint& n_parts [[buffer(6)]],
    device float* partial_o [[buffer(7)]],
    device float2* partial_ml [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    const uint kh = gid.x;
    const uint row = gid.y;
    const uint part = gid.z;
    if (kh >= TF_KVH || row >= a.rows || part >= n_parts) return;

    const uint h = kh * (TF_QH / TF_KVH) + sg;
    const uint d0 = lane * 4u;
    const float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(Q + (size_t(row) * TF_QH + h) * TF_D + d0)) * (a.scale * 1.4426950408889634f);

    const uint j_start = (a.kept + row > a.window) ? (a.kept + row - a.window) : 0u;
    const uint j_end = a.causal ? (a.kept + row + 1u) : (a.kept + a.rows);
    const uint total_k = (j_end > j_start) ? (j_end - j_start) : 0u;
    const uint chunk = (total_k + n_parts - 1u) / n_parts;
    const uint lo = j_start + part * chunk;
    const uint hi = min(j_end, lo + chunk);

    threadgroup bfloat4 tgK[8][32];
    threadgroup bfloat4 tgV[8][32];

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint j0 = lo; j0 < hi; j0 += 8u) {
        const uint cnt = min(8u, hi - j0);
        if (sg < cnt) {
            const uint j = j0 + sg;
            const bool in_ring = (j < a.kept);
            const size_t slot = in_ring ? size_t((a.begin + ulong(j)) % ulong(a.cap)) : size_t(j - a.kept);
            const size_t at = (slot * TF_KVH + kh) * TF_D + d0;
            tgK[sg][lane] = *reinterpret_cast<device const bfloat4*>((in_ring ? k_ring : K) + at);
            tgV[sg][lane] = *reinterpret_cast<device const bfloat4*>((in_ring ? v_ring : V) + at);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[8];
        float tile_m = m;
        for (uint k = 0; k < cnt; ++k) {
            const float4 k4 = float4(tgK[k][lane]);
            const float dot = fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w)));
            sc[k] = simd_sum(dot);
            tile_m = max(tile_m, sc[k]);
        }
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp2(m - tile_m);
        l *= alpha;
        acc *= alpha;
        for (uint k = 0; k < cnt; ++k) {
            const float p = metal::exp2(sc[k] - tile_m);
            l += p;
            acc = fma(float4(p), float4(tgV[k][lane]), acc);
        }
        m = tile_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t idx = (size_t(row) * TF_QH + h) * n_parts + part;
    *reinterpret_cast<device float4*>(partial_o + idx * TF_D + d0) = acc;
    if (lane == 0u) partial_ml[idx] = float2(m, l);
}

// Merge split-KV attention partials into Y.
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void tf_q4d2_attend_merge(
    device const float* partial_o [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& n_parts [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint h = gid.x;
    const uint row = gid.y;
    if (h >= TF_QH || row >= rows) return;
    const uint d0 = lane * 4u;
    const size_t base = (size_t(row) * TF_QH + h) * n_parts;

    float gm = -INFINITY;
    for (uint p = 0; p < n_parts; ++p) gm = max(gm, partial_ml[base + p].x);
    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = 0; p < n_parts; ++p) {
        const float2 ml = partial_ml[base + p];
        if (ml.x == -INFINITY) continue;
        const float w = metal::exp2(ml.x - gm);
        gl += ml.y * w;
        acc = fma(float4(w), *reinterpret_cast<device const float4*>(partial_o + (base + p) * TF_D + d0), acc);
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    *reinterpret_cast<device bfloat4*>(Y + (size_t(row) * TF_QH + h) * TF_D + d0) = bfloat4(acc * inv_l);
}

// One-pass threadgroup-tiled 8-GQA-head FlashAttention for short draft contexts.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void tf_q4d2_attend_1pass_tg(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device const bfloat* k_ring [[buffer(3)]],
    device const bfloat* v_ring [[buffer(4)]],
    constant Q4D2Attention& a [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint kh = gid.x;
    const uint row = gid.y;
    if (kh >= TF_KVH || row >= a.rows) return;

    const uint h = kh * (TF_QH / TF_KVH) + sg;
    const uint d0 = lane * 4u;
    const float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(Q + (size_t(row) * TF_QH + h) * TF_D + d0)) * (a.scale * 1.4426950408889634f);

    const uint j_start = (a.kept + row > a.window) ? (a.kept + row - a.window) : 0u;
    const uint j_end = a.causal ? (a.kept + row + 1u) : (a.kept + a.rows);

    threadgroup bfloat4 tgK[8][32];
    threadgroup bfloat4 tgV[8][32];

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
        const uint cnt = min(8u, j_end - j0);
        if (sg < cnt) {
            const uint j = j0 + sg;
            const bool in_ring = (j < a.kept);
            const size_t slot = in_ring ? size_t((a.begin + ulong(j)) % ulong(a.cap)) : size_t(j - a.kept);
            const size_t at = (slot * TF_KVH + kh) * TF_D + d0;
            tgK[sg][lane] = *reinterpret_cast<device const bfloat4*>((in_ring ? k_ring : K) + at);
            tgV[sg][lane] = *reinterpret_cast<device const bfloat4*>((in_ring ? v_ring : V) + at);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[8];
        float tile_m = m;
        for (uint k = 0; k < cnt; ++k) {
            const float4 k4 = float4(tgK[k][lane]);
            const float dot = fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w)));
            sc[k] = simd_sum(dot);
            tile_m = max(tile_m, sc[k]);
        }
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp2(m - tile_m);
        l *= alpha;
        acc *= alpha;
        for (uint k = 0; k < cnt; ++k) {
            const float p = metal::exp2(sc[k] - tile_m);
            l += p;
            acc = fma(float4(p), float4(tgV[k][lane]), acc);
        }
        m = tile_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    *reinterpret_cast<device bfloat4*>(Y + (size_t(row) * TF_QH + h) * TF_D + d0) = bfloat4(acc * inv_l);
}
