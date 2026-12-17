// Zero-TG-memory 2-stage register-pipelined dual-row BF16 lm_head + fail-closed deterministic greedy argmax.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

struct Qwen4LmHeadArgmaxArgs {
    uint rows;
    uint vocab;
    uint hidden;
    uint cols_per_sg;
    uint num_parts;
    uint aligned16;
};

// Preserve the raw projection's pair FMA, four-lane butterflies, and eight group additions per K=512 tile.
inline float q4_lm_argmax_group(uint4 xa, uint4 xb, uint4 wa, uint4 wb) {
    const float4 x0 = float4(as_type<bfloat4>(xa.xy)), x1 = float4(as_type<bfloat4>(xa.zw));
    const float4 y0 = float4(as_type<bfloat4>(xb.xy)), y1 = float4(as_type<bfloat4>(xb.zw));
    const float4 w0 = float4(as_type<bfloat4>(wa.xy)), w1 = float4(as_type<bfloat4>(wa.zw));
    const float4 v0 = float4(as_type<bfloat4>(wb.xy)), v1 = float4(as_type<bfloat4>(wb.zw));
    float p[8];
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        p[j] = fma(y0[j], v0[j], fma(x0[j], w0[j], 0.0f));
        p[j + 4u] = fma(y1[j], v1[j], fma(x1[j], w1[j], 0.0f));
    }
    #pragma unroll
    for (ushort off = 2; off > 0; off >>= 1) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) p[j] += simd_shuffle_xor(p[j], off);
    }
    return ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
}

inline float q4_lm_argmax_add_groups(float total, float group, uint lane) {
    #pragma unroll
    for (ushort g = 0; g < 8; ++g) {
        const float value = simd_shuffle(group, ushort(g * 4));
        if (lane == 0) total += value;
    }
    return total;
}

inline float q4_lm_argmax_reduce32(float value) {
    #pragma unroll
    for (ushort off = 16; off > 0; off >>= 1) value += simd_shuffle_xor(value, off);
    return value;
}

// Leaf update: rounds FP32 sum to BF16, fails closed on NaN/Inf, breaks exact ties to lowest vocab id.
inline void q4_lm_argmax_leaf(thread float& best_v, thread uint& best_id, thread bool& bad, float sum, uint col) {
    const float v = float(bfloat(sum));
    if (!isfinite(v)) {
        bad = true;
        best_v = NAN;
        best_id = 0xffffffffu;
        return;
    }
    if (!bad && (best_id == 0xffffffffu || v > best_v || (v == best_v && col < best_id))) {
        best_v = v;
        best_id = col;
    }
}

// Partial merge: NaN poisons fail-closed; inactive tail (0xffffffffu, -INF) skipped; ties to lowest id.
inline void q4_lm_argmax_merge(thread float& best_v, thread uint& best_id, float ov, uint oc) {
    if (isnan(ov)) {
        best_v = NAN;
        best_id = 0xffffffffu;
        return;
    }
    if (isnan(best_v) || oc == 0xffffffffu) return;
    if (best_id == 0xffffffffu || ov > best_v || (ov == best_v && oc < best_id)) {
        best_v = ov;
        best_id = oc;
    }
}

// Pass 1: zero TG SRAM, 4 simdgroups/TG, dual-row register pipeline preserving the raw reduction order.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_lm_head_argmax_p2_m1(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device uint* parts [[buffer(2)]],
    constant Qwen4LmHeadArgmaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y;
    const uint part = tg.x * 4u + sg;
    if (row >= a.rows || part >= a.num_parts) return;

    const uint sg_lo = part * a.cols_per_sg;
    const uint sg_hi = (sg_lo < a.vocab) ? min(sg_lo + a.cols_per_sg, a.vocab) : sg_lo;
    const device bfloat* x_row = x + ulong(row) * a.hidden;

    float best_v = -INFINITY;
    uint best_id = 0xffffffffu;
    bool bad = false;

    for (uint j0 = sg_lo; j0 < sg_hi; j0 += 2u) {
        const uint j1 = j0 + 1u;
        const bool has1 = j1 < sg_hi;
        const device bfloat* w0 = w + ulong(j0) * a.hidden;
        const device bfloat* w1 = has1 ? w + ulong(j1) * a.hidden : w0;
        float total0 = 0.0f, total1 = 0.0f;
        uint first = 0;
        if (a.aligned16 != 0u && a.hidden >= 512u) {
            const device uint4* xv = reinterpret_cast<const device uint4*>(x_row);
            const device uint4* wv0 = reinterpret_cast<const device uint4*>(w0);
            const device uint4* wv1 = reinterpret_cast<const device uint4*>(w1);
            const uint at = (lane >> 2) * 8u + (lane & 3u);
            uint4 cx0 = xv[at], cx1 = xv[at + 4u];
            uint4 cw00 = wv0[at], cw01 = wv0[at + 4u];
            uint4 cw10 = wv1[at], cw11 = wv1[at + 4u];
            for (; first + 1024u <= a.hidden; first += 512u) {
                const uint next = (first >> 3) + 64u + at;
                const uint4 nx0 = xv[next], nx1 = xv[next + 4u];
                const uint4 nw00 = wv0[next], nw01 = wv0[next + 4u];
                const uint4 nw10 = wv1[next], nw11 = wv1[next + 4u];
                total0 = q4_lm_argmax_add_groups(total0, q4_lm_argmax_group(cx0, cx1, cw00, cw01), lane);
                total1 = q4_lm_argmax_add_groups(total1, q4_lm_argmax_group(cx0, cx1, cw10, cw11), lane);
                cx0 = nx0; cx1 = nx1;
                cw00 = nw00; cw01 = nw01; cw10 = nw10; cw11 = nw11;
            }
            total0 = q4_lm_argmax_add_groups(total0, q4_lm_argmax_group(cx0, cx1, cw00, cw01), lane);
            total1 = q4_lm_argmax_add_groups(total1, q4_lm_argmax_group(cx0, cx1, cw10, cw11), lane);
            first += 512u;
        }
        for (; first < a.hidden; first += 64u) {
            float partial0 = 0.0f, partial1 = 0.0f;
            for (uint i = first + lane; i < min(first + 64u, a.hidden); i += 32u) {
                const float value = float(x_row[i]);
                partial0 = fma(value, float(w0[i]), partial0);
                partial1 = fma(value, float(w1[i]), partial1);
            }
            const float reduced0 = q4_lm_argmax_reduce32(partial0);
            const float reduced1 = q4_lm_argmax_reduce32(partial1);
            if (lane == 0) { total0 += reduced0; total1 += reduced1; }
        }
        if (lane == 0) {
            q4_lm_argmax_leaf(best_v, best_id, bad, total0, j0);
            if (has1) q4_lm_argmax_leaf(best_v, best_id, bad, total1, j1);
        }
    }

    if (lane == 0u) {
        const ulong at = (ulong(row) * a.num_parts + part) * 2ul;
        parts[at] = as_type<uint>(bad ? NAN : best_v);
        parts[at + 1ul] = bad ? 0xffffffffu : best_id;
    }
}

// Pass 2: zero TG SRAM, 1 simdgroup/row simd_shuffle_xor reduction writing final token id or 0xffffffffu sentinel.
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_lm_head_argmax_p2_join(
    const device uint* parts [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant Qwen4LmHeadArgmaxArgs& a [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    float best_v = -INFINITY;
    uint best_id = 0xffffffffu;
    const ulong base = ulong(row) * a.num_parts * 2ul;
    for (uint i = lane; i < a.num_parts; i += 32u) {
        const float ov = as_type<float>(parts[base + ulong(i) * 2ul]);
        const uint oc = parts[base + ulong(i) * 2ul + 1ul];
        q4_lm_argmax_merge(best_v, best_id, ov, oc);
    }
    #pragma unroll
    for (ushort o = 16u; o > 0u; o >>= 1) {
        const float ov = simd_shuffle_xor(best_v, o);
        const uint oc = simd_shuffle_xor(best_id, o);
        q4_lm_argmax_merge(best_v, best_id, ov, oc);
    }
    if (lane == 0u) out[row] = isnan(best_v) ? 0xffffffffu : best_id;
}
