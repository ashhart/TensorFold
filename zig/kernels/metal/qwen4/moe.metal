#include <metal_stdlib>
using namespace metal;

struct Qwen4MoeArgs {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint has_shared;
};

// Router logits [rows, num_experts] fp32 from bf16 x [rows, hidden] and bf16 gate [num_experts, hidden].
kernel void qwen4_moe_router_logits(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant Qwen4MoeArgs& a [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint expert = gid.x * 4u + sg;
    const uint row = gid.y;
    if (row >= a.rows || expert >= a.num_experts) return;
    const device bfloat* xr = x + (ulong)row * a.hidden;
    const device bfloat* wr = w + (ulong)expert * a.hidden;
    float acc = 0.0f;
    const uint h4 = a.hidden & ~3u;
    for (uint i = lane * 4u; i < h4; i += 128u) {
        acc += float(xr[i]) * float(wr[i]);
        acc += float(xr[i + 1u]) * float(wr[i + 1u]);
        acc += float(xr[i + 2u]) * float(wr[i + 2u]);
        acc += float(xr[i + 3u]) * float(wr[i + 3u]);
    }
    for (uint i = h4 + lane; i < a.hidden; i += 32u) {
        acc += float(xr[i]) * float(wr[i]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        logits[(ulong)row * a.num_experts + expert] = sum;
    }
}

// Deterministic top-k softmax over fp32 router logits; ties select the lower expert index.
kernel void qwen4_moe_topk_softmax(
    const device float* logits [[buffer(0)]],
    device uint* picks [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant Qwen4MoeArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    const device float* lr = logits + (ulong)row * a.num_experts;
    uint picked[32];
    float vals[32];
    const uint k = min(a.top_k, 32u);
    for (uint s = 0u; s < k; ++s) {
        float best_v = -INFINITY;
        uint best_e = 0xFFFFFFFFu;
        for (uint e = lane; e < a.num_experts; e += 32u) {
            bool taken = false;
            for (uint p = 0u; p < s; ++p) {
                if (picked[p] == e) {
                    taken = true;
                    break;
                }
            }
            if (taken) continue;
            const float v = lr[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        for (ushort d = 16u; d > 0u; d >>= 1u) {
            const float ov = simd_shuffle_down(best_v, d);
            const uint oe = simd_shuffle_down(best_e, d);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        picked[s] = simd_broadcast(best_e, 0u);
        vals[s] = simd_broadcast(best_v, 0u);
    }
    if (lane == 0u) {
        const float top = vals[0];
        float total = 0.0f;
        float exs[32];
        for (uint s = 0u; s < k; ++s) {
            const float ex = exp(vals[s] - top);
            exs[s] = ex;
            total += ex;
        }
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        const ulong base = (ulong)row * k;
        for (uint s = 0u; s < k; ++s) {
            picks[base + s] = picked[s];
            weights[base + s] = exs[s] * inv;
        }
    }
}

// Shared expert sigmoid gate: sigmoid(dot(x[r], shared_gate_w)) in fp32.
kernel void qwen4_moe_shared_gate(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant Qwen4MoeArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    const device bfloat* xr = x + (ulong)row * a.hidden;
    float acc = 0.0f;
    const uint h4 = a.hidden & ~3u;
    for (uint i = lane * 4u; i < h4; i += 128u) {
        acc += float(xr[i]) * float(w[i]);
        acc += float(xr[i + 1u]) * float(w[i + 1u]);
        acc += float(xr[i + 2u]) * float(w[i + 2u]);
        acc += float(xr[i + 3u]) * float(w[i + 3u]);
    }
    for (uint i = h4 + lane; i < a.hidden; i += 32u) {
        acc += float(xr[i]) * float(w[i]);
    }
    const float dot = simd_sum(acc);
    if (lane == 0u) {
        scales[row] = 1.0f / (1.0f + exp(-dot));
    }
}

// Fused BF16 stacked gate_up_proj + SwiGLU for routed pairs [rows * top_k, moe_inter].
kernel void qwen4_moe_bf16_gate_up_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w_gu [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant Qwen4MoeArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pairs = a.rows * a.top_k;
    const uint pair = gid.y;
    const uint col = gid.x * 4u + sg;
    if (pair >= pairs || col >= a.moe_inter) return;
    const uint row = pair / a.top_k;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) return;
    const device bfloat* xr = x + (ulong)row * a.hidden;
    const ulong exp_base = (ulong)expert * (2u * a.moe_inter) * a.hidden;
    const device bfloat* wg = w_gu + exp_base + (ulong)col * a.hidden;
    const device bfloat* wu = w_gu + exp_base + (ulong)(a.moe_inter + col) * a.hidden;
    float ga = 0.0f;
    float ua = 0.0f;
    const uint h4 = a.hidden & ~3u;
    for (uint i = lane * 4u; i < h4; i += 128u) {
        const float x0 = float(xr[i]);
        const float x1 = float(xr[i + 1u]);
        const float x2 = float(xr[i + 2u]);
        const float x3 = float(xr[i + 3u]);
        ga += x0 * float(wg[i]) + x1 * float(wg[i + 1u]) + x2 * float(wg[i + 2u]) + x3 * float(wg[i + 3u]);
        ua += x0 * float(wu[i]) + x1 * float(wu[i + 1u]) + x2 * float(wu[i + 2u]) + x3 * float(wu[i + 3u]);
    }
    for (uint i = h4 + lane; i < a.hidden; i += 32u) {
        const float xv = float(xr[i]);
        ga += xv * float(wg[i]);
        ua += xv * float(wu[i]);
    }
    const float gsum = simd_sum(ga);
    const float usum = simd_sum(ua);
    if (lane == 0u) {
        const float gv = float(bfloat(gsum));
        const float uv = float(bfloat(usum));
        const float silu = float(bfloat(gv / (1.0f + exp(-gv))));
        act[(ulong)pair * a.moe_inter + col] = bfloat(silu * uv);
    }
}

// BF16 stacked down_proj for routed pairs [rows * top_k, hidden].
kernel void qwen4_moe_bf16_down(
    const device bfloat* act [[buffer(0)]],
    const device bfloat* w_down [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Qwen4MoeArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pairs = a.rows * a.top_k;
    const uint pair = gid.y;
    const uint col = gid.x * 4u + sg;
    if (pair >= pairs || col >= a.hidden) return;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) return;
    const device bfloat* ar = act + (ulong)pair * a.moe_inter;
    const device bfloat* wd = w_down + ((ulong)expert * a.hidden + col) * a.moe_inter;
    float acc = 0.0f;
    const uint k4 = a.moe_inter & ~3u;
    for (uint i = lane * 4u; i < k4; i += 128u) {
        acc += float(ar[i]) * float(wd[i]);
        acc += float(ar[i + 1u]) * float(wd[i + 1u]);
        acc += float(ar[i + 2u]) * float(wd[i + 2u]);
        acc += float(ar[i + 3u]) * float(wd[i + 3u]);
    }
    for (uint i = k4 + lane; i < a.moe_inter; i += 32u) {
        acc += float(ar[i]) * float(wd[i]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(ulong)pair * a.hidden + col] = bfloat(sum);
    }
}

// Weighted routed sum plus optional gated shared expert output into bf16 [rows, hidden].
kernel void qwen4_moe_combine(
    const device bfloat* down_out [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device bfloat* shared_out [[buffer(2)]],
    const device float* shared_scales [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Qwen4MoeArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= a.rows || col >= a.hidden) return;
    float acc = 0.0f;
    const ulong base = (ulong)row * a.top_k;
    for (uint s = 0u; s < a.top_k; ++s) {
        acc += weights[base + s] * float(down_out[(base + s) * a.hidden + col]);
    }
    if (a.has_shared != 0u) {
        acc += shared_scales[row] * float(shared_out[(ulong)row * a.hidden + col]);
    }
    out[(ulong)row * a.hidden + col] = bfloat(acc);
}
