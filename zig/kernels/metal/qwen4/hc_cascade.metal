#include <metal_stdlib>
using namespace metal;

struct HcCascadeParams {
    uint rows;
    uint hidden_size;
    uint hc_count;
    uint num_experts;
    uint top_k;
    uint rank;
    uint num_target_lanes;
    uint target_lanes[8];
    float max_logit_delta;
    float eps;
};

inline float hc_silu(float x) {
    return x / (1.0f + precise::exp(-x));
}

inline float hc_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

inline float hc_bound_tanh(float x, float max_delta) {
    if (max_delta <= 0.0f) return x;
    return max_delta * tanh(x / max_delta);
}

inline bool hc_beats(float a, uint ia, float b, uint ib) {
    if (isnan(a)) return !isnan(b) || ia < ib;
    if (isnan(b)) return false;
    if (a > b) return true;
    if (a < b) return false;
    return ia < ib;
}

// Hop-1 FourStreamHCRouterRefine stage 1: mid[row, k] = silu(dot(float(hc_norm[row]), down_proj[k])).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_cascade_rr_down(
    const device bfloat* hc_norm [[buffer(0)]],
    const device float* down_proj [[buffer(1)]],
    const device uint* phase_mask [[buffer(2)]],
    device float* mid [[buffer(3)]],
    constant HcCascadeParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint k = tg.x;
    const uint row = tg.y;
    if (k >= p.rank || row >= p.rows) return;
    if (phase_mask[row] == 0u) {
        if (tid == 0u) mid[ulong(row) * p.rank + k] = 0.0f;
        return;
    }
    const uint stream_dim = p.hc_count * p.hidden_size;
    const device bfloat* xr = hc_norm + ulong(row) * stream_dim;
    const device float* wr = down_proj + ulong(k) * stream_dim;
    float acc = 0.0f;
    for (uint j = tid; j < stream_dim; j += 256u) {
        acc += float(xr[j]) * wr[j];
    }
    acc = simd_sum(acc);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sg_buf[i];
        mid[ulong(row) * p.rank + k] = hc_silu(total);
    }
}

// Hop-1 FourStreamHCRouterRefine stage 2: bounded tanh delta added to base_logits on active rows only.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_cascade_rr_up(
    const device float* mid [[buffer(0)]],
    const device float* up_proj [[buffer(1)]],
    const device ushort* base_logits [[buffer(2)]],
    const device uint* phase_mask [[buffer(3)]],
    device ushort* out_logits [[buffer(4)]],
    constant HcCascadeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint e = tg.x * 128u + tid;
    const uint row = tg.y;
    if (e >= p.num_experts || row >= p.rows) return;
    const ulong idx = ulong(row) * p.num_experts + e;
    if (phase_mask[row] == 0u) {
        out_logits[idx] = base_logits[idx];
        return;
    }
    const device float* mr = mid + ulong(row) * p.rank;
    const device float* ur = up_proj + ulong(e) * p.rank;
    float acc = 0.0f;
    for (uint k = 0u; k < p.rank; ++k) acc += mr[k] * ur[k];
    const float delta = hc_bound_tanh(acc, p.max_logit_delta);
    const float base_v = as_type<float>(uint(base_logits[idx]) << 16);
    out_logits[idx] = as_type<ushort>(bfloat(base_v + delta));
}

// Hop-2 stage 1a: unweighted FP32 per-stream RMSNorm over h_post1 [rows, hc_count, hidden_size].
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_cascade_hop2_norm(
    const device bfloat* h_post1 [[buffer(0)]],
    device float* h_unit [[buffer(1)]],
    constant HcCascadeParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint s_idx = tg.x;
    const uint row = tg.y;
    if (s_idx >= p.hc_count || row >= p.rows) return;
    const ulong base = (ulong(row) * p.hc_count + s_idx) * p.hidden_size;
    const device bfloat* xr = h_post1 + base;
    device float* yr = h_unit + base;
    float sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        const float v = float(xr[d]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sg_buf[i];
        sg_buf[0] = rsqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_buf[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        yr[d] = float(xr[d]) * inv_rms;
    }
}

// Hop-2 stage 1b: computes q_mid[row, 0..rank-1] and uncertainty gate u_t[row] (when tg.x == rank).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_cascade_hop2_u_qdown(
    const device float* h_unit [[buffer(0)]],
    const device float* u_gate_w [[buffer(1)]],
    const device float* u_gate_b [[buffer(2)]],
    const device float* query_down [[buffer(3)]],
    const device uint* phase_mask [[buffer(4)]],
    device float* u_t [[buffer(5)]],
    device float* q_mid [[buffer(6)]],
    constant HcCascadeParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint k = tg.x;
    const uint row = tg.y;
    if (k > p.rank || row >= p.rows) return;
    const uint stream_dim = p.hc_count * p.hidden_size;
    const device float* xr = h_unit + ulong(row) * stream_dim;
    const device float* wr = (k == p.rank) ? u_gate_w : (query_down + ulong(k) * stream_dim);
    float acc = 0.0f;
    for (uint j = tid; j < stream_dim; j += 256u) {
        acc += xr[j] * wr[j];
    }
    acc = simd_sum(acc);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sg_buf[i];
        if (k == p.rank) {
            u_t[row] = (phase_mask[row] != 0u) ? hc_sigmoid(total + u_gate_b[0]) : 0.0f;
        } else {
            q_mid[ulong(row) * p.rank + k] = hc_silu(total);
        }
    }
}

// Hop-2 stage 1c: q_hop2[row, d] = bfloat(mean_stream(h_unit) + dot(q_mid[row], query_up[d])).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_cascade_hop2_qup(
    const device float* h_unit [[buffer(0)]],
    const device float* q_mid [[buffer(1)]],
    const device float* query_up [[buffer(2)]],
    device bfloat* q_hop2 [[buffer(3)]],
    constant HcCascadeParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint d = tg.x * 128u + tid;
    const uint row = tg.y;
    if (d >= p.hidden_size || row >= p.rows) return;
    const ulong row_stream = ulong(row) * p.hc_count * p.hidden_size;
    float q_base = 0.0f;
    for (uint s_idx = 0u; s_idx < p.hc_count; ++s_idx) {
        q_base += h_unit[row_stream + ulong(s_idx) * p.hidden_size + d];
    }
    q_base /= float(p.hc_count);
    const device float* mr = q_mid + ulong(row) * p.rank;
    const device float* qr = query_up + ulong(d) * p.rank;
    float q_delta = 0.0f;
    for (uint k = 0u; k < p.rank; ++k) q_delta += mr[k] * qr[k];
    q_hop2[ulong(row) * p.hidden_size + d] = bfloat(q_base + q_delta);
}

// Hop-2 stage 2a: r_mid[row, k] = silu(dot(float(q_hop2[row]), router_delta_down[k])).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_cascade_hop2_rdown(
    const device bfloat* q_hop2 [[buffer(0)]],
    const device float* router_delta_down [[buffer(1)]],
    device float* r_mid [[buffer(2)]],
    constant HcCascadeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint k = tg.x;
    const uint row = tg.y;
    if (k >= p.rank || row >= p.rows) return;
    const device bfloat* qr = q_hop2 + ulong(row) * p.hidden_size;
    const device float* wr = router_delta_down + ulong(k) * p.hidden_size;
    float acc = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        acc += float(qr[d]) * wr[d];
    }
    acc = simd_sum(acc);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sg_buf[i];
        r_mid[ulong(row) * p.rank + k] = hc_silu(total);
    }
}

// Hop-2 stage 2b: pure-FP32 router delta + softmax + deterministic top-k + renorm -> BF16 weights.
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_hc_cascade_hop2_route(
    const device bfloat* base_logits [[buffer(0)]],
    const device float* r_mid [[buffer(1)]],
    const device float* router_delta_up [[buffer(2)]],
    device int* picks [[buffer(3)]],
    device bfloat* weights [[buffer(4)]],
    constant HcCascadeParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg;
    if (row >= p.rows || p.num_experts == 0u || p.num_experts > 512u || p.top_k == 0u || p.top_k > 16u || p.rank > 64u) {
        return;
    }
    threadgroup float s_mid[64];
    const device float* mr = r_mid + ulong(row) * p.rank;
    for (uint k = lane; k < p.rank; k += 32u) s_mid[k] = mr[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat* br = base_logits + ulong(row) * p.num_experts;
    float lv[16];
    bool alive[16];
    float local_max = -INFINITY;
    const uint chunks = (p.num_experts + 31u) >> 5;
    for (uint j = 0u; j < chunks; ++j) {
        const uint e = lane + j * 32u;
        if (e < p.num_experts) {
            const device float* ru = router_delta_up + ulong(e) * p.rank;
            float acc = 0.0f;
            for (uint k = 0u; k < p.rank; ++k) acc += s_mid[k] * ru[k];
            const float v = float(br[e]) + hc_bound_tanh(acc, p.max_logit_delta);
            lv[j] = v;
            alive[j] = true;
            if (v > local_max) local_max = v;
        } else {
            lv[j] = -INFINITY;
            alive[j] = false;
        }
    }
    const float max_v = simd_max(local_max);
    float local_sum = 0.0f;
    for (uint j = 0u; j < chunks; ++j) {
        if (alive[j]) {
            lv[j] = precise::exp(lv[j] - max_v);
            local_sum += lv[j];
        } else {
            lv[j] = 0.0f;
        }
    }
    const float exp_sum = simd_sum(local_sum);
    for (uint j = 0u; j < chunks; ++j) {
        if (alive[j]) lv[j] = lv[j] / exp_sum;
    }

    int out_ids[16];
    float out_vals[16];
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        float best_v = -INFINITY;
        uint best_id = 0x7fffffffu;
        for (uint j = 0u; j < chunks; ++j) {
            if (!alive[j]) continue;
            const uint e = lane + j * 32u;
            if (hc_beats(lv[j], e, best_v, best_id)) {
                best_v = lv[j];
                best_id = e;
            }
        }
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const uint oid = simd_shuffle_xor(best_id, off);
            if (hc_beats(ov, oid, best_v, best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        out_ids[slot] = int(best_id);
        out_vals[slot] = best_v;
        if ((best_id & 31u) == lane) {
            const uint j = best_id >> 5;
            if (j < chunks) alive[j] = false;
        }
    }
    if (lane == 0u) {
        float top_sum = 0.0f;
        for (uint slot = 0u; slot < p.top_k; ++slot) top_sum += out_vals[slot];
        const ulong base = ulong(row) * p.top_k;
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            picks[base + slot] = out_ids[slot];
            weights[base + slot] = bfloat(out_vals[slot] / top_sum);
        }
    }
}

// Routed-only BF16 expert combine without shared expert (matching q4_mix BF16 product rounding).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_cascade_routed_mix_bf16(
    const device bfloat* experts [[buffer(0)]],
    const device bfloat* weights [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant HcCascadeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint d = tg.x * 128u + tid;
    const uint row = tg.y;
    if (d >= p.hidden_size || row >= p.rows) return;
    float sum = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const ulong slot = ulong(row) * p.top_k + j;
        sum += float(bfloat(float(experts[slot * p.hidden_size + d]) * float(weights[slot])));
    }
    out[ulong(row) * p.hidden_size + d] = bfloat(sum);
}

// Routed-only FP32-input expert combine without shared expert (for EXL3 scalar down outputs).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_cascade_routed_mix_f32(
    const device float* experts [[buffer(0)]],
    const device bfloat* weights [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant HcCascadeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint d = tg.x * 128u + tid;
    const uint row = tg.y;
    if (d >= p.hidden_size || row >= p.rows) return;
    float sum = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const ulong slot = ulong(row) * p.top_k + j;
        sum = fma(experts[slot * p.hidden_size + d], float(weights[slot]), sum);
    }
    out[ulong(row) * p.hidden_size + d] = bfloat(sum);
}

// Hop-2 stage 3a: unweighted FP32 RMSNorm of routed-only exp_out [rows, hidden_size].
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_cascade_hop2_exp_norm(
    const device bfloat* exp_out [[buffer(0)]],
    const device uint* phase_mask [[buffer(1)]],
    device float* exp_unit [[buffer(2)]],
    constant HcCascadeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg;
    if (row >= p.rows || phase_mask[row] == 0u) return;
    const ulong base = ulong(row) * p.hidden_size;
    const device bfloat* xr = exp_out + base;
    device float* yr = exp_unit + base;
    float sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        const float v = float(xr[d]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sg_buf[i];
        sg_buf[0] = rsqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_buf[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        yr[d] = float(xr[d]) * inv_rms;
    }
}

// Hop-2 stage 3b: out_mid[row, k] = silu(dot(exp_unit[row], out_down[k])).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_cascade_hop2_odown(
    const device float* exp_unit [[buffer(0)]],
    const device float* out_down [[buffer(1)]],
    const device uint* phase_mask [[buffer(2)]],
    device float* out_mid [[buffer(3)]],
    constant HcCascadeParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint k = tg.x;
    const uint row = tg.y;
    if (k >= p.rank || row >= p.rows || phase_mask[row] == 0u) return;
    const device float* xr = exp_unit + ulong(row) * p.hidden_size;
    const device float* wr = out_down + ulong(k) * p.hidden_size;
    float acc = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        acc += xr[d] * wr[d];
    }
    acc = simd_sum(acc);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sg_buf[i];
        out_mid[ulong(row) * p.rank + k] = hc_silu(total);
    }
}

// Hop-2 stage 3c: orthogonal injection strictly into target_lanes on active rows (inactive rows bitwise unchanged).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_cascade_hop2_inject(
    const device float* out_mid [[buffer(0)]],
    const device float* out_up [[buffer(1)]],
    const device float* g_hop2_tanh [[buffer(2)]],
    const device float* u_t [[buffer(3)]],
    const device uint* phase_mask [[buffer(4)]],
    device ushort* h_inout [[buffer(5)]],
    constant HcCascadeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint d = tg.x * 128u + tid;
    const uint li = tg.y;
    const uint row = tg.z;
    if (d >= p.hidden_size || li >= p.num_target_lanes || row >= p.rows) return;
    if (phase_mask[row] == 0u) return;
    const uint lane_idx = p.target_lanes[li];
    if (lane_idx >= p.hc_count) return;
    const ulong out_row = ulong(li) * p.hidden_size + d;
    const device float* mr = out_mid + ulong(row) * p.rank;
    const device float* ur = out_up + out_row * p.rank;
    float delta = 0.0f;
    for (uint k = 0u; k < p.rank; ++k) delta += mr[k] * ur[k];
    const bfloat scaled = bfloat(u_t[row] * g_hop2_tanh[out_row] * delta);
    const ulong h_idx = (ulong(row) * p.hc_count + lane_idx) * p.hidden_size + d;
    const float cur = as_type<float>(uint(h_inout[h_idx]) << 16);
    h_inout[h_idx] = as_type<ushort>(bfloat(cur + float(scaled)));
}
