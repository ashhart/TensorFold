#include <metal_stdlib>
using namespace metal;

struct LoraParams {
    uint row0;
    uint draft_rows;
    uint in_dim;
    uint out_dim;
    uint rank;
};

struct HybridAttnParams {
    uint prefix_len;
    uint total_rows;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint key_stride;
    uint value_stride;
    uint has_gate;
    float scale;
    uint first_row;
};

// Compute latent[dr][k] = bf16(sum_i x[row0 + dr][i] * a_t[i][k]); rows [0..row0) are never read.
kernel void tf_solospec_lora_down(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* a_t [[buffer(1)]],
    device bfloat* latent [[buffer(2)]],
    constant LoraParams& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint dr = gid.x;
    const uint k = gid.y;
    if (dr >= p.draft_rows || k >= p.rank) return;
    const size_t row = (size_t)(p.row0 + dr);
    const device bfloat* xr = x + row * (size_t)p.in_dim;
    float acc = 0.0f;
    for (uint i = tid; i < p.in_dim; i += tg_size.x) {
        acc += float(xr[i]) * float(a_t[(size_t)i * (size_t)p.rank + k]);
    }
    threadgroup float scratch[8];
    const uint simd_lane = tid & 31u;
    const uint simd_id = tid >> 5u;
    const float partial = simd_sum(acc);
    if (simd_lane == 0u) scratch[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint n_simd = (tg_size.x + 31u) >> 5u;
        float total = 0.0f;
        for (uint s = 0u; s < n_simd; ++s) total += scratch[s];
        latent[(size_t)dr * (size_t)p.rank + k] = bfloat(total);
    }
}

// Add bf16(sum_k latent[dr][k] * b_t[k][j]) in-place into out[row0 + dr][j]; rows [0..row0) untouched.
kernel void tf_solospec_lora_up(
    device bfloat* out [[buffer(0)]],
    const device bfloat* latent [[buffer(1)]],
    const device bfloat* b_t [[buffer(2)]],
    constant LoraParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x;
    const uint dr = gid.y;
    if (dr >= p.draft_rows || j >= p.out_dim) return;
    const device bfloat* lr = latent + (size_t)dr * (size_t)p.rank;
    float acc = 0.0f;
    for (uint k = 0u; k < p.rank; ++k) {
        acc += float(lr[k]) * float(b_t[(size_t)k * (size_t)p.out_dim + j]);
    }
    const size_t dst_idx = (size_t)(p.row0 + dr) * (size_t)p.out_dim + j;
    const float delta = float(bfloat(acc));
    out[dst_idx] = bfloat(float(out[dst_idx]) + delta);
}

// Hybrid masked GQA attention with FP32 online softmax, FP32 output sum, optional Q-gate, and one final BF16 cast.
kernel void tf_solospec_hybrid_attn(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint64_t* row_masks [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    const device bfloat* q_gate [[buffer(5)]],
    constant HybridAttnParams& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint qh = gid.x;
    const uint row = gid.y;
    if (qh >= p.q_heads || row < p.first_row || row >= p.total_rows) return;
    const uint group = p.q_heads / p.kv_heads;
    const uint kh = qh / group;
    const uint64_t mask = row_masks[row];
    const device bfloat* q_ptr = q + ((size_t)row * p.q_heads + qh) * p.head_dim;
    const device bfloat* k_base = k_cache + (size_t)kh * (size_t)p.key_stride;
    const device bfloat* v_base = v_cache + (size_t)kh * (size_t)p.value_stride;
    device bfloat* o_ptr = out + ((size_t)row * p.q_heads + qh) * p.head_dim;
    threadgroup float scratch[8];
    threadgroup float shared_dot;
    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = tid + s * tg_size.x;
        if (d < p.head_dim) q_reg[s] = float(q_ptr[d]);
    }
    float mx = -INFINITY;
    float denom = 0.0f;
    const uint total_keys = p.prefix_len + p.total_rows;
    const uint simd_lane = tid & 31u;
    const uint simd_id = tid >> 5u;
    const uint n_simd = (tg_size.x + 31u) >> 5u;
    for (uint t = 0u; t < total_keys; ++t) {
        if (t >= p.prefix_len) {
            const uint win = t - p.prefix_len;
            if (((mask >> win) & 1ull) == 0ull) continue;
        }
        const device bfloat* kt = k_base + (size_t)t * p.head_dim;
        float partial = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = tid + s * tg_size.x;
            if (d < p.head_dim) partial += q_reg[s] * float(kt[d]);
        }
        const float lane_sum = simd_sum(partial);
        if (simd_lane == 0u) scratch[simd_id] = lane_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint si = 0u; si < n_simd; ++si) total += scratch[si];
            shared_dot = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = shared_dot * p.scale;
        const float new_mx = max(mx, score);
        const float alpha = denom > 0.0f ? exp(mx - new_mx) : 0.0f;
        const float w = exp(score - new_mx);
        denom = denom * alpha + w;
        mx = new_mx;
        const device bfloat* vt = v_base + (size_t)t * p.head_dim;
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = tid + s * tg_size.x;
            if (d < p.head_dim) o_acc[s] = o_acc[s] * alpha + w * float(vt[d]);
        }
    }
    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const device bfloat* g_ptr = q_gate + ((size_t)row * p.q_heads + qh) * 2 * p.head_dim + p.head_dim;
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = tid + s * tg_size.x;
        if (d < p.head_dim) {
            float val = o_acc[s] * inv;
            if (p.has_gate != 0u) {
                const float g = float(g_ptr[d]);
                val *= float(bfloat(1.0f / (1.0f + exp(-g))));
            }
            o_ptr[d] = bfloat(val);
        }
    }
}
