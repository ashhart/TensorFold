// Amazon-FMR/Ergo-dspark block-8 speculative drafter Metal 3.1+ kernels.
// Supports arbitrary hidden/intermediate multiples of 64, head_dim = 128,
// Qwen3-style QK-RMSNorm + split-half FP32 RoPE, sliding-window context KV +
// bidirectional block attention, SwiGLU, and optional Markov/confidence head.
#include <metal_stdlib>
using namespace metal;

#define DS_UNROLL _Pragma("clang loop unroll(full)")
constant constexpr uint DS_HD = 128u;

struct DsRowSumsParams {
    uint rows;
    uint width;
    uint sums_stride;
};

struct DsNormParams {
    uint rows;
    uint hidden;
    uint sums_stride;
    uint add_res;
    float eps;
};

struct DsPrepParams {
    uint rows;
    uint num_heads;
    uint num_kv_heads;
    uint qkv_stride;
    uint is_ctx;
    uint base_pos;
    uint ring_size;
    float eps;
};

struct DsAttnParams {
    uint block_rows;
    uint num_heads;
    uint num_kv_heads;
    uint ctx_begin;
    uint ctx_end;
    uint ring_size;
    uint sums_stride;
    float scale;
};

struct DsSwigluParams {
    uint rows;
    uint inter;
    uint sums_stride;
};

struct DsMarkovParams {
    uint vocab;
    uint rank;
    uint chunks;
    uint step_idx;
};

struct DsConfParams {
    uint rows;
    uint hidden;
    uint markov_rank;
    uint has_markov;
    float bias;
};

// Per-64-group row sums for qk4_g64 tiles: sums[g * sums_stride + row].
// Grid: threadgroups(width / 64, rows, 1) of 32 threads.
kernel void ergo_dspark_row_sums(
    const device bfloat* x [[buffer(0)]],
    device float* sums     [[buffer(1)]],
    constant DsRowSumsParams& p [[buffer(2)]],
    uint2 grp              [[threadgroup_position_in_grid]],
    ushort lane            [[thread_index_in_simdgroup]]
) {
    uint g = grp.x;
    uint row = grp.y;
    if (row >= p.rows) return;
    const device bfloat* xr = x + ulong(row) * p.width + ulong(g) * 64u;
    float s = simd_sum(float(xr[lane]) + float(xr[lane + 32u]));
    if (lane == 0u) sums[ulong(g) * p.sums_stride + row] = s;
}

// Optional residual add (h += delta) + RMSNorm (eps=1e-12) + per-64-group sums.
// Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
kernel void ergo_dspark_rmsnorm_sums(
    device bfloat* h       [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    device bfloat* out     [[buffer(3)]],
    device float* sums     [[buffer(4)]],
    constant DsNormParams& p [[buffer(5)]],
    uint2 grp              [[threadgroup_position_in_grid]],
    ushort sg              [[simdgroup_index_in_threadgroup]],
    ushort lane            [[thread_index_in_simdgroup]]
) {
    uint row = grp.y;
    if (row >= p.rows) return;
    uint tid = uint(sg) * 32u + uint(lane);
    device bfloat* hr = h + ulong(row) * p.hidden;
    const device bfloat* dr = delta + ulong(row) * p.hidden;
    device bfloat* orow = out + ulong(row) * p.hidden;

    float sq = 0.0f;
    for (uint c = tid; c < p.hidden; c += 256u) {
        float v = float(hr[c]);
        if (p.add_res != 0u) {
            v += float(dr[c]);
            hr[c] = bfloat(v);
        }
        sq = fma(v, v, sq);
    }
    threadgroup float sg_sq[8];
    float s_sg = simd_sum(sq);
    if (lane == 0u) sg_sq[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sq[lane] : 0.0f);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sq[0];

    uint n_groups = p.hidden / 64u;
    for (uint g = uint(sg); g < n_groups; g += 8u) {
        uint c0 = g * 64u + uint(lane);
        uint c1 = c0 + 32u;
        float v0 = float(hr[c0]) * inv * float(w[c0]);
        float v1 = float(hr[c1]) * inv * float(w[c1]);
        bfloat b0 = bfloat(v0);
        bfloat b1 = bfloat(v1);
        orow[c0] = b0;
        orow[c1] = b1;
        float gs = simd_sum(float(b0) + float(b1));
        if (lane == 0u && p.sums_stride != 0u) {
            sums[ulong(g) * p.sums_stride + row] = gs;
        }
    }
}

// Qwen3-style per-head QK RMSNorm (eps=1e-12) + split-half FP32 RoPE + KV store.
// Context path (is_ctx=1): qkv_in holds K (0..kv) and V (kv..2*kv), stored into ring[slot % ring_size].
// Block path   (is_ctx=0): qkv_in holds Q (0..q), K (q..q+kv), V (q+kv..q+2*kv), written to block bufs.
// Grid: threadgroups(is_ctx ? num_kv_heads : (num_heads + num_kv_heads), rows, 1) of 32 threads.
kernel void ergo_dspark_qk_rope_store(
    const device bfloat* qkv_in [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    const device float* inv_freq [[buffer(3)]],
    device bfloat* q_out        [[buffer(4)]],
    device bfloat* k_out        [[buffer(5)]],
    device bfloat* v_out        [[buffer(6)]],
    constant DsPrepParams& p    [[buffer(7)]],
    uint2 grp                   [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]]
) {
    uint idx = grp.x;
    uint row = grp.y;
    if (row >= p.rows) return;
    uint pos = p.base_pos + row;

    const device bfloat* row_ptr = qkv_in + ulong(row) * p.qkv_stride;
    if (p.is_ctx == 0u && idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * DS_HD;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * DS_HD;
        float x0 = float(src[lane]);
        float x1 = float(src[lane + 32u]);
        float x2 = float(src[lane + 64u]);
        float x3 = float(src[lane + 96u]);
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float inv = rsqrt(sq / float(DS_HD) + p.eps);
        x0 *= inv * float(q_norm[lane]);
        x1 *= inv * float(q_norm[lane + 32u]);
        x2 *= inv * float(q_norm[lane + 64u]);
        x3 *= inv * float(q_norm[lane + 96u]);
        // Split-half RoPE: (i, i+64)
        float a0 = float(pos) * inv_freq[lane];
        float a1 = float(pos) * inv_freq[lane + 32u];
        float c0 = cos(a0), s0 = sin(a0);
        float c1 = cos(a1), s1 = sin(a1);
        dst[lane]        = bfloat(x0 * c0 - x2 * s0);
        dst[lane + 32u]  = bfloat(x1 * c1 - x3 * s1);
        dst[lane + 64u]  = bfloat(x2 * c0 + x0 * s0);
        dst[lane + 96u]  = bfloat(x3 * c1 + x1 * s1);
        return;
    }

    uint kh = (p.is_ctx != 0u) ? idx : (idx - p.num_heads);
    if (kh >= p.num_kv_heads) return;
    ulong k_in_off = (p.is_ctx != 0u) ? (ulong(kh) * DS_HD) : (ulong(p.num_heads + kh) * DS_HD);
    ulong v_in_off = k_in_off + ulong(p.num_kv_heads) * DS_HD;
    const device bfloat* k_src = row_ptr + k_in_off;
    const device bfloat* v_src = row_ptr + v_in_off;

    uint slot = (p.is_ctx != 0u) ? (pos % p.ring_size) : row;
    ulong dst_off = (ulong(slot) * p.num_kv_heads + kh) * DS_HD;
    device bfloat* k_dst = k_out + dst_off;
    device bfloat* v_dst = v_out + dst_off;

    float k0 = float(k_src[lane]);
    float k1 = float(k_src[lane + 32u]);
    float k2 = float(k_src[lane + 64u]);
    float k3 = float(k_src[lane + 96u]);
    float sq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
    float inv = rsqrt(sq / float(DS_HD) + p.eps);
    k0 *= inv * float(k_norm[lane]);
    k1 *= inv * float(k_norm[lane + 32u]);
    k2 *= inv * float(k_norm[lane + 64u]);
    k3 *= inv * float(k_norm[lane + 96u]);

    float a0 = float(pos) * inv_freq[lane];
    float a1 = float(pos) * inv_freq[lane + 32u];
    float c0 = cos(a0), s0 = sin(a0);
    float c1 = cos(a1), s1 = sin(a1);
    k_dst[lane]       = bfloat(k0 * c0 - k2 * s0);
    k_dst[lane + 32u] = bfloat(k1 * c1 - k3 * s1);
    k_dst[lane + 64u] = bfloat(k2 * c0 + k0 * s0);
    k_dst[lane + 96u] = bfloat(k3 * c1 + k1 * s1);
    v_dst[lane]       = v_src[lane];
    v_dst[lane + 32u] = v_src[lane + 32u];
    v_dst[lane + 64u] = v_src[lane + 64u];
    v_dst[lane + 96u] = v_src[lane + 96u];
}

// Sliding-window context KV + bidirectional draft-block GQA FlashAttention (HD=128) + row sums.
// Grid: threadgroups(num_heads, block_rows, 1) of 128 threads (4 simdgroups).
kernel void ergo_dspark_sw_attn(
    const device bfloat* q_block [[buffer(0)]],
    const device bfloat* k_ctx   [[buffer(1)]],
    const device bfloat* v_ctx   [[buffer(2)]],
    const device bfloat* k_block [[buffer(3)]],
    const device bfloat* v_block [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    device float* sums           [[buffer(6)]],
    constant DsAttnParams& p     [[buffer(7)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.block_rows) return;
    uint kv_head = head / (p.num_heads / p.num_kv_heads);

    const device bfloat* qp = q_block + (ulong(row) * p.num_heads + head) * DS_HD;
    float q0 = float(qp[lane]) * p.scale;
    float q1 = float(qp[32u + lane]) * p.scale;
    float q2 = float(qp[64u + lane]) * p.scale;
    float q3 = float(qp[96u + lane]) * p.scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    ulong kv_stride = ulong(p.num_kv_heads) * DS_HD;
    ulong kh_off = ulong(kv_head) * DS_HD;
    uint ctx_len = (p.ctx_end > p.ctx_begin) ? (p.ctx_end - p.ctx_begin) : 0u;
    uint total_k = ctx_len + p.block_rows;

    for (uint ti = uint(sg); ti < total_k; ti += 4u) {
        const device bfloat* kp;
        const device bfloat* vp;
        if (ti < ctx_len) {
            uint slot = (p.ctx_begin + ti) % p.ring_size;
            kp = k_ctx + ulong(slot) * kv_stride + kh_off;
            vp = v_ctx + ulong(slot) * kv_stride + kh_off;
        } else {
            uint br = ti - ctx_len;
            kp = k_block + ulong(br) * kv_stride + kh_off;
            vp = v_block + ulong(br) * kv_stride + kh_off;
        }
        float score = simd_sum(fma(q0, float(kp[lane]),
                               fma(q1, float(kp[32u + lane]),
                               fma(q2, float(kp[64u + lane]),
                                   q3 * float(kp[96u + lane])))));
        float new_m = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;
        a0 = fma(a0, alpha, prob * float(vp[lane]));
        a1 = fma(a1, alpha, prob * float(vp[32u + lane]));
        a2 = fma(a2, alpha, prob * float(vp[64u + lane]));
        a3 = fma(a3, alpha, prob * float(vp[96u + lane]));
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_a[4 * DS_HD];
    if (lane == 0u) {
        sm_m[sg] = m_val;
        sm_l[sg] = l_val;
    }
    sm_a[uint(sg) * DS_HD + lane]        = a0;
    sm_a[uint(sg) * DS_HD + 32u + lane]  = a1;
    sm_a[uint(sg) * DS_HD + 64u + lane]  = a2;
    sm_a[uint(sg) * DS_HD + 96u + lane]  = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : exp(sm_m[0] - g_m);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : exp(sm_m[1] - g_m);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : exp(sm_m[2] - g_m);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : exp(sm_m[3] - g_m);
        float inv_l = 1.0f / max(w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3], 1e-20f);
        device bfloat* op = out + (ulong(row) * p.num_heads + head) * DS_HD;
        bfloat o0 = bfloat((w0 * sm_a[lane]       + w1 * sm_a[DS_HD + lane]       + w2 * sm_a[2u * DS_HD + lane]       + w3 * sm_a[3u * DS_HD + lane])       * inv_l);
        bfloat o1 = bfloat((w0 * sm_a[32u + lane] + w1 * sm_a[DS_HD + 32u + lane] + w2 * sm_a[2u * DS_HD + 32u + lane] + w3 * sm_a[3u * DS_HD + 32u + lane]) * inv_l);
        bfloat o2 = bfloat((w0 * sm_a[64u + lane] + w1 * sm_a[DS_HD + 64u + lane] + w2 * sm_a[2u * DS_HD + 64u + lane] + w3 * sm_a[3u * DS_HD + 64u + lane]) * inv_l);
        bfloat o3 = bfloat((w0 * sm_a[96u + lane] + w1 * sm_a[DS_HD + 96u + lane] + w2 * sm_a[2u * DS_HD + 96u + lane] + w3 * sm_a[3u * DS_HD + 96u + lane]) * inv_l);
        op[lane]       = o0;
        op[32u + lane] = o1;
        op[64u + lane] = o2;
        op[96u + lane] = o3;
        if (p.sums_stride != 0u) {
            float s0 = simd_sum(float(o0) + float(o1));
            float s1 = simd_sum(float(o2) + float(o3));
            if (lane == 0u) {
                uint g0 = head * 2u;
                sums[ulong(g0) * p.sums_stride + row] = s0;
                sums[ulong(g0 + 1u) * p.sums_stride + row] = s1;
            }
        }
    }
}

// Fused SwiGLU on concatenated [gate, up] -> out[rows, inter] + per-64-group sums.
// Grid: threadgroups(inter / 64, rows, 1) of 32 threads.
kernel void ergo_dspark_swiglu_sums(
    const device bfloat* gu [[buffer(0)]],
    device bfloat* out      [[buffer(1)]],
    device float* sums      [[buffer(2)]],
    constant DsSwigluParams& p [[buffer(3)]],
    uint2 grp               [[threadgroup_position_in_grid]],
    ushort lane             [[thread_index_in_simdgroup]]
) {
    uint g = grp.x;
    uint row = grp.y;
    if (row >= p.rows) return;
    const device bfloat* g_ptr = gu + ulong(row) * (2u * p.inter) + ulong(g) * 64u;
    const device bfloat* u_ptr = g_ptr + p.inter;
    device bfloat* o_ptr = out + ulong(row) * p.inter + ulong(g) * 64u;

    float g0 = float(g_ptr[lane]);
    float g1 = float(g_ptr[lane + 32u]);
    float u0 = float(u_ptr[lane]);
    float u1 = float(u_ptr[lane + 32u]);
    bfloat b0 = bfloat((g0 / (1.0f + exp(-g0))) * u0);
    bfloat b1 = bfloat((g1 / (1.0f + exp(-g1))) * u1);
    o_ptr[lane] = b0;
    o_ptr[lane + 32u] = b1;
    if (p.sums_stride != 0u) {
        float s = simd_sum(float(b0) + float(b1));
        if (lane == 0u) sums[ulong(g) * p.sums_stride + row] = s;
    }
}

// Residual add h += delta (final MLP residual before final_norm).
// Grid: threads(rows * hidden) of 256.
kernel void ergo_dspark_add_bf16(
    device bfloat* h           [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    constant uint& count       [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid < count) h[gid] = bfloat(float(h[gid]) + float(delta[gid]));
}

// VanillaMarkov sequential argmax stage 1: argmax_v(base_logits[step, v] + dot(w2[v], w1[prev])).
// Grid: threadgroups(chunks, 1, 1) of 256 threads (1024 vocab entries per threadgroup).
kernel void ergo_dspark_markov_argmax_stage1(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* mw1         [[buffer(1)]],
    const device bfloat* mw2         [[buffer(2)]],
    const device uint* prop_toks     [[buffer(3)]],
    device float* chunk_vals         [[buffer(4)]],
    device uint* chunk_idxs          [[buffer(5)]],
    constant DsMarkovParams& p       [[buffer(6)]],
    uint grp                         [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint tid = uint(sg) * 32u + uint(lane);
    threadgroup float tg_w1[512];
    uint prev = prop_toks[p.step_idx];
    const device bfloat* w1r = mw1 + ulong(prev) * p.rank;
    for (uint r = tid; r < p.rank; r += 256u) tg_w1[r] = float(w1r[r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    const device bfloat* row_lg = base_logits + ulong(p.step_idx) * p.vocab;
    uint base_v = grp * 1024u + tid;
    for (uint k = 0u; k < 4u; ++k) {
        uint v = base_v + k * 256u;
        if (v < p.vocab) {
            const device bfloat* w2r = mw2 + ulong(v) * p.rank;
            float dot = 0.0f;
            for (uint r = 0u; r < p.rank; ++r) dot = fma(float(w2r[r]), tg_w1[r], dot);
            float s = float(row_lg[v]) + dot;
            if (s > best_v || (s == best_v && v < best_i)) {
                best_v = s;
                best_i = v;
            }
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (ushort off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            chunk_vals[grp] = v;
            chunk_idxs[grp] = idx;
        }
    }
}

// VanillaMarkov sequential argmax stage 2: writes winning token id into prop_toks[step_idx + 1].
// Grid: threadgroups(1, 1, 1) of 256 threads.
kernel void ergo_dspark_markov_argmax_stage2(
    const device float* chunk_vals [[buffer(0)]],
    const device uint* chunk_idxs  [[buffer(1)]],
    device uint* prop_toks         [[buffer(2)]],
    constant DsMarkovParams& p     [[buffer(3)]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint tid = uint(sg) * 32u + uint(lane);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint c = tid; c < p.chunks; c += 256u) {
        float v = chunk_vals[c];
        uint idx = chunk_idxs[c];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (ushort off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) prop_toks[p.step_idx + 1u] = idx;
    }
}

// DSpark confidence head: sigmoid(dot(w[:H], h) + dot(w[H:], markov_w1[prev]) + bias).
// Grid: threadgroups(1, rows, 1) of 256 threads (rows = block_size - 1 masked positions).
kernel void ergo_dspark_confidence(
    const device bfloat* h       [[buffer(0)]],
    const device bfloat* conf_w  [[buffer(1)]],
    const device bfloat* mw1     [[buffer(2)]],
    const device uint* prev_toks [[buffer(3)]],
    device float* out_conf       [[buffer(4)]],
    constant DsConfParams& p     [[buffer(5)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint row = grp.y;
    if (row >= p.rows) return;
    uint tid = uint(sg) * 32u + uint(lane);
    const device bfloat* hr = h + ulong(row) * p.hidden;

    float acc = 0.0f;
    for (uint c = tid; c < p.hidden; c += 256u) {
        acc = fma(float(hr[c]), float(conf_w[c]), acc);
    }
    if (p.has_markov != 0u) {
        const device bfloat* w1r = mw1 + ulong(prev_toks[row]) * p.markov_rank;
        for (uint m = tid; m < p.markov_rank; m += 256u) {
            acc = fma(float(w1r[m]), float(conf_w[p.hidden + m]), acc);
        }
    }
    threadgroup float sg_sum[8];
    float s_sg = simd_sum(acc);
    if (lane == 0u) sg_sum[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sum[lane] : 0.0f) + p.bias;
        if (lane == 0u) out_conf[row] = 1.0f / (1.0f + exp(-tot));
    }
}
