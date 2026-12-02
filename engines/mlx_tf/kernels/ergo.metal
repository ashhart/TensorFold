// Amazon-FMR/Ergo (ErgoForCausalLM) Native Apple Silicon Metal 3.1+ Kernels.
//
// Matches ERGO_TENSORFOLD_SPEC.md & vLLM#71117 1:1:
//   - FP32 residual stream from tok_embeddings through all 64 layers
//   - rms_norm_eps = 1e-12 across every RMSNorm
//   - Gated spherical residual with numerically stable large-scale branch (s < 1 vs s >= 1)
//   - Per-head QK RMSNorm (BF16-rounded) + interleaved-pair (2i, 2i+1) FP32 RoPE (theta=1e6)
//     for local layers ((l+1)%4 != 0, window=512) and NoPE for global layers ((l+1)%4 == 0)
//   - FP32 sigmoid + router_bias top-8 router with routed_scaling_factor = 2*sqrt(2)
//   - Exact bf16(relu(f32(x))^2) activation for Layer 0 dense FFN and shared experts
//   - Per-expert output RMSNorm (eps=1e-12, BF16-rounded) BEFORE FP32-accumulated top-8 sum
#include <metal_stdlib>
using namespace metal;

#define ERGO_UNROLL _Pragma("clang loop unroll(full)")

// Numerically stable spherical residual gate coefficients:
//   alpha = sigmoid(s)
//   beta  = sqrt(1 - alpha^2)                for s < 1
//         = alpha * sqrt(2*exp(-s) + exp(-2s)) for s >= 1
inline float2 ergo_spherical_coefs(float s) {
    float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s)))
                            : (exp(s) / (1.0f + exp(s)));
    float res_coef;
    if (s < 1.0f) {
        res_coef = sqrt(max(1.0f - sig * sig, 0.0f));
    } else {
        float es = exp(-s);
        res_coef = sig * sqrt(fma(2.0f, es, es * es));
    }
    return float2(sig, res_coef);
}

inline float ergo_tg_sum_256(float partial, threadgroup float* sg_buf, ushort sg, ushort lane) {
    float s = simd_sum(partial);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) sg_buf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_buf[0];
}

// ============================================================================
// 1. Token Embedding Lookup (F32/BF16/F16) -> FP32 Residual + Layer-0 RMSNorm -> BF16
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoEmbedParams {
    uint  rows;
    uint  hidden;
    uint  embed_dtype; // 0 = bf16, 1 = f16, 2 = f32
    float eps;         // 1e-12
};

inline float ergo_load_embed(const device uchar* base, ulong idx, uint dtype) {
    if (dtype == 2u) return ((const device float*)base)[idx];
    if (dtype == 1u) return float(((const device half*)base)[idx]);
    return float(((const device bfloat*)base)[idx]);
}

kernel void ergo_embed_norm_f32_bf16(
    const device uint* tokens      [[buffer(0)]],
    const device uchar* embed_w    [[buffer(1)]],
    const device float* norm0_w    [[buffer(2)]],
    device float* residual_out     [[buffer(3)]],
    device bfloat* h_out           [[buffer(4)]],
    constant ErgoEmbedParams& p    [[buffer(5)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint tok = tokens[row];
    uint H = p.hidden;
    ulong tok_base = ulong(tok) * H;
    device float* r_dst = residual_out + ulong(row) * H;
    device bfloat* h_dst = h_out + ulong(row) * H;

    float sq = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float v = ergo_load_embed(embed_w, tok_base + c, p.embed_dtype);
        r_dst[c] = v;
        sq = fma(v, v, sq);
    }
    threadgroup float sg_buf[8];
    float total_sq = ergo_tg_sum_256(sq, sg_buf, sg, lane);
    float inv_rms = rsqrt(total_sq / float(H) + p.eps);

    for (uint c = uint(tid); c < H; c += 256u) {
        h_dst[c] = bfloat(r_dst[c] * inv_rms * norm0_w[c]);
    }
}

// ============================================================================
// 2. Exact Fused Sublayer Boundary: ergo_residual_norm_f32_bf16
//    1. Optional shared expert RMSNorm (eps=1e-12, BF16) + BF16 add to branch
//    2. post_norm (FP32 RMSNorm, eps=1e-12)
//    3. Gated spherical residual -> FP32 residual_out (in-place)
//    4. Optional next_norm (FP32 RMSNorm, eps=1e-12) -> BF16 next_input
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoResidualNormParams {
    uint  rows;
    uint  hidden;
    uint  has_shared;    // 1 on MoE FFN boundary, 0 on Attention / L0 dense boundary
    uint  has_next_norm; // 1 to write bf16 next_input
    float eps;           // 1e-12
    uint  pad0;
};

kernel void ergo_residual_norm_f32_bf16(
    const device bfloat* branch       [[buffer(0)]],
    const device bfloat* shared       [[buffer(1)]],
    const device float* shared_scale  [[buffer(2)]],
    const device float* post_w        [[buffer(3)]],
    const device float* res_scale     [[buffer(4)]],
    const device float* next_w        [[buffer(5)]],
    device float* residual            [[buffer(6)]],
    device bfloat* next_input         [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    ulong row_off = ulong(row) * H;

    const device bfloat* br = branch + row_off;
    const device bfloat* sh = shared + row_off;
    device float* res = residual + row_off;
    device bfloat* nxt = next_input + row_off;

    threadgroup float sg_buf[8];

    // Step 1: Optional shared expert RMSNorm -> BF16 round -> BF16 add with branch
    float inv_s = 0.0f;
    if (p.has_shared != 0u) {
        float sq_s = 0.0f;
        for (uint c = uint(tid); c < H; c += 256u) {
            float sv = float(sh[c]);
            sq_s = fma(sv, sv, sq_s);
        }
        float tot_s = ergo_tg_sum_256(sq_s, sg_buf, sg, lane);
        inv_s = rsqrt(tot_s / float(H) + p.eps);
    }

    // Step 2: Sum of squares for post_norm on (combined) BF16 branch
    float sq_b = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float b_val = float(br[c]);
        if (p.has_shared != 0u) {
            bfloat s_norm = bfloat(float(sh[c]) * inv_s * shared_scale[c]);
            bfloat b_comb = bfloat(b_val + float(s_norm));
            b_val = float(b_comb);
        }
        sq_b = fma(b_val, b_val, sq_b);
    }
    float tot_b = ergo_tg_sum_256(sq_b, sg_buf, sg, lane);
    float inv_b = rsqrt(tot_b / float(H) + p.eps);

    // Step 3: post_norm -> gated spherical residual -> FP32 residual_out + sq for next_norm
    float sq_r = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float b_val = float(br[c]);
        if (p.has_shared != 0u) {
            bfloat s_norm = bfloat(float(sh[c]) * inv_s * shared_scale[c]);
            bfloat b_comb = bfloat(b_val + float(s_norm));
            b_val = float(b_comb);
        }
        float b_norm = b_val * inv_b * post_w[c];
        float2 coefs = ergo_spherical_coefs(res_scale[c]);
        float r_new = fma(coefs.x, b_norm, coefs.y * res[c]);
        res[c] = r_new;
        sq_r = fma(r_new, r_new, sq_r);
    }

    // Step 4: Optional next_norm -> BF16 next_input
    if (p.has_next_norm != 0u) {
        float tot_r = ergo_tg_sum_256(sq_r, sg_buf, sg, lane);
        float inv_r = rsqrt(tot_r / float(H) + p.eps);
        for (uint c = uint(tid); c < H; c += 256u) {
            nxt[c] = bfloat(res[c] * inv_r * next_w[c]);
        }
    }
}

// ============================================================================
// 3. Per-Head QK RMSNorm (eps=1e-12, BF16-rounded) + Interleaved-Pair (2i, 2i+1)
//    FP32 RoPE (theta=1e6) for local layers, or NoPE for global layers.
//    Supports ring-buffer KV slots (pos % 512) for local layers and linear slots for global!
//    Grid: threadgroups(num_heads + num_kv_heads, rows, 1) of 32 threads (1 simdgroup/head).
// ============================================================================
struct ErgoQkRopeParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  head_dim;
    uint  qkv_stride;
    uint  use_rope;      // 1 for local layers ((l+1)%4 != 0), 0 for global NoPE layers
    uint  ring_size;     // 512 for local sliding-window ring buffer, 0 for linear global cache
    float eps;           // 1e-12
    float qk_scale;      // global layers: bf16(sqrt(global_attention_scale)), Q and K each times it in bf16; 0: none
};

kernel void ergo_qk_norm_interleaved_rope(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device float* inv_freq   [[buffer(3)]],
    const device uint* positions   [[buffer(4)]],
    const device uint* kv_slots    [[buffer(5)]],
    device bfloat* q_out           [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]],
    device bfloat* v_cache         [[buffer(8)]],
    constant ErgoQkRopeParams& p   [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    float pos = float(positions[row]);
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * hd;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * hd;

        float sq = 0.0f;
        for (uint i = uint(lane); i < half_hd; i += 32u) {
            float a = float(src[2u * i]);
            float b = float(src[2u * i + 1u]);
            sq = fma(a, a, fma(b, b, sq));
        }
        float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

        for (uint i = uint(lane); i < half_hd; i += 32u) {
            // BF16-rounded QK RMSNorm before optional interleaved FP32 RoPE
            float a = float(bfloat(float(src[2u * i])      * inv * q_norm[2u * i]));
            float b = float(bfloat(float(src[2u * i + 1u]) * inv * q_norm[2u * i + 1u]));
            if (p.use_rope != 0u) {
                float angle = pos * inv_freq[i];
                float c = float(bfloat(cos(angle))), s = float(bfloat(sin(angle))); // bf16, as the reference
                float ra = a * c - b * s;
                float rb = a * s + b * c;
                a = ra;
                b = rb;
            }
            dst[2u * i]      = p.qk_scale != 0.0f ? bfloat(float(bfloat(a)) * p.qk_scale) : bfloat(a);
            dst[2u * i + 1u] = p.qk_scale != 0.0f ? bfloat(float(bfloat(b)) * p.qk_scale) : bfloat(b);
        }
        return;
    }

    uint kh = idx - p.num_heads;
    uint raw_slot = kv_slots[row];
    uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;

    ulong k_off = ulong(p.num_heads + kh) * hd;
    ulong v_off = ulong(p.num_heads + p.num_kv_heads + kh) * hd;
    const device bfloat* k_src = row_ptr + k_off;
    const device bfloat* v_src = row_ptr + v_off;

    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * hd;
    device bfloat* k_dst = k_cache + cache_base;
    device bfloat* v_dst = v_cache + cache_base;

    float sq = 0.0f;
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(k_src[2u * i]);
        float b = float(k_src[2u * i + 1u]);
        sq = fma(a, a, fma(b, b, sq));
    }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(bfloat(float(k_src[2u * i])      * inv * k_norm[2u * i]));
        float b = float(bfloat(float(k_src[2u * i + 1u]) * inv * k_norm[2u * i + 1u]));
        if (p.use_rope != 0u) {
            float angle = pos * inv_freq[i];
            float c = float(bfloat(cos(angle))), s = float(bfloat(sin(angle))); // bf16, as the reference
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            a = ra;
            b = rb;
        }
        k_dst[2u * i]      = p.qk_scale != 0.0f ? bfloat(float(bfloat(a)) * p.qk_scale) : bfloat(a);
        k_dst[2u * i + 1u] = p.qk_scale != 0.0f ? bfloat(float(bfloat(b)) * p.qk_scale) : bfloat(b);
        v_dst[2u * i]      = v_src[2u * i];
        v_dst[2u * i + 1u] = v_src[2u * i + 1u];
    }
}

// ============================================================================
// 4. Ergo Hybrid Local (512-tok Ring Buffer) / Global Causal Flash GQA (HD=128)
//    Grid: threadgroups(num_heads, rows, 1) of 128 threads (4 simdgroups).
// ============================================================================
struct ErgoAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;      // 512 for local ring buffer, 0 for linear global cache
    uint  sliding_window; // 512 for local layers, 0 for global full causal
    float scale;          // 1/sqrt(128) (* global_attention_scale for global)
};

kernel void ergo_flash_attn(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant ErgoAttnParams& p   [[buffer(5)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * H128;

    float q0 = float(q_ptr[lane]) * p.scale;
    float q1 = float(q_ptr[32u + lane]) * p.scale;
    float q2 = float(q_ptr[64u + lane]) * p.scale;
    float q3 = float(q_ptr[96u + lane]) * p.scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    ulong kv_stride = ulong(p.num_kv_heads) * H128;
    ulong kh_off = ulong(kv_head) * H128;
    uint total_seq = seq_lens[row];
    uint sw_start = (p.sliding_window != 0u && total_seq > p.sliding_window)
        ? (total_seq - p.sliding_window) : 0u;
    uint t_first = uint(sg);
    if (t_first < sw_start) t_first += ((sw_start - t_first + 3u) & ~3u);

    for (uint t = t_first; t < total_seq; t += 4u) {
        uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
        const device bfloat* kp = k_cache + ulong(slot) * kv_stride + kh_off;
        float dot_part = fma(q0, float(kp[lane]),
                         fma(q1, float(kp[32u + lane]),
                         fma(q2, float(kp[64u + lane]),
                             q3 * float(kp[96u + lane]))));
        float score = simd_sum(dot_part);
        float new_m = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device bfloat* vp = v_cache + ulong(slot) * kv_stride + kh_off;
        a0 = fma(a0, alpha, prob * float(vp[lane]));
        a1 = fma(a1, alpha, prob * float(vp[32u + lane]));
        a2 = fma(a2, alpha, prob * float(vp[64u + lane]));
        a3 = fma(a3, alpha, prob * float(vp[96u + lane]));
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][H128];

    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_acc[sg][lane]       = a0;
    tg_acc[sg][32u + lane] = a1;
    tg_acc[sg][64u + lane] = a2;
    tg_acc[sg][96u + lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float w[4];
    float gl = 0.0f;
    ERGO_UNROLL for (uint s = 0u; s < 4u; ++s) {
        w[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
        gl += tg_l[s] * w[s];
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    device bfloat* out_ptr = out + (ulong(row) * p.num_heads + head) * H128;
    ERGO_UNROLL for (uint q = 0u; q < 4u; ++q) {
        uint idx = q * 32u + uint(lane);
        float o = 0.0f;
        ERGO_UNROLL for (uint s = 0u; s < 4u; ++s) {
            o = fma(tg_acc[s][idx], w[s], o);
        }
        out_ptr[idx] = bfloat(o * inv_l);
    }
}

// ============================================================================
// 5. Fused Ergo Sigmoid + Router-Bias Top-K Router
//    Computes FP32 logits from gate_kernel_T [E, H] (transposed on load),
//    probs = sigmoid(logits), sel_scores = probs + router_bias, top_k selection,
//    and renormalization * routed_scaling_factor (2.8284271247461903 = 2*sqrt(2)).
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoRouterParams {
    uint  rows;
    uint  hidden;
    uint  n_experts;             // <= ERGO_MAX_ROUTER_EXPERTS (256 for Ergo)
    uint  top_k;                 // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    uint  has_bias;              // 1 for Ergo router_bias
    float routed_scaling_factor; // 2.8284271247461903
};

kernel void ergo_sigmoid_topk_router(
    const device bfloat* X              [[buffer(0)]],
    const device bfloat* gate_kernel_T  [[buffer(1)]],
    const device float* router_bias     [[buffer(2)]],
    device uint* out_ids                [[buffer(3)]],
    device float* out_weights           [[buffer(4)]],
    constant ErgoRouterParams& p        [[buffer(5)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;

    threadgroup float probs_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float score_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    const device bfloat* x_row = X + ulong(row) * p.hidden;
    uint k4 = p.hidden >> 2;
    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)x_row;

    // 1. FP32 logits = X[row] @ gate_kernel_T^T -> sigmoid + bias
    for (uint e = uint(sg); e < p.n_experts; e += 8u) {
        const device vec<bfloat, 4>* w4 = (const device vec<bfloat, 4>*)(gate_kernel_T + ulong(e) * p.hidden);
        float4 acc = float4(0.0f);
        for (uint i = uint(lane); i < k4; i += 32u) {
            acc = fma(float4(x4[i]), float4(w4[i]), acc);
        }
        float logit = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) {
            float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                         : (exp(logit) / (1.0f + exp(logit)));
            probs_s[e] = prob;
            score_s[e] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact deterministic top-k selection by sel_scores (tie-break: lower expert id)
    threadgroup uint  sel_idx[ERGO_MAX_ROUTER_TOPK];
    threadgroup float sel_prob[ERGO_MAX_ROUTER_TOPK];

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < p.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Simdgroup argmax reduction
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sg_v[0];
            uint  gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                }
            }
            sel_idx[k]  = gi;
            sel_prob[k] = probs_s[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Renormalize selected probabilities & apply routed_scaling_factor (2*sqrt(2))
    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = float(bfloat(sel_prob[k] * scale)); // to bf16 and back, as the reference (:405)
        }
    }
}

// ============================================================================
// 6. Exact ReLU^2 Activation: bf16(relu(f32(x))^2) (Layer 0 dense & shared expert)
//    Grid: threads(count, 1, 1) of 256 threads. Supports in-place (in == out).
// ============================================================================
kernel void ergo_relu2_bf16(
    const device bfloat* in  [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float v = float(in[tid]);
    float r = max(v, 0.0f);
    out[tid] = bfloat(r * r);
}

// ============================================================================
// 7. Standalone Per-Expert Output RMSNorm (eps=1e-12, BF16-rounded) + Weighted Sum
//    - ergo_expert_rmsnorm_weighted_sum     : for BF16 expert outputs [rows, top_k, H]
//    - ergo_expert_rmsnorm_weighted_sum_f32 : for FP32 expert outputs [rows, top_k, H]
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoExpertCombineParams {
    uint  rows;
    uint  hidden;
    uint  top_k;   // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    float eps;     // 1e-12
};

kernel void ergo_expert_rmsnorm_weighted_sum(
    const device bfloat* expert_out        [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    // Each simdgroup computes inv_rms for expert slots sg, sg+8, ... in parallel!
    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device bfloat* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = float(yk[c]);
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = float(expert_out[(ulong(row) * p.top_k + k) * H + c]);
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

kernel void ergo_expert_rmsnorm_weighted_sum_f32(
    const device float* expert_out         [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device float* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = yk[c];
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = expert_out[(ulong(row) * p.top_k + k) * H + c];
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

// ============================================================================
// 8. FP32 Residual -> BF16 Aux Hidden State Capture (for Ergo-dspark drafter)
// ============================================================================
kernel void ergo_f32_to_bf16(
    const device float* in   [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    out[tid] = bfloat(in[tid]);
}
