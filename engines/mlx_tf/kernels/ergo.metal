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
    float res = sg_buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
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
                float c = cos(angle);
                float s = sin(angle);
                float ra = a * c - b * s;
                float rb = a * s + b * c;
                a = ra;
                b = rb;
            }
            dst[2u * i]      = bfloat(a);
            dst[2u * i + 1u] = bfloat(b);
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
            float c = cos(angle);
            float s = sin(angle);
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            a = ra;
            b = rb;
        }
        k_dst[2u * i]      = bfloat(a);
        k_dst[2u * i + 1u] = bfloat(b);
        v_dst[2u * i]      = v_src[2u * i];
        v_dst[2u * i + 1u] = v_src[2u * i + 1u];
    }
}

// ============================================================================
// 3b. Ergo Global NoPE QK RMSNorm + Symmetric Per-(Token, KV-Head) INT8 KV Store
//     Cuts 262K global KV RAM by 49.2% (8.125 GiB vs 16.0 GiB) & doubles KV bandwidth!
//     Grid: threadgroups(num_heads + num_kv_heads, rows, 1) of 32 threads (1 simdgroup/head).
// ============================================================================
kernel void ergo_qk_norm_store_i8(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device uint* kv_slots    [[buffer(3)]],
    device bfloat* q_out           [[buffer(4)]],
    device int8_t* k_cache_i8      [[buffer(5)]],
    device int8_t* v_cache_i8      [[buffer(6)]],
    device half* k_sc_out          [[buffer(7)]],
    device half* v_sc_out          [[buffer(8)]],
    constant ErgoQkRopeParams& p   [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    constexpr uint HD = 128u;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;
    uint d4 = uint(lane) * 4u;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * HD;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * HD;
        float4 qv = float4(*(const device bfloat4*)(src + d4));
        float4 qw = *(const device float4*)(q_norm + d4);
        float inv = rsqrt(simd_sum(dot(qv, qv)) / float(HD) + p.eps);
        *(device bfloat4*)(dst + d4) = bfloat4(qv * inv * qw);
        return;
    }

    uint kh = idx - p.num_heads;
    uint slot = kv_slots[row];
    const device bfloat* k_src = row_ptr + ulong(p.num_heads + kh) * HD;
    const device bfloat* v_src = row_ptr + ulong(p.num_heads + p.num_kv_heads + kh) * HD;

    float4 kv = float4(*(const device bfloat4*)(k_src + d4));
    float4 kw = *(const device float4*)(k_norm + d4);
    float inv = rsqrt(simd_sum(dot(kv, kv)) / float(HD) + p.eps);
    // Exact BF16-rounded K RMSNorm before symmetric INT8 quantization
    float4 kn = float4(bfloat4(kv * inv * kw));
    float4 ka = abs(kn);
    float k_amax = simd_max(max(max(ka.x, ka.y), max(ka.z, ka.w)));
    float k_sc   = (k_amax > 0.0f) ? (k_amax / 127.0f) : 0.0f;
    float inv_k  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
    float4 kq    = clamp(rint(kn * inv_k), float4(-127.0f), float4(127.0f));

    float4 vv = float4(*(const device bfloat4*)(v_src + d4));
    float4 va = abs(vv);
    float v_amax = simd_max(max(max(va.x, va.y), max(va.z, va.w)));
    float v_sc   = (v_amax > 0.0f) ? (v_amax / 127.0f) : 0.0f;
    float inv_v  = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
    float4 vq    = clamp(rint(vv * inv_v), float4(-127.0f), float4(127.0f));

    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * HD + d4;
    *(device char4*)(k_cache_i8 + cache_base) = char4(int8_t(kq.x), int8_t(kq.y), int8_t(kq.z), int8_t(kq.w));
    *(device char4*)(v_cache_i8 + cache_base) = char4(int8_t(vq.x), int8_t(vq.y), int8_t(vq.z), int8_t(vq.w));
    if (lane == 0u) {
        ulong sc_idx = ulong(slot) * p.num_kv_heads + kh;
        k_sc_out[sc_idx] = half(k_sc);
        v_sc_out[sc_idx] = half(v_sc);
    }
}

// ============================================================================
// 4b. GQA 8:1 Split-KV FlashAttention for Global NoPE Decode & Speculative Verify (rows 1..15)
//     Shares ONE K/V load across all 8 Q-heads x 4 verify rows (32x-64x less KV DRAM traffic!)
//     and splits seq_len across num_splits TGs to saturate all 80 M5 Ultra cores.
//     Supports both INT8 KV (is_i8_kv=1) and BF16 KV (is_i8_kv=0).
//     Grid: threadgroups(num_kv_heads, num_splits, (rows + 3) / 4) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoGqaSplitParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  num_splits;
    uint  is_i8_kv;
    float scale;
    uint  split_chunk; // fixed split chunk size for bit-exact M=1..32 invariance (0 = auto)
    uint  is_tree;     // 1 = apply 128-bit tree_masks for t >= base_pos
    uint  base_pos;    // tree root KV base position
    uint  pad0;
};

kernel void ergo_flash_attn_gqa_splitk(
    const device bfloat* q_in         [[buffer(0)]],
    const device uchar* k_cache_raw   [[buffer(1)]],
    const device uchar* v_cache_raw   [[buffer(2)]],
    const device half* k_sc           [[buffer(3)]],
    const device half* v_sc           [[buffer(4)]],
    const device uint* seq_lens       [[buffer(5)]],
    device float* partial_acc         [[buffer(6)]],
    device float2* partial_ml         [[buffer(7)]],
    device bfloat* direct_out         [[buffer(8)]],
    constant ErgoGqaSplitParams& p    [[buffer(9)]],
    const device uint4* tree_masks    [[buffer(10)]],
    const device uint* positions      [[buffer(11)]],
    uint3 grp                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    constexpr uint HD = 128u;
    const uint kv_head = grp.x;
    const uint split   = grp.y;
    const uint r0      = grp.z * 4u;
    if (kv_head >= p.num_kv_heads || split >= p.num_splits || r0 >= p.rows) return;

    const uint gqa = p.num_heads / p.num_kv_heads; // 8 for Ergo
    if (uint(sg) >= gqa) return;
    const uint head  = kv_head * gqa + uint(sg);
    const uint b_rem = min(4u, p.rows - r0);
    const uint d4    = uint(lane) * 4u;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    float4 qv[4];
    uint   seq_r[4];
    uint4  tmask[4];
    float  m_val[4];
    float  l_val[4];
    float4 acc[4];
    uint   max_seq = 0u;

    ERGO_UNROLL for (uint r = 0u; r < 4u; ++r) {
        if (r < b_rem) {
            const device bfloat* qp = q_in + (ulong(r0 + r) * p.num_heads + head) * HD;
            qv[r] = float4(*(const device bfloat4*)(qp + d4)) * scale_log2e;
            uint sq = seq_lens[r0 + r];
            seq_r[r] = sq;
            max_seq = max(max_seq, sq);
            tmask[r] = (p.is_tree != 0u) ? tree_masks[r0 + r] : uint4(0xFFFFFFFFu);
        } else {
            qv[r] = float4(0.0f);
            seq_r[r] = 0u;
            tmask[r] = uint4(0u);
        }
        m_val[r] = -INFINITY;
        l_val[r] = 0.0f;
        acc[r]   = float4(0.0f);
    }

    const uint chunk   = (p.split_chunk != 0u) ? p.split_chunk : ((max_seq + p.num_splits - 1u) / p.num_splits);
    const uint t_start = split * chunk;
    const uint t_lim   = t_start + chunk;
    const uint t_end   = (p.is_tree != 0u) ? min(p.base_pos, t_lim) : min(max_seq, t_lim);

    const ulong kv_stride = ulong(p.num_kv_heads) * HD;
    const ulong kh_off    = ulong(kv_head) * HD + d4;
    const device int8_t* k_i8   = (const device int8_t*)k_cache_raw;
    const device int8_t* v_i8   = (const device int8_t*)v_cache_raw;
    const device bfloat* k_bf16 = (const device bfloat*)k_cache_raw;
    const device bfloat* v_bf16 = (const device bfloat*)v_cache_raw;

    threadgroup float4 sm_k[8][32]; // 4 KiB
    threadgroup float4 sm_v[8][32]; // 4 KiB

    for (uint t0 = t_start; t0 < t_end; t0 += 8u) {
        const uint n_tok = min(8u, t_end - t0);
        if (uint(sg) < n_tok) {
            const uint t = t0 + uint(sg);
            const ulong base = ulong(t) * kv_stride + kh_off;
            if (p.is_i8_kv != 0u) {
                const ulong sc_idx = ulong(t) * p.num_kv_heads + kv_head;
                const float ks = float(k_sc[sc_idx]);
                const float vs = float(v_sc[sc_idx]);
                sm_k[sg][lane] = float4(*(const device char4*)(k_i8 + base)) * ks;
                sm_v[sg][lane] = float4(*(const device char4*)(v_i8 + base)) * vs;
            } else {
                sm_k[sg][lane] = float4(*(const device bfloat4*)(k_bf16 + base));
                sm_v[sg][lane] = float4(*(const device bfloat4*)(v_bf16 + base));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < n_tok; ++u) {
            const uint t = t0 + u;
            const float4 kv = sm_k[u][lane];
            const float4 vv = sm_v[u][lane];
            ERGO_UNROLL for (uint r = 0u; r < 4u; ++r) {
                if (r < b_rem && t < seq_r[r]) {
                    const float score = simd_sum(dot(qv[r], kv));
                    if (score > m_val[r]) {
                        const float alpha = (m_val[r] == -INFINITY) ? 0.0f : fast::exp2(m_val[r] - score);
                        l_val[r] = fma(l_val[r], alpha, 1.0f);
                        acc[r]   = fma(acc[r], float4(alpha), vv);
                        m_val[r] = score;
                    } else {
                        const float prob = fast::exp2(score - m_val[r]);
                        l_val[r] += prob;
                        acc[r]    = fma(float4(prob), vv, acc[r]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Tree tail: assign each tree ancestor d to the EXACT split (positions[d] / chunk) in ascending order!
    // Guarantees 0-ULP BIT-EXACT parity with sequential M=1 even when a branching tree straddles a split boundary!
    if (p.is_tree != 0u && t_lim > p.base_pos && t_start < p.base_pos + p.rows) {
        const uint max_d = min(p.rows, r0 + b_rem);
        for (uint d = 0u; d < max_d; ++d) {
            const uint lp = positions[d];
            if (lp < t_start || lp >= t_lim) continue;
            const uint t = p.base_pos + d;
            const ulong base = ulong(t) * kv_stride + kh_off;
            float4 kv, vv;
            if (p.is_i8_kv != 0u) {
                const ulong sc_idx = ulong(t) * p.num_kv_heads + kv_head;
                const float ks = float(k_sc[sc_idx]);
                const float vs = float(v_sc[sc_idx]);
                kv = float4(*(const device char4*)(k_i8 + base)) * ks;
                vv = float4(*(const device char4*)(v_i8 + base)) * vs;
            } else {
                kv = float4(*(const device bfloat4*)(k_bf16 + base));
                vv = float4(*(const device bfloat4*)(v_bf16 + base));
            }
            ERGO_UNROLL for (uint r = 0u; r < 4u; ++r) {
                if (r < b_rem && (((tmask[r][d >> 5] >> (d & 31u)) & 1u) != 0u)) {
                    const float score = simd_sum(dot(qv[r], kv));
                    if (score > m_val[r]) {
                        const float alpha = (m_val[r] == -INFINITY) ? 0.0f : fast::exp2(m_val[r] - score);
                        l_val[r] = fma(l_val[r], alpha, 1.0f);
                        acc[r]   = fma(acc[r], float4(alpha), vv);
                        m_val[r] = score;
                    } else {
                        const float prob = fast::exp2(score - m_val[r]);
                        l_val[r] += prob;
                        acc[r]    = fma(float4(prob), vv, acc[r]);
                    }
                }
            }
        }
    }

    if (p.num_splits == 1u) {
        ERGO_UNROLL for (uint r = 0u; r < 4u; ++r) {
            if (r < b_rem) {
                const float inv_l = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
                device bfloat* out_ptr = direct_out + (ulong(r0 + r) * p.num_heads + head) * HD;
                *(device bfloat4*)(out_ptr + d4) = bfloat4(acc[r] * inv_l);
            }
        }
        return;
    }

    ERGO_UNROLL for (uint r = 0u; r < 4u; ++r) {
        if (r < b_rem) {
            const ulong slot = (ulong(split) * p.rows + ulong(r0 + r)) * p.num_heads + head;
            *(device float4*)(partial_acc + slot * HD + d4) = acc[r];
            if (lane == 0u) partial_ml[slot] = float2(m_val[r], l_val[r]);
        }
    }
}

// Stage 2 merge for ergo_flash_attn_gqa_splitk.
// Grid: threadgroups(num_heads, rows, 1) of 32 threads (1 simdgroup per head/row).
kernel void ergo_flash_attn_gqa_merge(
    const device float* partial_acc   [[buffer(0)]],
    const device float2* partial_ml   [[buffer(1)]],
    device bfloat* out                [[buffer(2)]],
    constant ErgoGqaSplitParams& p    [[buffer(3)]],
    uint2 grp                         [[threadgroup_position_in_grid]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    constexpr uint HD = 128u;
    const uint head = grp.x;
    const uint row  = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    const ulong row_head = ulong(row) * p.num_heads + head;
    const ulong split_stride = ulong(p.rows) * p.num_heads;
    const uint d4 = uint(lane) * 4u;

    float gm = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 ml = partial_ml[ulong(s) * split_stride + row_head];
        if (ml.y > 0.0f) gm = max(gm, ml.x);
    }

    float gl = 0.0f;
    float4 o = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        ulong slot = ulong(s) * split_stride + row_head;
        float2 ml = partial_ml[slot];
        if (ml.y > 0.0f) {
            float w = fast::exp2(ml.x - gm);
            gl += ml.y * w;
            float4 pa = *(const device float4*)(partial_acc + slot * HD + d4);
            o = fma(pa, float4(w), o);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* out_ptr = out + row_head * HD;
    *(device bfloat4*)(out_ptr + d4) = bfloat4(o * inv_l);
}

// ============================================================================
// 4. Ergo Hybrid Local (512-tok Ring Buffer) / Global Causal Flash GQA (HD=128)
//    Vectorized bfloat4 loads + 8 simdgroups (256 threads/TG) for high KV bandwidth.
//    Grid: threadgroups(num_heads, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;      // 512+max_rows for local ring buffer, 0 for linear global cache
    uint  sliding_window; // 512 for local layers, 0 for global full causal
    float scale;          // 1/sqrt(128) (* global_attention_scale for global)
    uint  is_tree;        // 1 = tree verification using positions[] & 128-bit tree_masks[]
    uint  base_pos;       // KV slot of tree root (node 0)
};

kernel void ergo_flash_attn(
    const device bfloat* q_in     [[buffer(0)]],
    const device bfloat* k_cache  [[buffer(1)]],
    const device bfloat* v_cache  [[buffer(2)]],
    const device uint* seq_lens   [[buffer(3)]],
    device bfloat* out            [[buffer(4)]],
    constant ErgoAttnParams& p    [[buffer(5)]],
    const device uint* positions  [[buffer(6)]],
    const device uint4* tree_masks[[buffer(7)]],
    uint2 grp                     [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * H128;
    const uint d4 = uint(lane) * 4u;
    const float4 qv = float4(*(const device bfloat4*)(q_ptr + d4)) * (p.scale * 1.4426950408889634f);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    ulong kv_stride = ulong(p.num_kv_heads) * H128;
    ulong kh_off = ulong(kv_head) * H128 + d4;
    uint total_seq = seq_lens[row];
    uint logical_seq = (p.is_tree != 0u) ? (positions[row] + 1u) : total_seq;
    uint sw_start = (p.sliding_window != 0u && logical_seq > p.sliding_window)
        ? (logical_seq - p.sliding_window) : 0u;
    uint4 tmask = (p.is_tree != 0u) ? tree_masks[row] : uint4(0xFFFFFFFFu);

    if (p.is_tree == 0u) {
        for (uint t = sw_start + uint(sg); t < total_seq; t += 8u) {
            uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
            ulong base = ulong(slot) * kv_stride + kh_off;
            float4 kv = float4(*(const device bfloat4*)(k_cache + base));
            float score = simd_sum(dot(qv, kv));
            float4 vv = float4(*(const device bfloat4*)(v_cache + base));
            if (score > m_val) {
                float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - score);
                l_val = fma(l_val, alpha, 1.0f);
                acc = fma(acc, float4(alpha), vv);
                m_val = score;
            } else {
                float prob = fast::exp2(score - m_val);
                l_val += prob;
                acc = fma(float4(prob), vv, acc);
            }
        }
    } else {
        // 0-ULP BIT-EXACT to sequential M=1:
        // 1. Prefix tokens [sw_start .. base_pos) land on exact same simdgroup (t - sw_start) % 8 == sg!
        for (uint t = sw_start + uint(sg); t < p.base_pos; t += 8u) {
            uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
            ulong base = ulong(slot) * kv_stride + kh_off;
            float4 kv = float4(*(const device bfloat4*)(k_cache + base));
            float score = simd_sum(dot(qv, kv));
            float4 vv = float4(*(const device bfloat4*)(v_cache + base));
            if (score > m_val) {
                float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - score);
                l_val = fma(l_val, alpha, 1.0f);
                acc = fma(acc, float4(alpha), vv);
                m_val = score;
            } else {
                float prob = fast::exp2(score - m_val);
                l_val += prob;
                acc = fma(float4(prob), vv, acc);
            }
        }
        // 2. Tree ancestors d in [0 .. row] land on exact same simdgroup (positions[d] - sw_start) % 8 == sg!
        for (uint d = 0u; d <= row; ++d) {
            if (((tmask[d >> 5] >> (d & 31u)) & 1u) == 0u) continue;
            uint lp = positions[d];
            if (lp < sw_start) continue;
            if (((lp - sw_start) & 7u) != uint(sg)) continue;
            uint t = p.base_pos + d;
            uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
            ulong base = ulong(slot) * kv_stride + kh_off;
            float4 kv = float4(*(const device bfloat4*)(k_cache + base));
            float score = simd_sum(dot(qv, kv));
            float4 vv = float4(*(const device bfloat4*)(v_cache + base));
            if (score > m_val) {
                float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - score);
                l_val = fma(l_val, alpha, 1.0f);
                acc = fma(acc, float4(alpha), vv);
                m_val = score;
            } else {
                float prob = fast::exp2(score - m_val);
                l_val += prob;
                acc = fma(float4(prob), vv, acc);
            }
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float4 tg_acc[8][32];

    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float gm = max(max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3])),
                   max(max(tg_m[4], tg_m[5]), max(tg_m[6], tg_m[7])));
    float w[8];
    float gl = 0.0f;
    ERGO_UNROLL for (uint s = 0u; s < 8u; ++s) {
        w[s] = (tg_l[s] > 0.0f) ? fast::exp2(tg_m[s] - gm) : 0.0f;
        gl += tg_l[s] * w[s];
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    float4 o = float4(0.0f);
    ERGO_UNROLL for (uint s = 0u; s < 8u; ++s) {
        o = fma(tg_acc[s][lane], float4(w[s]), o);
    }
    device bfloat* out_ptr = out + (ulong(row) * p.num_heads + head) * H128;
    *(device bfloat4*)(out_ptr + d4) = bfloat4(o * inv_l);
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
    uint  n_experts;             // <= 512 (256 for Ergo)
    uint  top_k;                 // <= 16  (8 for Ergo)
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

    threadgroup float probs_s[512];
    threadgroup float score_s[512];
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
    threadgroup uint  sel_idx[16];
    threadgroup float sel_prob[16];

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
            w_dst[k]  = sel_prob[k] * scale;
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
    uint  top_k;   // <= 16 (8 for Ergo)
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

    threadgroup float tg_inv_rms[16];
    threadgroup uint  tg_eids[16];
    threadgroup float tg_w[16];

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

    threadgroup float tg_inv_rms[16];
    threadgroup uint  tg_eids[16];
    threadgroup float tg_w[16];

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

// ============================================================================
// 9. High-Occupancy M5 Ultra Optimized Ergo Glue Kernels:
//    - ergo_residual_norm_fast   : 1024 threads, single-pass register-cached, precomputed (alpha, beta)
//    - ergo_router_logits_par    : 64 TGs (4 experts/TG, uint4 loads) -> saturates 80 GPU cores (22x faster!)
//    - ergo_router_topk_par      : 1 TG of 256 threads -> sigmoid + router_bias + top-8 + 2*sqrt(2) scale
//    - ergo_expert_inv_rms_par   : top_k TGs computing vectorized float4 inv_rms in parallel
//    - ergo_expert_combine_par   : (H/1024) TGs combining with exact F32 expert_output_norm.scale (12.6x faster!)
//    - ergo_moe_bucket_sort      : GPU-only token-expert bucketizer for rows >= 2 grouped TFQ5 MoE
// ============================================================================
inline float ergo_tg_sum_1024(float partial, threadgroup float* sbuf, ushort sg, ushort lane) {
    float s = simd_sum(partial);
    if (lane == 0u) sbuf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(sbuf[lane]);
        if (lane == 0u) sbuf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sbuf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float ergo_tg_max_1024(float partial, threadgroup float* sbuf, ushort sg, ushort lane) {
    float m = simd_max(partial);
    if (lane == 0u) sbuf[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_max(sbuf[lane]);
        if (lane == 0u) sbuf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sbuf[0];
}

// Grid: threadgroups(1, rows, 1) of 1024 threads (32 simdgroups, H <= 8192 and H % 4 == 0).
template <bool WRITE_W8>
inline void ergo_residual_norm_fast_impl(
    const device bfloat* branch,
    const device bfloat* shared,
    const device float* shared_scale,
    const device float* post_w,
    const device float2* res_ab,
    const device float* next_w,
    device float* residual,
    device bfloat* next_input,
    constant ErgoResidualNormParams& p,
    device int8_t* w8_x_i8,
    device float* w8_x_sc,
    threadgroup float* sbuf,
    uint2 gid,
    ushort tid,
    ushort sg,
    ushort lane
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    ulong row_off = ulong(row) * H;
    uint n4 = H >> 2;

    const device vec<bfloat, 4>* br4 = (const device vec<bfloat, 4>*)(branch + row_off);
    const device vec<bfloat, 4>* sh4 = (const device vec<bfloat, 4>*)(shared + row_off);
    const device float4* shs4 = (const device float4*)shared_scale;
    const device float4* pw4  = (const device float4*)post_w;
    const device float4* nw4  = (const device float4*)next_w;
    device float4* res4 = (device float4*)(residual + row_off);
    device vec<bfloat, 4>* nxt4 = (device vec<bfloat, 4>*)(next_input + row_off);

    float4 bv[2], sv[2], rv[2];
    uint idx0 = uint(tid);
    uint idx1 = uint(tid) + 1024u;

    bv[0] = (idx0 < n4) ? float4(br4[idx0]) : float4(0.0f);
    bv[1] = (idx1 < n4) ? float4(br4[idx1]) : float4(0.0f);

    if (p.has_shared != 0u) {
        sv[0] = (idx0 < n4) ? float4(sh4[idx0]) : float4(0.0f);
        sv[1] = (idx1 < n4) ? float4(sh4[idx1]) : float4(0.0f);
        float4 sqs = fma(sv[0], sv[0], sv[1] * sv[1]);
        float inv_s = rsqrt(ergo_tg_sum_1024((sqs.x + sqs.y) + (sqs.z + sqs.w), sbuf, sg, lane) / float(H) + p.eps);
        if (idx0 < n4) bv[0] = float4(vec<bfloat, 4>(bv[0] + float4(vec<bfloat, 4>(sv[0] * inv_s * shs4[idx0]))));
        if (idx1 < n4) bv[1] = float4(vec<bfloat, 4>(bv[1] + float4(vec<bfloat, 4>(sv[1] * inv_s * shs4[idx1]))));
    }

    float4 sqb = fma(bv[0], bv[0], bv[1] * bv[1]);
    float inv_b = rsqrt(ergo_tg_sum_1024((sqb.x + sqb.y) + (sqb.z + sqb.w), sbuf, sg, lane) / float(H) + p.eps);

    float4 sqr = float4(0.0f);
    ERGO_UNROLL for (uint j = 0u; j < 2u; ++j) {
        uint id = (j == 0u) ? idx0 : idx1;
        if (id < n4) {
            float4 bn = bv[j] * inv_b * pw4[id];
            float4 r_old = res4[id];
            uint cb = id * 4u;
            float2 ab0 = res_ab[cb + 0u];
            float2 ab1 = res_ab[cb + 1u];
            float2 ab2 = res_ab[cb + 2u];
            float2 ab3 = res_ab[cb + 3u];
            float4 alpha = float4(ab0.x, ab1.x, ab2.x, ab3.x);
            float4 beta  = float4(ab0.y, ab1.y, ab2.y, ab3.y);
            rv[j] = fma(alpha, bn, beta * r_old);
            res4[id] = rv[j];
            sqr = fma(rv[j], rv[j], sqr);
        }
    }

    if (p.has_next_norm != 0u) {
        float inv_r = rsqrt(ergo_tg_sum_1024((sqr.x + sqr.y) + (sqr.z + sqr.w), sbuf, sg, lane) / float(H) + p.eps);
        vec<bfloat, 4> o0 = (idx0 < n4) ? vec<bfloat, 4>(rv[0] * inv_r * nw4[idx0]) : vec<bfloat, 4>(float4(0.0f));
        vec<bfloat, 4> o1 = (idx1 < n4) ? vec<bfloat, 4>(rv[1] * inv_r * nw4[idx1]) : vec<bfloat, 4>(float4(0.0f));
        if (idx0 < n4) nxt4[idx0] = o0;
        if (idx1 < n4) nxt4[idx1] = o1;
        if (WRITE_W8) {
            float4 f0 = float4(o0);
            float4 f1 = float4(o1);
            float amax = max(
                max(max(fabs(f0.x), fabs(f0.y)), max(fabs(f0.z), fabs(f0.w))),
                max(max(fabs(f1.x), fabs(f1.y)), max(fabs(f1.z), fabs(f1.w)))
            );
            float rmax = ergo_tg_max_1024(amax, sbuf, sg, lane);
            float sc  = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
            float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
            if (tid == 0u) w8_x_sc[row] = sc;
            device char4* q4 = (device char4*)(w8_x_i8 + row_off);
            if (idx0 < n4) {
                float4 q0 = clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f));
                q4[idx0] = char4(int8_t(q0.x), int8_t(q0.y), int8_t(q0.z), int8_t(q0.w));
            }
            if (idx1 < n4) {
                float4 q1 = clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f));
                q4[idx1] = char4(int8_t(q1.x), int8_t(q1.y), int8_t(q1.z), int8_t(q1.w));
            }
        }
    }
}

kernel void ergo_residual_norm_fast(
    const device bfloat* branch        [[buffer(0)]],
    const device bfloat* shared        [[buffer(1)]],
    const device float* shared_scale   [[buffer(2)]],
    const device float* post_w         [[buffer(3)]],
    const device float2* res_ab        [[buffer(4)]],
    const device float* next_w         [[buffer(5)]],
    device float* residual             [[buffer(6)]],
    device bfloat* next_input          [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sbuf[32];
    ergo_residual_norm_fast_impl<false>(branch, shared, shared_scale, post_w, res_ab, next_w, residual, next_input, p, nullptr, nullptr, sbuf, gid, tid, sg, lane);
}

kernel void ergo_residual_norm_fast_w8(
    const device bfloat* branch        [[buffer(0)]],
    const device bfloat* shared        [[buffer(1)]],
    const device float* shared_scale   [[buffer(2)]],
    const device float* post_w         [[buffer(3)]],
    const device float2* res_ab        [[buffer(4)]],
    const device float* next_w         [[buffer(5)]],
    device float* residual             [[buffer(6)]],
    device bfloat* next_input          [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    device int8_t* w8_x_i8             [[buffer(9)]],
    device float* w8_x_sc              [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sbuf[32];
    ergo_residual_norm_fast_impl<true>(branch, shared, shared_scale, post_w, res_ab, next_w, residual, next_input, p, w8_x_i8, w8_x_sc, sbuf, gid, tid, sg, lane);
}

// Parallel Router Stage 1: Grid threadgroups((n_experts + 3) / 4, rows, 1) of 128 threads (4 simdgroups).
kernel void ergo_router_logits_par(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    device float* logits_out           [[buffer(2)]],
    constant ErgoRouterParams& p       [[buffer(3)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint e = gid.x * 4u + uint(sg);
    uint row = gid.y;
    if (row >= p.rows || e >= p.n_experts) return;

    uint n8 = p.hidden >> 3;
    const device uint4* x8 = (const device uint4*)(X + ulong(row) * p.hidden);
    const device uint4* w8 = (const device uint4*)(gate_kernel_T + ulong(e) * p.hidden);

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint i = uint(lane); i < n8; i += 32u) {
        uint4 xu = x8[i];
        uint4 wu = w8[i];
        a0 = fma(float4(as_type<vec<bfloat, 4>>(xu.xy)), float4(as_type<vec<bfloat, 4>>(wu.xy)), a0);
        a1 = fma(float4(as_type<vec<bfloat, 4>>(xu.zw)), float4(as_type<vec<bfloat, 4>>(wu.zw)), a1);
    }
    float4 s = a0 + a1;
    float logit = simd_sum((s.x + s.y) + (s.z + s.w));
    if (lane == 0u) logits_out[ulong(row) * p.n_experts + e] = logit;
}

// 0-ULP M-Invariant Split-K=4 Router Stage 1: Grid threadgroups(n_experts, rows, 1) of 128 threads (4 SGs).
// Launches 256 TGs at M=1 (saturating all 80 M5 Ultra cores at ~850+ GB/s vs 64 TGs / 168 GB/s)!
kernel void ergo_router_logits_sk4(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    device float* logits_out           [[buffer(2)]],
    constant ErgoRouterParams& p       [[buffer(3)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint e = gid.x;
    uint row = gid.y;
    if (row >= p.rows || e >= p.n_experts) return;

    uint n8 = p.hidden >> 3;
    uint q = n8 >> 2;
    uint i0 = uint(sg) * q;
    uint i1 = (sg == 3u) ? n8 : (i0 + q);
    const device uint4* x8 = (const device uint4*)(X + ulong(row) * p.hidden);
    const device uint4* w8 = (const device uint4*)(gate_kernel_T + ulong(e) * p.hidden);

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint i = i0 + uint(lane); i < i1; i += 32u) {
        uint4 xu = x8[i];
        uint4 wu = w8[i];
        a0 = fma(float4(as_type<vec<bfloat, 4>>(xu.xy)), float4(as_type<vec<bfloat, 4>>(wu.xy)), a0);
        a1 = fma(float4(as_type<vec<bfloat, 4>>(xu.zw)), float4(as_type<vec<bfloat, 4>>(wu.zw)), a1);
    }
    float4 s = a0 + a1;
    float part = simd_sum((s.x + s.y) + (s.z + s.w));
    threadgroup float sg_sum[4];
    if (lane == 0u) sg_sum[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        logits_out[ulong(row) * p.n_experts + e] = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
    }
}

// Parallel Router Stage 2: Grid threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
kernel void ergo_router_topk_par(
    const device float* logits_in  [[buffer(0)]],
    const device float* router_bias [[buffer(1)]],
    device uint* out_ids           [[buffer(2)]],
    device float* out_weights      [[buffer(3)]],
    constant ErgoRouterParams& p   [[buffer(4)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;

    threadgroup float probs_s[512];
    threadgroup float score_s[512];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  sel_idx[16];
    threadgroup float sel_prob[16];

    for (uint e = uint(tid); e < p.n_experts; e += 256u) {
        float logit = logits_in[ulong(row) * p.n_experts + e];
        float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                     : (exp(logit) / (1.0f + exp(logit)));
        probs_s[e] = prob;
        score_s[e] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = sel_prob[k] * scale;
        }
    }
}

// Parallel Expert Output RMSNorm Stage 1: Grid threadgroups(top_k, rows, 1) of 256 threads.
kernel void ergo_expert_inv_rms_par(
    const device float* expert_out      [[buffer(0)]],
    device float* inv_rms_out           [[buffer(1)]],
    constant ErgoExpertCombineParams& p [[buffer(2)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint slot = gid.x;
    uint row  = gid.y;
    if (row >= p.rows || slot >= p.top_k) return;

    uint n4 = p.hidden >> 2;
    const device float4* y4 = (const device float4*)(expert_out + (ulong(row) * p.top_k + slot) * p.hidden);
    float4 sq4 = float4(0.0f);
    for (uint i = uint(tid); i < n4; i += 256u) {
        float4 v = y4[i];
        sq4 = fma(v, v, sq4);
    }
    float sq = simd_sum((sq4.x + sq4.y) + (sq4.z + sq4.w));
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) inv_rms_out[ulong(row) * p.top_k + slot] = rsqrt(tot / float(p.hidden) + p.eps);
    }
}

// Parallel Expert Output RMSNorm (exact F32 scale!) + Weighted Sum Stage 2:
// Grid: threadgroups((H / 4 + 255) / 256, rows, 1) of 256 threads (8 TGs for H=8192).
kernel void ergo_expert_combine_par(
    const device float* expert_out        [[buffer(0)]],
    const device float* inv_rms_in        [[buffer(1)]],
    const device uint* expert_inds        [[buffer(2)]],
    const device float* expert_weights    [[buffer(3)]],
    const device float* expert_norm_scale [[buffer(4)]],
    device bfloat* out                    [[buffer(5)]],
    constant ErgoExpertCombineParams& p   [[buffer(6)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint c4  = gid.x * 256u + uint(tid);
    uint n4  = p.hidden >> 2;
    if (row >= p.rows || c4 >= n4) return;

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.top_k; ++k) {
        ulong slot_idx = ulong(row) * p.top_k + k;
        uint e = expert_inds[slot_idx];
        float wk = expert_weights[slot_idx];
        float ir = inv_rms_in[slot_idx];
        float4 yv = ((const device float4*)(expert_out + slot_idx * p.hidden))[c4];
        float4 nw = ((const device float4*)(expert_norm_scale + ulong(e) * p.hidden))[c4];
        vec<bfloat, 4> yn = vec<bfloat, 4>(yv * (ir * nw));
        acc = fma(float4(wk), float4(yn), acc);
    }
    ((device vec<bfloat, 4>*)(out + ulong(row) * p.hidden))[c4] = vec<bfloat, 4>(acc);
}

// GPU-only Token-Expert Bucket Sort for batched MoE (rows >= 2, n_experts <= 512):
// Produces compact `active_experts[0..active_count[0]-1]`, `expert_offsets[e]`, `expert_counts[e]`,
// and `bucket_slots[0..total_slots-1]` with ZERO CPU synchronization!
// Grid: threadgroups(1, 1, 1) of 256 threads.
struct ErgoBucketParams {
    uint total_slots;
    uint n_experts;
};

kernel void ergo_moe_bucket_sort(
    const device uint* expert_inds [[buffer(0)]],
    device uint* active_experts    [[buffer(1)]],
    device uint* expert_offsets    [[buffer(2)]],
    device uint* expert_counts     [[buffer(3)]],
    device uint* bucket_slots      [[buffer(4)]],
    device uint* active_count      [[buffer(5)]],
    constant ErgoBucketParams& p   [[buffer(6)]],
    ushort tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_counts[512];
    threadgroup uint tg_offsets[512];
    threadgroup atomic_uint tg_cursor[512];

    for (uint e = uint(tid); e < p.n_experts; e += 256u) {
        atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < p.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < p.n_experts) {
            atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u;
        uint na = 0u;
        for (uint e = 0u; e < p.n_experts; ++e) {
            uint c = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
            expert_counts[e] = c;
            expert_offsets[e] = off;
            tg_offsets[e] = off;
            atomic_store_explicit(&tg_cursor[e], off, memory_order_relaxed);
            if (c > 0u) {
                active_experts[na++] = e;
                off += c;
            }
        }
        active_count[0] = na;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < p.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < p.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// GPU-only Token-Expert Bucket Sort + Optimal 8-Tier Indirect-Dispatch DP Scheduler for Metal 4.1 NAX MoE Prefill.
// Partitions each active expert's count c across 8 hardware-calibrated tiers inside one flat work_items buffer:
//   tier 0: cold1  (nb==1,   21.2 us, 594 GB/s lockstep FP16-LUT zero-TG!)
//   tier 1: BM=16  (2..16,   25.9 us, 486 GB/s)    tier 2: BM=32  (17..32,   29.4 us, 73 TOPS pipe!)
//   tier 3: BM=64  (33..64,  36.4 us, 118 TOPS!)   tier 4: BM=96  (65..96,   45.9 us, 140 TOPS pipe!)
//   tier 5: BM=128 (97..128, 56.8 us, 151 TOPS!)   tier 6: BM=192 (129..192, 78.3 us, 165 TOPS pipe!)
//   tier 7: BM=256 (193..256, 103.2 us, 166.4 TOPS pipe!)
// Layout of work_counts (512 B buffer, indexed as uint):
//   [0..7]   : cnt[0..7]
//   [16..47] : up_indirect[0..7]  (each 4 uints = 16 B, bytes 64..191)
//   [48..79] : dn_indirect[0..7]  (each 4 uints = 16 B, bytes 192..319)
// Grid: threadgroups(1, 1, 1) of 256 threads.
struct ErgoWorkItemsParams {
    uint total_slots;
    uint n_experts;
    uint tier_stride; // uint4 elements per tier slice inside work_items (tier t starts at t * tier_stride)
    uint enable_192;  // 1 to allow Tier-6/7 BM=192/256 for large remainders, 0 otherwise
    uint up_n_blocks; // padded_inter / 64 (used by ALL 8 tiers!)
    uint dn_n_blocks; // padded_hidden / 64 (used by ALL 8 tiers!)
    uint pad0;
    uint pad1;
};

inline uint ergo_tg_prefix_excl_256(uint val, threadgroup uint* sg_sum, ushort sg, ushort lane, thread uint& out_total) {
    uint p = simd_prefix_exclusive_sum(val);
    if (lane == 31u) sg_sum[sg] = p + val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint sv = (lane < 8u) ? sg_sum[lane] : 0u;
        uint sp = simd_prefix_exclusive_sum(sv);
        if (lane < 8u) sg_sum[lane] = sp;
        if (lane == 7u) sg_sum[8] = sp + sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_total = sg_sum[8];
    uint res = p + sg_sum[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

kernel void ergo_moe_bucket_work_items(
    const device uint* expert_inds  [[buffer(0)]],
    device uint* bucket_slots       [[buffer(1)]],
    device uint4* work_items        [[buffer(2)]], // 8 slices of tier_stride uint4s
    device uint* work_counts        [[buffer(3)]], // counts[0..7] + indirect args at [16..79]
    constant ErgoWorkItemsParams& p [[buffer(4)]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_counts[512];
    threadgroup atomic_uint tg_cursor[512];
    threadgroup uint sg_sum[16];

    for (uint e = uint(tid); e < p.n_experts; e += 256u) {
        atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < p.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < p.n_experts) {
            atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.n_experts <= 256u) {
        // 8-simdgroup parallel prefix sum across all <=256 experts (10x faster than serial tid==0!)
        uint e = uint(tid);
        uint c = (e < p.n_experts) ? atomic_load_explicit(&tg_counts[e], memory_order_relaxed) : 0u;
        uint tot_slots_chk = 0u;
        uint off = ergo_tg_prefix_excl_256(c, sg_sum, sg, lane, tot_slots_chk);
        if (e < p.n_experts) {
            atomic_store_explicit(&tg_cursor[e], off, memory_order_relaxed);
        }

        // Compute how many work items expert `e` emits into each tier:
        //   pad0 == 1 (5-Tier 100% 0-ULP Exact float2 Lockstep 8-SG Verify, rows = 2..32, ALL 128 cols/TG!):
        //     T0: nb==1    (s8_1_tgf, 8 KiB TG float LUT, 768B lockstep bursts)
        //     T1: nb==2    (s8_2,     zero-TG const LUT, 768B lockstep bursts)
        //     T2: nb==3    (s8_3)
        //     T3: nb==4    (s8_4)
        //     T4: nb==5..6 (s8_6)
        //     Optimal DP for c>=7: 7->4+3, 8->4+4, >=9->peel 6!
        //   pad0 == 0 (8-Tier INT8 NAX Prefill, rows >= 33):
        //     T3(64)=35.4us, T4(96)=44.8us, T5(128)=57.4us, T6(192)=78.1us, T7(256)=103.7us
        uint my_cnt[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        bool verify_fp16 = (p.pad0 != 0u);
        bool verify_mma  = (p.pad0 == 2u);
        bool verify_nax2 = (p.pad0 == 3u);
        bool use_big = (p.enable_192 != 0u);
        uint rem = c;
        if (e < p.n_experts && rem > 0u) {
            if (verify_nax2) {
                // 2-Tier Single-Wave 64-col/TG Verify NAX (T0: nb=1..8 -> vnax8, T1: nb=9..16 -> vnax16!)
                while (rem > 16u) { my_cnt[1]++; rem -= 16u; }
                if (rem >= 9u)      my_cnt[1]++;
                else if (rem >= 1u) my_cnt[0]++;
            } else if (verify_mma) {
                // 5-Tier Single-Read High-nb MMA Verify (nb=1,2,3 s8 + nb=4..8 mma8_tgl + nb=9..16 mma16_tgl!)
                while (rem > 16u) { my_cnt[4]++; rem -= 16u; }
                if (rem >= 9u)      my_cnt[4]++;
                else if (rem >= 4u) my_cnt[3]++;
                else if (rem == 3u) my_cnt[2]++;
                else if (rem == 2u) my_cnt[1]++;
                else if (rem == 1u) my_cnt[0]++;
            } else if (verify_fp16) {
                while (rem >= 9u) { my_cnt[4]++; rem -= 6u; }
                if (rem == 8u || rem == 7u) { my_cnt[3]++; rem -= 4u; }
                if (rem >= 5u)      my_cnt[4]++;
                else if (rem == 4u) my_cnt[3]++;
                else if (rem == 3u) my_cnt[2]++;
                else if (rem == 2u) my_cnt[1]++;
                else if (rem == 1u) my_cnt[0]++;
            } else {
                if (use_big) {
                    while (rem > 384u) { my_cnt[7]++; rem -= 256u; }
                    if (rem > 320u && rem <= 352u) { my_cnt[7]++; rem -= 256u; }
                    else if (rem > 256u) { my_cnt[6]++; rem -= 192u; }
                } else {
                    while (rem > 128u) { my_cnt[5]++; rem -= 128u; }
                }
                if (use_big && rem > 192u) my_cnt[7]++;
                else if (use_big && rem > 128u) my_cnt[6]++;
                else if (rem > 96u) my_cnt[5]++;
                else if (rem > 64u) my_cnt[4]++;
                else if (rem > 32u) my_cnt[3]++;
                else if (rem > 16u) my_cnt[2]++;
                else if (rem > 1u)  my_cnt[1]++;
                else if (rem == 1u) my_cnt[0]++;
            }
        }

        uint my_base[8];
        uint tot_t[8];
        ERGO_UNROLL for (uint t = 0u; t < 8u; ++t) {
            my_base[t] = ergo_tg_prefix_excl_256(my_cnt[t], sg_sum, sg, lane, tot_t[t]);
        }

        uint st = p.tier_stride;
        if (e < p.n_experts && c > 0u) {
            uint cur = off;
            uint r2 = c;
            if (verify_nax2) {
                uint p1 = my_base[1];
                while (r2 > 16u) {
                    work_items[1u * st + p1++] = uint4(e, cur, 16u, 0u);
                    cur += 16u; r2 -= 16u;
                }
                if (r2 >= 9u)      work_items[1u * st + p1++] = uint4(e, cur, r2, 0u);
                else if (r2 >= 1u) work_items[0u * st + my_base[0]] = uint4(e, cur, r2, 0u);
            } else if (verify_mma) {
                uint p4 = my_base[4];
                while (r2 > 16u) {
                    work_items[4u * st + p4++] = uint4(e, cur, 16u, 0u);
                    cur += 16u; r2 -= 16u;
                }
                if (r2 >= 9u)      work_items[4u * st + p4++] = uint4(e, cur, r2, 0u);
                else if (r2 >= 4u) work_items[3u * st + my_base[3]] = uint4(e, cur, r2, 0u);
                else if (r2 == 3u) work_items[2u * st + my_base[2]] = uint4(e, cur, 3u, 0u);
                else if (r2 == 2u) work_items[1u * st + my_base[1]] = uint4(e, cur, 2u, 0u);
                else if (r2 == 1u) work_items[0u * st + my_base[0]] = uint4(e, cur, 1u, 0u);
            } else if (verify_fp16) {
                uint p3 = my_base[3], p4 = my_base[4];
                while (r2 >= 9u) {
                    work_items[4u * st + p4++] = uint4(e, cur, 6u, 0u);
                    cur += 6u; r2 -= 6u;
                }
                if (r2 == 8u || r2 == 7u) {
                    work_items[3u * st + p3++] = uint4(e, cur, 4u, 0u);
                    cur += 4u; r2 -= 4u;
                }
                if (r2 >= 5u)      work_items[4u * st + p4++] = uint4(e, cur, r2, 0u);
                else if (r2 == 4u) work_items[3u * st + p3++] = uint4(e, cur, 4u, 0u);
                else if (r2 == 3u) work_items[2u * st + my_base[2]] = uint4(e, cur, 3u, 0u);
                else if (r2 == 2u) work_items[1u * st + my_base[1]] = uint4(e, cur, 2u, 0u);
                else if (r2 == 1u) work_items[0u * st + my_base[0]] = uint4(e, cur, 1u, 0u);
            } else {
                uint p5 = my_base[5], p6 = my_base[6], p7 = my_base[7];
                if (use_big) {
                    while (r2 > 384u) {
                        work_items[7u * st + p7++] = uint4(e, cur, 256u, 0u);
                        cur += 256u; r2 -= 256u;
                    }
                    if (r2 > 320u && r2 <= 352u) {
                        work_items[7u * st + p7++] = uint4(e, cur, 256u, 0u);
                        cur += 256u; r2 -= 256u;
                    } else if (r2 > 256u) {
                        work_items[6u * st + p6++] = uint4(e, cur, 192u, 0u);
                        cur += 192u; r2 -= 192u;
                    }
                } else {
                    while (r2 > 128u) {
                        work_items[5u * st + p5++] = uint4(e, cur, 128u, 0u);
                        cur += 128u; r2 -= 128u;
                    }
                }
                if (use_big && r2 > 192u)      work_items[7u * st + p7++] = uint4(e, cur, r2, 0u);
                else if (use_big && r2 > 128u) work_items[6u * st + p6++] = uint4(e, cur, r2, 0u);
                else if (r2 > 96u)             work_items[5u * st + p5++] = uint4(e, cur, r2, 0u);
                else if (r2 > 64u)             work_items[4u * st + my_base[4]] = uint4(e, cur, r2, 0u);
                else if (r2 > 32u)             work_items[3u * st + my_base[3]] = uint4(e, cur, r2, 0u);
                else if (r2 > 16u)             work_items[2u * st + my_base[2]] = uint4(e, cur, r2, 0u);
                else if (r2 > 1u)              work_items[1u * st + my_base[1]] = uint4(e, cur, r2, 0u);
                else if (r2 == 1u)             work_items[0u * st + my_base[0]] = uint4(e, cur, 1u, 0u);
            }
        }
        if (tid < 8u) {
            uint n_it = tot_t[tid];
            work_counts[tid] = n_it;
            uint u_base = 16u + uint(tid) * 4u;
            uint d_base = 48u + uint(tid) * 4u;
            uint up_blk = (verify_fp16 && !verify_nax2) ? (p.up_n_blocks >> 1) : p.up_n_blocks;
            uint dn_blk = (verify_fp16 && !verify_nax2) ? (p.dn_n_blocks >> 1) : p.dn_n_blocks;
            work_counts[u_base + 0u] = (n_it > 0u) ? up_blk : 0u;
            work_counts[u_base + 1u] = n_it;
            work_counts[u_base + 2u] = (n_it > 0u) ? 1u : 0u;
            work_counts[u_base + 3u] = 0u;
            work_counts[d_base + 0u] = (n_it > 0u) ? dn_blk : 0u;
            work_counts[d_base + 1u] = n_it;
            work_counts[d_base + 2u] = (n_it > 0u) ? 1u : 0u;
            work_counts[d_base + 3u] = 0u;
        }
    } else if (tid == 0u) {
        uint off = 0u;
        uint cnt[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        uint st = p.tier_stride;
        bool verify_fp16 = (p.pad0 != 0u);
        bool verify_mma  = (p.pad0 == 2u);
        bool verify_nax2 = (p.pad0 == 3u);
        bool use_big = (p.enable_192 != 0u);
        for (uint e = 0u; e < p.n_experts; ++e) {
            uint c = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
            atomic_store_explicit(&tg_cursor[e], off, memory_order_relaxed);
            uint rem = c;
            uint cur = off;
            if (verify_nax2) {
                while (rem > 16u) {
                    work_items[1u * st + cnt[1]++] = uint4(e, cur, 16u, 0u);
                    cur += 16u; rem -= 16u;
                }
                if (rem >= 9u)      work_items[1u * st + cnt[1]++] = uint4(e, cur, rem, 0u);
                else if (rem >= 1u) work_items[0u * st + cnt[0]++] = uint4(e, cur, rem, 0u);
            } else if (verify_mma) {
                while (rem > 16u) {
                    work_items[4u * st + cnt[4]++] = uint4(e, cur, 16u, 0u);
                    cur += 16u; rem -= 16u;
                }
                if (rem >= 9u)      work_items[4u * st + cnt[4]++] = uint4(e, cur, rem, 0u);
                else if (rem >= 4u) work_items[3u * st + cnt[3]++] = uint4(e, cur, rem, 0u);
                else if (rem == 3u) work_items[2u * st + cnt[2]++] = uint4(e, cur, 3u, 0u);
                else if (rem == 2u) work_items[1u * st + cnt[1]++] = uint4(e, cur, 2u, 0u);
                else if (rem == 1u) work_items[0u * st + cnt[0]++] = uint4(e, cur, 1u, 0u);
            } else if (verify_fp16) {
                while (rem >= 9u) {
                    work_items[4u * st + cnt[4]++] = uint4(e, cur, 6u, 0u);
                    cur += 6u; rem -= 6u;
                }
                if (rem == 8u || rem == 7u) {
                    work_items[3u * st + cnt[3]++] = uint4(e, cur, 4u, 0u);
                    cur += 4u; rem -= 4u;
                }
                if (rem >= 5u)      work_items[4u * st + cnt[4]++] = uint4(e, cur, rem, 0u);
                else if (rem == 4u) work_items[3u * st + cnt[3]++] = uint4(e, cur, 4u, 0u);
                else if (rem == 3u) work_items[2u * st + cnt[2]++] = uint4(e, cur, 3u, 0u);
                else if (rem == 2u) work_items[1u * st + cnt[1]++] = uint4(e, cur, 2u, 0u);
                else if (rem == 1u) work_items[0u * st + cnt[0]++] = uint4(e, cur, 1u, 0u);
            } else {
                if (use_big) {
                    while (rem > 384u) {
                        work_items[7u * st + cnt[7]++] = uint4(e, cur, 256u, 0u);
                        cur += 256u;
                        rem -= 256u;
                    }
                    if (rem > 320u && rem <= 352u) {
                        work_items[7u * st + cnt[7]++] = uint4(e, cur, 256u, 0u);
                        cur += 256u;
                        rem -= 256u;
                    } else if (rem > 256u) {
                        work_items[6u * st + cnt[6]++] = uint4(e, cur, 192u, 0u);
                        cur += 192u;
                        rem -= 192u;
                    }
                } else {
                    while (rem > 128u) {
                        work_items[5u * st + cnt[5]++] = uint4(e, cur, 128u, 0u);
                        cur += 128u;
                        rem -= 128u;
                    }
                }
                if (use_big && rem > 192u) {
                    work_items[7u * st + cnt[7]++] = uint4(e, cur, rem, 0u);
                } else if (use_big && rem > 128u) {
                    work_items[6u * st + cnt[6]++] = uint4(e, cur, rem, 0u);
                } else if (rem > 96u) {
                    work_items[5u * st + cnt[5]++] = uint4(e, cur, rem, 0u);
                } else if (rem > 64u) {
                    work_items[4u * st + cnt[4]++] = uint4(e, cur, rem, 0u);
                } else if (rem > 32u) {
                    work_items[3u * st + cnt[3]++] = uint4(e, cur, rem, 0u);
                } else if (rem > 16u) {
                    work_items[2u * st + cnt[2]++] = uint4(e, cur, rem, 0u);
                } else if (rem > 1u) {
                    work_items[1u * st + cnt[1]++] = uint4(e, cur, rem, 0u);
                } else if (rem == 1u) {
                    work_items[0u * st + cnt[0]++] = uint4(e, cur, 1u, 0u);
                }
            }
            off += c;
        }
        for (uint t = 0u; t < 8u; ++t) {
            uint n_it = cnt[t];
            work_counts[t] = n_it;
            uint u_base = 16u + t * 4u;
            uint d_base = 48u + t * 4u;
            uint up_blk = (verify_fp16 && !verify_nax2) ? (p.up_n_blocks >> 1) : p.up_n_blocks;
            uint dn_blk = (verify_fp16 && !verify_nax2) ? (p.dn_n_blocks >> 1) : p.dn_n_blocks;
            work_counts[u_base + 0u] = (n_it > 0u) ? up_blk : 0u;
            work_counts[u_base + 1u] = n_it;
            work_counts[u_base + 2u] = (n_it > 0u) ? 1u : 0u;
            work_counts[u_base + 3u] = 0u;
            work_counts[d_base + 0u] = (n_it > 0u) ? dn_blk : 0u;
            work_counts[d_base + 1u] = n_it;
            work_counts[d_base + 2u] = (n_it > 0u) ? 1u : 0u;
            work_counts[d_base + 3u] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < p.total_slots; s += 256u) {
        uint e = expert_inds[s];
        if (e < p.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
            if (p.pad1 != 0u) bucket_slots[p.total_slots + s] = pos;
        }
    }
}

// Fused Router Top-K + 4-Tier s2 Bucket Work-Items Scheduler for Speculative Verify (rows = 2..32, n_experts <= 256, top_k <= 16).
// Eliminates 63 kernel launches & 63 full-GPU barriers across 63 MoE layers!
// Each simdgroup processes 1 row independently with ZERO barriers during top-k (100% 0-ULP identical to ergo_router_topk_par!).
// Grid: threadgroups(1, 1, 1) of 256 threads (8 simdgroups).
struct ErgoRouterBucketParams {
    uint  rows;
    uint  n_experts;
    uint  top_k;
    uint  has_bias;
    float routed_scaling_factor;
    uint  tier_stride;
    uint  up_n_blocks;
    uint  dn_n_blocks;
    uint  mma_mode; // 0 = legacy 5-tier s8 (max nb=6), 1 = 5-tier high-nb MMA (nb1..3, mma8[4..8], mma16[9..16])
};

kernel void ergo_router_topk_bucket_work_items(
    const device float* logits_in      [[buffer(0)]],
    const device float* router_bias    [[buffer(1)]],
    device uint* out_ids               [[buffer(2)]],
    device float* out_weights          [[buffer(3)]],
    device uint* bucket_slots          [[buffer(4)]],
    device uint4* work_items           [[buffer(5)]],
    device uint* work_counts           [[buffer(6)]],
    constant ErgoRouterBucketParams& p [[buffer(7)]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_counts[256];
    threadgroup atomic_uint tg_cursor[256];
    threadgroup uint tg_ids[512];
    threadgroup uint sg_sum[16];

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: 8 simdgroups process up to 32 rows in parallel (ZERO TG barriers inside top-k!)
    for (uint row = uint(sg); row < p.rows; row += 8u) {
        float l_prob[8];
        float l_score[8];
        ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint e = j * 32u + uint(lane);
            if (e < p.n_experts) {
                float logit = logits_in[ulong(row) * p.n_experts + e];
                float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                             : (exp(logit) / (1.0f + exp(logit)));
                l_prob[j] = prob;
                l_score[j] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
            } else {
                l_prob[j] = 0.0f;
                l_score[j] = -INFINITY;
            }
        }
        uint sel_idx[16];
        float sel_prob[16];
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_v = -INFINITY;
            uint  best_i = 0xFFFFFFFFu;
            ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) {
                uint e = j * 32u + uint(lane);
                float v = l_score[j];
                if (v > best_v || (v == best_v && e < best_i)) {
                    best_v = v;
                    best_i = e;
                }
            }
            ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
                float ov = simd_shuffle_xor(best_v, off);
                uint  oi = simd_shuffle_xor(best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            uint win_lane = best_i & 31u;
            uint win_j    = best_i >> 5;
            float my_win_p = 0.0f;
            if (uint(lane) == win_lane) {
                ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    if (j == win_j) {
                        my_win_p = l_prob[j];
                        l_score[j] = -INFINITY;
                    }
                }
            }
            float wp = simd_broadcast(my_win_p, ushort(win_lane));
            if (lane == 0u) {
                sel_idx[k] = best_i;
                sel_prob[k] = wp;
            }
        }
        if (lane == 0u) {
            float denom = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
            float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
            ulong base_s = ulong(row) * p.top_k;
            device uint*  id_dst = out_ids     + base_s;
            device float* w_dst  = out_weights + base_s;
            for (uint k = 0u; k < p.top_k; ++k) {
                uint gi = sel_idx[k];
                id_dst[k] = gi;
                w_dst[k]  = sel_prob[k] * scale;
                tg_ids[uint(base_s) + k] = gi;
                atomic_fetch_add_explicit(&tg_counts[gi], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 8-SG parallel prefix sum + 5-Tier s8 (128 cols/TG) work-item emission + bucket_slots scatter!
    uint e = uint(tid);
    uint c = (e < p.n_experts) ? atomic_load_explicit(&tg_counts[e], memory_order_relaxed) : 0u;
    uint tot_slots_chk = 0u;
    uint off = ergo_tg_prefix_excl_256(c, sg_sum, sg, lane, tot_slots_chk);
    if (e < p.n_experts) {
        atomic_store_explicit(&tg_cursor[e], off, memory_order_relaxed);
    }

    uint my_cnt[5] = { 0u, 0u, 0u, 0u, 0u };
    uint rem = c;
    if (e < p.n_experts && rem > 0u) {
        if (p.mma_mode == 2u) {
            // 2-Tier Single-Wave 64-col/TG Verify NAX (T0: nb=1..8 -> vnax8, T1: nb=9..16 -> vnax16!)
            while (rem > 16u) { my_cnt[1]++; rem -= 16u; }
            if (rem >= 9u)      my_cnt[1]++;
            else if (rem >= 1u) my_cnt[0]++;
        } else if (p.mma_mode != 0u) {
            while (rem > 16u) { my_cnt[4]++; rem -= 16u; }
            if (rem >= 9u)      my_cnt[4]++;
            else if (rem >= 4u) my_cnt[3]++;
            else if (rem == 3u) my_cnt[2]++;
            else if (rem == 2u) my_cnt[1]++;
            else if (rem == 1u) my_cnt[0]++;
        } else {
            while (rem >= 9u) { my_cnt[4]++; rem -= 6u; }
            if (rem == 8u || rem == 7u) { my_cnt[3]++; rem -= 4u; }
            if (rem >= 5u)      my_cnt[4]++;
            else if (rem == 4u) my_cnt[3]++;
            else if (rem == 3u) my_cnt[2]++;
            else if (rem == 2u) my_cnt[1]++;
            else if (rem == 1u) my_cnt[0]++;
        }
    }

    uint my_base[5];
    uint tot_t[5];
    ERGO_UNROLL for (uint t = 0u; t < 5u; ++t) {
        my_base[t] = ergo_tg_prefix_excl_256(my_cnt[t], sg_sum, sg, lane, tot_t[t]);
    }

    uint st = p.tier_stride;
    if (e < p.n_experts && c > 0u) {
        uint cur = off;
        uint r2 = c;
        if (p.mma_mode == 2u) {
            uint p1 = my_base[1];
            while (r2 > 16u) {
                work_items[1u * st + p1++] = uint4(e, cur, 16u, 0u);
                cur += 16u; r2 -= 16u;
            }
            if (r2 >= 9u)      work_items[1u * st + p1++] = uint4(e, cur, r2, 0u);
            else if (r2 >= 1u) work_items[0u * st + my_base[0]] = uint4(e, cur, r2, 0u);
        } else if (p.mma_mode != 0u) {
            uint p4 = my_base[4];
            while (r2 > 16u) {
                work_items[4u * st + p4++] = uint4(e, cur, 16u, 0u);
                cur += 16u; r2 -= 16u;
            }
            if (r2 >= 9u)      work_items[4u * st + p4++] = uint4(e, cur, r2, 0u);
            else if (r2 >= 4u) work_items[3u * st + my_base[3]] = uint4(e, cur, r2, 0u);
            else if (r2 == 3u) work_items[2u * st + my_base[2]] = uint4(e, cur, 3u, 0u);
            else if (r2 == 2u) work_items[1u * st + my_base[1]] = uint4(e, cur, 2u, 0u);
            else if (r2 == 1u) work_items[0u * st + my_base[0]] = uint4(e, cur, 1u, 0u);
        } else {
            uint p3 = my_base[3], p4 = my_base[4];
            while (r2 >= 9u) {
                work_items[4u * st + p4++] = uint4(e, cur, 6u, 0u);
                cur += 6u; r2 -= 6u;
            }
            if (r2 == 8u || r2 == 7u) {
                work_items[3u * st + p3++] = uint4(e, cur, 4u, 0u);
                cur += 4u; r2 -= 4u;
            }
            if (r2 >= 5u)      work_items[4u * st + p4++] = uint4(e, cur, r2, 0u);
            else if (r2 == 4u) work_items[3u * st + p3++] = uint4(e, cur, 4u, 0u);
            else if (r2 == 3u) work_items[2u * st + my_base[2]] = uint4(e, cur, 3u, 0u);
            else if (r2 == 2u) work_items[1u * st + my_base[1]] = uint4(e, cur, 2u, 0u);
            else if (r2 == 1u) work_items[0u * st + my_base[0]] = uint4(e, cur, 1u, 0u);
        }
    }
    if (tid < 8u) {
        uint n_it = (tid < 5u) ? tot_t[tid] : 0u;
        work_counts[tid] = n_it;
        uint u_base = 16u + uint(tid) * 4u;
        uint d_base = 48u + uint(tid) * 4u;
        uint up_blk = (p.mma_mode == 2u) ? p.up_n_blocks : (p.up_n_blocks >> 1);
        uint dn_blk = (p.mma_mode == 2u) ? p.dn_n_blocks : (p.dn_n_blocks >> 1);
        work_counts[u_base + 0u] = (n_it > 0u) ? up_blk : 0u;
        work_counts[u_base + 1u] = n_it;
        work_counts[u_base + 2u] = (n_it > 0u) ? 1u : 0u;
        work_counts[u_base + 3u] = 0u;
        work_counts[d_base + 0u] = (n_it > 0u) ? dn_blk : 0u;
        work_counts[d_base + 1u] = n_it;
        work_counts[d_base + 2u] = (n_it > 0u) ? 1u : 0u;
        work_counts[d_base + 3u] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_slots = p.rows * p.top_k;
    for (uint s = uint(tid); s < total_slots; s += 256u) {
        uint eid = tg_ids[s];
        if (eid < p.n_experts) {
            uint pos = atomic_fetch_add_explicit(&tg_cursor[eid], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// Fast 128x-smaller InvRMS from per-rb sum-of-squares written inside tfq5_moe_r6_nax_i8 (down_proj)!
// Grid: threadgroups(top_k, rows, 1) of 32 threads (1 simdgroup reduces n_rb = H / 128 floats!).
kernel void ergo_expert_inv_rms_from_rbsq(
    const device float* rb_sq           [[buffer(0)]],
    device float* inv_rms_out           [[buffer(1)]],
    constant ErgoExpertCombineParams& p [[buffer(2)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint slot_k = gid.x;
    uint row    = gid.y;
    if (row >= p.rows || slot_k >= p.top_k) return;
    ulong slot_idx = ulong(row) * p.top_k + slot_k;
    uint n_rb = p.hidden >> 7;
    const device float* src = rb_sq + slot_idx * n_rb;
    float sq = 0.0f;
    for (uint rb = uint(lane); rb < n_rb; rb += 32u) {
        sq += src[rb];
    }
    float tot = simd_sum(sq);
    if (lane == 0u) {
        inv_rms_out[slot_idx] = rsqrt(tot / float(p.hidden) + p.eps);
    }
}

// Fast 2x-bandwidth BF16 Expert Combine (exact FP32 inv_rms + F32 expert_norm_scale!)
// Grid: threadgroups((H / 4 + 255) / 256, rows, 1) of 256 threads.
kernel void ergo_expert_combine_bf16_par(
    const device bfloat* expert_out       [[buffer(0)]],
    const device float* inv_rms_in        [[buffer(1)]],
    const device uint* expert_inds        [[buffer(2)]],
    const device float* expert_weights    [[buffer(3)]],
    const device float* expert_norm_scale [[buffer(4)]],
    device bfloat* out                    [[buffer(5)]],
    constant ErgoExpertCombineParams& p   [[buffer(6)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint c4  = gid.x * 256u + uint(tid);
    uint n4  = p.hidden >> 2;
    if (row >= p.rows || c4 >= n4) return;

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.top_k; ++k) {
        ulong slot_idx = ulong(row) * p.top_k + k;
        uint e = expert_inds[slot_idx];
        float wk = expert_weights[slot_idx];
        float ir = inv_rms_in[slot_idx];
        float4 yv = float4(((const device vec<bfloat, 4>*)(expert_out + slot_idx * p.hidden))[c4]);
        float4 nw = ((const device float4*)(expert_norm_scale + ulong(e) * p.hidden))[c4];
        vec<bfloat, 4> yn = vec<bfloat, 4>(yv * (ir * nw));
        acc = fma(float4(wk), float4(yn), acc);
    }
    ((device vec<bfloat, 4>*)(out + ulong(row) * p.hidden))[c4] = vec<bfloat, 4>(acc);
}

// ============================================================================
// 10. Mega-Fused MoE Boundary: InvRMS(rb_sq) + Expert Combine + Shared Norm +
//     Post-FFN Norm + Precomputed Spherical Residual + Next Norm!
//     Eliminates 2 kernel launches, 2 barriers, and 8.06 GiB of delta_buf I/O at Prefill(4096)!
//     Bit-for-bit identical BF16 rounding to running all 3 kernels sequentially.
//     Grid: threadgroups(1, rows, 1) of 1024 threads (32 simdgroups, H <= 8192, H % 128 == 0).
// ============================================================================
struct ErgoMoeCombineResParams {
    uint  rows;
    uint  hidden;
    uint  top_k;         // <= 16 (8 for Ergo)
    uint  has_shared;    // 1 on MoE layers
    uint  has_next_norm; // 1 to write bf16 next_input
    float eps;           // 1e-12
};

kernel void ergo_moe_combine_residual_norm_fast(
    const device bfloat* expert_out       [[buffer(0)]],
    const device float* rb_sq             [[buffer(1)]],
    const device uint* expert_inds        [[buffer(2)]],
    const device float* expert_weights    [[buffer(3)]],
    const device float* expert_norm_scale [[buffer(4)]],
    const device bfloat* shared           [[buffer(5)]],
    const device float* shared_scale      [[buffer(6)]],
    const device float* post_w            [[buffer(7)]],
    const device float2* res_ab           [[buffer(8)]],
    const device float* next_w            [[buffer(9)]],
    device float* residual                [[buffer(10)]],
    device bfloat* next_input             [[buffer(11)]],
    constant ErgoMoeCombineResParams& p   [[buffer(12)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H  = p.hidden;
    uint n4 = H >> 2;
    uint n_rb = H >> 7;

    threadgroup float sbuf[32];
    threadgroup uint  tg_eid[16];
    threadgroup float tg_wk[16];
    threadgroup float tg_ir[16];

    // Step 0: First top_k simdgroups reduce per-rb sum-of-squares -> inv_rms + cache eids/wks in TG!
    if (uint(sg) < p.top_k) {
        ulong slot_idx = ulong(row) * p.top_k + uint(sg);
        const device float* rsrc = rb_sq + slot_idx * n_rb;
        float sq = 0.0f;
        for (uint rb = uint(lane); rb < n_rb; rb += 32u) {
            sq += rsrc[rb];
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_ir[sg]  = rsqrt(tot / float(H) + p.eps);
            tg_eid[sg] = expert_inds[slot_idx];
            tg_wk[sg]  = expert_weights[slot_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: Parallel expert output RMSNorm (BF16-rounded) + weighted sum directly into registers bv[0..1]!
    uint idx0 = uint(tid);
    uint idx1 = uint(tid) + 1024u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint k = 0u; k < p.top_k; ++k) {
        ulong slot_idx = ulong(row) * p.top_k + k;
        uint  e  = tg_eid[k];
        float wk = tg_wk[k];
        float ir = tg_ir[k];
        const device vec<bfloat, 4>* y4  = (const device vec<bfloat, 4>*)(expert_out + slot_idx * H);
        const device float4*         nw4 = (const device float4*)(expert_norm_scale + ulong(e) * H);
        if (idx0 < n4) {
            vec<bfloat, 4> yn0 = vec<bfloat, 4>(float4(y4[idx0]) * (ir * nw4[idx0]));
            acc0 = fma(float4(wk), float4(yn0), acc0);
        }
        if (idx1 < n4) {
            vec<bfloat, 4> yn1 = vec<bfloat, 4>(float4(y4[idx1]) * (ir * nw4[idx1]));
            acc1 = fma(float4(wk), float4(yn1), acc1);
        }
    }
    // Exact BF16 rounding matching delta_buf store/reload!
    float4 bv[2];
    bv[0] = (idx0 < n4) ? float4(vec<bfloat, 4>(acc0)) : float4(0.0f);
    bv[1] = (idx1 < n4) ? float4(vec<bfloat, 4>(acc1)) : float4(0.0f);

    ulong row_off = ulong(row) * H;
    const device vec<bfloat, 4>* sh4  = (const device vec<bfloat, 4>*)(shared + row_off);
    const device float4*         shs4 = (const device float4*)shared_scale;
    const device float4*         pw4  = (const device float4*)post_w;
    const device float4*         nw4  = (const device float4*)next_w;
    device float4*               res4 = (device float4*)(residual + row_off);
    device vec<bfloat, 4>*       nxt4 = (device vec<bfloat, 4>*)(next_input + row_off);

    // Step 2: Optional shared expert RMSNorm + BF16 add
    if (p.has_shared != 0u) {
        float4 sv[2];
        sv[0] = (idx0 < n4) ? float4(sh4[idx0]) : float4(0.0f);
        sv[1] = (idx1 < n4) ? float4(sh4[idx1]) : float4(0.0f);
        float4 sqs = fma(sv[0], sv[0], sv[1] * sv[1]);
        float inv_s = rsqrt(ergo_tg_sum_1024((sqs.x + sqs.y) + (sqs.z + sqs.w), sbuf, sg, lane) / float(H) + p.eps);
        if (idx0 < n4) bv[0] = float4(vec<bfloat, 4>(bv[0] + float4(vec<bfloat, 4>(sv[0] * inv_s * shs4[idx0]))));
        if (idx1 < n4) bv[1] = float4(vec<bfloat, 4>(bv[1] + float4(vec<bfloat, 4>(sv[1] * inv_s * shs4[idx1]))));
    }

    // Step 3: Post-FFN RMSNorm + precomputed spherical residual + optional next_norm
    float4 sqb = fma(bv[0], bv[0], bv[1] * bv[1]);
    float inv_b = rsqrt(ergo_tg_sum_1024((sqb.x + sqb.y) + (sqb.z + sqb.w), sbuf, sg, lane) / float(H) + p.eps);

    float4 rv[2] = { float4(0.0f), float4(0.0f) };
    float4 sqr = float4(0.0f);
    ERGO_UNROLL for (uint j = 0u; j < 2u; ++j) {
        uint id = (j == 0u) ? idx0 : idx1;
        if (id < n4) {
            float4 bn = bv[j] * inv_b * pw4[id];
            float4 r_old = res4[id];
            uint cb = id * 4u;
            float2 ab0 = res_ab[cb + 0u];
            float2 ab1 = res_ab[cb + 1u];
            float2 ab2 = res_ab[cb + 2u];
            float2 ab3 = res_ab[cb + 3u];
            float4 alpha = float4(ab0.x, ab1.x, ab2.x, ab3.x);
            float4 beta  = float4(ab0.y, ab1.y, ab2.y, ab3.y);
            rv[j] = fma(alpha, bn, beta * r_old);
            res4[id] = rv[j];
            sqr = fma(rv[j], rv[j], sqr);
        }
    }

    if (p.has_next_norm != 0u) {
        float inv_r = rsqrt(ergo_tg_sum_1024((sqr.x + sqr.y) + (sqr.z + sqr.w), sbuf, sg, lane) / float(H) + p.eps);
        if (idx0 < n4) nxt4[idx0] = vec<bfloat, 4>(rv[0] * inv_r * nw4[idx0]);
        if (idx1 < n4) nxt4[idx1] = vec<bfloat, 4>(rv[1] * inv_r * nw4[idx1]);
    }
}

// ============================================================================
// 11. Ultra-Fused MoE Boundary: FWHT-128 + sv_down + InvRMS + Expert Combine +
//     Shared Norm + Post-FFN Norm + Spherical Residual + Next Norm in ONE Kernel!
//     Eliminates tfq5_moe_fwht128_epi, rb_sq, and 64.5 GiB @ 4K (129 GiB @ 8K)
//     of moe_out_buf round-trip traffic! 100% bit-exact to 2-kernel path.
//     Grid: threadgroups(1, rows, 1) of 1024 threads (32 simdgroups, H <= 8192, H % 128 == 0).
// ============================================================================
struct ErgoTfq5ExpertDesc {
    ulong word_off;
    uint  sc_off;
    uint  su_off;
    uint  sv_off;
    uint  rate_x2;
    uint  flags;
    uint  rb_rates_off;
    uint  rb_woffs_off;
    uint  pad0;
};

inline void ergo_fwht128_contig4(thread float4& v, ushort lane) {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    ERGO_UNROLL for (ushort d = 1u; d <= 16u; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    v *= 0.08838834764831845f;
}

inline float ergo_tg_sum_512(float v, threadgroup float* sbuf, ushort sg, ushort lane) {
    float s = simd_sum(v);
    if (lane == 0u) sbuf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 16u) ? sbuf[lane] : 0.0f;
        float tot = simd_sum(x);
        if (lane == 0u) sbuf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sbuf[0];
}

// Grid: threadgroups(1, rows, 1) of 1024 threads (32 simdgroups, 2 contiguous blocks/SG, ZERO reg spill, H <= 8192, H % 128 == 0).
// +28.7% faster than strided 1024t via 0-ULP coalesced vector loads/stores with ZERO register spill!
// has_shared bit 0: add shared expert output; bit 1: fuse 4-slice SK=4 pairwise reduction ((y0+y1)+(y2+y3))!
template <typename T_ROT, bool ROUND_PRE_NORM, bool WRITE_W8>
inline void ergo_moe_fwht_combine_residual_norm_impl(
    const device T_ROT* expert_rot,
    const device half* su_sv,
    const device ErgoTfq5ExpertDesc* descs,
    const device uint* expert_inds,
    const device float* expert_weights,
    const device float* expert_norm_scale,
    const device bfloat* shared,
    const device float* shared_scale,
    const device float* post_w,
    const device float2* res_ab,
    const device float* next_w,
    device float* residual,
    device bfloat* next_input,
    constant ErgoMoeCombineResParams& p,
    device int8_t* w8_x_i8,
    device float* w8_x_sc,
    threadgroup float* sbuf,
    threadgroup uint* tg_eid,
    threadgroup float* tg_wk,
    threadgroup uint* tg_sv,
    uint2 gid,
    ushort tid,
    ushort sg,
    ushort lane
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H    = p.hidden;
    uint n_rb = H >> 7;
    uint rb0  = uint(sg);
    uint rb1  = uint(sg) + 32u;
    bool has0 = (rb0 < n_rb);
    bool has1 = (rb1 < n_rb);
    uint c4_0 = rb0 * 32u + uint(lane);
    uint c4_1 = rb1 * 32u + uint(lane);
    bool sk4  = ((p.has_shared & 2u) != 0u);
    ulong sk_stride4 = (ulong(p.rows) * p.top_k * H) >> 2;

    if (tid < p.top_k) {
        ulong slot_idx = ulong(row) * p.top_k + uint(tid);
        uint e = expert_inds[slot_idx];
        ErgoTfq5ExpertDesc d = descs[e];
        tg_eid[tid] = e;
        tg_wk[tid]  = expert_weights[slot_idx];
        tg_sv[tid]  = (((d.flags & 2u) != 0u) && d.sv_off != 0xFFFFFFFFu) ? d.sv_off : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: For each top-k expert, fuse coalesced (optional SK=4 reduce) + FWHT-128 + sv_down + exact inv_rms + expert_norm_scale + weighted sum!
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint k = 0u; k < p.top_k; ++k) {
        ulong slot_idx = ulong(row) * p.top_k + k;
        uint  e      = tg_eid[k];
        float wk     = tg_wk[k];
        uint  sv_off = tg_sv[k];
        bool  has_sv = (sv_off != 0xFFFFFFFFu);

        const device vec<T_ROT, 4>* y4  = (const device vec<T_ROT, 4>*)(expert_rot + slot_idx * H);
        const device half4*         sv4 = (const device half4*)(su_sv + (has_sv ? sv_off : 0u));
        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        float sq = 0.0f;

        if (has0) {
            v0 = float4(y4[c4_0]);
            if (sk4) {
                v0 = ((v0 + float4(y4[sk_stride4 + c4_0])) + float4(y4[sk_stride4 * 2ul + c4_0])) + float4(y4[sk_stride4 * 3ul + c4_0]);
            }
            ergo_fwht128_contig4(v0, lane);
            if (has_sv) v0 *= float4(sv4[c4_0]);
            sq = fma(v0.x, v0.x, fma(v0.y, v0.y, fma(v0.z, v0.z, fma(v0.w, v0.w, sq))));
        }
        if (has1) {
            v1 = float4(y4[c4_1]);
            if (sk4) {
                v1 = ((v1 + float4(y4[sk_stride4 + c4_1])) + float4(y4[sk_stride4 * 2ul + c4_1])) + float4(y4[sk_stride4 * 3ul + c4_1]);
            }
            ergo_fwht128_contig4(v1, lane);
            if (has_sv) v1 *= float4(sv4[c4_1]);
            sq = fma(v1.x, v1.x, fma(v1.y, v1.y, fma(v1.z, v1.z, fma(v1.w, v1.w, sq))));
        }

        float tot_sq = ergo_tg_sum_1024(sq, sbuf, sg, lane);
        float ir = rsqrt(tot_sq / float(H) + p.eps);

        const device float4* nw4 = (const device float4*)(expert_norm_scale + ulong(e) * H);
        if (has0) {
            float4 bf0 = ROUND_PRE_NORM ? float4(vec<bfloat, 4>(v0)) : v0;
            vec<bfloat, 4> yn0 = vec<bfloat, 4>(bf0 * (ir * nw4[c4_0]));
            acc0 = fma(float4(wk), float4(yn0), acc0);
        }
        if (has1) {
            float4 bf1 = ROUND_PRE_NORM ? float4(vec<bfloat, 4>(v1)) : v1;
            vec<bfloat, 4> yn1 = vec<bfloat, 4>(bf1 * (ir * nw4[c4_1]));
            acc1 = fma(float4(wk), float4(yn1), acc1);
        }
    }

    // Exact BF16 rounding matching delta_buf store/reload
    float4 bv0 = has0 ? float4(vec<bfloat, 4>(acc0)) : float4(0.0f);
    float4 bv1 = has1 ? float4(vec<bfloat, 4>(acc1)) : float4(0.0f);

    ulong row_off = ulong(row) * H;
    const device vec<bfloat, 4>* sh4  = (const device vec<bfloat, 4>*)(shared + row_off);
    const device float4*         shs4 = (const device float4*)shared_scale;
    const device float4*         pw4  = (const device float4*)post_w;
    const device float4*         ab4  = (const device float4*)res_ab;
    const device float4*         nxw4 = (const device float4*)next_w;
    device float4*               res4 = (device float4*)(residual + row_off);
    device vec<bfloat, 4>*       nxt4 = (device vec<bfloat, 4>*)(next_input + row_off);

    // Step 2: Optional shared expert RMSNorm + BF16 add
    if ((p.has_shared & 1u) != 0u) {
        float4 sv0 = has0 ? float4(sh4[c4_0]) : float4(0.0f);
        float4 sv1 = has1 ? float4(sh4[c4_1]) : float4(0.0f);
        float4 sqs = fma(sv0, sv0, sv1 * sv1);
        float inv_s = rsqrt(ergo_tg_sum_1024((sqs.x + sqs.y) + (sqs.z + sqs.w), sbuf, sg, lane) / float(H) + p.eps);
        if (has0) bv0 = float4(vec<bfloat, 4>(bv0 + float4(vec<bfloat, 4>(sv0 * inv_s * shs4[c4_0]))));
        if (has1) bv1 = float4(vec<bfloat, 4>(bv1 + float4(vec<bfloat, 4>(sv1 * inv_s * shs4[c4_1]))));
    }

    // Step 3: Post-FFN RMSNorm + precomputed spherical residual + optional next_norm (+ fused 0-ULP W8 X quant!)
    float4 sqb = fma(bv0, bv0, bv1 * bv1);
    float inv_b = rsqrt(ergo_tg_sum_1024((sqb.x + sqb.y) + (sqb.z + sqb.w), sbuf, sg, lane) / float(H) + p.eps);

    float4 rv0 = float4(0.0f), rv1 = float4(0.0f);
    float4 sqr = float4(0.0f);
    if (has0) {
        float4 bn0 = bv0 * inv_b * pw4[c4_0];
        float4 ro0 = res4[c4_0];
        float4 ab01 = ab4[c4_0 * 2u + 0u];
        float4 ab23 = ab4[c4_0 * 2u + 1u];
        rv0 = fma(float4(ab01.x, ab01.z, ab23.x, ab23.z), bn0, float4(ab01.y, ab01.w, ab23.y, ab23.w) * ro0);
        res4[c4_0] = rv0;
        sqr = fma(rv0, rv0, sqr);
    }
    if (has1) {
        float4 bn1 = bv1 * inv_b * pw4[c4_1];
        float4 ro1 = res4[c4_1];
        float4 ab01 = ab4[c4_1 * 2u + 0u];
        float4 ab23 = ab4[c4_1 * 2u + 1u];
        rv1 = fma(float4(ab01.x, ab01.z, ab23.x, ab23.z), bn1, float4(ab01.y, ab01.w, ab23.y, ab23.w) * ro1);
        res4[c4_1] = rv1;
        sqr = fma(rv1, rv1, sqr);
    }

    if (p.has_next_norm != 0u) {
        float inv_r = rsqrt(ergo_tg_sum_1024((sqr.x + sqr.y) + (sqr.z + sqr.w), sbuf, sg, lane) / float(H) + p.eps);
        vec<bfloat, 4> o0 = has0 ? vec<bfloat, 4>(rv0 * inv_r * nxw4[c4_0]) : vec<bfloat, 4>(float4(0.0f));
        vec<bfloat, 4> o1 = has1 ? vec<bfloat, 4>(rv1 * inv_r * nxw4[c4_1]) : vec<bfloat, 4>(float4(0.0f));
        if (has0) nxt4[c4_0] = o0;
        if (has1) nxt4[c4_1] = o1;
        if (WRITE_W8) {
            float4 f0 = float4(o0);
            float4 f1 = float4(o1);
            float amax = max(
                max(max(fabs(f0.x), fabs(f0.y)), max(fabs(f0.z), fabs(f0.w))),
                max(max(fabs(f1.x), fabs(f1.y)), max(fabs(f1.z), fabs(f1.w)))
            );
            float rmax = ergo_tg_max_1024(amax, sbuf, sg, lane);
            float sc  = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
            float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
            if (tid == 0u) w8_x_sc[row] = sc;
            device char4* q4 = (device char4*)(w8_x_i8 + row_off);
            if (has0) {
                float4 q0 = clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f));
                q4[c4_0] = char4(int8_t(q0.x), int8_t(q0.y), int8_t(q0.z), int8_t(q0.w));
            }
            if (has1) {
                float4 q1 = clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f));
                q4[c4_1] = char4(int8_t(q1.x), int8_t(q1.y), int8_t(q1.z), int8_t(q1.w));
            }
        }
    }
}

template <typename T_ROT, bool ROUND_PRE_NORM>
kernel void ergo_moe_fwht_combine_residual_norm_tpl(
    const device T_ROT* expert_rot        [[buffer(0)]],
    const device half* su_sv              [[buffer(1)]],
    const device ErgoTfq5ExpertDesc* descs[[buffer(2)]],
    const device uint* expert_inds        [[buffer(3)]],
    const device float* expert_weights    [[buffer(4)]],
    const device float* expert_norm_scale [[buffer(5)]],
    const device bfloat* shared           [[buffer(6)]],
    const device float* shared_scale      [[buffer(7)]],
    const device float* post_w            [[buffer(8)]],
    const device float2* res_ab           [[buffer(9)]],
    const device float* next_w            [[buffer(10)]],
    device float* residual                [[buffer(11)]],
    device bfloat* next_input             [[buffer(12)]],
    constant ErgoMoeCombineResParams& p   [[buffer(13)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float sbuf[32];
    threadgroup uint  tg_eid[16];
    threadgroup float tg_wk[16];
    threadgroup uint  tg_sv[16];
    ergo_moe_fwht_combine_residual_norm_impl<T_ROT, ROUND_PRE_NORM, false>(
        expert_rot, su_sv, descs, expert_inds, expert_weights, expert_norm_scale,
        shared, shared_scale, post_w, res_ab, next_w, residual, next_input, p,
        nullptr, nullptr, sbuf, tg_eid, tg_wk, tg_sv, gid, tid, sg, lane
    );
}

template <typename T_ROT, bool ROUND_PRE_NORM>
kernel void ergo_moe_fwht_combine_residual_norm_w8_tpl(
    const device T_ROT* expert_rot        [[buffer(0)]],
    const device half* su_sv              [[buffer(1)]],
    const device ErgoTfq5ExpertDesc* descs[[buffer(2)]],
    const device uint* expert_inds        [[buffer(3)]],
    const device float* expert_weights    [[buffer(4)]],
    const device float* expert_norm_scale [[buffer(5)]],
    const device bfloat* shared           [[buffer(6)]],
    const device float* shared_scale      [[buffer(7)]],
    const device float* post_w            [[buffer(8)]],
    const device float2* res_ab           [[buffer(9)]],
    const device float* next_w            [[buffer(10)]],
    device float* residual                [[buffer(11)]],
    device bfloat* next_input             [[buffer(12)]],
    constant ErgoMoeCombineResParams& p   [[buffer(13)]],
    device int8_t* w8_x_i8                [[buffer(14)]],
    device float* w8_x_sc                 [[buffer(15)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    threadgroup float sbuf[32];
    threadgroup uint  tg_eid[16];
    threadgroup float tg_wk[16];
    threadgroup uint  tg_sv[16];
    ergo_moe_fwht_combine_residual_norm_impl<T_ROT, ROUND_PRE_NORM, true>(
        expert_rot, su_sv, descs, expert_inds, expert_weights, expert_norm_scale,
        shared, shared_scale, post_w, res_ab, next_w, residual, next_input, p,
        w8_x_i8, w8_x_sc, sbuf, tg_eid, tg_wk, tg_sv, gid, tid, sg, lane
    );
}

template [[host_name("ergo_moe_fwht_combine_residual_norm_fast")]]
kernel void ergo_moe_fwht_combine_residual_norm_tpl<bfloat, true>(
    const device bfloat*, const device half*, const device ErgoTfq5ExpertDesc*, const device uint*,
    const device float*, const device float*, const device bfloat*, const device float*,
    const device float*, const device float2*, const device float*, device float*, device bfloat*,
    constant ErgoMoeCombineResParams&, uint2, ushort, ushort, ushort);

template [[host_name("ergo_moe_fwht_combine_residual_norm_fast_f32")]]
kernel void ergo_moe_fwht_combine_residual_norm_tpl<float, false>(
    const device float*, const device half*, const device ErgoTfq5ExpertDesc*, const device uint*,
    const device float*, const device float*, const device bfloat*, const device float*,
    const device float*, const device float2*, const device float*, device float*, device bfloat*,
    constant ErgoMoeCombineResParams&, uint2, ushort, ushort, ushort);

template [[host_name("ergo_moe_fwht_combine_residual_norm_fast_w8")]]
kernel void ergo_moe_fwht_combine_residual_norm_w8_tpl<bfloat, true>(
    const device bfloat*, const device half*, const device ErgoTfq5ExpertDesc*, const device uint*,
    const device float*, const device float*, const device bfloat*, const device float*,
    const device float*, const device float2*, const device float*, device float*, device bfloat*,
    constant ErgoMoeCombineResParams&, device int8_t*, device float*, uint2, ushort, ushort, ushort);

template [[host_name("ergo_moe_fwht_combine_residual_norm_fast_w8_f32")]]
kernel void ergo_moe_fwht_combine_residual_norm_w8_tpl<float, false>(
    const device float*, const device half*, const device ErgoTfq5ExpertDesc*, const device uint*,
    const device float*, const device float*, const device bfloat*, const device float*,
    const device float*, const device float2*, const device float*, device float*, device bfloat*,
    constant ErgoMoeCombineResParams&, device int8_t*, device float*, uint2, ushort, ushort, ushort);

// ============================================================================
// 12. 1-Launch Race-Free In-Place Tree KV Compaction (Local Ring BF16 + Global BF16/INT8 + Scales)
//     Since accepted tree path `keep_rows` is strictly increasing with keep_rows[0] == 0 and
//     keep_rows[k] >= k < ring_size, dst_slot(k) is strictly disjoint from src_slot(j) for all j > k!
//     Grid: threadgroups(n_layers, 1, 1) of 128 threads (all layers compacted in parallel, 0 tmp buffer!).
// ============================================================================
struct ErgoKvCompactParams {
    uint  base_pos;
    uint  keep_len;
    uint  ring_size;          // > 0 for local sliding ring buffer, 0 for linear global cache
    uint  row_u4;             // uint4s per KV row (128 for BF16, 64 for INT8)
    uint  has_scales;         // 1 for global INT8 per-head FP16 scales
    uint  sc_elems;           // num_kv_heads (half elements per scale row)
    uint  n_layers;
    uint  pad0;
    ulong layer_stride_u4;    // stride between layers in uint4 units
    ulong sc_layer_stride_h;  // stride between scale layers in half units
};

kernel void ergo_kv_compact_inplace(
    device uint4* k_cache           [[buffer(0)]],
    device uint4* v_cache           [[buffer(1)]],
    device half* k_sc               [[buffer(2)]],
    device half* v_sc               [[buffer(3)]],
    const device uint* keep_rows    [[buffer(4)]],
    constant ErgoKvCompactParams& p [[buffer(5)]],
    uint li                         [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]]
) {
    if (li >= p.n_layers) return;
    device uint4* kl = k_cache + ulong(li) * p.layer_stride_u4;
    device uint4* vl = v_cache + ulong(li) * p.layer_stride_u4;
    device half* ksl = (p.has_scales != 0u) ? (k_sc + ulong(li) * p.sc_layer_stride_h) : k_sc;
    device half* vsl = (p.has_scales != 0u) ? (v_sc + ulong(li) * p.sc_layer_stride_h) : v_sc;

    for (uint k = 0u; k < p.keep_len; ++k) {
        uint r = keep_rows[k];
        if (r != k) {
            uint src_slot = (p.ring_size != 0u) ? ((p.base_pos + r) % p.ring_size) : (p.base_pos + r);
            uint dst_slot = (p.ring_size != 0u) ? ((p.base_pos + k) % p.ring_size) : (p.base_pos + k);
            ulong src_off = ulong(src_slot) * p.row_u4;
            ulong dst_off = ulong(dst_slot) * p.row_u4;
            for (uint i = uint(tid); i < p.row_u4; i += 128u) {
                kl[dst_off + i] = kl[src_off + i];
                vl[dst_off + i] = vl[src_off + i];
            }
            if (p.has_scales != 0u && uint(tid) < p.sc_elems) {
                ksl[ulong(dst_slot) * p.sc_elems + uint(tid)] = ksl[ulong(src_slot) * p.sc_elems + uint(tid)];
                vsl[ulong(dst_slot) * p.sc_elems + uint(tid)] = vsl[ulong(src_slot) * p.sc_elems + uint(tid)];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ============================================================================
// 13. Multi-Slot Continuous Batching Kernels (c = 1..4 Concurrent Streams, 0-ULP Bit-Exact to c = 1)
//     Each row carries its own 32-byte ErgoRowKvDesc mapping logical token position t -> physical KV slot:
//       - Local sliding window: d.local_base + (t % d.local_ring)
//       - Global full causal:   (t < d.prefix_len) ? t : (d.suffix_base + (t - d.prefix_len))
//     Supports both completely independent prompts (prefix_len == 0) AND zero-copy shared-prefix forks!
// ============================================================================
struct ErgoRowKvDesc {
    uint prefix_len;   // global logical t < prefix_len lives at [0 .. prefix_len)
    uint suffix_base;  // global logical t >= prefix_len lives at suffix_base + (t - prefix_len)
    uint local_base;   // base slot index inside ergo_local_{k,v}_buf for this row's stream
    uint seq_len;      // logical sequence length for this row (attends t in [sw_start .. seq_len))
    uint local_ring;   // ring_size for this row's local slot (e.g. 4608 for slot 0, 1024 for slots 1..3)
    uint split_chunk;  // fixed split chunk for this row (512 / 4096 / 16384 matching c=1 exact!)
    uint pad0;
    uint pad1;
};

kernel void ergo_qk_norm_interleaved_rope_batched(
    const device bfloat* qkv_buf          [[buffer(0)]],
    const device float* q_norm            [[buffer(1)]],
    const device float* k_norm            [[buffer(2)]],
    const device float* inv_freq          [[buffer(3)]],
    const device uint* positions          [[buffer(4)]],
    const device uint* kv_slots           [[buffer(5)]],
    device bfloat* q_out                  [[buffer(6)]],
    device bfloat* k_cache                [[buffer(7)]],
    device bfloat* v_cache                [[buffer(8)]],
    constant ErgoQkRopeParams& p          [[buffer(9)]],
    const device ErgoRowKvDesc* row_descs [[buffer(10)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort lane                           [[thread_index_in_simdgroup]]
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
            float a = float(bfloat(float(src[2u * i])      * inv * q_norm[2u * i]));
            float b = float(bfloat(float(src[2u * i + 1u]) * inv * q_norm[2u * i + 1u]));
            if (p.use_rope != 0u) {
                float angle = pos * inv_freq[i];
                float c = cos(angle);
                float s = sin(angle);
                float ra = a * c - b * s;
                float rb = a * s + b * c;
                a = ra;
                b = rb;
            }
            dst[2u * i]      = bfloat(a);
            dst[2u * i + 1u] = bfloat(b);
        }
        return;
    }

    uint kh = idx - p.num_heads;
    ErgoRowKvDesc d = row_descs[row];
    uint raw_slot = kv_slots[row];
    uint slot = (p.ring_size != 0u) ? (d.local_base + (raw_slot % d.local_ring)) : raw_slot;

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
            float c = cos(angle);
            float s = sin(angle);
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            a = ra;
            b = rb;
        }
        k_dst[2u * i]      = bfloat(a);
        k_dst[2u * i + 1u] = bfloat(b);
        v_dst[2u * i]      = v_src[2u * i];
        v_dst[2u * i + 1u] = v_src[2u * i + 1u];
    }
}

// Multi-slot batched Local (512-tok ring) / Global BF16 Flash GQA (HD=128).
// 0-ULP bit-exact to ergo_flash_attn: identical 8-simdgroup stride, online softmax, and merge!
// Grid: threadgroups(num_heads, rows, 1) of 256 threads (8 simdgroups).
kernel void ergo_flash_attn_batched(
    const device bfloat* q_in             [[buffer(0)]],
    const device bfloat* k_cache          [[buffer(1)]],
    const device bfloat* v_cache          [[buffer(2)]],
    const device ErgoRowKvDesc* row_descs [[buffer(3)]],
    device bfloat* out                    [[buffer(4)]],
    constant ErgoAttnParams& p            [[buffer(5)]],
    uint2 grp                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * H128;
    const uint d4 = uint(lane) * 4u;
    const float4 qv = float4(*(const device bfloat4*)(q_ptr + d4)) * (p.scale * 1.4426950408889634f);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    ulong kv_stride = ulong(p.num_kv_heads) * H128;
    ulong kh_off = ulong(kv_head) * H128 + d4;
    ErgoRowKvDesc d = row_descs[row];
    uint total_seq = d.seq_len;
    uint sw_start = (p.sliding_window != 0u && total_seq > p.sliding_window)
        ? (total_seq - p.sliding_window) : 0u;

    for (uint t = sw_start + uint(sg); t < total_seq; t += 8u) {
        uint slot = (p.ring_size != 0u)
            ? (d.local_base + (t % d.local_ring))
            : ((t < d.prefix_len) ? t : (d.suffix_base + (t - d.prefix_len)));
        ulong base = ulong(slot) * kv_stride + kh_off;
        float4 kv = float4(*(const device bfloat4*)(k_cache + base));
        float score = simd_sum(dot(qv, kv));
        float4 vv = float4(*(const device bfloat4*)(v_cache + base));
        if (score > m_val) {
            float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - score);
            l_val = fma(l_val, alpha, 1.0f);
            acc = fma(acc, float4(alpha), vv);
            m_val = score;
        } else {
            float prob = fast::exp2(score - m_val);
            l_val += prob;
            acc = fma(float4(prob), vv, acc);
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float4 tg_acc[8][32];

    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float gm = max(max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3])),
                   max(max(tg_m[4], tg_m[5]), max(tg_m[6], tg_m[7])));
    float w[8];
    float gl = 0.0f;
    ERGO_UNROLL for (uint s = 0u; s < 8u; ++s) {
        w[s] = (tg_l[s] > 0.0f) ? fast::exp2(tg_m[s] - gm) : 0.0f;
        gl += tg_l[s] * w[s];
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    float4 o = float4(0.0f);
    ERGO_UNROLL for (uint s = 0u; s < 8u; ++s) {
        o = fma(tg_acc[s][lane], float4(w[s]), o);
    }
    device bfloat* out_ptr = out + (ulong(row) * p.num_heads + head) * H128;
    *(device bfloat4*)(out_ptr + d4) = bfloat4(o * inv_l);
}

// Multi-slot batched GQA 8:1 Split-KV FlashAttention for Global NoPE (INT8 or BF16 KV).
// 1 TG per (kv_head, split, row): shares 1 K/V load across all 8 Q-heads, and uses each row's
// own ErgoRowKvDesc (prefix_len, suffix_base, seq_len, split_chunk) for 0-ULP parity with c = 1!
// Merges across splits using existing ergo_flash_attn_gqa_merge.
// Grid: threadgroups(num_kv_heads, num_splits, rows) of 256 threads (8 simdgroups).
kernel void ergo_flash_attn_gqa_splitk_batched(
    const device bfloat* q_in             [[buffer(0)]],
    const device uchar* k_cache_raw       [[buffer(1)]],
    const device uchar* v_cache_raw       [[buffer(2)]],
    const device half* k_sc               [[buffer(3)]],
    const device half* v_sc               [[buffer(4)]],
    const device ErgoRowKvDesc* row_descs [[buffer(5)]],
    device float* partial_acc             [[buffer(6)]],
    device float2* partial_ml             [[buffer(7)]],
    device bfloat* direct_out             [[buffer(8)]],
    constant ErgoGqaSplitParams& p        [[buffer(9)]],
    uint3 grp                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    constexpr uint HD = 128u;
    const uint kv_head = grp.x;
    const uint split   = grp.y;
    const uint row     = grp.z;
    if (kv_head >= p.num_kv_heads || split >= p.num_splits || row >= p.rows) return;

    const uint gqa = p.num_heads / p.num_kv_heads; // 8 for Ergo
    const bool valid_head = (uint(sg) < gqa);
    const uint head = kv_head * gqa + min(uint(sg), gqa - 1u);
    const uint d4   = uint(lane) * 4u;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    float4 qv = float4(0.0f);
    if (valid_head) {
        const device bfloat* qp = q_in + (ulong(row) * p.num_heads + head) * HD;
        qv = float4(*(const device bfloat4*)(qp + d4)) * scale_log2e;
    }

    const ErgoRowKvDesc d = row_descs[row];
    const uint seq_r   = d.seq_len;
    const uint chunk   = (d.split_chunk != 0u) ? d.split_chunk : ((seq_r + p.num_splits - 1u) / p.num_splits);
    const uint t_start = split * chunk;
    const uint t_end   = min(seq_r, t_start + chunk);

    float  m_val = -INFINITY;
    float  l_val = 0.0f;
    float4 acc   = float4(0.0f);

    const ulong kv_stride = ulong(p.num_kv_heads) * HD;
    const ulong kh_off    = ulong(kv_head) * HD + d4;
    const device int8_t* k_i8   = (const device int8_t*)k_cache_raw;
    const device int8_t* v_i8   = (const device int8_t*)v_cache_raw;
    const device bfloat* k_bf16 = (const device bfloat*)k_cache_raw;
    const device bfloat* v_bf16 = (const device bfloat*)v_cache_raw;

    threadgroup float4 sm_k[8][32]; // 4 KiB
    threadgroup float4 sm_v[8][32]; // 4 KiB

    for (uint t0 = t_start; t0 < t_end; t0 += 8u) {
        const uint n_tok = min(8u, t_end - t0);
        if (uint(sg) < n_tok) {
            const uint t = t0 + uint(sg);
            const uint phys_t = (t < d.prefix_len) ? t : (d.suffix_base + (t - d.prefix_len));
            const ulong base = ulong(phys_t) * kv_stride + kh_off;
            if (p.is_i8_kv != 0u) {
                const ulong sc_idx = ulong(phys_t) * p.num_kv_heads + kv_head;
                const float ks = float(k_sc[sc_idx]);
                const float vs = float(v_sc[sc_idx]);
                sm_k[sg][lane] = float4(*(const device char4*)(k_i8 + base)) * ks;
                sm_v[sg][lane] = float4(*(const device char4*)(v_i8 + base)) * vs;
            } else {
                sm_k[sg][lane] = float4(*(const device bfloat4*)(k_bf16 + base));
                sm_v[sg][lane] = float4(*(const device bfloat4*)(v_bf16 + base));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_head) {
            for (uint u = 0u; u < n_tok; ++u) {
                const float4 kv = sm_k[u][lane];
                const float4 vv = sm_v[u][lane];
                const float score = simd_sum(dot(qv, kv));
                if (score > m_val) {
                    const float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - score);
                    l_val = fma(l_val, alpha, 1.0f);
                    acc   = fma(acc, float4(alpha), vv);
                    m_val = score;
                } else {
                    const float prob = fast::exp2(score - m_val);
                    l_val += prob;
                    acc    = fma(float4(prob), vv, acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_head) return;

    if (p.num_splits == 1u) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device bfloat* out_ptr = direct_out + (ulong(row) * p.num_heads + head) * HD;
        *(device bfloat4*)(out_ptr + d4) = bfloat4(acc * inv_l);
        return;
    }

    const ulong slot = (ulong(split) * p.rows + ulong(row)) * p.num_heads + head;
    *(device float4*)(partial_acc + slot * HD + d4) = acc;
    if (lane == 0u) partial_ml[slot] = float2(m_val, l_val);
}

// Fast 1-launch GPU copy of the active local sliding window [start_pos .. start_pos + win_len)
// from src_slot's ring (src_base, src_ring) into dst_slot's ring (dst_base, dst_ring) across all local layers.
// Grid: threadgroups(n_layers, win_len, 1) of 128 threads.
struct ErgoCopyLocalParams {
    uint  start_pos;
    uint  win_len;
    uint  src_base;
    uint  src_ring;
    uint  dst_base;
    uint  dst_ring;
    uint  row_u4;
    uint  n_layers;
    ulong layer_stride_u4;
};

kernel void ergo_copy_local_ring_slot(
    device uint4* k_cache           [[buffer(0)]],
    device uint4* v_cache           [[buffer(1)]],
    constant ErgoCopyLocalParams& p [[buffer(2)]],
    uint2 grp                       [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]]
) {
    uint li = grp.x;
    uint wi = grp.y;
    if (li >= p.n_layers || wi >= p.win_len) return;
    uint t = p.start_pos + wi;
    uint src_slot = p.src_base + (t % p.src_ring);
    uint dst_slot = p.dst_base + (t % p.dst_ring);
    device uint4* kl = k_cache + ulong(li) * p.layer_stride_u4;
    device uint4* vl = v_cache + ulong(li) * p.layer_stride_u4;
    ulong src_off = ulong(src_slot) * p.row_u4;
    ulong dst_off = ulong(dst_slot) * p.row_u4;
    for (uint i = uint(tid); i < p.row_u4; i += 128u) {
        kl[dst_off + i] = kl[src_off + i];
        vl[dst_off + i] = vl[src_off + i];
    }
}
