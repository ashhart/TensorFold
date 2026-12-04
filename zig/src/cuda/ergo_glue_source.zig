//! Embedded Ergo CUDA source fragment, joined by the symbol registry.
pub const text =
    \\// TensorFold Amazon-FMR/Ergo (ErgoForCausalLM) native CUDA serving kernels.
    \\// Compiled with IEEE-exact glue flags (--fmad=false --ftz=false --prec-div=true --prec-sqrt=true).
    \\#include <cuda_bf16.h>
    \\#include <math.h>
    \\#include <stdint.h>
    \\
    \\static __device__ __forceinline__ float ergo_bf16_to_f32(uint16_t b) {
    \\    return __uint_as_float(static_cast<uint32_t>(b) << 16);
    \\}
    \\
    \\static __device__ __forceinline__ uint16_t ergo_f32_to_bf16_u16(float f) {
    \\    __nv_bfloat16 b = __float2bfloat16_rn(f);
    \\    return *reinterpret_cast<const uint16_t*>(&b);
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_round_bf16_f32(float f) {
    \\    return __bfloat162float(__float2bfloat16_rn(f));
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_load_norm_w(const void* w, uint64_t idx, bool is_bf16) {
    \\    if (!w) return 1.0f;
    \\    if (is_bf16) {
    \\        return ergo_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(w) + idx));
    \\    }
    \\    return __ldg(reinterpret_cast<const float*>(w) + idx);
    \\}
    \\
    \\// Numerically stable Ergo spherical residual coefficients:
    \\//   alpha = sigmoid(s)
    \\//   beta  = sqrt(1 - alpha^2)                   for s < 1
    \\//         = alpha * sqrt(2*exp(-s) + exp(-2*s)) for s >= 1 (avoids cancellation at large s)
    \\static __device__ __forceinline__ void ergo_spherical_coeffs(float s, float& alpha, float& beta) {
    \\    float ems = expf(-s);
    \\    alpha = __fdiv_rn(1.0f, 1.0f + ems);
    \\    if (s < 1.0f) {
    \\        float rem = 1.0f - alpha * alpha;
    \\        beta = __fsqrt_rn(rem > 0.0f ? rem : 0.0f);
    \\    } else {
    \\        beta = alpha * __fsqrt_rn(2.0f * ems + ems * ems);
    \\    }
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_warp_sum(float v) {
    \\    #pragma unroll
    \\    for (int offset = 16; offset >= 1; offset >>= 1) {
    \\        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    \\    }
    \\    return v;
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_block_sum_256(float v, float* s_red, uint32_t warp, uint32_t lane) {
    \\    v = ergo_warp_sum(v);
    \\    if (lane == 0u) s_red[warp] = v;
    \\    __syncthreads();
    \\    if (warp == 0u) {
    \\        float wv = (lane < 8u) ? s_red[lane] : 0.0f;
    \\        wv = ergo_warp_sum(wv);
    \\        if (lane == 0u) s_red[0] = wv;
    \\    }
    \\    __syncthreads();
    \\    float total = s_red[0];
    \\    __syncthreads();
    \\    return total;
    \\}
    \\
    \\// ============================================================================
    \\// 1. Fused Ergo Sublayer Boundary:
    \\//    optional shared RMSNorm (bf16) -> bf16 add -> post_norm (eps=1e-12) ->
    \\//    gated spherical residual (s<1 / s>=1) -> FP32 residual + next_norm -> bf16 next_input
    \\//    grid = (num_tokens, 1, 1), block = 256.
    \\//    flags: bit 0 = post_w_bf16, bit 1 = next_w_bf16, bit 2 = shared_scale_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(256) void ergo_residual_norm_f32_bf16_k(
    \\    const uint16_t* __restrict__ branch_bf16,
    \\    const float* __restrict__ residual_in,
    \\    const void* __restrict__ post_w,
    \\    const float* __restrict__ residual_scale,
    \\    const void* __restrict__ next_w,
    \\    const uint16_t* __restrict__ shared_bf16,
    \\    const void* __restrict__ shared_scale,
    \\    float* __restrict__ residual_out,
    \\    uint16_t* __restrict__ next_input_bf16,
    \\    uint32_t hidden,
    \\    uint32_t branch_stride,
    \\    uint32_t res_stride,
    \\    uint32_t shared_stride,
    \\    uint32_t next_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    if (hidden == 0u) return;
    \\    const uint32_t tok = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\
    \\    const bool post_bf16 = (flags & 1u) != 0u;
    \\    const bool next_bf16 = (flags & 2u) != 0u;
    \\    const bool shared_w_bf16 = (flags & 4u) != 0u;
    \\    const bool has_shared = (shared_bf16 != nullptr);
    \\    const bool write_next = (next_w != nullptr && next_input_bf16 != nullptr);
    \\
    \\    const uint16_t* b_row = branch_bf16 + static_cast<uint64_t>(tok) * branch_stride;
    \\    const float* r_in_row = residual_in + static_cast<uint64_t>(tok) * res_stride;
    \\    float* r_out_row = residual_out + static_cast<uint64_t>(tok) * res_stride;
    \\    const uint16_t* sh_row = has_shared ? (shared_bf16 + static_cast<uint64_t>(tok) * shared_stride) : nullptr;
    \\    uint16_t* nxt_row = write_next ? (next_input_bf16 + static_cast<uint64_t>(tok) * next_stride) : nullptr;
    \\
    \\    __shared__ float s_red[8];
    \\    const float inv_h = __fdiv_rn(1.0f, static_cast<float>(hidden));
    \\
    \\    if (hidden <= 8192u) {
    \\        float reg[32];
    \\        uint32_t count = 0u;
    \\        float inv_rms_s = 0.0f;
    \\
    \\        if (has_shared) {
    \\            float sum_s = 0.0f;
    \\            for (uint32_t i = tid; i < hidden; i += 256u) {
    \\                float sv = ergo_bf16_to_f32(sh_row[i]);
    \\                reg[count++] = sv;
    \\                sum_s += sv * sv;
    \\            }
    \\            float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\            inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\        }
    \\
    \\        float sum_b = 0.0f;
    \\        count = 0u;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float bv = ergo_bf16_to_f32(b_row[i]);
    \\            if (has_shared) {
    \\                float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\                float s_norm = ergo_round_bf16_f32(reg[count] * inv_rms_s * sw);
    \\                bv = ergo_round_bf16_f32(bv + s_norm);
    \\            }
    \\            reg[count++] = bv;
    \\            sum_b += bv * bv;
    \\        }
    \\        float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\        float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\        float sum_r = 0.0f;
    \\        count = 0u;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\            float b_norm = reg[count] * inv_rms_b * pw;
    \\            float alpha = 0.0f, beta = 1.0f;
    \\            ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\            float res = alpha * b_norm + beta * r_in_row[i];
    \\            r_out_row[i] = res;
    \\            reg[count++] = res;
    \\            sum_r += res * res;
    \\        }
    \\
    \\        if (write_next) {
    \\            float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\            float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\            count = 0u;
    \\            for (uint32_t i = tid; i < hidden; i += 256u) {
    \\                float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\                nxt_row[i] = ergo_f32_to_bf16_u16(reg[count++] * inv_rms_r * nw);
    \\            }
    \\        }
    \\        return;
    \\    }
    \\
    \\    // General fallback for hidden > 8192 (unbounded hidden dimension).
    \\    float inv_rms_s = 0.0f;
    \\    if (has_shared) {
    \\        float sum_s = 0.0f;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float sv = ergo_bf16_to_f32(sh_row[i]);
    \\            sum_s += sv * sv;
    \\        }
    \\        float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\        inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\    }
    \\
    \\    float sum_b = 0.0f;
    \\    for (uint32_t i = tid; i < hidden; i += 256u) {
    \\        float bv = ergo_bf16_to_f32(b_row[i]);
    \\        if (has_shared) {
    \\            float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\            float s_norm = ergo_round_bf16_f32(ergo_bf16_to_f32(sh_row[i]) * inv_rms_s * sw);
    \\            bv = ergo_round_bf16_f32(bv + s_norm);
    \\        }
    \\        sum_b += bv * bv;
    \\    }
    \\    float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\    float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\    float sum_r = 0.0f;
    \\    for (uint32_t i = tid; i < hidden; i += 256u) {
    \\        float bv = ergo_bf16_to_f32(b_row[i]);
    \\        if (has_shared) {
    \\            float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\            float s_norm = ergo_round_bf16_f32(ergo_bf16_to_f32(sh_row[i]) * inv_rms_s * sw);
    \\            bv = ergo_round_bf16_f32(bv + s_norm);
    \\        }
    \\        float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\        float b_norm = bv * inv_rms_b * pw;
    \\        float alpha = 0.0f, beta = 1.0f;
    \\        ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\        float res = alpha * b_norm + beta * r_in_row[i];
    \\        r_out_row[i] = res;
    \\        sum_r += res * res;
    \\    }
    \\
    \\    if (write_next) {
    \\        float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\        float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\            nxt_row[i] = ergo_f32_to_bf16_u16(r_out_row[i] * inv_rms_r * nw);
    \\        }
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 2. Per-Head QK RMSNorm (eps=1e-12, BF16 rounded) + Interleaved-Pair (2i, 2i+1)
    \\//    FP32 RoPE (theta=1e6, double-precision phase for 1M context) for local layers.
    \\//    grid = (num_q_heads + num_kv_heads, num_tokens, 1), block = 32 (1 warp/head).
    \\//    flags: bit 0 = q_norm_bf16, bit 1 = k_norm_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(32) void ergo_qk_norm_interleaved_rope_k(
    \\    uint16_t* __restrict__ q_bf16,
    \\    uint16_t* __restrict__ k_bf16,
    \\    const void* __restrict__ q_norm_w,
    \\    const void* __restrict__ k_norm_w,
    \\    const int32_t* __restrict__ positions,
    \\    uint32_t num_q_heads,
    \\    uint32_t num_kv_heads,
    \\    uint32_t head_dim,
    \\    uint32_t q_stride,
    \\    uint32_t k_stride,
    \\    float eps,
    \\    float rope_theta,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t h_idx = blockIdx.x;
    \\    const uint32_t tok = blockIdx.y;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (h_idx >= num_q_heads + num_kv_heads || head_dim == 0u || (head_dim & 1u) != 0u) return;
    \\
    \\    const bool is_q = (h_idx < num_q_heads);
    \\    const uint32_t local_h = is_q ? h_idx : (h_idx - num_q_heads);
    \\    uint16_t* vec = is_q
    \\        ? (q_bf16 + static_cast<uint64_t>(tok) * q_stride + static_cast<uint64_t>(local_h) * head_dim)
    \\        : (k_bf16 + static_cast<uint64_t>(tok) * k_stride + static_cast<uint64_t>(local_h) * head_dim);
    \\    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    \\    const bool w_bf16 = is_q ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);
    \\
    \\    const uint32_t half_dim = head_dim >> 1;
    \\    float sum_sq = 0.0f;
    \\    for (uint32_t p = lane; p < half_dim; p += 32u) {
    \\        float v0 = ergo_bf16_to_f32(vec[2u * p]);
    \\        float v1 = ergo_bf16_to_f32(vec[2u * p + 1u]);
    \\        sum_sq += v0 * v0 + v1 * v1;
    \\    }
    \\    sum_sq = ergo_warp_sum(sum_sq);
    \\    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));
    \\
    \\    const double pos = static_cast<double>(positions[tok]);
    \\
    \\    for (uint32_t p = lane; p < half_dim; p += 32u) {
    \\        const uint32_t i0 = 2u * p;
    \\        const uint32_t i1 = i0 + 1u;
    \\        float x0 = ergo_round_bf16_f32(ergo_bf16_to_f32(vec[i0]) * inv_rms * ergo_load_norm_w(norm_w, i0, w_bf16));
    \\        float x1 = ergo_round_bf16_f32(ergo_bf16_to_f32(vec[i1]) * inv_rms * ergo_load_norm_w(norm_w, i1, w_bf16));
    \\        // the reference's fp32 inverse frequency 1 / fp32(theta^(2i/d)), an fp64 phase, fp64 trig kept in fp32
    \\        const float expo = __fdiv_rn(static_cast<float>(i0), static_cast<float>(head_dim));
    \\        const float inv_freq = __fdiv_rn(1.0f, static_cast<float>(pow(static_cast<double>(rope_theta), static_cast<double>(expo))));
    \\        double angle = pos * static_cast<double>(inv_freq);
    \\        float c = static_cast<float>(cos(angle));
    \\        float s = static_cast<float>(sin(angle));
    \\        float r0 = x0 * c - x1 * s;
    \\        float r1 = x0 * s + x1 * c;
    \\        vec[i0] = ergo_f32_to_bf16_u16(r0);
    \\        vec[i1] = ergo_f32_to_bf16_u16(r1);
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 3. Per-Head QK RMSNorm (eps=1e-12, BF16 rounded) for global NoPE layers.
    \\//    grid = (num_q_heads + num_kv_heads, num_tokens, 1), block = 32 (1 warp/head).
    \\//    flags: bit 0 = q_norm_bf16, bit 1 = k_norm_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(32) void ergo_qk_norm_nope_k(
    \\    uint16_t* __restrict__ q_bf16,
    \\    uint16_t* __restrict__ k_bf16,
    \\    const void* __restrict__ q_norm_w,
    \\    const void* __restrict__ k_norm_w,
    \\    uint32_t num_q_heads,
    \\    uint32_t num_kv_heads,
    \\    uint32_t head_dim,
    \\    uint32_t q_stride,
    \\    uint32_t k_stride,
    \\    float eps,
    \\    float qk_scale,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t h_idx = blockIdx.x;
    \\    const uint32_t tok = blockIdx.y;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (h_idx >= num_q_heads + num_kv_heads || head_dim == 0u) return;
    \\
    \\    const bool is_q = (h_idx < num_q_heads);
    \\    const uint32_t local_h = is_q ? h_idx : (h_idx - num_q_heads);
    \\    uint16_t* vec = is_q
    \\        ? (q_bf16 + static_cast<uint64_t>(tok) * q_stride + static_cast<uint64_t>(local_h) * head_dim)
    \\        : (k_bf16 + static_cast<uint64_t>(tok) * k_stride + static_cast<uint64_t>(local_h) * head_dim);
    \\    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    \\    const bool w_bf16 = is_q ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);
    \\
    \\    float sum_sq = 0.0f;
    \\    for (uint32_t i = lane; i < head_dim; i += 32u) {
    \\        float v = ergo_bf16_to_f32(vec[i]);
    \\        sum_sq += v * v;
    \\    }
    \\    sum_sq = ergo_warp_sum(sum_sq);
    \\    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));
    \\
    \\    for (uint32_t i = lane; i < head_dim; i += 32u) {
    \\        float v = ergo_bf16_to_f32(vec[i]);
    \\        float y = ergo_round_bf16_f32(v * inv_rms * ergo_load_norm_w(norm_w, i, w_bf16));
    \\        // a global layer's qk_scale (a bf16 value; 0: none) times the bf16 normed value, the product rounded to bf16
    \\        if (qk_scale != 0.0f) y = __fmul_rn(y, qk_scale);
    \\        vec[i] = ergo_f32_to_bf16_u16(y);
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 4. Ergo Sigmoid + Router-Bias Top-K Router (top_k = 8, scale = 2*sqrt(2)):
    \\//    probs = sigmoid(logits), sel = probs + router_bias
    \\//    top_ids = argtopk(sel, k) (tie-break: lower expert id wins)
    \\//    top_weights[r] = (probs[top_ids[r]] / sum_j probs[top_ids[j]]) * routed_scaling_factor
    \\//    grid = (num_tokens, 1, 1), block = 32 (1 warp/token).
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(32) void ergo_sigmoid_topk_router_k(
    \\    const float* __restrict__ logits,
    \\    const float* __restrict__ router_bias,
    \\    int32_t* __restrict__ top_ids,
    \\    float* __restrict__ top_weights,
    \\    uint32_t num_tokens,
    \\    uint32_t num_experts,
    \\    uint32_t top_k,
    \\    uint32_t logit_stride,
    \\    uint32_t out_stride,
    \\    float routed_scaling_factor
    \\) {
    \\    const uint32_t tok = blockIdx.x;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (tok >= num_tokens || num_experts == 0u || top_k == 0u) return;
    \\
    \\    const uint32_t k = (top_k < num_experts) ? ((top_k <= 32u) ? top_k : 32u) : ((num_experts <= 32u) ? num_experts : 32u);
    \\    const float* l_row = logits + static_cast<uint64_t>(tok) * logit_stride;
    \\
    \\    __shared__ int32_t s_ids[32];
    \\    __shared__ float s_probs[32];
    \\
    \\    for (uint32_t r = 0u; r < k; ++r) {
    \\        float best_sc = -3.402823466e+38f;
    \\        float best_p = 0.0f;
    \\        int32_t best_id = -1;
    \\
    \\        for (uint32_t e = lane; e < num_experts; e += 32u) {
    \\            bool taken = false;
    \\            for (uint32_t prev = 0u; prev < r; ++prev) {
    \\                if (s_ids[prev] == static_cast<int32_t>(e)) {
    \\                    taken = true;
    \\                    break;
    \\                }
    \\            }
    \\            if (taken) continue;
    \\
    \\            float p = __fdiv_rn(1.0f, 1.0f + expf(-l_row[e]));
    \\            float sc = p + (router_bias ? __ldg(router_bias + e) : 0.0f);
    \\            if (best_id < 0 || sc > best_sc || (sc == best_sc && static_cast<int32_t>(e) < best_id)) {
    \\                best_sc = sc;
    \\                best_p = p;
    \\                best_id = static_cast<int32_t>(e);
    \\            }
    \\        }
    \\
    \\        #pragma unroll
    \\        for (int offset = 16; offset >= 1; offset >>= 1) {
    \\            float o_sc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, offset);
    \\            float o_p = __shfl_xor_sync(0xFFFFFFFFu, best_p, offset);
    \\            int32_t o_id = __shfl_xor_sync(0xFFFFFFFFu, best_id, offset);
    \\            if (o_id >= 0 && (best_id < 0 || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
    \\                best_sc = o_sc;
    \\                best_p = o_p;
    \\                best_id = o_id;
    \\            }
    \\        }
    \\
    \\        if (lane == 0u) {
    \\            s_ids[r] = best_id;
    \\            s_probs[r] = best_p;
    \\        }
    \\        __syncwarp();
    \\    }
    \\
    \\    float p_lane = (lane < k) ? s_probs[lane] : 0.0f;
    \\    float prob_sum = ergo_warp_sum(p_lane);
    \\    // the reference's order: w / (sum + 1e-20) * routed_scaling_factor in fp32, then the weight rounded to bf16
    \\    const float denom = __fadd_rn(prob_sum, 1e-20f);
    \\
    \\    if (lane < k) {
    \\        top_ids[static_cast<uint64_t>(tok) * out_stride + lane] = s_ids[lane];
    \\        top_weights[static_cast<uint64_t>(tok) * out_stride + lane] = ergo_round_bf16_f32(__fmul_rn(__fdiv_rn(p_lane, denom), routed_scaling_factor));
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 5. Exact BF16 ReLU^2 Activation: bf16(relu(f32(x))^2)
    \\//    Used for Layer 0 dense FFN (32768) and L01..L63 shared experts (8192).
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(256) void ergo_relu2_bf16_k(
    \\    const uint16_t* __restrict__ x_in,
    \\    uint16_t* __restrict__ y_out,
    \\    uint64_t count
    \\) {
    \\    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    \\    uint64_t step = static_cast<uint64_t>(gridDim.x) * 256ull;
    \\    for (; idx < count; idx += step) {
    \\        float v = ergo_bf16_to_f32(x_in[idx]);
    \\        float r = (v > 0.0f) ? v : 0.0f;
    \\        y_out[idx] = ergo_f32_to_bf16_u16(r * r);
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 6. Standalone Ergo Per-Expert Output RMSNorm + Weighted Top-K Sum Finalize:
    \\//    For each active slot s in 0..top_k-1 with owned eid in [0, num_experts):
    \\//      y_norm_s = bf16(rms_norm_f32(ey[row, s, :], expert_norm_w[eid, :], eps))
    \\//    out[row, j] = bf16_or_f32(sum_{s} weights[row, s] * f32(y_norm_s[j]))
    \\//    grid = (rows, 1, 1), block = 256 (8 warps compute top_k=8 norms in parallel).
    \\//    flags: bit 0 = in_f32, bit 1 = out_f32, bit 2 = norm_w_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(256) void ergo_expert_rmsnorm_weighted_sum_bf16_k(
    \\    const void* __restrict__ ey,
    \\    const void* __restrict__ expert_norm_w,
    \\    const int32_t* __restrict__ picks,
    \\    const float* __restrict__ weights,
    \\    void* __restrict__ out,
    \\    uint32_t dims,
    \\    uint32_t num_experts,
    \\    uint32_t top_k,
    \\    uint32_t pick_stride,
    \\    uint32_t weight_stride,
    \\    uint32_t slot_stride,
    \\    uint32_t out_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    if (dims == 0u || top_k == 0u) return;
    \\    const uint32_t row = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\
    \\    const bool in_f32 = (flags & 1u) != 0u;
    \\    const bool out_f32 = (flags & 2u) != 0u;
    \\    const bool norm_bf16 = (flags & 4u) != 0u;
    \\    const uint32_t k = (top_k <= 32u) ? top_k : 32u;
    \\
    \\    __shared__ int32_t s_eid[32];
    \\    __shared__ float s_w[32];
    \\    __shared__ float s_inv_rms[32];
    \\
    \\    const float inv_d = __fdiv_rn(1.0f, static_cast<float>(dims));
    \\
    \\    // Phase 1: each warp reduces sum-of-squares for one expert slot in parallel.
    \\    for (uint32_t s = warp; s < k; s += 8u) {
    \\        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\        if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
    \\            if (lane == 0u) {
    \\                s_eid[s] = -1;
    \\                s_w[s] = 0.0f;
    \\                s_inv_rms[s] = 0.0f;
    \\            }
    \\            continue;
    \\        }
    \\        const uint64_t base = (static_cast<uint64_t>(row) * slot_stride + s) * dims;
    \\        float sum_sq = 0.0f;
    \\        if (in_f32) {
    \\            const float* src = reinterpret_cast<const float*>(ey) + base;
    \\            for (uint32_t j = lane; j < dims; j += 32u) {
    \\                float v = src[j];
    \\                sum_sq += v * v;
    \\            }
    \\        } else {
    \\            const uint16_t* src = reinterpret_cast<const uint16_t*>(ey) + base;
    \\            for (uint32_t j = lane; j < dims; j += 32u) {
    \\                float v = ergo_bf16_to_f32(src[j]);
    \\                sum_sq += v * v;
    \\            }
    \\        }
    \\        sum_sq = ergo_warp_sum(sum_sq);
    \\        if (lane == 0u) {
    \\            s_eid[s] = eid;
    \\            s_w[s] = weights[static_cast<uint64_t>(row) * weight_stride + s];
    \\            s_inv_rms[s] = __fdiv_rn(1.0f, __fsqrt_rn(sum_sq * inv_d + eps));
    \\        }
    \\    }
    \\    __syncthreads();
    \\
    \\    // Phase 2: coalesced per-channel BF16-rounded RMSNorm + FP32 weighted sum across top_k.
    \\    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    \\    for (uint32_t j = tid; j < dims; j += 256u) {
    \\        float acc = 0.0f;
    \\        for (uint32_t s = 0u; s < k; ++s) {
    \\            int32_t eid = s_eid[s];
    \\            if (eid < 0) continue;
    \\            const uint64_t base = (static_cast<uint64_t>(row) * slot_stride + s) * dims + j;
    \\            float y = in_f32
    \\                ? reinterpret_cast<const float*>(ey)[base]
    \\                : ergo_bf16_to_f32(reinterpret_cast<const uint16_t*>(ey)[base]);
    \\            float nw = ergo_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + j, norm_bf16);
    \\            float y_norm = ergo_round_bf16_f32(y * s_inv_rms[s] * nw);
    \\            acc += s_w[s] * y_norm;
    \\        }
    \\        if (out_f32) {
    \\            reinterpret_cast<float*>(out)[out_base + j] = acc;
    \\        } else {
    \\            reinterpret_cast<uint16_t*>(out)[out_base + j] = ergo_f32_to_bf16_u16(acc);
    \\        }
    \\    }
    \\}
    \\
    \\// ============================================================================
;
