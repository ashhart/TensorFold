// Muse Glimmer dense BF16/FP16 CUDA pointwise, norm, QK-norm/rotary, and softcap kernels.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"

namespace mg_cuda {

using tf_common::block_sum_serial;
using tf_common::rms_scale;
using tf_common::warp_sum;
using tf_glue::tf_sigmoid;
using tf_glue::tf_silu;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr float kSoftcapClamp = 15.0f;

__device__ __forceinline__ float load_f16_or_bf16(const uint16_t* p, int64_t idx, int is_fp16) {
    const uint16_t raw = p[idx];
    return is_fp16 ? __half2float(__ushort_as_half(raw))
                   : __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ uint16_t store_f16_or_bf16(float v, int is_fp16) {
    return is_fp16 ? __half_as_ushort(__float2half_rn(v))
                   : __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float round_f16_or_bf16(float v, int is_fp16) {
    const uint16_t raw = store_f16_or_bf16(v, is_fp16);
    return is_fp16 ? __half2float(__ushort_as_half(raw))
                   : __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ float norm_weight(const uint16_t* w, int idx, int centered, int is_fp16) {
    const float val = load_f16_or_bf16(w, static_cast<int64_t>(idx), is_fp16);
    return centered ? __fadd_rn(1.0f, val) : val;
}

}  // namespace mg_cuda

// Gather embeddings and apply weightless RMSNorm (embed_norm) into FP32 residual rows.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_embed_lookup(const uint16_t* __restrict__ table, const uint32_t* __restrict__ ids,
                   float* __restrict__ out, int hidden, int vocab, float eps, int is_fp16) {
    __shared__ float scratch[mg_cuda::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t dst_base = row * static_cast<int64_t>(hidden);
    const uint32_t tok = ids[row];
    if (tok >= static_cast<uint32_t>(vocab)) {
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) out[dst_base + d] = 0.0f;
        return;
    }
    const int64_t src_base = static_cast<int64_t>(tok) * static_cast<int64_t>(hidden);
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = mg_cuda::load_f16_or_bf16(table, src_base + d, is_fp16);
        ss = __fmaf_rn(v, v, ss);
    }
    ss = mg_cuda::block_sum_serial(ss, scratch);
    const float inv = mg_cuda::rms_scale(ss, hidden, eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = mg_cuda::load_f16_or_bf16(table, src_base + d, is_fp16);
        out[dst_base + d] = mg_cuda::round_f16_or_bf16(__fmul_rn(v, inv), is_fp16);
    }
}

// RMSNorm (centered 1+w for layer norms, plain w for final norm) into verbatim BF16/FP16 output.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_rmsnorm(const void* __restrict__ x, int x_is_f32, const uint16_t* __restrict__ w,
              uint16_t* __restrict__ out, int hidden, float eps, int centered, int is_fp16) {
    __shared__ float scratch[mg_cuda::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(hidden);
    const float* xf = static_cast<const float*>(x);
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = x_is_f32 ? xf[base + d] : mg_cuda::load_f16_or_bf16(x16, base + d, is_fp16);
        ss = __fmaf_rn(v, v, ss);
    }
    ss = mg_cuda::block_sum_serial(ss, scratch);
    const float inv = mg_cuda::rms_scale(ss, hidden, eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = x_is_f32 ? xf[base + d] : mg_cuda::load_f16_or_bf16(x16, base + d, is_fp16);
        const float scale = mg_cuda::norm_weight(w, d, centered, is_fp16);
        const float normed = __fmul_rn(__fmul_rn(v, inv), scale);
        out[base + d] = mg_cuda::store_f16_or_bf16(normed, is_fp16);
    }
}

// Post-sublayer centered RMSNorm added into FP32 residual, with optional next norm (centered or plain).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_post_norm_residual(float* __restrict__ residual, const uint16_t* __restrict__ sublayer,
                         const uint16_t* __restrict__ post_w, const uint16_t* __restrict__ next_w,
                         uint16_t* __restrict__ next_out, int hidden, float post_eps,
                         float next_eps, int next_centered, int is_fp16) {
    __shared__ float scratch[mg_cuda::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(hidden);
    float ss_sub = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float y = mg_cuda::load_f16_or_bf16(sublayer, base + d, is_fp16);
        ss_sub = __fmaf_rn(y, y, ss_sub);
    }
    ss_sub = mg_cuda::block_sum_serial(ss_sub, scratch);
    const float inv_sub = mg_cuda::rms_scale(ss_sub, hidden, post_eps);
    float ss_res = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float y = mg_cuda::load_f16_or_bf16(sublayer, base + d, is_fp16);
        const float pw = mg_cuda::norm_weight(post_w, d, 1, is_fp16);
        const float upd = __fadd_rn(residual[base + d], __fmul_rn(__fmul_rn(y, inv_sub), pw));
        residual[base + d] = upd;
        ss_res = __fmaf_rn(upd, upd, ss_res);
    }
    if (!next_w || !next_out) return;
    ss_res = mg_cuda::block_sum_serial(ss_res, scratch);
    const float inv_res = mg_cuda::rms_scale(ss_res, hidden, next_eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float r = residual[base + d];
        const float nw = mg_cuda::norm_weight(next_w, d, next_centered, is_fp16);
        next_out[base + d] = mg_cuda::store_f16_or_bf16(__fmul_rn(__fmul_rn(r, inv_res), nw), is_fp16);
    }
}

// Per-head weightless QK-norm (Q scaled by qk_scale), NeoX RoPE/NoPE, and verbatim KV cache write.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_rope_neox_kv_write(uint16_t* __restrict__ q_io, const uint16_t* __restrict__ k_in,
                         const uint16_t* __restrict__ v_in, uint16_t* __restrict__ k_cache,
                         uint16_t* __restrict__ v_cache, const int64_t* __restrict__ positions,
                         int q_heads, int kv_heads, int head_dim, int64_t kv_slots,
                         int ring_window, double rope_theta, float qk_scale, float eps,
                         int is_fp16) {
    const int64_t row = blockIdx.x;
    const int64_t pos = positions[row];
    if (pos < 0 || kv_slots <= 0) return;
    const int64_t slot = ring_window > 0 ? (pos % kv_slots) : pos;
    if (slot < 0 || slot >= kv_slots) return;
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];
    const int half = head_dim >> 1;
    const bool use_rope = rope_theta > 0.0;
    if (use_rope) {
        for (int p = threadIdx.x; p < half; p += blockDim.x) {
            const double inv = exp((-2.0 * static_cast<double>(p) / static_cast<double>(head_dim)) * log(rope_theta));
            constexpr double kInvTwoPi = 0.15915494309189533577;
            constexpr double kTwoPi = 6.28318530717958647692;
            const double ang = static_cast<double>(pos) * inv;
            const double red = ang - rint(ang * kInvTwoPi) * kTwoPi;
            float s_a, c_a;
            __sincosf(static_cast<float>(red), &s_a, &c_a);
            s_cos[p] = c_a;
            s_sin[p] = s_a;
        }
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int64_t q_row_base = row * static_cast<int64_t>(q_heads) * static_cast<int64_t>(head_dim);
    for (int h = warp; h < q_heads; h += warps) {
        const int64_t off = q_row_base + static_cast<int64_t>(h) * head_dim;
        float ss = 0.0f;
        for (int p = lane; p < half; p += 32) {
            const float a0 = mg_cuda::load_f16_or_bf16(q_io, off + p, is_fp16);
            const float a1 = mg_cuda::load_f16_or_bf16(q_io, off + p + half, is_fp16);
            ss = __fmaf_rn(a0, a0, ss);
            ss = __fmaf_rn(a1, a1, ss);
        }
        ss = mg_cuda::warp_sum(ss);
        const float q_mult = __fmul_rn(mg_cuda::rms_scale(ss, head_dim, eps), qk_scale);
        for (int p = lane; p < half; p += 32) {
            const float x0 = mg_cuda::round_f16_or_bf16(
                __fmul_rn(mg_cuda::load_f16_or_bf16(q_io, off + p, is_fp16), q_mult), is_fp16);
            const float x1 = mg_cuda::round_f16_or_bf16(
                __fmul_rn(mg_cuda::load_f16_or_bf16(q_io, off + p + half, is_fp16), q_mult), is_fp16);
            if (use_rope) {
                const float c = s_cos[p];
                const float s = s_sin[p];
                q_io[off + p] = mg_cuda::store_f16_or_bf16(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)), is_fp16);
                q_io[off + p + half] = mg_cuda::store_f16_or_bf16(__fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c)), is_fp16);
            } else {
                q_io[off + p] = mg_cuda::store_f16_or_bf16(x0, is_fp16);
                q_io[off + p + half] = mg_cuda::store_f16_or_bf16(x1, is_fp16);
            }
        }
    }
    const int64_t kv_in_base = row * static_cast<int64_t>(kv_heads) * static_cast<int64_t>(head_dim);
    const int64_t kv_dst_base = slot * static_cast<int64_t>(kv_heads) * static_cast<int64_t>(head_dim);
    for (int h = warp; h < kv_heads; h += warps) {
        const int64_t src_off = kv_in_base + static_cast<int64_t>(h) * head_dim;
        const int64_t dst_off = kv_dst_base + static_cast<int64_t>(h) * head_dim;
        float ss = 0.0f;
        for (int p = lane; p < half; p += 32) {
            const float a0 = mg_cuda::load_f16_or_bf16(k_in, src_off + p, is_fp16);
            const float a1 = mg_cuda::load_f16_or_bf16(k_in, src_off + p + half, is_fp16);
            ss = __fmaf_rn(a0, a0, ss);
            ss = __fmaf_rn(a1, a1, ss);
        }
        ss = mg_cuda::warp_sum(ss);
        const float k_mult = mg_cuda::rms_scale(ss, head_dim, eps);
        for (int p = lane; p < half; p += 32) {
            const float k0 = mg_cuda::round_f16_or_bf16(
                __fmul_rn(mg_cuda::load_f16_or_bf16(k_in, src_off + p, is_fp16), k_mult), is_fp16);
            const float k1 = mg_cuda::round_f16_or_bf16(
                __fmul_rn(mg_cuda::load_f16_or_bf16(k_in, src_off + p + half, is_fp16), k_mult), is_fp16);
            if (use_rope) {
                const float c = s_cos[p];
                const float s = s_sin[p];
                k_cache[dst_off + p] = mg_cuda::store_f16_or_bf16(__fsub_rn(__fmul_rn(k0, c), __fmul_rn(k1, s)), is_fp16);
                k_cache[dst_off + p + half] = mg_cuda::store_f16_or_bf16(__fadd_rn(__fmul_rn(k0, s), __fmul_rn(k1, c)), is_fp16);
            } else {
                k_cache[dst_off + p] = mg_cuda::store_f16_or_bf16(k0, is_fp16);
                k_cache[dst_off + p + half] = mg_cuda::store_f16_or_bf16(k1, is_fp16);
            }
            v_cache[dst_off + p] = v_in[src_off + p];
            v_cache[dst_off + p + half] = v_in[src_off + p + half];
        }
    }
}

// Sigmoid attention output gating: out = round(attn * sigmoid(gate)).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_attn_gate_sigmoid(const uint16_t* __restrict__ attn, const uint16_t* __restrict__ gate,
                        uint16_t* __restrict__ out, int64_t count, int is_fp16) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float a = mg_cuda::load_f16_or_bf16(attn, i, is_fp16);
    const float g = mg_cuda::load_f16_or_bf16(gate, i, is_fp16);
    out[i] = mg_cuda::store_f16_or_bf16(__fmul_rn(a, mg_cuda::tf_sigmoid(g)), is_fp16);
}

// Dense SwiGLU activation: out = round(silu(gate) * up).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_swiglu(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
             uint16_t* __restrict__ out, int64_t count, int is_fp16) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float g = mg_cuda::load_f16_or_bf16(gate, i, is_fp16);
    const float u = mg_cuda::load_f16_or_bf16(up, i, is_fp16);
    out[i] = mg_cuda::store_f16_or_bf16(__fmul_rn(mg_cuda::tf_silu(g), u), is_fp16);
}

// Final logits post-op: scale by output_multiplier, then apply clamped tanh softcap [-15, 15].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_logit_softcap(float* __restrict__ logits, int64_t count, float output_multiplier, float softcap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float scaled = __fmul_rn(logits[i], output_multiplier);
    if (softcap <= 0.0f) {
        logits[i] = scaled;
        return;
    }
    if (isnan(scaled)) {
        logits[i] = scaled;
        return;
    }
    float u = __fdiv_rn(scaled, softcap);
    if (u > mg_cuda::kSoftcapClamp) u = mg_cuda::kSoftcapClamp;
    if (u < -mg_cuda::kSoftcapClamp) u = -mg_cuda::kSoftcapClamp;
    logits[i] = __fmul_rn(softcap, tanhf(u));
}

// Exact FP32 greedy argmax per row with first-max tie-break and non-finite (NaN/Inf) detection.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_argmax_f32(const float* __restrict__ logits, uint32_t* __restrict__ out_tokens,
                 uint32_t* __restrict__ out_nonfinite, int vocab) {
    __shared__ float s_val[mg_cuda::kWarps];
    __shared__ uint32_t s_idx[mg_cuda::kWarps];
    __shared__ uint32_t s_nf[mg_cuda::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(vocab);
    float best_val = -INFINITY;
    uint32_t best_idx = 0u;
    uint32_t has_nf = (vocab <= 0) ? 1u : 0u;
    if ((vocab & 3) == 0) {
        const int v4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(logits + base);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            const float4 q = row4[i];
            const uint32_t b = static_cast<uint32_t>(i << 2);
            const float vals[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v = vals[k];
                const uint32_t id = b + static_cast<uint32_t>(k);
                if (!isfinite(v)) {
                    has_nf = 1u;
                } else if (v > best_val || (v == best_val && id < best_idx)) {
                    best_val = v;
                    best_idx = id;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const float v = logits[base + i];
            if (!isfinite(v)) {
                has_nf = 1u;
            } else if (v > best_val || (v == best_val && static_cast<uint32_t>(i) < best_idx)) {
                best_val = v;
                best_idx = static_cast<uint32_t>(i);
            }
        }
    }
    const unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(mask, best_val, off);
        const uint32_t oi = __shfl_xor_sync(mask, best_idx, off);
        const uint32_t onf = __shfl_xor_sync(mask, has_nf, off);
        has_nf |= onf;
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
        s_nf[warp] = has_nf;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0];
        uint32_t bi = s_idx[0];
        uint32_t nf = s_nf[0];
        for (int w = 1; w < mg_cuda::kWarps; ++w) {
            nf |= s_nf[w];
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        out_nonfinite[row] = nf;
        out_tokens[row] = nf ? 0u : bi;
    }
}

#include "muse_glimmer/ops_fused.cuh"

#include "muse_glimmer/ops_topk.cuh"
