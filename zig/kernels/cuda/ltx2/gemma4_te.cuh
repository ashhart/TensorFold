#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"

// Gemma 4 12B text encoder CUDA kernels: RMSNorm, residual*scalar, QK-RoPE+V-norm, causal attn, GeGLU.
namespace tf_ltx2_g4 {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ bf16 to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float gelu_tanh_f32(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

using tf_common::block_sum_serial;
using tf_common::warp_sum;

}  // namespace tf_ltx2_g4

// Gemma 4 RMSNorm: y = bf16((x * rsqrt(mean(x^2) + eps)) * w); w null gives weightless RMSNorm.
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ w,
                 __nv_bfloat16* y, int rows, int width, float eps) {
    __shared__ float scratch[8];
    const int r = blockIdx.x;
    if (r >= rows || width <= 0) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * width;
    __nv_bfloat16* yr = y + static_cast<int64_t>(r) * width;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        const float v = tf_ltx2_g4::ld(xr + i);
        ss += v * v;
    }
    const float tot = tf_ltx2_g4::block_sum_serial(ss, scratch);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(width)), eps)));
    for (int i = threadIdx.x; i < width; i += 256) {
        const float nv = tf_ltx2_g4::ld(xr + i) * inv;
        yr[i] = tf_ltx2_g4::to_bf16(w ? (nv * tf_ltx2_g4::ld(w + i)) : nv);
    }
}

// Residual add with optional Gemma 4 layer_scalar: dst = bf16(bf16(r + x) * scalar[0]).
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_add_scale_residual(const __nv_bfloat16* r, const __nv_bfloat16* x,
                           const __nv_bfloat16* __restrict__ scalar, __nv_bfloat16* dst, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    float v = __bfloat162float(tf_ltx2_g4::to_bf16(tf_ltx2_g4::ld(r + i) + tf_ltx2_g4::ld(x + i)));
    if (scalar) v = v * tf_ltx2_g4::ld(scalar);
    dst[i] = tf_ltx2_g4::to_bf16(v);
}

// Gemma 4 Q/K head RMSNorm + half-split RoPE and weightless V RMSNorm (reads raw K if k_eq_v != 0).
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_qk_rope_vnorm(__nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
                      const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
                      const __nv_bfloat16* __restrict__ cos_tab, const __nv_bfloat16* __restrict__ sin_tab,
                      int seq_len, int n_q, int n_kv, int head_dim, int k_eq_v, float eps) {
    __shared__ float scratch[8];
    __shared__ float buf[512];
    const int t = blockIdx.x;
    const int slot = blockIdx.y;
    if (t >= seq_len || slot >= n_q + n_kv || head_dim <= 0 || head_dim > 512) return;

    const int half_d = head_dim >> 1;
    const __nv_bfloat16* cs = cos_tab + static_cast<int64_t>(t) * head_dim;
    const __nv_bfloat16* sn = sin_tab + static_cast<int64_t>(t) * head_dim;

    if (slot < n_q) {
        __nv_bfloat16* qh = Q + (static_cast<int64_t>(t) * n_q + slot) * head_dim;
        float ss = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            const float v = tf_ltx2_g4::ld(qh + d);
            buf[d] = v;
            ss += v * v;
        }
        const float tot = tf_ltx2_g4::block_sum_serial(ss, scratch);
        const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(head_dim)), eps)));
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            buf[d] = __bfloat162float(tf_ltx2_g4::to_bf16((buf[d] * inv) * tf_ltx2_g4::ld(q_norm + d)));
        }
        __syncthreads();
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            const int partner = (d < half_d) ? (d + half_d) : (d - half_d);
            const float c = tf_ltx2_g4::ld(cs + d);
            const float s = tf_ltx2_g4::ld(sn + d);
            const float rot = (d < half_d) ? (buf[d] * c - buf[partner] * s) : (buf[d] * c + buf[partner] * s);
            qh[d] = tf_ltx2_g4::to_bf16(rot);
        }
        return;
    }

    const int kv = slot - n_q;
    __nv_bfloat16* kh = K + (static_cast<int64_t>(t) * n_kv + kv) * head_dim;
    __nv_bfloat16* vh = V + (static_cast<int64_t>(t) * n_kv + kv) * head_dim;
    float kss = 0.0f;
    float vss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        const float kv_val = tf_ltx2_g4::ld(kh + d);
        buf[d] = kv_val;
        kss += kv_val * kv_val;
        const float vv_val = k_eq_v ? kv_val : tf_ltx2_g4::ld(vh + d);
        vss += vv_val * vv_val;
    }
    const float vtot = tf_ltx2_g4::block_sum_serial(vss, scratch);
    const float inv_v = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(vtot, static_cast<float>(head_dim)), eps)));
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        const float vv_val = k_eq_v ? buf[d] : tf_ltx2_g4::ld(vh + d);
        vh[d] = tf_ltx2_g4::to_bf16(vv_val * inv_v);
    }
    const float ktot = tf_ltx2_g4::block_sum_serial(kss, scratch);
    const float inv_k = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ktot, static_cast<float>(head_dim)), eps)));
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        buf[d] = __bfloat162float(tf_ltx2_g4::to_bf16((buf[d] * inv_k) * tf_ltx2_g4::ld(k_norm + d)));
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        const int partner = (d < half_d) ? (d + half_d) : (d - half_d);
        const float c = tf_ltx2_g4::ld(cs + d);
        const float s = tf_ltx2_g4::ld(sn + d);
        const float rot = (d < half_d) ? (buf[d] * c - buf[partner] * s) : (buf[d] * c + buf[partner] * s);
        kh[d] = tf_ltx2_g4::to_bf16(rot);
    }
}

template <int PER>
__device__ __forceinline__ void g4_causal_attn_body(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const uint8_t* __restrict__ mask,
    __nv_bfloat16* __restrict__ O, int seq_len, int n_q, int n_kv, int window, float scale) {
    constexpr int HEAD_DIM = PER * 32;
    const int q_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    if (q_pos >= seq_len || q_head >= n_q || n_kv <= 0) return;

    __nv_bfloat16* out_row = O + (static_cast<int64_t>(q_pos) * n_q + q_head) * HEAD_DIM;
    if (mask && mask[q_pos] == 0) {
        const __nv_bfloat16 zero = tf_ltx2_g4::to_bf16(0.0f);
        for (int d = threadIdx.x; d < HEAD_DIM; d += 256) out_row[d] = zero;
        return;
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kv_head = q_head / (n_q / n_kv);
    const __nv_bfloat16* q_row = Q + (static_cast<int64_t>(q_pos) * n_q + q_head) * HEAD_DIM;

    float q_reg[PER];
    float acc_reg[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        q_reg[i] = tf_ltx2_g4::ld(q_row + lane + 32 * i);
        acc_reg[i] = 0.0f;
    }

    const int k_lo = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int k = k_lo + warp; k <= q_pos; k += 8) {
        if (mask && mask[k] == 0) continue;
        const int64_t kv_off = (static_cast<int64_t>(k) * n_kv + kv_head) * HEAD_DIM;
        const __nv_bfloat16* k_row = K + kv_off;
        const __nv_bfloat16* v_row = V + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) dot += q_reg[i] * tf_ltx2_g4::ld(k_row + lane + 32 * i);
        const float score = tf_ltx2_g4::warp_sum(dot) * scale;

        const bool better = score > m_w;
        const float e = (m_w == -INFINITY) ? 0.0f : expf(better ? (m_w - score) : (score - m_w));
        const float alpha = better ? e : 1.0f;
        const float w = better ? 1.0f : e;
        l_w = l_w * alpha + w;
#pragma unroll
        for (int i = 0; i < PER; ++i) acc_reg[i] = acc_reg[i] * alpha + w * tf_ltx2_g4::ld(v_row + lane + 32 * i);
        if (better) m_w = score;
    }

    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float red[8][128];
    if (lane == 0) wm[warp] = m_w;
    __syncthreads();
    float m_all = -INFINITY;
#pragma unroll
    for (int s = 0; s < 8; ++s) m_all = fmaxf(m_all, wm[s]);
    if (m_all == -INFINITY) {
        const __nv_bfloat16 zero = tf_ltx2_g4::to_bf16(0.0f);
        for (int d = threadIdx.x; d < HEAD_DIM; d += 256) out_row[d] = zero;
        return;
    }

    const float sc_w = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_all);
    if (lane == 0) wl[warp] = l_w * sc_w;
    __syncthreads();
    float l_all = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) l_all += wl[s];
    const float inv_l = (l_all > 0.0f) ? __fdiv_rn(1.0f, l_all) : 0.0f;

#pragma unroll
    for (int base = 0; base < PER; base += 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) red[warp][j * 32 + lane] = acc_reg[base + j] * sc_w;
        __syncthreads();
        if (warp < 4) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) sum += red[s][warp * 32 + lane];
            out_row[lane + 32 * (base + warp)] = tf_ltx2_g4::to_bf16(sum * inv_l);
        }
        __syncthreads();
    }
}

// Gemma 4 causal attention: scale=1.0, sliding window, left-pad mask, head_dim 256 or 512, FP32 softmax.
extern "C" __global__ void __launch_bounds__(256, 2)
ltx2_g4_causal_attn(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                    const __nv_bfloat16* __restrict__ V, const uint8_t* __restrict__ mask,
                    __nv_bfloat16* __restrict__ O, int seq_len, int n_q, int n_kv,
                    int head_dim, int window, float scale) {
    if (head_dim == 256) {
        g4_causal_attn_body<8>(Q, K, V, mask, O, seq_len, n_q, n_kv, window, scale);
    } else if (head_dim == 512) {
        g4_causal_attn_body<16>(Q, K, V, mask, O, seq_len, n_q, n_kv, window, scale);
    }
}

// Gemma 4 GeGLU activation: out[i] = bf16(gelu_tanh(gate[i]) * up[i]).
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_geglu(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
              __nv_bfloat16* __restrict__ out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    out[i] = tf_ltx2_g4::to_bf16(tf_ltx2_g4::gelu_tanh_f32(tf_ltx2_g4::ld(gate + i)) * tf_ltx2_g4::ld(up + i));
}
