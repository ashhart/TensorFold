// Mistral 5 core CUDA kernels (Wide Residual, norms, Clamped ReLU^2, GDP) for sm_121.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

// OCP FP4 E2M1 lookup table (4-bit signed magnitude).
__device__ __forceinline__ float fp4_e2m1(uint32_t nib) {
  static constexpr float lut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return lut[nib & 0xFu];
}

// E8M0 unsigned 8-bit exponent to float32 power-of-two scale.
__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
  if (s == 0) return ldexpf(1.0f, -127);
  uint32_t bits = static_cast<uint32_t>(s) << 23;
  return __uint_as_float(bits);
}

}  // namespace

extern "C" {

// Indirect embed_init reading token_id from d_meta[0] into FP32 wide residual streams.
__global__ void tf_ml5_embed_init_indirect(
    const __nv_bfloat16* __restrict__ tok_emb,
    float* __restrict__ streams,
    const int32_t* __restrict__ d_meta,
    int num_res, int dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const int token_id = d_meta[0];
  const float v = __bfloat162float(tok_emb[(int64_t)token_id * dim + c]);
  for (int r = 0; r < num_res; ++r) {
    streams[(int64_t)r * dim + c] = v;
  }
}

// Wide Residual read (FP32 streams) fused with RMSNorm (BF16 output).
__global__ void tf_ml5_wide_read_rms_norm(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float smem[];
  float* mix = smem;
  float* red = smem + dim;

  float factors[8];
  for (int r = 0; r < num_res; ++r) {
    factors[r] = sigmoid_f32(__bfloat162float(read_logit[r]));
  }

  float sum_sq = 0.0f;
  const float* base = streams + (int64_t)row * num_res * dim;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float acc = 0.0f;
    for (int r = 0; r < num_res; ++r) {
      acc += factors[r] * base[(int64_t)r * dim + c];
    }
    float rounded = __bfloat162float(__float2bfloat16(acc));
    mix[c] = rounded;
    sum_sq += rounded * rounded;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)dim + eps);
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(mix[c] * inv_rms * __bfloat162float(norm_w[c]));
  }
}

// Wide Residual in-place write on FP32 streams.
__global__ void tf_ml5_wide_write(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int rows, int num_res, int dim, float max_forget) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)rows * dim;
  if (idx >= total) return;
  const int row = (int)(idx / dim);
  const int col = (int)(idx % dim);
  const float u = __bfloat162float(update[idx]);
  float* base = streams + (int64_t)row * num_res * dim + col;
  for (int r = 0; r < num_res; ++r) {
    const float w = 2.0f * sigmoid_f32(__bfloat162float(write_logit[r]));
    const float ret = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[r]));
    base[(int64_t)r * dim] = base[(int64_t)r * dim] * ret + u * w;
  }
}

// Standalone BF16 RMSNorm (used for routed_expert_norm).
__global__ void tf_ml5_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = __bfloat162float(src[c]);
    sum_sq += v * v;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)dim + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(__bfloat162float(src[c]) * inv_rms * __bfloat162float(w[c]));
  }
}

// Standalone BF16 LayerNorm with weight and bias (DSA indexer norms).
__global__ void tf_ml5_layer_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int rows, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];
  float* s_sum = red;
  float* s_sq = red + blockDim.x;
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) sum += __bfloat162float(src[c]);
  s_sum[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = s_sum[0] / (float)dim;
  float var_sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float d = __bfloat162float(src[c]) - mean;
    var_sum += d * d;
  }
  s_sq[threadIdx.x] = var_sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_sq[0] / (float)dim + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = (__bfloat162float(src[c]) - mean) * inv_std;
    dst[c] = __float2bfloat16(v * __bfloat162float(w[c]) + __bfloat162float(b[c]));
  }
}

// Non-gated Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2.
__global__ void tf_ml5_clamped_relu2(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n, float scale, float inv_scale) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float c = scale * tanhf(__bfloat162float(x[i]) * inv_scale);
  float r = c > 0.0f ? c : 0.0f;
  out[i] = __float2bfloat16(r * r);
}

// GDP causal depthwise conv1d (kernel_size=4) fused with SiLU.
__global__ void tf_ml5_gdp_conv1d_silu(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  __nv_bfloat16* st = state + (int64_t)c * 3;
  const __nv_bfloat16* wc = w + (int64_t)c * 4;
  const float acc = __bfloat162float(st[0]) * __bfloat162float(wc[0])
                  + __bfloat162float(st[1]) * __bfloat162float(wc[1])
                  + __bfloat162float(st[2]) * __bfloat162float(wc[2])
                  + __bfloat162float(x[c]) * __bfloat162float(wc[3]);
  st[0] = st[1];
  st[1] = st[2];
  st[2] = x[c];
  out[c] = __float2bfloat16(silu_f32(acc));
}

// GDP softplus log-decay: g[h] = -exp(A_log[h]) * softplus(decay_logit[h] + dt_bias[h]).
__global__ void tf_ml5_gdp_log_decay(
    const __nv_bfloat16* __restrict__ decay_logit,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    int n_heads) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_heads) return;
  const float x = __bfloat162float(decay_logit[h]) + __bfloat162float(dt_bias[h]);
  const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
  g_out[h] = -expf(__bfloat162float(a_log[h])) * sp;
}

// Gated Delta Product single-token decode (num_householder=3, Q/K L2-norm + q_scale).
__global__ void tf_ml5_gdp_decode(
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ beta_logit,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int qk_dim, int v_dim, int num_h) {
  const int hd = blockIdx.x;
  if (hd >= n_heads) return;

  extern __shared__ float smem[];
  float* q_s = smem;
  float* k_s = smem + qk_dim;
  float* red = k_s + num_h * qk_dim;

  const __nv_bfloat16* q_ptr = q + (int64_t)hd * qk_dim;
  const __nv_bfloat16* k_base = k + (int64_t)hd * num_h * qk_dim;
  const __nv_bfloat16* v_base = v + (int64_t)hd * num_h * v_dim;
  const __nv_bfloat16* beta_base = beta_logit + (int64_t)hd * num_h;

  float q_sq = 0.0f;
  for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
    float qv = __bfloat162float(q_ptr[dk]);
    q_s[dk] = qv;
    q_sq += qv * qv;
  }
  red[threadIdx.x] = q_sq;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float q_inv = rsqrtf(red[0] + 1e-6f) * rsqrtf((float)qk_dim);
  for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) q_s[dk] *= q_inv;
  __syncthreads();

  for (int h = 0; h < num_h; ++h) {
    const __nv_bfloat16* kh = k_base + h * qk_dim;
    float* dst = k_s + h * qk_dim;
    float k_sq = 0.0f;
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
      float kv = __bfloat162float(kh[dk]);
      dst[dk] = kv;
      k_sq += kv * kv;
    }
    red[threadIdx.x] = k_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
      __syncthreads();
    }
    const float k_inv = rsqrtf(red[0] + 1e-6f);
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) dst[dk] *= k_inv;
    __syncthreads();
  }

  float* S = state + (int64_t)hd * qk_dim * v_dim;
  const float decay = expf(g[hd]);

  for (int dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
    for (int dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] *= decay;
    for (int h = 0; h < num_h; ++h) {
      const float* kh = k_s + h * qk_dim;
      const float vh = __bfloat162float(v_base[h * v_dim + dv]);
      const float bh = sigmoid_f32(__bfloat162float(beta_base[h]));
      float pred = 0.0f;
      for (int dk = 0; dk < qk_dim; ++dk) pred += S[dk * v_dim + dv] * kh[dk];
      const float delta = bh * (vh - pred);
      for (int dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] += delta * kh[dk];
    }
    float acc = 0.0f;
    for (int dk = 0; dk < qk_dim; ++dk) acc += S[dk * v_dim + dv] * q_s[dk];
    out[(int64_t)hd * v_dim + dv] = __float2bfloat16(acc);
  }
}

// GDP Gated RMSNorm (group_size=64, norm_before_gate=False, activation=silu).
__global__ void tf_ml5_gdp_gated_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int n_groups, int group_size, float eps) {
  const int g = blockIdx.x;
  if (g >= n_groups) return;
  extern __shared__ float smem[];
  float* y = smem;
  float* red = smem + group_size;
  const int base = g * group_size;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    float v = __bfloat162float(x[base + i]) * silu_f32(__bfloat162float(gate[base + i]));
    y[i] = v;
    sum_sq += v * v;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)group_size + eps);
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    out[base + i] = __float2bfloat16(y[i] * inv_rms * __bfloat162float(weight[base + i]));
  }
}

}  // extern "C"

#include "mistral5_moe.cuh"
