// Mistral 5 core CUDA kernels (Wide Residual, vision splice, norms, GDP-3 + rollback) for sm_120/sm_121.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

// Single-token indirect embed_init with optional Pixtral vision override (d_meta[3] & 1).
__global__ void tf_ml5_embed_init_indirect(
    const __nv_bfloat16* __restrict__ tok_emb,
    const __nv_bfloat16* __restrict__ vision_override,
    float* __restrict__ streams,
    const int32_t* __restrict__ d_meta,
    int32_t num_res, int32_t dim) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const int32_t flags = d_meta[3];
  const float v = ((flags & 1) != 0 && vision_override != nullptr)
      ? __bfloat162float(vision_override[c])
      : __bfloat162float(tok_emb[(int64_t)d_meta[0] * dim + c]);
  for (int32_t r = 0; r < num_res; ++r) {
    streams[(int64_t)r * dim + c] = v;
  }
}

// Batched embed_init with optional multimodal vision row splice into FP32 wide residual streams.
__global__ void tf_ml5_embed_init_rows(
    const __nv_bfloat16* __restrict__ tok_emb,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ vision_embeds,
    const int32_t* __restrict__ vision_row_map,
    float* __restrict__ streams,
    int32_t rows, int32_t num_res, int32_t dim) {
  const int32_t row = blockIdx.x;
  const int32_t c = blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= rows || c >= dim) return;
  const int32_t v_idx = (vision_row_map != nullptr) ? vision_row_map[row] : -1;
  const float v = (v_idx >= 0 && vision_embeds != nullptr)
      ? __bfloat162float(vision_embeds[(int64_t)v_idx * dim + c])
      : __bfloat162float(tok_emb[(int64_t)token_ids[row] * dim + c]);
  float* base = streams + (int64_t)row * num_res * dim + c;
  for (int32_t r = 0; r < num_res; ++r) {
    base[(int64_t)r * dim] = v;
  }
}

// Single-token Q8_row indirect embed_init with optional Pixtral vision override (PACK_CONTRACT §3.3).
__global__ void tf_ml5_embed_init_q8_indirect(
    const int8_t* __restrict__ tok_qw,
    const half* __restrict__ tok_scale,
    const __nv_bfloat16* __restrict__ vision_override,
    float* __restrict__ streams,
    const int32_t* __restrict__ d_meta,
    int32_t num_res, int32_t dim) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const int32_t flags = d_meta[3];
  const int32_t tid = d_meta[0];
  const float v = ((flags & 1) != 0 && vision_override != nullptr)
      ? __bfloat162float(vision_override[c])
      : ((float)tok_qw[(int64_t)tid * dim + c] * __half2float(tok_scale[tid]));
  for (int32_t r = 0; r < num_res; ++r) {
    streams[(int64_t)r * dim + c] = v;
  }
}

// Single-token Q8_row embedding decode to BF16 row (used by MTP3 draft step).
__global__ void tf_ml5_embed_lookup_q8(
    const int8_t* __restrict__ tok_qw,
    const half* __restrict__ tok_scale,
    __nv_bfloat16* __restrict__ out,
    int32_t token_id, int32_t dim) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const float v = (float)tok_qw[(int64_t)token_id * dim + c] * __half2float(tok_scale[token_id]);
  out[c] = __float2bfloat16_rn(v);
}

// Wide Residual read (FP32 streams) fused with RMSNorm (BF16 output).
__global__ void tf_ml5_wide_read_rms_norm(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t num_res, int32_t dim, float eps) {
  const int32_t row = blockIdx.x;
  if (row >= rows || num_res <= 0 || num_res > 8) return;
  extern __shared__ float smem[];
  float* mix = smem;
  float* red = smem + dim;

  float factors[8];
  for (int32_t r = 0; r < num_res; ++r) {
    factors[r] = sigmoid_f32(__bfloat162float(read_logit[r]));
  }

  float sum_sq = 0.0f;
  const float* base = streams + (int64_t)row * num_res * dim;
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    float acc = 0.0f;
    for (int32_t r = 0; r < num_res; ++r) {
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
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(mix[c] * inv_rms * __bfloat162float(norm_w[c]));
  }
}

// Wide Residual in-place write on FP32 streams.
__global__ void tf_ml5_wide_write(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int32_t rows, int32_t num_res, int32_t dim, float max_forget) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)rows * dim;
  if (idx >= total || num_res <= 0 || num_res > 8) return;
  const int32_t row = (int32_t)(idx / dim);
  const int32_t col = (int32_t)(idx % dim);
  const float u = __bfloat162float(update[idx]);
  float* base = streams + (int64_t)row * num_res * dim + col;
  for (int32_t r = 0; r < num_res; ++r) {
    const float w = 2.0f * sigmoid_f32(__bfloat162float(write_logit[r]));
    const float ret = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[r]));
    base[(int64_t)r * dim] = base[(int64_t)r * dim] * ret + u * w;
  }
}

// Standalone BF16 RMSNorm (routed_expert_norm and MTP norms).
__global__ void tf_ml5_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t dim, float eps) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum_sq = 0.0f;
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) {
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
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(__bfloat162float(src[c]) * inv_rms * __bfloat162float(w[c]));
  }
}

// Standalone BF16 LayerNorm with weight and bias (DSA indexer norms).
__global__ void tf_ml5_layer_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t dim, float eps) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];
  float* s_sum = red;
  float* s_sq = red + blockDim.x;
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum = 0.0f;
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) sum += __bfloat162float(src[c]);
  s_sum[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = s_sum[0] / (float)dim;
  float var_sum = 0.0f;
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) {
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
  for (int32_t c = threadIdx.x; c < dim; c += blockDim.x) {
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

// Concatenate two BF16 [rows, dim] tensors into [rows, 2 * dim] (MTP3 mtp_linear input).
__global__ void tf_ml5_concat2_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t dim) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)rows * dim;
  if (idx >= total) return;
  const int32_t row = (int32_t)(idx / dim);
  const int32_t col = (int32_t)(idx % dim);
  __nv_bfloat16* dst = out + (int64_t)row * (2 * dim);
  dst[col] = a[idx];
  dst[dim + col] = b[idx];
}

// GDP causal depthwise conv1d (kernel_size=4) fused with SiLU (single step).
__global__ void tf_ml5_gdp_conv1d_silu(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t C) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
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

// Batched GDP causal depthwise conv1d (kernel_size=4) + SiLU over `rows` tokens.
__global__ void tf_ml5_gdp_conv1d_silu_rows(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t C) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  __nv_bfloat16* st = state + (int64_t)c * 3;
  const __nv_bfloat16* wc = w + (int64_t)c * 4;
  float s0 = __bfloat162float(st[0]);
  float s1 = __bfloat162float(st[1]);
  float s2 = __bfloat162float(st[2]);
  const float w0 = __bfloat162float(wc[0]);
  const float w1 = __bfloat162float(wc[1]);
  const float w2 = __bfloat162float(wc[2]);
  const float w3 = __bfloat162float(wc[3]);
  for (int32_t r = 0; r < rows; ++r) {
    const float xr = __bfloat162float(x[(int64_t)r * C + c]);
    const float acc = s0 * w0 + s1 * w1 + s2 * w2 + xr * w3;
    out[(int64_t)r * C + c] = __float2bfloat16(silu_f32(acc));
    s0 = s1;
    s1 = s2;
    s2 = xr;
  }
  st[0] = __float2bfloat16(s0);
  st[1] = __float2bfloat16(s1);
  st[2] = __float2bfloat16(s2);
}

// Bounded GDP softplus log-decay supporting arbitrary head count (Flash: 40 heads, lower_bound=-20.0).
__global__ void tf_ml5_gdp_log_decay(
    const __nv_bfloat16* __restrict__ decay_logit,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    int32_t rows, int32_t n_heads, float lower_bound) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)rows * n_heads;
  if (idx >= total) return;
  const int32_t h = (int32_t)(idx % n_heads);
  const float x = __bfloat162float(decay_logit[idx]) + __bfloat162float(dt_bias[h]);
  const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
  const float ld = -expf(__bfloat162float(a_log[h])) * sp;
  g_out[idx] = fmaxf(ld, lower_bound);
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
    int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
  const int32_t hd = blockIdx.x;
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
  for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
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
  for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) q_s[dk] *= q_inv;
  __syncthreads();

  for (int32_t h = 0; h < num_h; ++h) {
    const __nv_bfloat16* kh = k_base + h * qk_dim;
    float* dst = k_s + h * qk_dim;
    float k_sq = 0.0f;
    for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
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
    for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) dst[dk] *= k_inv;
    __syncthreads();
  }

  float* S = state + (int64_t)hd * qk_dim * v_dim;
  const float decay = expf(g[hd]);
  for (int32_t dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
    for (int32_t dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] *= decay;
    for (int32_t h = 0; h < num_h; ++h) {
      const float* kh = k_s + h * qk_dim;
      const float vh = __bfloat162float(v_base[h * v_dim + dv]);
      const float bh = sigmoid_f32(__bfloat162float(beta_base[h]));
      float pred = 0.0f;
      for (int32_t dk = 0; dk < qk_dim; ++dk) pred += S[dk * v_dim + dv] * kh[dk];
      const float delta = bh * (vh - pred);
      for (int32_t dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] += delta * kh[dk];
    }
    float acc = 0.0f;
    for (int32_t dk = 0; dk < qk_dim; ++dk) acc += S[dk * v_dim + dv] * q_s[dk];
    out[(int64_t)hd * v_dim + dv] = __float2bfloat16(acc);
  }
}

// GDP-3 chunked prefill / MTP verify with optional per-token state snapshots for O(1) rollback.
__global__ void tf_ml5_gdp_prefill_chunk(
    float* __restrict__ state,
    float* __restrict__ snap_states,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ beta_logit,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
  const int32_t hd = blockIdx.x;
  if (hd >= n_heads) return;
  extern __shared__ float smem[];
  float* q_s = smem;
  float* k_s = smem + qk_dim;
  float* red = k_s + num_h * qk_dim;

  const int64_t state_stride = (int64_t)n_heads * qk_dim * v_dim;
  float* S = state + (int64_t)hd * qk_dim * v_dim;

  for (int32_t t = 0; t < rows; ++t) {
    const __nv_bfloat16* q_ptr = q + ((int64_t)t * n_heads + hd) * qk_dim;
    const __nv_bfloat16* k_base = k + ((int64_t)t * n_heads + hd) * num_h * qk_dim;
    const __nv_bfloat16* v_base = v + ((int64_t)t * n_heads + hd) * num_h * v_dim;
    const __nv_bfloat16* beta_base = beta_logit + ((int64_t)t * n_heads + hd) * num_h;

    float q_sq = 0.0f;
    for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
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
    for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) q_s[dk] *= q_inv;
    __syncthreads();

    for (int32_t h = 0; h < num_h; ++h) {
      const __nv_bfloat16* kh = k_base + h * qk_dim;
      float* dst = k_s + h * qk_dim;
      float k_sq = 0.0f;
      for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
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
      for (int32_t dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) dst[dk] *= k_inv;
      __syncthreads();
    }

    const float decay = expf(g[(int64_t)t * n_heads + hd]);
    for (int32_t dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
      for (int32_t dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] *= decay;
      for (int32_t h = 0; h < num_h; ++h) {
        const float* kh = k_s + h * qk_dim;
        const float vh = __bfloat162float(v_base[h * v_dim + dv]);
        const float bh = sigmoid_f32(__bfloat162float(beta_base[h]));
        float pred = 0.0f;
        for (int32_t dk = 0; dk < qk_dim; ++dk) pred += S[dk * v_dim + dv] * kh[dk];
        const float delta = bh * (vh - pred);
        for (int32_t dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] += delta * kh[dk];
      }
      float acc = 0.0f;
      for (int32_t dk = 0; dk < qk_dim; ++dk) acc += S[dk * v_dim + dv] * q_s[dk];
      out[((int64_t)t * n_heads + hd) * v_dim + dv] = __float2bfloat16(acc);
      if (snap_states != nullptr) {
        float* dst_snap = snap_states + (int64_t)t * state_stride + (int64_t)hd * qk_dim * v_dim;
        for (int32_t dk = 0; dk < qk_dim; ++dk) dst_snap[dk * v_dim + dv] = S[dk * v_dim + dv];
      }
    }
    __syncthreads();
  }
}

// GDP-3 rollback: restores recurrent state and conv shift registers from accepted step `accept_idx`.
__global__ void tf_ml5_gdp_rollback(
    float* __restrict__ state,
    const float* __restrict__ snap_states,
    __nv_bfloat16* __restrict__ q_conv,
    const __nv_bfloat16* __restrict__ q_conv_snap,
    __nv_bfloat16* __restrict__ k_conv,
    const __nv_bfloat16* __restrict__ k_conv_snap,
    __nv_bfloat16* __restrict__ v_conv,
    const __nv_bfloat16* __restrict__ v_conv_snap,
    int32_t accept_idx, int32_t state_elems, int32_t q_elems, int32_t k_elems, int32_t v_elems) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < state_elems) state[i] = snap_states[(int64_t)accept_idx * state_elems + i];
  if (i < q_elems) q_conv[i] = q_conv_snap[(int64_t)accept_idx * q_elems + i];
  if (i < k_elems) k_conv[i] = k_conv_snap[(int64_t)accept_idx * k_elems + i];
  if (i < v_elems) v_conv[i] = v_conv_snap[(int64_t)accept_idx * v_elems + i];
}

// GDP Gated RMSNorm (group_size=v_head_dim=64, norm_before_gate=False, activation=silu), multi-row.
__global__ void tf_ml5_gdp_gated_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t n_groups, int32_t group_size, float eps) {
  const int32_t bg = blockIdx.x;
  if (bg >= rows * n_groups) return;
  const int32_t g = bg % n_groups;
  extern __shared__ float smem[];
  float* y = smem;
  float* red = smem + group_size;
  const int64_t base = (int64_t)bg * group_size;
  const int32_t wbase = g * group_size;
  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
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
  for (int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
    out[base + i] = __float2bfloat16(y[i] * inv_rms * __bfloat162float(weight[wbase + i]));
  }
}

}  // extern "C"

#include "mistral5_moe.cuh"
#include "mistral5_mqa.cuh"
