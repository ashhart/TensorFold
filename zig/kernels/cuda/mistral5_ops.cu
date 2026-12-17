// Mistral 5 (NemoChonk) complete CUDA kernel suite for NVIDIA GB10 (sm_121):
//   - Embedding -> 3-stream FP32 Wide Residual init, read+RMSNorm, write
//   - Standalone BF16 RMSNorm & LayerNorm
//   - Causal depthwise Conv1d (K=4) + SiLU, bounded log-decay, 3-Householder GDP decode (with Q/K L2-norm + q_scale), Gated RMSNorm (norm_before_gate=False)
//   - Clamped squared-ReLU: relu(16 * tanh(x / 16))^2
//   - Vectorized BF16 GEMV (BF16 or FP32 output)
//   - Normalized sigmoid top-k router with score-space load-balancing bias (E=512, topk=10)
//   - Packed MXFP4 (OCP E2M1 + E8M0) non-gated MoE W1+ClampedReLU2 and W2+weighted-accum
//   - NoPE Sparse MQA decode with DSA indexer (n_heads=16, n_kv_heads=1, head_dim=256, topk=2048)
//   - Elementwise BF16 add and GPU argmax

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

// OCP FP4 E2M1 lookup table (4-bit signed magnitude)
__device__ __forceinline__ float fp4_e2m1(uint32_t nib) {
  static constexpr float lut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return lut[nib & 0xFu];
}

// E8M0 unsigned 8-bit exponent -> float32 power-of-two scale
__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
  if (s == 0) return ldexpf(1.0f, -127);
  uint32_t bits = static_cast<uint32_t>(s) << 23;
  return __uint_as_float(bits);
}

}  // namespace

extern "C" {

// 0b. Indirect embed_init reading token_id from d_meta[0] (CUDA Graph friendly)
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

// 0. Embed token_id into num_res FP32 wide residual streams:
//    tok_emb: [vocab, dim] (bf16), streams: [num_res, dim] (f32)
__global__ void tf_ml5_embed_init(
    const __nv_bfloat16* __restrict__ tok_emb,
    float* __restrict__ streams,
    int token_id, int num_res, int dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const float v = __bfloat162float(tok_emb[(int64_t)token_id * dim + c]);
  for (int r = 0; r < num_res; ++r) {
    streams[(int64_t)r * dim + c] = v;
  }
}

// 1. Wide Residual Read (FP32 streams) + RMSNorm (BF16 output):
//    streams: [rows, num_res, dim] (f32), read_logit: [num_res] (bf16), norm_w: [dim] (bf16)
//    out: [rows, dim] (bf16)
__global__ void tf_ml5_wide_read_rms_norm(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float smem[];
  float* mix = smem;        // [dim]
  float* red = smem + dim;  // [blockDim.x]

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
    // Match reference: mix rounded to bf16 before variance accumulation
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
    float w = __bfloat162float(norm_w[c]);
    dst[c] = __float2bfloat16(mix[c] * inv_rms * w);
  }
}

// 2. Wide Residual Write (in-place on FP32 streams):
//    streams[row, r, c] = retention[r] * streams[row, r, c] + write[r] * update[row, c]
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

// 3. Standalone BF16 RMSNorm (e.g. routed_expert_norm [768]):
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
    float v = __bfloat162float(src[c]);
    dst[c] = __float2bfloat16(v * inv_rms * __bfloat162float(w[c]));
  }
}

// 4. Standalone BF16 LayerNorm (weight + bias, for DSA indexer q_input_norm / k_norm):
__global__ void tf_ml5_layer_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int rows, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];  // [2 * blockDim.x]
  float* s_sum = red;
  float* s_sq = red + blockDim.x;
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    sum += __bfloat162float(src[c]);
  }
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

// 5. Non-gated Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2
__global__ void tf_ml5_clamped_relu2(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n, float scale, float inv_scale) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = __bfloat162float(x[i]);
  float c = scale * tanhf(v * inv_scale);
  float r = c > 0.0f ? c : 0.0f;
  out[i] = __float2bfloat16(r * r);
}

// 6. GDP causal depthwise conv1d (kernel_size=4) + SiLU, single token step:
//    x: [C] (bf16), state: [C, 3] (bf16, oldest..newest), w: [C, 4] (bf16), out: [C] (bf16)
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
  const float s0 = __bfloat162float(st[0]);
  const float s1 = __bfloat162float(st[1]);
  const float s2 = __bfloat162float(st[2]);
  const float cur = __bfloat162float(x[c]);
  const float acc = s0 * __bfloat162float(wc[0])
                  + s1 * __bfloat162float(wc[1])
                  + s2 * __bfloat162float(wc[2])
                  + cur * __bfloat162float(wc[3]);
  st[0] = st[1];
  st[1] = st[2];
  st[2] = x[c];
  out[c] = __float2bfloat16(silu_f32(acc));
}

// 7. GDP log-decay: g[h] = -exp(A_log[h]) * softplus(decay_logit[h] + dt_bias[h])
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

// 8. Gated Delta Product (GDP) single-token recurrent decode step (num_householder=3):
//    One block per head (blockDim.x = 64 == v_dim).
//    Applies L2-norm to q and each k_h, scales q by 1/sqrt(qk_dim), applies exp(g) on step 0,
//    then 3 sequential Householder delta-rule updates with beta = sigmoid(beta_logit), then q readout.
//    state: [n_heads, qk_dim, v_dim] (f32)
//    q:     [n_heads, qk_dim] (bf16)
//    k:     [n_heads, num_h, qk_dim] (bf16)
//    v:     [n_heads, num_h, v_dim] (bf16)
//    g:     [n_heads] (f32, log decay <= 0)
//    beta_logit: [n_heads, num_h] (bf16)
//    out:   [n_heads, v_dim] (bf16)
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

  // Load & L2-normalize q and k[0..num_h-1] in shared memory: [ (1 + num_h) * qk_dim ]
  extern __shared__ float smem[];
  float* q_s = smem;                         // [qk_dim]
  float* k_s = smem + qk_dim;                // [num_h * qk_dim]
  float* red = k_s + num_h * qk_dim;         // [blockDim.x]

  const __nv_bfloat16* q_ptr = q + (int64_t)hd * qk_dim;
  const __nv_bfloat16* k_base = k + (int64_t)hd * num_h * qk_dim;
  const __nv_bfloat16* v_base = v + (int64_t)hd * num_h * v_dim;
  const __nv_bfloat16* beta_base = beta_logit + (int64_t)hd * num_h;

  // L2-norm q and scale by 1/sqrt(qk_dim)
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
  for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
    q_s[dk] *= q_inv;
  }
  __syncthreads();

  // L2-norm each k_h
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
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
      dst[dk] *= k_inv;
    }
    __syncthreads();
  }

  float* S = state + (int64_t)hd * qk_dim * v_dim;
  const float decay = expf(g[hd]);

  for (int dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
    // Decay state once on step 0
    for (int dk = 0; dk < qk_dim; ++dk) {
      S[dk * v_dim + dv] *= decay;
    }
    // num_h sequential Householder delta-rule updates
    for (int h = 0; h < num_h; ++h) {
      const float* kh = k_s + h * qk_dim;
      const float vh = __bfloat162float(v_base[h * v_dim + dv]);
      const float bh = sigmoid_f32(__bfloat162float(beta_base[h]));
      float pred = 0.0f;
      for (int dk = 0; dk < qk_dim; ++dk) {
        pred += S[dk * v_dim + dv] * kh[dk];
      }
      const float delta = bh * (vh - pred);
      for (int dk = 0; dk < qk_dim; ++dk) {
        S[dk * v_dim + dv] += delta * kh[dk];
      }
    }
    // Readout with scaled L2-normed q
    float acc = 0.0f;
    for (int dk = 0; dk < qk_dim; ++dk) {
      acc += S[dk * v_dim + dv] * q_s[dk];
    }
    out[(int64_t)hd * v_dim + dv] = __float2bfloat16(acc);
  }
}

// 9. GDP Gated RMSNorm (RMSNormGated with group_size=64, norm_before_gate=False, activation=silu):
//    One block per head (blockDim.x = 64 == group_size).
//    y = x * silu(gate), then RMSNorm(y, eps) * weight
__global__ void tf_ml5_gdp_gated_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int n_groups, int group_size, float eps) {
  const int g = blockIdx.x;
  if (g >= n_groups) return;
  extern __shared__ float smem[];  // [2 * group_size]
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

// 10b. Quantize BF16 weight matrix [N, K] to row-wise FP8 E4M3 [N, K] + FP32 scale [N]:
//      One block per row (blockDim.x = 256), gridDim.x = N.
__global__ void tf_ml5_quantize_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ row_scales,
    int N, int K) {
  const int row = blockIdx.x;
  if (row >= N) return;
  __shared__ float smax[256];
  const __nv_bfloat16* srow = src + (int64_t)row * K;
  uint8_t* drow = dst + (int64_t)row * K;

  float amax = 0.0f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    amax = fmaxf(amax, fabsf(__bfloat162float(srow[k])));
  }
  smax[threadIdx.x] = amax;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
    __syncthreads();
  }
  const float scale = (smax[0] > 0.0f) ? (smax[0] / 448.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  if (threadIdx.x == 0) row_scales[row] = scale;

  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    float v = __bfloat162float(srow[k]) * inv_scale;
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(v);
    drow[k] = q.__x;
  }
}

// 10c. Vectorized warp-per-row FP8 E4M3 GEMV: y[N] = (W_fp8[N, K] * row_scale[N]) @ x[K]
//      Launch with blockDim.x = 128 (4 warps), gridDim.x = (N + 3) / 4.
//      Requires K % 16 == 0.
__global__ void tf_ml5_fp8_gemv(
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  const int k16 = K >> 4;
  float acc = 0.0f;
  for (int i = lane; i < k16; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const uint4 xv0 = __ldg(x_vec + (i << 1));
    const uint4 xv1 = __ldg(x_vec + (i << 1) + 1);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(xp0[j]);
      __nv_fp8_e4m3 q0; q0.__x = wb[2 * j];
      __nv_fp8_e4m3 q1; q1.__x = wb[2 * j + 1];
      acc = fmaf((float)q0, xf.x, acc);
      acc = fmaf((float)q1, xf.y, acc);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(xp1[j]);
      __nv_fp8_e4m3 q0; q0.__x = wb[8 + 2 * j];
      __nv_fp8_e4m3 q1; q1.__x = wb[8 + 2 * j + 1];
      acc = fmaf((float)q0, xf.x, acc);
      acc = fmaf((float)q1, xf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = __float2bfloat16(acc * __ldg(row_scales + row));
}

// 10. Fast warp-per-row BF16 GEMV: y[N] = W[N, K] @ x[K]
//     Launch with blockDim.x = 128 (4 warps per block), gridDim.x = (N + 3) / 4.
//     Requires K % 8 == 0.
__global__ void tf_ml5_bf16_gemv(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  const int k8 = K >> 3;
  float acc = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const uint4 xv = __ldg(x_vec + i);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __bfloat1622float2(wp[j]);
      float2 xf = __bfloat1622float2(xp[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = __float2bfloat16(acc);
}

// 11. Same as tf_ml5_bf16_gemv but writes FP32 output (for router logits & indexer weights).
__global__ void tf_ml5_bf16_gemv_f32out(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  const int k8 = K >> 3;
  float acc = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const uint4 xv = __ldg(x_vec + i);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __bfloat1622float2(wp[j]);
      float2 xf = __bfloat1622float2(xp[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

// 12. Normalized sigmoid top-k router with score-space load-balancing bias (E=512, topk=10):
__global__ void tf_ml5_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int rows, int E, int topk, float routed_scale) {
  const int row = blockIdx.x;
  if (row >= rows || threadIdx.x != 0) return;
  const float* lr = logits + (int64_t)row * E;

  int32_t ids[16];
  float raw_s[16];
  float biased_s[16];
  for (int k = 0; k < topk; ++k) {
    ids[k] = -1;
    raw_s[k] = 0.0f;
    biased_s[k] = -1e30f;
  }
  for (int e = 0; e < E; ++e) {
    float s = sigmoid_f32(lr[e]);
    float bs = s + (bias ? bias[e] : 0.0f);
    if (bs > biased_s[topk - 1]) {
      int pos = topk - 1;
      while (pos > 0 && bs > biased_s[pos - 1]) {
        biased_s[pos] = biased_s[pos - 1];
        raw_s[pos] = raw_s[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
      }
      biased_s[pos] = bs;
      raw_s[pos] = s;
      ids[pos] = e;
    }
  }
  float denom = 0.0f;
  for (int k = 0; k < topk; ++k) denom += raw_s[k];
  float inv = denom > 0.0f ? (routed_scale / denom) : 0.0f;
  for (int k = 0; k < topk; ++k) {
    top_ids[(int64_t)row * topk + k] = ids[k];
    top_weights[(int64_t)row * topk + k] = raw_s[k] * inv;
  }
}

// 13. Packed MXFP4 (OCP E2M1 + E8M0) non-gated MoE W1 + fused Clamped ReLU^2:
//     32 lanes process 2 blocks (64 elements) per iteration with distinct 1-byte loads + bf162 x loads.
__global__ void tf_ml5_mxfp4_moe_w1_relu2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ top_ids,
    __nv_bfloat16* __restrict__ inter,
    int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int slot = blockIdx.y;
  const int e = top_ids[slot];
  if (e < 0) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int n_blocks = K >> 5;  // K / 32 (24 for K=768, always even)
  const int64_t row_idx = (int64_t)e * N + row;
  const uint8_t* codes = w1_codes + row_idx * (K >> 1);
  const uint8_t* scales = w1_scales + row_idx * n_blocks;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);

  const int sub_blk = lane >> 4;       // 0 or 1
  const int byte_in_blk = lane & 15;   // 0..15 (each byte = 2 elements)
  float acc = 0.0f;
  for (int b = sub_blk; b < n_blocks; b += 2) {
    const float sc = e8m0_to_f32(__ldg(scales + b));
    const uint8_t packed = __ldg(codes + b * 16 + byte_in_blk);
    const float2 xv = __bfloat1622float2(__ldg(x2 + b * 16 + byte_in_blk));
    acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, xv.x, acc);
    acc = fmaf(fp4_e2m1(packed >> 4) * sc, xv.y, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    float c = clamp_scale * tanhf(acc * inv_clamp_scale);
    float r = c > 0.0f ? c : 0.0f;
    inter[(int64_t)slot * N + row] = __float2bfloat16(r * r);
  }
}

// 14. Packed MXFP4 MoE W2 + weighted sum across topk active experts:
//     32 lanes process 2 blocks (64 elements) per iteration with distinct 1-byte loads + bf162 x loads.
__global__ void tf_ml5_mxfp4_moe_w2_accum(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int topk) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int n_blocks = K >> 5;  // K / 32 (128 for K=4096, even)
  const int sub_blk = lane >> 4;
  const int byte_in_blk = lane & 15;

  float total = 0.0f;
  for (int slot = 0; slot < topk; ++slot) {
    const int e = top_ids[slot];
    if (e < 0) continue;
    const float wt = top_weights[slot];
    const int64_t row_idx = (int64_t)e * N + row;
    const uint8_t* codes = w2_codes + row_idx * (K >> 1);
    const uint8_t* scales = w2_scales + row_idx * n_blocks;
    const __nv_bfloat162* xs2 = reinterpret_cast<const __nv_bfloat162*>(inter + (int64_t)slot * K);
    float acc = 0.0f;
    for (int b = sub_blk; b < n_blocks; b += 2) {
      const float sc = e8m0_to_f32(__ldg(scales + b));
      const uint8_t packed = __ldg(codes + b * 16 + byte_in_blk);
      const float2 xv = __bfloat1622float2(__ldg(xs2 + b * 16 + byte_in_blk));
      acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, xv.x, acc);
      acc = fmaf(fp4_e2m1(packed >> 4) * sc, xv.y, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) total = fmaf(wt, acc, total);
  }
  if (lane == 0) out[row] = __float2bfloat16(total);
}

// 15b. Indirect kv_write reading pos from d_meta[1] (CUDA Graph friendly)
__global__ void tf_ml5_kv_write_indirect(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ k_idx,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_idx_cache,
    const int32_t* __restrict__ d_meta,
    int head_dim, int idx_dim) {
  const int pos = d_meta[1];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < head_dim) {
    k_cache[(int64_t)pos * head_dim + i] = k[i];
    v_cache[(int64_t)pos * head_dim + i] = v[i];
  }
  if (i < idx_dim) {
    k_idx_cache[(int64_t)pos * idx_dim + i] = k_idx[i];
  }
}

// 15. Write single token K, V into BF16 MQA KV cache + indexer K cache:
__global__ void tf_ml5_kv_write(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ k_idx,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_idx_cache,
    int pos, int head_dim, int idx_dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < head_dim) {
    k_cache[(int64_t)pos * head_dim + i] = k[i];
    v_cache[(int64_t)pos * head_dim + i] = v[i];
  }
  if (i < idx_dim) {
    k_idx_cache[(int64_t)pos * idx_dim + i] = k_idx[i];
  }
}

// 16. DSA Indexer score kernel (for seq_len > topk):
//     score[t] = sum_{h=0..idx_heads-1} (w[h] * w_scale) * relu(dot(q_idx[h], k_idx_cache[t]))
__global__ void tf_ml5_dsa_scores(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    int seq_len, int idx_heads, int idx_dim, float w_scale) {
  const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= seq_len) return;
  const __nv_bfloat16* kt = k_idx_cache + (int64_t)t * idx_dim;
  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const __nv_bfloat16* qh = q_idx + h * idx_dim;
    float dot = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) {
      dot = fmaf(__bfloat162float(qh[d]), __bfloat162float(kt[d]), dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      float r = dot > 0.0f ? dot : 0.0f;
      total = fmaf(w_idx[h] * w_scale, r, total);
    }
  }
  if (lane == 0) scores[t] = total;
}

// 17b. Indirect sparse_mqa_decode reading num_active = d_meta[1] + 1 (CUDA Graph friendly)
__global__ void tf_ml5_sparse_mqa_decode_indirect(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_meta,
    int n_heads, int head_dim, float scale) {
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const int d = threadIdx.x;
  extern __shared__ float smem[];
  float* red = smem;

  const int num_active = d_meta[1] + 1;
  const float qd = (d < head_dim) ? __bfloat162float(q[(int64_t)h * head_dim + d]) : 0.0f;

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;

  for (int pos = 0; pos < num_active; ++pos) {
    const __nv_bfloat16* kp = k_cache + (int64_t)pos * head_dim;
    const __nv_bfloat16* vp = v_cache + (int64_t)pos * head_dim;

    float prod = (d < head_dim) ? qd * __bfloat162float(kp[d]) : 0.0f;
    red[d] = prod;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (d < s) red[d] += red[d + s];
      __syncthreads();
    }
    const float score = red[0] * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    const float vd = (d < head_dim) ? __bfloat162float(vp[d]) : 0.0f;
    acc = acc * alpha + p * vd;
    l = l * alpha + p;
    m = m_new;
    __syncthreads();
  }

  if (d < head_dim) {
    out[(int64_t)h * head_dim + d] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
  }
}

// 17. NoPE Sparse MQA single-token decode (n_heads=16, n_kv_heads=1, head_dim=256):
//     One block per query head (blockDim.x = 256 == head_dim).
//     If topk_indices == nullptr, attends densely over [0, seq_len).
//     Otherwise attends over topk_indices[0..num_active-1].
__global__ void tf_ml5_sparse_mqa_decode(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int head_dim, int num_active, float scale) {
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const int d = threadIdx.x;  // [0, 256)
  extern __shared__ float smem[];
  float* red = smem;  // [256]

  const float qd = (d < head_dim) ? __bfloat162float(q[(int64_t)h * head_dim + d]) : 0.0f;

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;

  for (int i = 0; i < num_active; ++i) {
    const int pos = topk_indices ? topk_indices[i] : i;
    if (pos < 0) continue;
    const __nv_bfloat16* kp = k_cache + (int64_t)pos * head_dim;
    const __nv_bfloat16* vp = v_cache + (int64_t)pos * head_dim;

    float prod = (d < head_dim) ? qd * __bfloat162float(kp[d]) : 0.0f;
    red[d] = prod;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (d < s) red[d] += red[d + s];
      __syncthreads();
    }
    const float score = red[0] * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    const float vd = (d < head_dim) ? __bfloat162float(vp[d]) : 0.0f;
    acc = acc * alpha + p * vd;
    l = l * alpha + p;
    m = m_new;
    __syncthreads();
  }

  if (d < head_dim) {
    out[(int64_t)h * head_dim + d] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
  }
}

// 18. Elementwise BF16 add: out[i] = a[i] + b[i]
__global__ void tf_ml5_add_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

// 19. Single-block GPU argmax over BF16 logits [vocab_size]:
__global__ void tf_ml5_argmax_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ out_id,
    int vocab_size) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    float v = __bfloat162float(logits[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      if (s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
        s_val[threadIdx.x] = s_val[threadIdx.x + s];
        s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_id[0] = s_idx[0];
}

}  // extern "C"
