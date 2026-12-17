// Mistral 5 (NemoChonk) core CUDA kernels for NVIDIA GB10 (sm_121):
//   - 3-stream Wide Residual read + RMSNorm and write
//   - Clamped squared-ReLU: relu(scale * tanh(x / scale))^2
//   - Gated Delta Product (GDP) 3-Householder decode step
//   - Normalized sigmoid top-k router with score-space load-balancing bias

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

extern "C" {

// 1. Wide Residual Read + RMSNorm:
//    streams: [rows, num_res, dim] (bf16), read_logit: [num_res] (f32), norm_w: [dim] (bf16)
//    out: [rows, dim] (bf16)
__global__ void tf_ml5_wide_read_rms_norm(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float smem[];
  float* mix = smem;  // [dim]
  float* red = smem + dim;  // [blockDim.x]

  float factors[8];
  for (int r = 0; r < num_res; ++r) {
    factors[r] = 1.0f / (1.0f + expf(-read_logit[r]));
  }

  float sum_sq = 0.0f;
  const __nv_bfloat16* base = streams + (int64_t)row * num_res * dim;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float acc = 0.0f;
    for (int r = 0; r < num_res; ++r) {
      acc += factors[r] * __bfloat162float(base[(int64_t)r * dim + c]);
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

// 2. Wide Residual Write (in-place):
//    streams[row, r, c] = retention[r] * streams[row, r, c] + write[r] * update[row, c]
__global__ void tf_ml5_wide_write(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    int rows, int num_res, int dim, float max_forget) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)rows * dim;
  if (idx >= total) return;
  const int row = (int)(idx / dim);
  const int col = (int)(idx % dim);
  const float u = __bfloat162float(update[idx]);
  __nv_bfloat16* base = streams + (int64_t)row * num_res * dim + col;
  for (int r = 0; r < num_res; ++r) {
    const float w = 2.0f / (1.0f + expf(-write_logit[r]));
    const float ret = 1.0f - max_forget / (1.0f + expf(retention_logit[r]));
    const float s = __bfloat162float(base[(int64_t)r * dim]);
    base[(int64_t)r * dim] = __float2bfloat16(s * ret + u * w);
  }
}

// 3. Non-gated Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2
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

// 4. Gated Delta Product (GDP) single-token recurrent decode step (num_householder=3):
//    One block per (batch_item, head).
//    state: [batch, n_heads, qk_dim, v_dim] (f32)
//    q:     [batch, n_heads, qk_dim] (bf16)
//    k:     [batch, n_heads, H, qk_dim] (bf16)
//    v:     [batch, n_heads, H, v_dim] (bf16)
//    g:     [batch, n_heads] (f32, log decay <= 0)
//    beta:  [batch, n_heads, H] (f32, sigmoid(w_beta))
//    out:   [batch, n_heads, v_dim] (bf16)
__global__ void tf_ml5_gdp_decode(
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int qk_dim, int v_dim, int num_h) {
  const int b = blockIdx.y;
  const int hd = blockIdx.x;
  if (hd >= n_heads) return;

  const int bh = b * n_heads + hd;
  float* S = state + (int64_t)bh * qk_dim * v_dim;
  const __nv_bfloat16* q_ptr = q + (int64_t)bh * qk_dim;
  const __nv_bfloat16* k_base = k + (int64_t)bh * num_h * qk_dim;
  const __nv_bfloat16* v_base = v + (int64_t)bh * num_h * v_dim;
  const float* beta_base = beta + (int64_t)bh * num_h;
  const float decay = expf(g[bh]);

  // Each thread owns one or more columns d_v in [0, v_dim)
  for (int dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
    // Apply decay once on step 0
    for (int dk = 0; dk < qk_dim; ++dk) {
      S[dk * v_dim + dv] *= decay;
    }
    // H sequential Householder rank-1 updates
    for (int h = 0; h < num_h; ++h) {
      const __nv_bfloat16* kh = k_base + h * qk_dim;
      const float vh = __bfloat162float(v_base[h * v_dim + dv]);
      const float bh_val = beta_base[h];
      float pred = 0.0f;
      for (int dk = 0; dk < qk_dim; ++dk) {
        pred += S[dk * v_dim + dv] * __bfloat162float(kh[dk]);
      }
      const float delta = bh_val * (vh - pred);
      for (int dk = 0; dk < qk_dim; ++dk) {
        S[dk * v_dim + dv] += delta * __bfloat162float(kh[dk]);
      }
    }
    // Final readout with q
    float acc = 0.0f;
    for (int dk = 0; dk < qk_dim; ++dk) {
      acc += S[dk * v_dim + dv] * __bfloat162float(q_ptr[dk]);
    }
    out[(int64_t)bh * v_dim + dv] = __float2bfloat16(acc);
  }
}

// 5. Normalized sigmoid top-k router with score-space load-balancing bias (E=512, topk=10):
//    logits: [rows, E] (f32), bias: [E] (f32)
//    top_ids: [rows, topk] (i32), top_weights: [rows, topk] (f32)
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
    float s = 1.0f / (1.0f + expf(-lr[e]));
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

}  // extern "C"
