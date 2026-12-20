// Mistral 5 GEMV, FP8 quantization, router (logit/score bias), MXFP4 MoE, and argmax CUDA kernels.
#pragma once

extern "C" {

// Quantizes BF16 weight matrix [N, K] to row-wise FP8 E4M3 [N, K] + FP32 scale [N].
__global__ void tf_ml5_quantize_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ row_scales,
    int32_t N, int32_t K) {
  const int32_t row = blockIdx.x;
  if (row >= N) return;
  __shared__ float smax[256];
  const __nv_bfloat16* srow = src + (int64_t)row * K;
  uint8_t* drow = dst + (int64_t)row * K;

  float amax = 0.0f;
  for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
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

  for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
    float v = __bfloat162float(srow[k]) * inv_scale;
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(v);
    drow[k] = q.__x;
  }
}

// Vectorized warp-per-row FP8 E4M3 GEMV/small-M GEMM: y[rows, N] = x[rows, K] @ W_fp8[N, K]^T (K % 16 == 0).
__global__ void tf_ml5_fp8_gemv(
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
  const int32_t batch_row = blockIdx.y;
  if (batch_row >= rows) return;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x + (int64_t)batch_row * K);
  const int32_t k16 = K >> 4;
  float acc = 0.0f;
  for (int32_t i = lane; i < k16; i += 32) {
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
  if (lane == 0) y[(int64_t)batch_row * N + row] = __float2bfloat16(acc * __ldg(row_scales + row));
}

// Vectorized warp-per-row FP8 E4M3 GEMV writing FP32 output (unemb_logits_in_fp32=true).
__global__ void tf_ml5_fp8_gemv_f32out(
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
  const int32_t batch_row = blockIdx.y;
  if (batch_row >= rows) return;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x + (int64_t)batch_row * K);
  const int32_t k16 = K >> 4;
  float acc = 0.0f;
  for (int32_t i = lane; i < k16; i += 32) {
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
  if (lane == 0) y[(int64_t)batch_row * N + row] = acc * __ldg(row_scales + row);
}

// Warp-per-row BF16 GEMV: y[rows, N] = x[rows, K] @ W[N, K]^T (K % 8 == 0).
__global__ void tf_ml5_bf16_gemv(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
  const int32_t batch_row = blockIdx.y;
  if (batch_row >= rows) return;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x + (int64_t)batch_row * K);
  const int32_t k8 = K >> 3;
  float acc = 0.0f;
  for (int32_t i = lane; i < k8; i += 32) {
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
  if (lane == 0) y[(int64_t)batch_row * N + row] = __float2bfloat16(acc);
}

// Warp-per-row BF16 GEMV writing FP32 output (router logits and indexer weights).
__global__ void tf_ml5_bf16_gemv_f32out(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
  const int32_t batch_row = blockIdx.y;
  if (batch_row >= rows) return;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x + (int64_t)batch_row * K);
  const int32_t k8 = K >> 3;
  float acc = 0.0f;
  for (int32_t i = lane; i < k8; i += 32) {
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
  if (lane == 0) y[(int64_t)batch_row * N + row] = acc;
}

// Normalized sigmoid top-k router supporting Flash logit-space (bias_on_logits=1) and Nano score-space (0).
__global__ void tf_ml5_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int32_t rows, int32_t E, int32_t topk, float routed_scale, int32_t bias_on_logits) {
  const int32_t row = blockIdx.x;
  if (row >= rows || threadIdx.x != 0 || topk <= 0 || topk > 16) return;
  const float* lr = logits + (int64_t)row * E;

  int32_t ids[16];
  float raw_s[16];
  float keys[16];
  for (int32_t k = 0; k < topk; ++k) {
    ids[k] = -1;
    raw_s[k] = 0.0f;
    keys[k] = -1e30f;
  }
  for (int32_t e = 0; e < E; ++e) {
    const float lg = lr[e];
    const float s = sigmoid_f32(lg);
    const float b = (bias != nullptr) ? bias[e] : 0.0f;
    const float key = (bias_on_logits != 0) ? (lg + b) : (s + b);
    if (key > keys[topk - 1]) {
      int32_t pos = topk - 1;
      while (pos > 0 && key > keys[pos - 1]) {
        keys[pos] = keys[pos - 1];
        raw_s[pos] = raw_s[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
      }
      keys[pos] = key;
      raw_s[pos] = s;
      ids[pos] = e;
    }
  }
  float denom = 0.0f;
  for (int32_t k = 0; k < topk; ++k) denom += raw_s[k];
  const float inv = denom > 0.0f ? (routed_scale / denom) : 0.0f;
  for (int32_t k = 0; k < topk; ++k) {
    top_ids[(int64_t)row * topk + k] = ids[k];
    top_weights[(int64_t)row * topk + k] = raw_s[k] * inv;
  }
}

// Packed MXFP4 (OCP E2M1 + E8M0) non-gated MoE W1 with fused Clamped ReLU^2.
__global__ void tf_ml5_mxfp4_moe_w1_relu2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ top_ids,
    __nv_bfloat16* __restrict__ inter,
    int32_t rows, int32_t topk, int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
  const int32_t pair = blockIdx.y;
  if (pair >= rows * topk) return;
  const int32_t batch_row = pair / topk;
  const int32_t e = top_ids[pair];
  if (e < 0) return;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int32_t n_blocks = K >> 5;
  const int64_t row_idx = (int64_t)e * N + row;
  const uint8_t* codes = w1_codes + row_idx * (K >> 1);
  const uint8_t* scales = w1_scales + row_idx * n_blocks;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (int64_t)batch_row * K);

  const int32_t sub_blk = lane >> 4;
  const int32_t byte_in_blk = lane & 15;
  float acc = 0.0f;
  for (int32_t b = sub_blk; b < n_blocks; b += 2) {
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
    inter[(int64_t)pair * N + row] = __float2bfloat16(r * r);
  }
}

// Packed MXFP4 MoE W2 with weighted sum across topk active experts.
__global__ void tf_ml5_mxfp4_moe_w2_accum(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t topk, int32_t N, int32_t K) {
  const int32_t batch_row = blockIdx.y;
  if (batch_row >= rows) return;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int32_t n_blocks = K >> 5;
  const int32_t sub_blk = lane >> 4;
  const int32_t byte_in_blk = lane & 15;

  float total = 0.0f;
  for (int32_t slot = 0; slot < topk; ++slot) {
    const int32_t pair = batch_row * topk + slot;
    const int32_t e = top_ids[pair];
    if (e < 0) continue;
    const float wt = top_weights[pair];
    const int64_t row_idx = (int64_t)e * N + row;
    const uint8_t* codes = w2_codes + row_idx * (K >> 1);
    const uint8_t* scales = w2_scales + row_idx * n_blocks;
    const __nv_bfloat162* xs2 = reinterpret_cast<const __nv_bfloat162*>(inter + (int64_t)pair * K);
    float acc = 0.0f;
    for (int32_t b = sub_blk; b < n_blocks; b += 2) {
      const float sc = e8m0_to_f32(__ldg(scales + b));
      const uint8_t packed = __ldg(codes + b * 16 + byte_in_blk);
      const float2 xv = __bfloat1622float2(__ldg(xs2 + b * 16 + byte_in_blk));
      acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, xv.x, acc);
      acc = fmaf(fp4_e2m1(packed >> 4) * sc, xv.y, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) total = fmaf(wt, acc, total);
  }
  if (lane == 0) out[(int64_t)batch_row * N + row] = __float2bfloat16(total);
}

// Elementwise BF16 add: out[i] = a[i] + b[i].
__global__ void tf_ml5_add_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

// Single-block GPU argmax over FP32 logits [vocab_size] (unemb_logits_in_fp32=true).
__global__ void tf_ml5_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_id,
    int32_t vocab_size) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int32_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    float v = logits[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
      s_val[threadIdx.x] = s_val[threadIdx.x + s];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_id[0] = s_idx[0];
}

// Single-block GPU argmax over BF16 logits [vocab_size].
__global__ void tf_ml5_argmax_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ out_id,
    int32_t vocab_size) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int32_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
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
    if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
      s_val[threadIdx.x] = s_val[threadIdx.x + s];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_id[0] = s_idx[0];
}

}  // extern "C"
