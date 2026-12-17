// Mistral 5 GEMV, FP8 quantization, MXFP4 MoE, FP8 Sparse MQA, and argmax CUDA kernels for sm_121.
#pragma once

extern "C" {

// Quantizes BF16 weight matrix [N, K] to row-wise FP8 E4M3 [N, K] + FP32 scale [N].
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

// Vectorized warp-per-row FP8 E4M3 GEMV: y[N] = (W_fp8[N, K] * row_scale[N]) @ x[K] (K % 16 == 0).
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

// Warp-per-row BF16 GEMV: y[N] = W[N, K] @ x[K] (K % 8 == 0).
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

// Warp-per-row BF16 GEMV writing FP32 output (router logits and indexer weights).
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

// Normalized sigmoid top-k router with score-space load-balancing bias (E=512, topk=10).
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

// Packed MXFP4 (OCP E2M1 + E8M0) non-gated MoE W1 with fused Clamped ReLU^2.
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

  const int n_blocks = K >> 5;
  const int64_t row_idx = (int64_t)e * N + row;
  const uint8_t* codes = w1_codes + row_idx * (K >> 1);
  const uint8_t* scales = w1_scales + row_idx * n_blocks;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);

  const int sub_blk = lane >> 4;
  const int byte_in_blk = lane & 15;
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

// Packed MXFP4 MoE W2 with weighted sum across topk active experts.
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

  const int n_blocks = K >> 5;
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

// FP8 E4M3 KV + indexer K cache write reading pos from d_meta[1].
__global__ void tf_ml5_kv_write_fp8_indirect(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ k_idx,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint8_t* __restrict__ k_idx_cache,
    float* __restrict__ k_idx_scale,
    const int32_t* __restrict__ d_meta,
    int head_dim, int idx_dim) {
  const int pos = d_meta[1];
  const int tid = threadIdx.x;
  __shared__ float sk[256];
  __shared__ float sv[256];
  __shared__ float si[256];

  const float kv = (tid < head_dim) ? __bfloat162float(k[tid]) : 0.0f;
  const float vv = (tid < head_dim) ? __bfloat162float(v[tid]) : 0.0f;
  const float iv = (tid < idx_dim) ? __bfloat162float(k_idx[tid]) : 0.0f;
  sk[tid] = fabsf(kv);
  sv[tid] = fabsf(vv);
  si[tid] = fabsf(iv);
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      sk[tid] = fmaxf(sk[tid], sk[tid + s]);
      sv[tid] = fmaxf(sv[tid], sv[tid + s]);
      si[tid] = fmaxf(si[tid], si[tid + s]);
    }
    __syncthreads();
  }
  const float ks = (sk[0] > 0.0f) ? (sk[0] / 448.0f) : 1.0f;
  const float vs = (sv[0] > 0.0f) ? (sv[0] / 448.0f) : 1.0f;
  const float is = (si[0] > 0.0f) ? (si[0] / 448.0f) : 1.0f;
  if (tid == 0) {
    k_scale[pos] = ks;
    v_scale[pos] = vs;
    k_idx_scale[pos] = is;
  }
  if (tid < head_dim) {
    __nv_fp8_e4m3 qk(fminf(fmaxf(kv / ks, -448.0f), 448.0f));
    __nv_fp8_e4m3 qv(fminf(fmaxf(vv / vs, -448.0f), 448.0f));
    k_cache[(int64_t)pos * head_dim + tid] = qk.__x;
    v_cache[(int64_t)pos * head_dim + tid] = qv.__x;
  }
  if (tid < idx_dim) {
    __nv_fp8_e4m3 qi(fminf(fmaxf(iv / is, -448.0f), 448.0f));
    k_idx_cache[(int64_t)pos * idx_dim + tid] = qi.__x;
  }
}

// FP8 NoPE Sparse MQA decode over active context up to topk tokens.
__global__ void tf_ml5_sparse_mqa_decode_fp8_indirect(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_meta,
    int n_heads, int head_dim, int topk, float scale) {
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const int d = threadIdx.x;
  extern __shared__ float smem[];
  float* red = smem;

  const int seq_len = d_meta[1] + 1;
  const int num_active = (seq_len <= topk) ? seq_len : topk;
  const int start_pos = (seq_len <= topk) ? 0 : (seq_len - topk);
  const float qd = (d < head_dim) ? __bfloat162float(q[(int64_t)h * head_dim + d]) : 0.0f;

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;

  for (int i = 0; i < num_active; ++i) {
    const int pos = (seq_len > topk && topk_indices != nullptr) ? topk_indices[i] : (start_pos + i);
    if (pos < 0) continue;
    const float ks = __ldg(k_scale + pos);
    const float vs = __ldg(v_scale + pos);
    __nv_fp8_e4m3 qk; qk.__x = __ldg(k_cache + (int64_t)pos * head_dim + d);
    __nv_fp8_e4m3 qv; qv.__x = __ldg(v_cache + (int64_t)pos * head_dim + d);

    float prod = (d < head_dim) ? qd * ((float)qk * ks) : 0.0f;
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
    const float vd = (d < head_dim) ? ((float)qv * vs) : 0.0f;
    acc = acc * alpha + p * vd;
    l = l * alpha + p;
    m = m_new;
    __syncthreads();
  }

  if (d < head_dim) {
    out[(int64_t)h * head_dim + d] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
  }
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

// Single-block GPU argmax over BF16 logits [vocab_size].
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
    if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
      s_val[threadIdx.x] = s_val[threadIdx.x + s];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_id[0] = s_idx[0];
}

}  // extern "C"
