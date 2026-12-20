// Mistral 5 450K-context FP8 MQA KV cache, DSA Lightning Indexer top-k, and Sparse MQA CUDA kernels.
#pragma once

extern "C" {

// FP8 E4M3 KV + optional indexer K cache write reading pos from d_meta[1] (64-bit offsets for 450K-1M ctx).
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
    int32_t head_dim, int32_t idx_dim) {
  const int64_t pos = (int64_t)d_meta[1];
  const int32_t tid = threadIdx.x;
  const bool do_idx = (k_idx != nullptr && k_idx_cache != nullptr && k_idx_scale != nullptr);
  __shared__ float sk[256];
  __shared__ float sv[256];
  __shared__ float si[256];

  const float kv = (tid < head_dim) ? __bfloat162float(k[tid]) : 0.0f;
  const float vv = (tid < head_dim) ? __bfloat162float(v[tid]) : 0.0f;
  const float iv = (do_idx && tid < idx_dim) ? __bfloat162float(k_idx[tid]) : 0.0f;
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
    if (do_idx) k_idx_scale[pos] = is;
  }
  if (tid < head_dim) {
    __nv_fp8_e4m3 qk(fminf(fmaxf(kv / ks, -448.0f), 448.0f));
    __nv_fp8_e4m3 qv(fminf(fmaxf(vv / vs, -448.0f), 448.0f));
    k_cache[pos * head_dim + tid] = qk.__x;
    v_cache[pos * head_dim + tid] = qv.__x;
  }
  if (do_idx && tid < idx_dim) {
    __nv_fp8_e4m3 qi(fminf(fmaxf(iv / is, -448.0f), 448.0f));
    k_idx_cache[pos * idx_dim + tid] = qi.__x;
  }
}

// Batched FP8 KV + optional indexer K cache write over `rows` tokens starting at `start_pos`.
__global__ void tf_ml5_kv_write_fp8_rows(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ k_idx,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint8_t* __restrict__ k_idx_cache,
    float* __restrict__ k_idx_scale,
    int32_t start_pos, int32_t rows, int32_t head_dim, int32_t idx_dim) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const int64_t pos = (int64_t)start_pos + r;
  const int32_t tid = threadIdx.x;
  const bool do_idx = (k_idx != nullptr && k_idx_cache != nullptr && k_idx_scale != nullptr);
  __shared__ float sk[256];
  __shared__ float sv[256];
  __shared__ float si[256];

  const float kv = (tid < head_dim) ? __bfloat162float(k[(int64_t)r * head_dim + tid]) : 0.0f;
  const float vv = (tid < head_dim) ? __bfloat162float(v[(int64_t)r * head_dim + tid]) : 0.0f;
  const float iv = (do_idx && tid < idx_dim) ? __bfloat162float(k_idx[(int64_t)r * idx_dim + tid]) : 0.0f;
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
    if (do_idx) k_idx_scale[pos] = is;
  }
  if (tid < head_dim) {
    __nv_fp8_e4m3 qk(fminf(fmaxf(kv / ks, -448.0f), 448.0f));
    __nv_fp8_e4m3 qv(fminf(fmaxf(vv / vs, -448.0f), 448.0f));
    k_cache[pos * head_dim + tid] = qk.__x;
    v_cache[pos * head_dim + tid] = qv.__x;
  }
  if (do_idx && tid < idx_dim) {
    __nv_fp8_e4m3 qi(fminf(fmaxf(iv / is, -448.0f), 448.0f));
    k_idx_cache[pos * idx_dim + tid] = qi.__x;
  }
}

// DSA Lightning Indexer scoring + 3-pass IEEE-754 radix-histogram top-k selection for 450K KV.
__global__ void tf_ml5_dsa_indexer_topk(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ head_weights,
    const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale,
    float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ d_meta,
    int32_t start_pos, int32_t rows, int32_t score_stride,
    int32_t idx_heads, int32_t idx_dim, int32_t topk, int32_t use_indirect) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const int32_t pos_t = (use_indirect != 0) ? d_meta[1] : (start_pos + r);
  const int32_t seq_len = pos_t + 1;
  int32_t* out_idx = topk_indices + (int64_t)r * topk;

  if (seq_len <= topk) {
    for (int32_t i = threadIdx.x; i < topk; i += blockDim.x) {
      out_idx[i] = (i < seq_len) ? i : -1;
    }
    return;
  }

  const int64_t stride = (score_stride > 0) ? (int64_t)score_stride : (int64_t)seq_len;
  float* scores = score_scratch + (int64_t)r * stride;
  const __nv_bfloat16* qr = q_idx + (int64_t)r * idx_heads * idx_dim;
  const float* wr = head_weights + (int64_t)r * idx_heads;
  const float scale = rsqrtf((float)idx_dim) / (float)idx_heads;

  __shared__ uint32_t hist[1024];
  __shared__ uint32_t s_c1, s_gt1, s_cutoff20, s_out_cnt;
  for (int32_t b = threadIdx.x; b < 1024; b += blockDim.x) hist[b] = 0;
  __syncthreads();

  for (int32_t p = threadIdx.x; p < seq_len; p += blockDim.x) {
    const float ks = __ldg(k_idx_scale + p);
    const uint8_t* kp = k_idx_cache + (int64_t)p * idx_dim;
    float total = 0.0f;
    for (int32_t h = 0; h < idx_heads; ++h) {
      float dot = 0.0f;
      const __nv_bfloat16* qh = qr + (int64_t)h * idx_dim;
      for (int32_t d = 0; d < idx_dim; ++d) {
        __nv_fp8_e4m3 qk;
        qk.__x = __ldg(kp + d);
        dot = fmaf(__bfloat162float(qh[d]), (float)qk * ks, dot);
      }
      const float relu_dot = dot > 0.0f ? dot : 0.0f;
      total = fmaf(wr[h] * scale, relu_dot, total);
    }
    const float safe_v = isnan(total) ? -1e30f : total;
    scores[p] = safe_v;
    const uint32_t u = __float_as_uint(safe_v);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    atomicAdd(&hist[key >> 22], 1u);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t cum = 0;
    uint32_t c1 = 0;
    uint32_t gt1 = 0;
    for (int32_t b = 1023; b >= 0; --b) {
      if (cum + hist[b] >= (uint32_t)topk) {
        c1 = (uint32_t)b;
        gt1 = cum;
        break;
      }
      cum += hist[b];
    }
    s_c1 = c1;
    s_gt1 = gt1;
  }
  __syncthreads();

  for (int32_t b = threadIdx.x; b < 1024; b += blockDim.x) hist[b] = 0;
  __syncthreads();

  const uint32_t c1 = s_c1;
  for (int32_t p = threadIdx.x; p < seq_len; p += blockDim.x) {
    const uint32_t u = __float_as_uint(scores[p]);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t cum = s_gt1;
    uint32_t c2 = 0;
    for (int32_t b = 1023; b >= 0; --b) {
      if (cum + hist[b] >= (uint32_t)topk) {
        c2 = (uint32_t)b;
        break;
      }
      cum += hist[b];
    }
    s_cutoff20 = (c1 << 10) | c2;
    s_out_cnt = 0;
  }
  __syncthreads();

  const uint32_t cutoff20 = s_cutoff20;
  for (int32_t p = threadIdx.x; p < seq_len; p += blockDim.x) {
    const uint32_t u = __float_as_uint(scores[p]);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    if ((key >> 12) > cutoff20) {
      const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
      if (idx < (uint32_t)topk) out_idx[idx] = p;
    }
  }
  __syncthreads();

  for (int32_t p = threadIdx.x; p < seq_len; p += blockDim.x) {
    if (s_out_cnt >= (uint32_t)topk) break;
    const uint32_t u = __float_as_uint(scores[p]);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    if ((key >> 12) == cutoff20) {
      const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
      if (idx < (uint32_t)topk) out_idx[idx] = p;
    }
  }
}

// FP8 NoPE Sparse MQA decode over active context up to topk tokens (64-bit KV offsets).
__global__ void tf_ml5_sparse_mqa_decode_fp8_indirect(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_meta,
    int32_t n_heads, int32_t head_dim, int32_t topk, float scale) {
  const int32_t h = blockIdx.x;
  if (h >= n_heads) return;
  const int32_t d = threadIdx.x;
  extern __shared__ float smem[];
  float* red = smem;

  const int32_t seq_len = d_meta[1] + 1;
  const int32_t num_active = (seq_len <= topk) ? seq_len : topk;
  const int32_t start_pos = (seq_len <= topk) ? 0 : (seq_len - topk);
  const float qd = (d < head_dim) ? __bfloat162float(q[(int64_t)h * head_dim + d]) : 0.0f;

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  for (int32_t i = 0; i < num_active; ++i) {
    const int32_t pos = (seq_len > topk && topk_indices != nullptr) ? topk_indices[i] : (start_pos + i);
    if (pos < 0) continue;
    const float ks = __ldg(k_scale + pos);
    const float vs = __ldg(v_scale + pos);
    __nv_fp8_e4m3 qk;
    qk.__x = __ldg(k_cache + (int64_t)pos * head_dim + d);
    __nv_fp8_e4m3 qv;
    qv.__x = __ldg(v_cache + (int64_t)pos * head_dim + d);

    red[d] = (d < head_dim) ? qd * ((float)qk * ks) : 0.0f;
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

// Batched FP8 NoPE Sparse MQA prefill over `rows` tokens starting at `start_pos`.
__global__ void tf_ml5_sparse_mqa_prefill_fp8_rows(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk, float scale) {
  const int32_t h = blockIdx.x;
  const int32_t r = blockIdx.y;
  if (h >= n_heads || r >= rows) return;
  const int32_t d = threadIdx.x;
  extern __shared__ float smem[];
  float* red = smem;

  const int32_t seq_len = start_pos + r + 1;
  const int32_t num_active = (seq_len <= topk) ? seq_len : topk;
  const int32_t win_start = (seq_len <= topk) ? 0 : (seq_len - topk);
  const float qd = (d < head_dim) ? __bfloat162float(q[((int64_t)r * n_heads + h) * head_dim + d]) : 0.0f;
  const int32_t* tk_row = (topk_indices != nullptr) ? (topk_indices + (int64_t)r * topk) : nullptr;

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  for (int32_t i = 0; i < num_active; ++i) {
    const int32_t pos = (seq_len > topk && tk_row != nullptr) ? tk_row[i] : (win_start + i);
    if (pos < 0 || pos >= seq_len) continue;
    const float ks = __ldg(k_scale + pos);
    const float vs = __ldg(v_scale + pos);
    __nv_fp8_e4m3 qk;
    qk.__x = __ldg(k_cache + (int64_t)pos * head_dim + d);
    __nv_fp8_e4m3 qv;
    qv.__x = __ldg(v_cache + (int64_t)pos * head_dim + d);

    red[d] = (d < head_dim) ? qd * ((float)qk * ks) : 0.0f;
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
    out[((int64_t)r * n_heads + h) * head_dim + d] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
  }
}

}  // extern "C"
