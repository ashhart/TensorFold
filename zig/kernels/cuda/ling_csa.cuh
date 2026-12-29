// Ling-3.3-flash BailingCSAIndexer CUDA kernels (pooling, scoring, radix top-k expansion).
#pragma once
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/reduce.cuh"

namespace ling_csa {

using tf_common::warp_sum;

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ unsigned int float_key(float v) {
  if (v != v) return 0u;
  if (v == 0.0f) v = 0.0f;
  const unsigned int bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

}  // namespace ling_csa

// Update 8-block raw ring and finalize completed 4-token blocks into k_cache; block (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_csa_update_keys(const __nv_bfloat16* __restrict__ wk_out, const __nv_bfloat16* __restrict__ wkg_out,
                            const float* __restrict__ wk_gate_ape, const float* __restrict__ k_norm_w,
                            const float* __restrict__ k_norm_b, const float* __restrict__ inv_freq,
                            const int* __restrict__ pos_dev, __nv_bfloat16* __restrict__ raw_k,
                            __nv_bfloat16* __restrict__ raw_g, __nv_bfloat16* __restrict__ k_cache, int rows,
                            int max_blocks, int ratio, int rope_base, int k_norm_layernorm, int weighted_pooling,
                            float k_norm_eps, const int* __restrict__ pos3, int frame_end, int mrope_delta,
                            int hw_n) {
  using namespace ling_csa;
  __shared__ float sh_sum[4];
  __shared__ float sh_rot[64];

  const int d = threadIdx.x;
  const int warp = d >> 5;
  const int lane = d & 31;
  const int pos0 = pos_dev[0];
  if (pos0 < 0) return;

  for (int i = 0; i < rows; ++i) {
    const int p = pos0 + i;
    const int lane_in_blk = p % ratio;
    const int blk = p / ratio;
    const int ring_base = (blk & 7) * ratio;

    raw_k[(ring_base + lane_in_blk) * 128 + d] = wk_out[(size_t)i * 128 + d];
    if (weighted_pooling != 0) {
      raw_g[(ring_base + lane_in_blk) * 128 + d] = wkg_out[(size_t)i * 128 + d];
    }

    if (lane_in_blk + 1 == ratio && blk < max_blocks) {
      float pooled = 0.0f;
      if (weighted_pooling != 0) {
        float lg[4];
        float m = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          lg[j] = bf(raw_g[(ring_base + j) * 128 + d]) + wk_gate_ape[j * 128 + d];
          m = fmaxf(m, lg[j]);
        }
        const float w0 = expf(lg[0] - m);
        const float w1 = expf(lg[1] - m);
        const float w2 = expf(lg[2] - m);
        const float w3 = expf(lg[3] - m);
        const float inv = 1.0f / (w0 + w1 + w2 + w3);
        pooled = bf(raw_k[(ring_base + 0) * 128 + d]) * (w0 * inv) +
                 bf(raw_k[(ring_base + 1) * 128 + d]) * (w1 * inv) +
                 bf(raw_k[(ring_base + 2) * 128 + d]) * (w2 * inv) +
                 bf(raw_k[(ring_base + 3) * 128 + d]) * (w3 * inv);
      } else {
        pooled = 0.25f * (bf(raw_k[(ring_base + 0) * 128 + d]) + bf(raw_k[(ring_base + 1) * 128 + d]) +
                          bf(raw_k[(ring_base + 2) * 128 + d]) + bf(raw_k[(ring_base + 3) * 128 + d]));
      }
      // Match HF reference: k_norm(pooled.to(raw.dtype)).
      const float pv = rbf(pooled);

      float mean = 0.0f;
      if (k_norm_layernorm != 0) {
        const float ps = warp_sum(pv);
        if (lane == 0) sh_sum[warp] = ps;
        __syncthreads();
        mean = (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) * (1.0f / 128.0f);
        __syncthreads();
      }
      const float diff = pv - mean;
      const float vs = warp_sum(diff * diff);
      if (lane == 0) sh_sum[warp] = vs;
      __syncthreads();
      const float var = (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) * (1.0f / 128.0f);
      const float rstd = rsqrtf(var + k_norm_eps);
      const float normed =
          (k_norm_layernorm != 0) ? fmaf(diff * rstd, k_norm_w[d], k_norm_b[d]) : (pv * rstd * k_norm_w[d]);
      const float nv = rbf(normed);

      if (d < 64) sh_rot[d] = nv;
      __syncthreads();

      __nv_bfloat16 out_val = __float2bfloat16_rn(nv);
      if (d < 64) {
        const int pi = d >> 1;
        const float x0 = sh_rot[2 * pi];
        const float x1 = sh_rot[2 * pi + 1];
        const int axis = (hw_n > 0 && hw_n <= 32) ? (pi < hw_n ? ((pi & 1) == 0 ? 1 : 2) : 0) : 0;
        const int64_t seq_p = (int64_t)blk * ratio;
        const int64_t rp = (pos3 != nullptr && seq_p >= 0 && seq_p < frame_end)
                               ? ((int64_t)pos3[seq_p * 3 + axis] + rope_base)
                               : (seq_p + (int64_t)mrope_delta + rope_base);
        float s, c;
        sincosf(__fmul_rn(inv_freq[pi], (float)rp), &s, &c);
        out_val = ((d & 1) == 0) ? __float2bfloat16_rn(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)))
                                 : __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
      }
      k_cache[(size_t)blk * 128 + d] = out_val;
      __syncthreads();
    }
  }
}

// Score complete blocks 0..n_complete-1 per row; grid (ceil(scored/4), rows), block (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_csa_score(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                      const __nv_bfloat16* __restrict__ k_cache, const int* __restrict__ pos_dev,
                      float* __restrict__ scores, int rows, int idx_heads, int ratio, int budget, int score_ld,
                      int max_blocks) {
  using namespace ling_csa;
  const int row = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp;
  if (row >= rows) return;

  const int pos = pos_dev[0] + row;
  if (pos < 0) return;
  const int n_complete = min((pos + 1) / ratio, max_blocks);
  if (n_complete <= budget || blk >= n_complete) return;

  const __nv_bfloat16* kb = k_cache + (size_t)blk * 128 + lane * 4;
  const float k0 = bf(kb[0]), k1 = bf(kb[1]), k2 = bf(kb[2]), k3 = bf(kb[3]);
  const __nv_bfloat16* qr = q_idx + (size_t)row * idx_heads * 128 + lane * 4;
  const __nv_bfloat16* wr = w_idx + (size_t)row * idx_heads;

  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const __nv_bfloat16* qh = qr + (size_t)h * 128;
    float p = bf(qh[0]) * k0;
    p = fmaf(bf(qh[1]), k1, p);
    p = fmaf(bf(qh[2]), k2, p);
    p = fmaf(bf(qh[3]), k3, p);
    const float dot = warp_sum(p);
    if (lane == 0 && dot > 0.0f) {
      total = fmaf(dot, bf(wr[h]), total);
    }
  }
  if (lane == 0) {
    scores[(size_t)row * score_ld + blk] = total;
  }
}

// Exact radix top-K (K <= 512) block select + expand to token list; grid (rows), block (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_csa_topk_expand(const float* __restrict__ scores, const int* __restrict__ pos_dev,
                            int* __restrict__ tokens, int* __restrict__ counts, int rows, int ratio, int budget,
                            int score_ld, int tok_w, int max_blocks) {
  using namespace ling_csa;
  __shared__ unsigned int hist[256];
  __shared__ unsigned int prefix;
  __shared__ unsigned int want_rem;
  __shared__ unsigned int out_cnt;
  __shared__ unsigned int sel[512];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;

  const int pos = pos_dev[0] + row;
  if (pos < 0) {
    if (tid == 0) counts[row] = 0;
    return;
  }
  const int total_vis = pos + 1;
  const int n_complete = min(total_vis / ratio, max_blocks);
  const int trail_start = n_complete * ratio;
  const int trail_n = min(total_vis - trail_start, tok_w - budget * ratio);
  int* dst = tokens + (size_t)row * tok_w;

  if (n_complete <= budget) {
    for (int i = tid; i < total_vis; i += 256) dst[i] = i;
    if (tid == 0) counts[row] = total_vis;
    return;
  }

  const float* sc = scores + (size_t)row * score_ld;
  const unsigned int k = static_cast<unsigned int>(budget);

  if (tid == 0) {
    prefix = 0u;
    want_rem = k;
    out_cnt = 0u;
  }
  __syncthreads();

  // 4-pass 8-bit MSB radix threshold finding (descending order of sortable u32 key).
  for (int pass = 3; pass >= 0; --pass) {
    const unsigned int shift = static_cast<unsigned int>(pass) * 8u;
    const unsigned int mask = (pass == 3) ? 0u : (0xFFFFFFFFu << (shift + 8u));
    hist[tid] = 0u;
    __syncthreads();

    const unsigned int cur_pref = prefix;
    for (int b = tid; b < n_complete; b += 256) {
      const unsigned int key = float_key(sc[b]);
      if ((key & mask) == cur_pref) {
        const unsigned int bucket = (key >> shift) & 0xFFu;
        atomicAdd(&hist[bucket], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      unsigned int rem = want_rem;
      unsigned int chosen = 0u;
      for (int bkt = 255; bkt >= 0; --bkt) {
        const unsigned int cnt = hist[bkt];
        if (rem <= cnt) {
          chosen = static_cast<unsigned int>(bkt);
          break;
        }
        rem -= cnt;
      }
      prefix = cur_pref | (chosen << shift);
      want_rem = rem;
    }
    __syncthreads();
  }

  const unsigned int thresh = prefix;
  // Pass A: collect all strictly greater keys.
  for (int b = tid; b < n_complete; b += 256) {
    if (float_key(sc[b]) > thresh) {
      const unsigned int at = atomicAdd(&out_cnt, 1u);
      if (at < k) sel[at] = static_cast<unsigned int>(b);
    }
  }
  __syncthreads();

  // Pass B: deterministic tie-break on lowest block index for keys == thresh.
  if (tid == 0) {
    unsigned int cur = out_cnt;
    for (int b = 0; b < n_complete && cur < k; ++b) {
      if (float_key(sc[b]) == thresh) sel[cur++] = static_cast<unsigned int>(b);
    }
  }
  __syncthreads();

  // Bitonic sort sel[0..511] ascending (pad unused tail if k < 512 with 0xFFFFFFFF).
  if (tid >= static_cast<int>(k)) sel[tid] = 0xFFFFFFFFu;
  if (tid + 256 < 512 && tid + 256 >= static_cast<int>(k)) sel[tid + 256] = 0xFFFFFFFFu;
  __syncthreads();

  for (unsigned int size = 2u; size <= 512u; size <<= 1u) {
    for (unsigned int stride = size >> 1u; stride > 0u; stride >>= 1u) {
      const unsigned int i = static_cast<unsigned int>(tid);
      const unsigned int idx = (i / stride) * (stride * 2u) + (i % stride);
      const unsigned int j = idx + stride;
      const bool asc = ((idx & size) == 0u);
      const unsigned int a_v = sel[idx];
      const unsigned int b_v = sel[j];
      if ((asc && a_v > b_v) || (!asc && a_v < b_v)) {
        sel[idx] = b_v;
        sel[j] = a_v;
      }
      __syncthreads();
    }
  }

  // Expand sorted blocks into token positions, followed by trailing incomplete block tokens.
  for (int bi = tid; bi < budget; bi += 256) {
    const int base = static_cast<int>(sel[bi]) * ratio;
    for (int j = 0; j < ratio; ++j) dst[bi * ratio + j] = base + j;
  }
  if (tid < trail_n) dst[budget * ratio + tid] = trail_start + tid;
  if (tid == 0) counts[row] = budget * ratio + trail_n;
}
