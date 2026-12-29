// Planted contract controls for Ling-3.3 CSA indexer kernels (ling_csa.cuh): each breaks its target gate.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/reduce.cuh"

namespace ling_csa_ctl {

__device__ __forceinline__ float csa_bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float csa_rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float f16_add(float a, float b) {
  return __half2float(__float2half(__half2float(__float2half(a)) + __half2float(__float2half(b))));
}

__device__ __forceinline__ float warp_sum_f16(float v) {
  float s = __half2float(__float2half(v));
  for (int off = 16; off > 0; off >>= 1) {
    s = f16_add(s, __shfl_xor_sync(0xffffffffu, s, off));
  }
  return s;
}

__device__ __forceinline__ unsigned int float_key(float v) {
  if (v != v) return 0u;
  if (v == 0.0f) v = 0.0f;
  const unsigned int bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

}  // namespace ling_csa_ctl

// Control (sums): accumulates LayerNorm mean across the 128 channels in FP16 instead of FP32.
extern "C" __global__ void __launch_bounds__(128)
    tf_ctl_ling_csa_update_keys_f16_sum(const __nv_bfloat16* __restrict__ wk_out,
                                        const __nv_bfloat16* __restrict__ wkg_out,
                                        const float* __restrict__ wk_gate_ape,
                                        const float* __restrict__ k_norm_w,
                                        const float* __restrict__ k_norm_b,
                                        const float* __restrict__ inv_freq,
                                        const int* __restrict__ pos_dev,
                                        __nv_bfloat16* __restrict__ raw_k,
                                        __nv_bfloat16* __restrict__ raw_g,
                                        __nv_bfloat16* __restrict__ k_cache, int rows,
                                        int max_blocks, int ratio, int rope_base,
                                        int k_norm_layernorm, int weighted_pooling,
                                        float k_norm_eps, const int* __restrict__ pos3,
                                        int frame_end, int mrope_delta, int hw_n) {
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
    if (weighted_pooling != 0) raw_g[(ring_base + lane_in_blk) * 128 + d] = wkg_out[(size_t)i * 128 + d];
    if (lane_in_blk + 1 == ratio && blk < max_blocks) {
      float pooled = 0.25f * (ling_csa_ctl::csa_bf(raw_k[(ring_base + 0) * 128 + d]) +
                              ling_csa_ctl::csa_bf(raw_k[(ring_base + 1) * 128 + d]) +
                              ling_csa_ctl::csa_bf(raw_k[(ring_base + 2) * 128 + d]) +
                              ling_csa_ctl::csa_bf(raw_k[(ring_base + 3) * 128 + d]));
      const float pv = ling_csa_ctl::csa_rbf(pooled);
      float mean = 0.0f;
      if (k_norm_layernorm != 0) {
        const float ps = ling_csa_ctl::warp_sum_f16(pv);
        if (lane == 0) sh_sum[warp] = ps;
        __syncthreads();
        const float s01 = ling_csa_ctl::f16_add(sh_sum[0], sh_sum[1]);
        const float s23 = ling_csa_ctl::f16_add(sh_sum[2], sh_sum[3]);
        mean = ling_csa_ctl::f16_add(s01, s23) * (1.0f / 128.0f);
        __syncthreads();
      }
      const float diff = pv - mean;
      const float vs = tf_common::warp_sum(diff * diff);
      if (lane == 0) sh_sum[warp] = vs;
      __syncthreads();
      const float var = (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) * (1.0f / 128.0f);
      const float rstd = rsqrtf(var + k_norm_eps);
      const float normed =
          (k_norm_layernorm != 0) ? fmaf(diff * rstd, k_norm_w[d], k_norm_b[d]) : (pv * rstd * k_norm_w[d]);
      const float nv = ling_csa_ctl::csa_rbf(normed);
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

// Control (sums): narrows per-head 128-dim dot product accumulation to FP16 instead of FP32.
extern "C" __global__ void __launch_bounds__(128)
    tf_ctl_ling_csa_score_f16_sum(const __nv_bfloat16* __restrict__ q_idx,
                                  const __nv_bfloat16* __restrict__ w_idx,
                                  const __nv_bfloat16* __restrict__ k_cache,
                                  const int* __restrict__ pos_dev, float* __restrict__ scores,
                                  int rows, int idx_heads, int ratio, int budget, int score_ld,
                                  int max_blocks) {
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
  const float k0 = ling_csa_ctl::csa_bf(kb[0]), k1 = ling_csa_ctl::csa_bf(kb[1]);
  const float k2 = ling_csa_ctl::csa_bf(kb[2]), k3 = ling_csa_ctl::csa_bf(kb[3]);
  const __nv_bfloat16* qr = q_idx + (size_t)row * idx_heads * 128 + lane * 4;
  const __nv_bfloat16* wr = w_idx + (size_t)row * idx_heads;

  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const __nv_bfloat16* qh = qr + (size_t)h * 128;
    float p = ling_csa_ctl::f16_add(ling_csa_ctl::csa_bf(qh[0]) * k0, ling_csa_ctl::csa_bf(qh[1]) * k1);
    p = ling_csa_ctl::f16_add(p, ling_csa_ctl::csa_bf(qh[2]) * k2);
    p = ling_csa_ctl::f16_add(p, ling_csa_ctl::csa_bf(qh[3]) * k3);
    const float dot = ling_csa_ctl::warp_sum_f16(p);
    if (lane == 0 && dot > 0.0f) total = fmaf(dot, ling_csa_ctl::csa_bf(wr[h]), total);
  }
  if (lane == 0) scores[(size_t)row * score_ld + blk] = total;
}

// Control (shapes): breaks equal-score threshold ties toward the highest block index instead of lowest.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ling_csa_topk_expand_bad_tie(const float* __restrict__ scores,
                                        const int* __restrict__ pos_dev,
                                        int* __restrict__ tokens, int* __restrict__ counts,
                                        int rows, int ratio, int budget, int score_ld,
                                        int tok_w, int max_blocks) {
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

  for (int pass = 3; pass >= 0; --pass) {
    const unsigned int shift = static_cast<unsigned int>(pass) * 8u;
    const unsigned int mask = (pass == 3) ? 0u : (0xFFFFFFFFu << (shift + 8u));
    hist[tid] = 0u;
    __syncthreads();
    const unsigned int cur_pref = prefix;
    for (int b = tid; b < n_complete; b += 256) {
      const unsigned int key = ling_csa_ctl::float_key(sc[b]);
      if ((key & mask) == cur_pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned int rem = want_rem;
      unsigned int chosen = 0u;
      for (int bkt = 255; bkt >= 0; --bkt) {
        if (rem <= hist[bkt]) {
          chosen = static_cast<unsigned int>(bkt);
          break;
        }
        rem -= hist[bkt];
      }
      prefix = cur_pref | (chosen << shift);
      want_rem = rem;
    }
    __syncthreads();
  }

  const unsigned int thresh = prefix;
  for (int b = tid; b < n_complete; b += 256) {
    if (ling_csa_ctl::float_key(sc[b]) > thresh) {
      const unsigned int at = atomicAdd(&out_cnt, 1u);
      if (at < k) sel[at] = static_cast<unsigned int>(b);
    }
  }
  __syncthreads();
  if (tid == 0) {
    unsigned int cur = out_cnt;
    for (int b = n_complete - 1; b >= 0 && cur < k; --b) {
      if (ling_csa_ctl::float_key(sc[b]) == thresh) sel[cur++] = static_cast<unsigned int>(b);
    }
  }
  __syncthreads();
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
  for (int bi = tid; bi < budget; bi += 256) {
    const int base = static_cast<int>(sel[bi]) * ratio;
    for (int j = 0; j < ratio; ++j) dst[bi * ratio + j] = base + j;
  }
  if (tid < trail_n) dst[budget * ratio + tid] = trail_start + tid;
  if (tid == 0) counts[row] = budget * ratio + trail_n;
}
