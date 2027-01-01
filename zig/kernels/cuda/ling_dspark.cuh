// Ling-3.3-flash DSpark CUDA kernels: KV ring write, bidirectional SWA-2048 MLA, Markov top-1, confidence.
#pragma once
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/reduce.cuh"

namespace ling_dspark {

using tf_common::warp_sum;

struct alignas(16) PickPair {
  float val;
  int id;
  int pad0;
  int pad1;
};
static_assert(sizeof(PickPair) == 16, "ling_dspark::PickPair must be 16 bytes for RoCE gather");

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ bool better(float v, int id, float bv, int bi) {
  return (v > bv) || (v == bv && id < bi);
}

}  // namespace ling_dspark

// Write bf16 [rows][576] latent+rope rows into ring[(p0 + r) % ring_cap][576]; block (256), grid (rows).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_dspark_kv_ring_write(const __nv_bfloat16* __restrict__ lat, __nv_bfloat16* __restrict__ ring, int rows,
                                 int pos0, int ring_cap, const int* __restrict__ pos_ptr) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= rows || tid >= 72 || ring_cap <= 0) return;
  const int p0 = (pos_ptr != nullptr) ? pos_ptr[0] : pos0;
  const int p = p0 + r;
  if (p < 0) return;
  const int slot = p % ring_cap;
  reinterpret_cast<uint4*>(ring + (size_t)slot * 576)[tid] =
      reinterpret_cast<const uint4*>(lat + (size_t)r * 576)[tid];
}

// Bidirectional SWA-2048 absorbed MLA split-K over ring[lo..hi); grid (heads, splits, rows), block (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_dspark_mla_attn(const __nv_bfloat16* __restrict__ qa, const __nv_bfloat16* __restrict__ ring,
                            float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int rows,
                            int heads, int lo, int hi, int ring_cap, int splits, float scale,
                            const int* __restrict__ bounds) {
  using namespace ling_dspark;
  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int r = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (h >= heads || sp >= splits || r >= rows || ring_cap <= 0) return;
  const int lo_v = (bounds != nullptr) ? bounds[1] : lo;
  const int hi_v = (bounds != nullptr) ? bounds[2] : hi;

  __shared__ float sq[576];
  __shared__ float wsum[8];
  __shared__ float sh_s;

  const __nv_bfloat16* qp = qa + ((size_t)r * heads + h) * 576;
  sq[tid] = bf(qp[tid]);
  sq[tid + 256] = bf(qp[tid + 256]);
  if (tid < 64) sq[512 + tid] = bf(qp[512 + tid]);
  __syncthreads();

  const int n_keys = hi_v > lo_v ? (hi_v - lo_v) : 0;
  const int chunk = (n_keys + splits - 1) / splits;
  const int k0 = lo_v + sp * chunk;
  const int k1 = (k0 + chunk < hi_v) ? (k0 + chunk) : hi_v;

  float m = -INFINITY;
  float l = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  for (int k = k0; k < k1; ++k) {
    const __nv_bfloat16* kp = ring + (size_t)(k % ring_cap) * 576;
    const float kv0 = bf(kp[tid]);
    const float kv1 = bf(kp[tid + 256]);
    float p = __fmaf_rn(sq[tid], kv0, __fmul_rn(sq[tid + 256], kv1));
    if (tid < 64) p = __fmaf_rn(sq[512 + tid], bf(kp[512 + tid]), p);
    p = warp_sum(p);
    if (lane == 0) wsum[warp] = p;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += wsum[w];
      sh_s = tot * scale;
    }
    __syncthreads();
    const float s = sh_s;
    const float nm = fmaxf(m, s);
    const float a = (m == -INFINITY) ? 0.0f : expf(m - nm);
    const float b = expf(s - nm);
    o0 = o0 * a + b * kv0;
    o1 = o1 * a + b * kv1;
    l = l * a + b;
    m = nm;
  }

  const size_t pidx = ((size_t)r * heads + h) * splits + sp;
  if (tid == 0) {
    pm[pidx] = m;
    pl[pidx] = l;
  }
  float* op = po + pidx * 512;
  op[tid] = o0;
  op[tid + 256] = o1;
}

// Merge DSpark MLA split-K partials into bf16 ol [rows][heads][512]; grid (heads, rows), block (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_dspark_mla_merge(const float* __restrict__ po, const float* __restrict__ pm, const float* __restrict__ pl,
                             __nv_bfloat16* __restrict__ ol, int rows, int heads, int splits) {
  const int h = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= heads || r >= rows) return;

  const size_t base = ((size_t)r * heads + h) * splits;
  float gm = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    if (pl[base + s] > 0.0f) gm = fmaxf(gm, pm[base + s]);
  }
  float gl = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float ls = pl[base + s];
    if (ls <= 0.0f) continue;
    const float w = expf(pm[base + s] - gm);
    gl += ls * w;
    const float* op = po + (base + s) * 512;
    acc0 += op[tid] * w;
    acc1 += op[tid + 256] * w;
  }
  const float inv = gl > 0.0f ? (1.0f / gl) : 0.0f;
  __nv_bfloat16* dst = ol + ((size_t)r * heads + h) * 512;
  dst[tid] = __float2bfloat16_rn(acc0 * inv);
  dst[tid + 256] = __float2bfloat16_rn(acc1 * inv);
}

// Coalesced rank-256 vanilla Markov top-1 across vocab_rank (64 rows/block); writes one PickPair per block.
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_dspark_markov_top1(const __nv_bfloat16* __restrict__ logits, const __nv_bfloat16* __restrict__ w1,
                               const __nv_bfloat16* __restrict__ w2, const int* __restrict__ seq,
                               ling_dspark::PickPair* __restrict__ blk_pairs, int vocab_rank, int v_lo, int step) {
  using namespace ling_dspark;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sh_w1[256];
  __shared__ PickPair w_best[8];

  const int prev = seq[step];
  sh_w1[tid] = bf(w1[(size_t)prev * 256 + tid]);
  __syncthreads();

  float bv = -INFINITY;
  int bi = 0x7fffffff;
  const int v_base = blockIdx.x * 64 + warp * 8;
  const float* sw = sh_w1 + lane * 8;

  for (int j = 0; j < 8; ++j) {
    const int v = v_base + j;
    if (v >= vocab_rank) break;
    const uint4 raw = reinterpret_cast<const uint4*>(w2 + (size_t)v * 256)[lane];
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float dot = __fmaf_rn(a0.x, sw[0], __fmul_rn(a0.y, sw[1]));
    dot = __fmaf_rn(a1.x, sw[2], __fmaf_rn(a1.y, sw[3], dot));
    dot = __fmaf_rn(a2.x, sw[4], __fmaf_rn(a2.y, sw[5], dot));
    dot = __fmaf_rn(a3.x, sw[6], __fmaf_rn(a3.y, sw[7], dot));
    dot = warp_sum(dot);
    if (lane == 0) {
      const float s = bf(logits[(size_t)step * vocab_rank + v]) + dot;
      const int gid = v_lo + v;
      if (better(s, gid, bv, bi)) {
        bv = s;
        bi = gid;
      }
    }
  }
  if (lane == 0) w_best[warp] = {bv, bi, 0, 0};
  __syncthreads();
  if (tid == 0) {
    float rv = -INFINITY;
    int ri = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (better(w_best[w].val, w_best[w].id, rv, ri)) {
        rv = w_best[w].val;
        ri = w_best[w].id;
      }
    }
    blk_pairs[blockIdx.x] = {rv, ri, 0, 0};
  }
}

// Reduce count PickPairs to one global PickPair and/or seq_out[step + 1]; grid (1), block (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_dspark_pick_merge(const ling_dspark::PickPair* __restrict__ in_pairs, int count,
                              ling_dspark::PickPair* __restrict__ out_pair, int* __restrict__ seq_out, int step) {
  using namespace ling_dspark;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ PickPair w_best[8];

  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = tid; i < count; i += 256) {
    const PickPair p = in_pairs[i];
    if (better(p.val, p.id, bv, bi)) {
      bv = p.val;
      bi = p.id;
    }
  }
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) w_best[warp] = {bv, bi, 0, 0};
  __syncthreads();
  if (tid == 0) {
    float rv = -INFINITY;
    int ri = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (better(w_best[w].val, w_best[w].id, rv, ri)) {
        rv = w_best[w].val;
        ri = w_best[w].id;
      }
    }
    if (out_pair != nullptr) out_pair[0] = {rv, ri, 0, 0};
    if (seq_out != nullptr) seq_out[step + 1] = ri;
  }
}

// Confidence head over post-final_layernorm xf [steps][hidden] and optional w1[seq[s]]; grid (steps), block (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_dspark_conf(const __nv_bfloat16* __restrict__ xf, const __nv_bfloat16* __restrict__ w1,
                        const int* __restrict__ seq, const float* __restrict__ cw, float cb,
                        float* __restrict__ out_conf, int hidden, int rank, int with_markov, int steps) {
  using namespace ling_dspark;
  const int s = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (s >= steps) return;

  __shared__ float wsum[8];
  const __nv_bfloat16* hrow = xf + (size_t)s * hidden;
  float acc = 0.0f;
  for (int j = tid; j < hidden; j += 256) acc = __fmaf_rn(bf(hrow[j]), cw[j], acc);
  if (with_markov != 0) {
    const int prev = seq[s];
    const __nv_bfloat16* erow = w1 + (size_t)prev * rank;
    for (int j = tid; j < rank; j += 256) acc = __fmaf_rn(bf(erow[j]), cw[hidden + j], acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) wsum[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = cb;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wsum[w];
    const float p = isfinite(tot) ? fminf(fmaxf(1.0f / (1.0f + expf(-tot)), 0.001f), 0.999f) : 0.5f;
    out_conf[s] = p;
  }
}
