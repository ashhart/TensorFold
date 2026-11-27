// Every family's indexer over its streams' caches (core/sparse_index.zig): each row's keys by its position and stream.
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/nvfp4_round.cuh"

namespace tf_irows {

constexpr int D = 128, KEYS = 64;  // key width; keys a block (a thread each)

// Cache row of position p in stream s: paged, its page id times the page's rows plus p's place; linear, s * ctx + p.
__device__ __forceinline__ int64_t cache_row(const int* table, int64_t tstride, int pt, int64_t ctx, int64_t s,
                                             int64_t p) {
  return table ? (int64_t)table[s * tstride + p / pt] * pt + p % pt : s * ctx + p;
}

}  // namespace tf_irows

// grid (ceil(ld / 64), rows), 64 threads, H * D * 2 bytes shared; row r scores keys [sink, pos + 1 - local) only.
extern "C" __global__ void __launch_bounds__(64)
    tf_index_scores_rows(const __nv_bfloat16* q, int64_t qs, const __nv_bfloat16* k, int64_t ks, const int* pos,
                         const int* slots, const int* table, int64_t tstride, int pt, int64_t ctx, int sink, int local,
                         float* out, int* counts, int64_t ld, int H, float scale, int relu, int max,
                         int round_q) {
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs_ = reinterpret_cast<__nv_bfloat16*>(smem);
  const int64_t r = blockIdx.y, t = pos[r], c0 = t + 1 - sink - local, n = c0 < 0 ? 0 : (c0 > ld ? ld : c0);
  if (blockIdx.x == 0 && threadIdx.x == 0) counts[r] = (int)n;
  if ((int64_t)blockIdx.x * tf_irows::KEYS >= n) return;  // past the row's keys: top-k reads only counts[r] of them
  for (int i = threadIdx.x; i < H * tf_irows::D / 8; i += tf_irows::KEYS)
    reinterpret_cast<uint4*>(qs_)[i] = reinterpret_cast<const uint4*>(q + r * qs)[i];
  __syncthreads();
  if (round_q) {  // routing queries as NVFP4 (Kolibri 1.1); the attention reads its own unrounded copy
    for (int g = threadIdx.x; g < H * tf_irows::D / 16; g += tf_irows::KEYS) tf_fp4::round16(qs_ + g * 16);
    __syncthreads();
  }
  const int64_t j = (int64_t)blockIdx.x * tf_irows::KEYS + threadIdx.x;
  if (j >= n) return;
  const int64_t row = tf_irows::cache_row(table, tstride, pt, ctx, slots[r], sink + j);
  const uint4* kp = reinterpret_cast<const uint4*>(k + row * ks);
  float acc = 0.0f;
  for (int h = 0; h < H; ++h) {
    const uint4* qp = reinterpret_cast<const uint4*>(qs_ + h * tf_irows::D);
    float dot = 0.0f;
    for (int c = 0; c < tf_irows::D / 8; ++c) {
      const uint4 kv = kp[c], qv = qp[c];
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      for (int e = 0; e < 4; ++e) {
        const float2 a = __bfloat1622float2(qb[e]), b = __bfloat1622float2(kb[e]);
        dot = __fmaf_rn(a.x, b.x, dot);
        dot = __fmaf_rn(a.y, b.y, dot);
      }
    }
    if (relu && dot < 0.0f) dot = 0.0f;  // NaN stays NaN
    if (h == 0) acc = dot;
    else if (max) acc = (dot > acc || dot != dot) ? dot : acc;
    else acc = __fadd_rn(acc, dot);
  }
  out[r * ld + j] = __fmul_rn(acc, scale);
}

// A row a block: every key up to sink + k + local, else sinks, picks + sink, local keys; as cache rows, per key head.
extern "C" __global__ void __launch_bounds__(256)
    tf_index_lists(const int* pos, const int* slots, const int* top, const int* picked, int k, int sink, int local,
                   const int* table, int64_t tstride, int pt, int64_t ctx, int* list, int* counts, int hk, int cap) {
  const int64_t r = blockIdx.x, t = pos[r], s = slots[r];
  const bool dense = t + 1 <= (int64_t)sink + k + local;
  const int p = dense ? 0 : (picked[r] < 0 ? 0 : (picked[r] > k ? k : picked[r]));
  const int64_t n0 = dense ? t + 1 : (int64_t)sink + p + local;
  const int n = n0 > cap ? cap : (int)n0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t at;
    if (dense || i < sink) at = i;
    else if (i < sink + p) at = sink + (int64_t)top[r * k + (i - sink)];
    else at = t + 1 - local + (i - sink - p);
    const int row = (int)tf_irows::cache_row(table, tstride, pt, ctx, s, at);
    for (int g = 0; g < hk; ++g) list[(r * hk + g) * (int64_t)cap + i] = row;
  }
  if (threadIdx.x < hk) counts[r * hk + threadIdx.x] = n;
}
