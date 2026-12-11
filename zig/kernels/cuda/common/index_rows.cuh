// An indexer's per-key score over a stream's cache rows (sparse_rows.cu, sparse_pool.cu): one fp32 rule for both.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

#include "nvfp4_round.cuh"

namespace tf_irows {

constexpr int D = 128, KEYS = 64;  // key width; keys a block (a thread each)

// Cache row of position p in stream s: paged, its page id times the page's rows plus p's place; linear, s * ctx + p.
__device__ __forceinline__ int64_t cache_row(const int* table, int64_t tstride, int pt, int64_t ctx, int64_t s,
                                             int64_t p) {
  return table ? (int64_t)table[s * tstride + p / pt] * pt + p % pt : s * ctx + p;
}

// H staged query heads (qs, D apart) against key row kp: per head an fma chain over d, ReLU (NaN kept), heads in order.
__device__ __forceinline__ float score_key(const __nv_bfloat16* qs, const uint4* kp, int H, int relu, int max) {
  float acc = 0.0f;
  for (int h = 0; h < H; ++h) {
    const uint4* qp = reinterpret_cast<const uint4*>(qs + h * D);
    float dot = 0.0f;
    for (int c = 0; c < D / 8; ++c) {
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
  return acc;
}

}  // namespace tf_irows
