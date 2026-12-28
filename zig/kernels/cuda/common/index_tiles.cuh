// An indexer's scores, R query rows a block, each key head read once for them (sparse_index.cu, sparse_index_r1.cu).
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace tf_iscore {

constexpr int D = 128, TILE_KEYS = 128;  // key width; keys a block (a thread each)

// Keep a key head in registers across the query heads and rows, with the dot and head chains in scores' order.
template <int R>
__device__ __forceinline__ void scores_rows(const __nv_bfloat16* q, const __nv_bfloat16* k, int64_t ks, const float* w,
                                          const int* counts, float* out, int64_t ld, int n, int H, int hk, float scale,
                                          int relu, int max, int rows) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* qs = reinterpret_cast<float*>(smem);  // [R][D]: one head of each row
  float* ws = qs + R * D;                     // [R][H]
  const int r0 = blockIdx.y * R, nr = rows - r0 < R ? rows - r0 : R;
  for (int i = threadIdx.x; i < R * H; i += TILE_KEYS) {
    const int r = i / H;
    ws[i] = (r < nr && w) ? w[(int64_t)(r0 + r) * H + i % H] : 1.0f;
  }
  const int64_t key = (int64_t)blockIdx.x * TILE_KEYS + threadIdx.x;
  int limit[R];  // each row's keys, its count clamped to [0, n] (n fits i32: sparse_index.checkScores)
  int most = 0;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = r < nr ? (counts ? counts[r0 + r] : n) : 0;
    limit[r] = c < 0 ? 0 : (c > n ? n : c);
    most = limit[r] > most ? limit[r] : most;
  }
  const bool live = key < most;  // some row reads this key; the others write -inf for it
  const int group = H / hk;
  float kf[D];
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.0f;
  for (int h = 0; h < H; ++h) {
    __syncthreads();  // the last head's rows are read
    for (int i = threadIdx.x; i < R * D / 8; i += TILE_KEYS) {
      const int r = i / (D / 8), c = i % (D / 8);
      float* dst = qs + r * D + c * 8;
      if (r < nr) {
        const uint4 v = reinterpret_cast<const uint4*>(q + ((int64_t)(r0 + r) * H + h) * D)[c];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(b[j]);
          dst[2 * j] = f.x;
          dst[2 * j + 1] = f.y;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = 0.0f;
      }
    }
    __syncthreads();
    if (!live) continue;
    if (h % group == 0) {  // this head's key head, in fp32 once
      const uint4* kp = reinterpret_cast<const uint4*>(k + key * ks + (int64_t)(h / group) * D);
#pragma unroll
      for (int c = 0; c < D / 8; ++c) {
        const uint4 v = kp[c];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(b[j]);
          kf[c * 8 + 2 * j] = f.x;
          kf[c * 8 + 2 * j + 1] = f.y;
        }
      }
    }
    float dot[R];
#pragma unroll
    for (int r = 0; r < R; ++r) dot[r] = 0.0f;
#pragma unroll
    for (int d = 0; d < D; d += 4) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4 a = *reinterpret_cast<const float4*>(qs + r * D + d);
        dot[r] = __fmaf_rn(a.x, kf[d], dot[r]);
        dot[r] = __fmaf_rn(a.y, kf[d + 1], dot[r]);
        dot[r] = __fmaf_rn(a.z, kf[d + 2], dot[r]);
        dot[r] = __fmaf_rn(a.w, kf[d + 3], dot[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float t = dot[r];
      if (relu && t < 0.0f) t = 0.0f;  // NaN stays NaN
      if (w) t = __fmul_rn(ws[r * H + h], t);
      if (h == 0) acc[r] = t;
      else if (max) acc[r] = (t > acc[r] || t != t) ? t : acc[r];
      else acc[r] = __fadd_rn(acc[r], t);
    }
  }
  if (key >= ld) return;
#pragma unroll
  for (int r = 0; r < R; ++r)
    if (r < nr) out[(int64_t)(r0 + r) * ld + key] = key < limit[r] ? __fmul_rn(acc[r], scale) : -INFINITY;
}

}  // namespace tf_iscore
