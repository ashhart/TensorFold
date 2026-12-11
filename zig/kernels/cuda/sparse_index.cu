// Every family's indexer on the GPU (core/sparse_index.zig): the scores and the block summaries a first stage scores.
#include <cuda_bf16.h>
#include <stdint.h>

namespace tf_iscore {

constexpr int D = 128, KEYS = 64;  // key width; keys a block (a thread each)

// A thread a key of row r: per head an fma chain over d, phi, times w; heads in order (sum, or max keeping NaN).
__device__ __forceinline__ void scores(const __nv_bfloat16* q, const __nv_bfloat16* k, int64_t ks, const float* w,
                                       const int* counts, float* out, int64_t ld, int n, int H, int hk, float scale,
                                       int relu, int max) {
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem);
  float* ws = reinterpret_cast<float*>(qs + H * D);
  const int64_t r = blockIdx.y;
  for (int i = threadIdx.x; i < H * D / 8; i += KEYS)
    reinterpret_cast<uint4*>(qs)[i] = reinterpret_cast<const uint4*>(q + r * H * D)[i];
  for (int i = threadIdx.x; i < H; i += KEYS) ws[i] = w ? w[r * H + i] : 1.0f;
  __syncthreads();
  const int64_t key = (int64_t)blockIdx.x * KEYS + threadIdx.x;
  if (key >= ld) return;
  const int64_t c = counts ? (int64_t)counts[r] : n, limit = c < 0 ? 0 : (c > n ? n : c);
  if (key >= limit) {  // past the row's count (clamped to [0, n]), up to ld: no stale score is left
    out[r * ld + key] = -INFINITY;
    return;
  }
  const int group = H / hk;
  float acc = 0.0f;
  for (int h = 0; h < H; ++h) {
    const uint4* kp = reinterpret_cast<const uint4*>(k + key * ks + (int64_t)(h / group) * D);
    const uint4* qp = reinterpret_cast<const uint4*>(qs + h * D);
    float dot = 0.0f;
    for (int c = 0; c < D / 8; ++c) {
      const uint4 kv = kp[c], qv = qp[c];
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      for (int j = 0; j < 4; ++j) {
        const float2 a = __bfloat1622float2(qb[j]), b = __bfloat1622float2(kb[j]);
        dot = __fmaf_rn(a.x, b.x, dot);
        dot = __fmaf_rn(a.y, b.y, dot);
      }
    }
    if (relu && dot < 0.0f) dot = 0.0f;  // NaN stays NaN
    const float t = w ? __fmul_rn(ws[h], dot) : dot;
    if (h == 0) acc = t;
    else if (max) acc = (t > acc || t != t) ? t : acc;
    else acc = __fadd_rn(acc, t);
  }
  out[r * ld + key] = __fmul_rn(acc, scale);
}

constexpr int R8 = 8, KEYS8 = 128;  // query rows and keys (a thread each) a block of scores_r8

// scores for R8 rows a block, a key head in fp32 registers once: each dot and head chain as scores', the same bits.
__device__ __forceinline__ void scores_r8(const __nv_bfloat16* q, const __nv_bfloat16* k, int64_t ks, const float* w,
                                          const int* counts, float* out, int64_t ld, int n, int H, int hk, float scale,
                                          int relu, int max, int rows) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* qs = reinterpret_cast<float*>(smem);  // [R8][D]: one head of each row
  float* ws = qs + R8 * D;                     // [R8][H]
  const int r0 = blockIdx.y * R8, nr = rows - r0 < R8 ? rows - r0 : R8;
  for (int i = threadIdx.x; i < R8 * H; i += KEYS8) {
    const int r = i / H;
    ws[i] = (r < nr && w) ? w[(int64_t)(r0 + r) * H + i % H] : 1.0f;
  }
  const int64_t key = (int64_t)blockIdx.x * KEYS8 + threadIdx.x;
  int limit[R8];  // each row's keys, its count clamped to [0, n] (n fits i32: sparse_index.checkScores)
  int most = 0;
#pragma unroll
  for (int r = 0; r < R8; ++r) {
    const int c = r < nr ? (counts ? counts[r0 + r] : n) : 0;
    limit[r] = c < 0 ? 0 : (c > n ? n : c);
    most = limit[r] > most ? limit[r] : most;
  }
  const bool live = key < most;  // some row reads this key; the others write -inf for it
  const int group = H / hk;
  float kf[D];
  float acc[R8];
#pragma unroll
  for (int r = 0; r < R8; ++r) acc[r] = 0.0f;
  for (int h = 0; h < H; ++h) {
    __syncthreads();  // the last head's rows are read
    for (int i = threadIdx.x; i < R8 * D / 8; i += KEYS8) {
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
    float dot[R8];
#pragma unroll
    for (int r = 0; r < R8; ++r) dot[r] = 0.0f;
#pragma unroll
    for (int d = 0; d < D; d += 4) {
#pragma unroll
      for (int r = 0; r < R8; ++r) {
        const float4 a = *reinterpret_cast<const float4*>(qs + r * D + d);
        dot[r] = __fmaf_rn(a.x, kf[d], dot[r]);
        dot[r] = __fmaf_rn(a.y, kf[d + 1], dot[r]);
        dot[r] = __fmaf_rn(a.z, kf[d + 2], dot[r]);
        dot[r] = __fmaf_rn(a.w, kf[d + 3], dot[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R8; ++r) {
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
  for (int r = 0; r < R8; ++r)
    if (r < nr) out[(int64_t)(r0 + r) * ld + key] = key < limit[r] ? __fmul_rn(acc[r], scale) : -INFINITY;
}

// Keys [lo, hi) (hi > lo) summarised, a thread a dim: mean (fp32 in key order), max (NaN kept), first or last.
__device__ __forceinline__ float summary(const __nv_bfloat16* k, int64_t ks, int64_t lo, int64_t hi, int mode,
                                         int unit) {
  __shared__ float part[D / 32];
  const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
  float acc = 0.0f;
  for (int64_t i = lo; i < hi; ++i) {
    float x = __bfloat162float(k[i * ks + d]);
    if (unit) {  // the key times 1 / sqrt(its mean square), 0 when that is 0
      float sq = __fmul_rn(x, x);
      for (int o = 16; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
      __syncthreads();
      if (lane == 0) part[warp] = sq;
      __syncthreads();
      const float ss = __fadd_rn(__fadd_rn(part[0], part[1]), __fadd_rn(part[2], part[3]));
      const float ms = __fdiv_rn(ss, (float)D);
      x = ms > 0.0f ? __fmul_rn(x, __fdiv_rn(1.0f, __fsqrt_rn(ms))) : (ms == 0.0f ? 0.0f : __fmul_rn(x, ms));
    }
    if (i == lo) acc = x;
    else if (mode == 0) acc = __fadd_rn(acc, x);
    else if (mode == 1) acc = (x > acc || x != x) ? x : acc;
    else if (mode == 3) acc = x;
  }
  if (mode == 0) acc = __fdiv_rn(acc, (float)(hi - lo));
  return acc;
}

}  // namespace tf_iscore

// grid (ceil(ld / 64), rows), 64 threads, H * D * 2 + H * 4 bytes of dynamic shared memory.
extern "C" __global__ void __launch_bounds__(64)
    tf_index_scores(const __nv_bfloat16* q, const __nv_bfloat16* k, int64_t ks, const float* w, const int* counts,
                    float* out, int64_t ld, int n, int H, int hk, float scale, int relu, int max) {
  tf_iscore::scores(q, k, ks, w, counts, out, ld, n, H, hk, scale, relu, max);
}

// tf_index_scores' bits, 8 rows a block: grid (ceil(ld / 128), ceil(rows / 8)), 128 threads, (1024 + 8 H) * 4 B shared.
extern "C" __global__ void __launch_bounds__(128)
    tf_index_scores_r8(const __nv_bfloat16* q, const __nv_bfloat16* k, int64_t ks, const float* w, const int* counts,
                       float* out, int64_t ld, int n, int H, int hk, float scale, int relu, int max, int rows) {
  tf_iscore::scores_r8(q, k, ks, w, counts, out, ld, n, H, hk, scale, relu, max, rows);
}

// A block a summary, 128 threads (a dim each); grid: ceil(n / B) summaries.
extern "C" __global__ void __launch_bounds__(128)
    tf_index_blocks(const __nv_bfloat16* k, int64_t ks, __nv_bfloat16* out, int64_t os, int64_t n, int B, int mode,
                    int unit) {
  const int64_t lo = (int64_t)blockIdx.x * B, hi = lo + B < n ? lo + B : n;
  out[(int64_t)blockIdx.x * os + threadIdx.x] = __float2bfloat16_rn(tf_iscore::summary(k, ks, lo, hi, mode, unit));
}

// Row r's open block, keys [end - end % B, end) of end = ends[r] = t + 1 clamped to [0, n]; 0 if none. A row a block.
extern "C" __global__ void __launch_bounds__(128)
    tf_index_open_blocks(const __nv_bfloat16* k, int64_t ks, __nv_bfloat16* out, int64_t os, const int* ends, int64_t n,
                         int B, int mode, int unit) {
  const int64_t e = ends[blockIdx.x], end = e < 0 ? 0 : (e > n ? n : e), lo = end - end % B;
  const float v = lo < end ? tf_iscore::summary(k, ks, lo, end, mode, unit) : 0.0f;
  out[(int64_t)blockIdx.x * os + threadIdx.x] = __float2bfloat16_rn(v);
}
