// Two-stage indexer pools (core/sparse_index.zig): block summaries of keys as written, a ring, pool scores.
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/index_rows.cuh"
#include "common/qmm_frag.cuh"

namespace tf_ipool {

// Whether the call holds the row of stream s at position p, found from row r at position t of the same chain.
__device__ __forceinline__ bool in_call(const int* pos, const int* slots, int rows, int64_t r, int64_t t, int s,
                                        int64_t p) {
  const int64_t at = r + (p - t);
  return at >= 0 && at < rows && slots[at] == s && pos[at] == p;
}

}  // namespace tf_ipool

// A row a block: last[r] = (t + 1) / B - 1; closing block b: fp32 sum / B, NVFP4 (L135-137; order ASSUMED: by position)
extern "C" __global__ void __launch_bounds__(128)
    tf_pool_summaries(const __nv_bfloat16* k, int64_t ks, const int* pos, const int* slots, int rows,
                      const __nv_bfloat16* ring, int R, __nv_bfloat16* sums, int64_t nb, int B, int* last) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  const int64_t r = blockIdx.x, t = pos[r];
  const int s = slots[r], d = threadIdx.x;
  if (d == 0) last[r] = (int)((t + 1) / B) - 1;
  if ((t + 1) % B != 0) return;
  float acc = 0.0f;
  for (int64_t p = t + 1 - B; p <= t; ++p) {
    const __nv_bfloat16* src = tf_ipool::in_call(pos, slots, rows, r, t, s, p)
                                   ? k + (r + p - t) * ks
                                   : ring + ((int64_t)s * R + p % R) * tf_irows::D;
    const float x = __bfloat162float(src[d]);
    acc = p == t + 1 - B ? x : __fadd_rn(acc, x);
  }
  acc = __fdiv_rn(acc, (float)B);
  // a group of 16 dims is 16 lanes: their amax (any NaN: the group's NaN, as round16)
  float amax = fabsf(acc);
  int nan = acc != acc;
  for (int o = 8; o > 0; o >>= 1) {  // xor 8..1 stays inside each aligned 16-lane group
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    nan |= __shfl_xor_sync(0xffffffffu, nan, o);
  }
  const float sc = tf_fp4::scale_of(nan ? __int_as_float(0x7fc00000) : amax);
  sums[((int64_t)s * nb + t / B) * tf_irows::D + d] = __float2bfloat16_rn(tf_fp4::round_value(acc, sc));
}

// A block a row, 128 threads: row r's key into ring row t % R unless the call holds position t + R (that row owns it).
extern "C" __global__ void __launch_bounds__(128)
    tf_pool_ring(const __nv_bfloat16* k, int64_t ks, const int* pos, const int* slots, int rows, __nv_bfloat16* ring,
                 int R) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  const int64_t r = blockIdx.x, t = pos[r];
  const int s = slots[r];
  if (tf_ipool::in_call(pos, slots, rows, r, t, s, t + R)) return;
  ring[((int64_t)s * R + t % R) * tf_irows::D + threadIdx.x] = k[r * ks + threadIdx.x];
}

// Pool token j of row r at B * blocks[r][j / B] + j % B: scored as sparse_rows in [sink, t + 1 - local), else -inf.
extern "C" __global__ void __launch_bounds__(64)
    tf_pool_scores(const __nv_bfloat16* q, int64_t qs, const __nv_bfloat16* k, int64_t ks, const int* pos,
                   const int* slots, const int* table, int64_t tstride, int pt, int64_t ctx, const int* blocks,
                   const int* picked, int kb, int B, int sink, int local, float* out, int* counts, int64_t P, int H,
                   float scale, int relu, int max, int round_q) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs_ = reinterpret_cast<__nv_bfloat16*>(smem);
  const int64_t r = blockIdx.y;
  for (int i = threadIdx.x; i < H * tf_irows::D / 8; i += tf_irows::KEYS)
    reinterpret_cast<uint4*>(qs_)[i] = reinterpret_cast<const uint4*>(q + r * qs)[i];
  __syncthreads();
  if (round_q) {
    for (int g = threadIdx.x; g < H * tf_irows::D / 16; g += tf_irows::KEYS) tf_fp4::round16(qs_ + g * 16);
    __syncthreads();
  }
  const int64_t t = pos[r], nb = picked[r] < 0 ? 0 : (picked[r] > kb ? kb : picked[r]), n0 = nb * B;
  const int64_t n = n0 > P ? P : n0;
  if (blockIdx.x == 0 && threadIdx.x == 0) counts[r] = (int)n;
  const int64_t j = (int64_t)blockIdx.x * tf_irows::KEYS + threadIdx.x;
  if (j >= P) return;
  const int64_t p = j < n ? (int64_t)blocks[r * kb + j / B] * B + j % B : -1;
  if (p < sink || p >= t + 1 - local) {  // past the pool, a sink, a local key (or a block past t: never picked)
    out[r * P + j] = -INFINITY;
    return;
  }
  const int64_t row = tf_irows::cache_row(table, tstride, pt, ctx, slots[r], p);
  const float acc = tf_irows::score_key(qs_, reinterpret_cast<const uint4*>(k + row * ks), H, relu, max);
  out[r * P + j] = __fmul_rn(acc, scale);
}

// A row a block: top-k pool indices (topk_rows' out, -1 past its picks) to positions - sink, as tf_index_lists takes.
extern "C" __global__ void __launch_bounds__(256)
    tf_pool_positions(int* top, const int* picked, int k, const int* blocks, int kb, int B, int sink) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  const int64_t r = blockIdx.x;
  const int n = picked[r] < 0 ? 0 : (picked[r] > k ? k : picked[r]);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int j = top[r * k + i];
    top[r * k + i] = blocks[r * kb + j / B] * B + j % B - sink;
  }
}
