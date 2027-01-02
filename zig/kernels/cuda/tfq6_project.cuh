// Dense TFQ v6 at 6 bits under A8 for 1 to 8 rows: a warp decodes 16 outputs' weights once and meets every row's codes.
#pragma once
#include "tfq6_common.cuh"
#include "tfq6_f16_heads.cuh"

// Half of a 128-column block for 16 outputs: four 16x16 tiles' words and the 64 input codes a lane's rows bring.
struct Tfq6ProjectHalf {
  uint32_t w0[4], w1[4], x[4];
  __device__ __forceinline__ void request(const uint32_t* w, const uint32_t* a, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      tfq6_load_steps<12>(w + i * 8 * 48, lane, w0[i], w1[i]);
      x[i] = __ldg(a + i * 4);
    }
  }
  __device__ __forceinline__ void consume(int lane, int32_t (&d)[4]) const {
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      uint32_t left[4];
      tfq6_decode_words_i8<12>(w0[i], w1[i], lane, left[0], left[1]);
      tfq6_decode_words_i8<12>(w0[i + 1], w1[i + 1], lane, left[2], left[3]);
      const uint32_t right[2] = {x[i], x[i + 1]};
      tfq6_mma_s8(d, left, right);
    }
  }
};

// Rows' dots in tf_tfq6_decode_a8_r12's order, one fmaf a block, into part [ROWS][n]; tf_tfq6_reduce_sv ends it.
template <int ROWS>
__device__ __forceinline__ void tfq6_project_a8(const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
                                                const uint32_t* __restrict__ xq, const float* __restrict__ xs,
                                                float* __restrict__ part, int n, int groups) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = 4 * blockIdx.x + (threadIdx.x >> 5), br = tile >> 3;
  const uint32_t* w = words + ((int64_t)br * groups * 64 + (tile & 7)) * 48;
  const uint32_t* a = xq + (g < ROWS ? g : 0) * groups * 32 + t;
  const __half* ws = reinterpret_cast<const __half*>(scales) + br * groups;
  const float unit = __uint_as_float(Tfq6RateTraits<12>::unit_u32);
  float sum[4] = {};
  Tfq6ProjectHalf lo, hi;
  lo.request(w, a, lane);
#pragma unroll 1
  for (int bc = 0; bc < groups; ++bc) {
    int32_t d[4] = {};
    hi.request(w + bc * 3072 + 1536, a + bc * 32 + 16, lane);
    lo.consume(lane, d);
    if (bc + 1 < groups) lo.request(w + (bc + 1) * 3072, a + (bc + 1) * 32, lane);
    hi.consume(lane, d);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row = 2 * t + j;
      if (row >= ROWS) continue;
      const float s = xs[row * groups + bc] * (__half2float(ws[bc]) * unit);
      sum[j] = fmaf((float)d[j], s, sum[j]);
      sum[j + 2] = fmaf((float)d[j + 2], s, sum[j + 2]);
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int row = 2 * t + j;
    if (row >= ROWS) continue;
    const int64_t p = (int64_t)row * n + tile * 16 + g;
    part[p] = sum[j];
    part[p + 8] = sum[2 + j];
  }
}

#define TFQ6_PROJECT(M) \
  extern "C" __global__ __launch_bounds__(128, 4) void tf_tfq6_project_a8_m##M( \
      const uint32_t* words, const uint16_t* scales, const uint32_t* xq, const float* xs, float* part, int n, int groups) { \
    tfq6_project_a8<M>(words, scales, xq, xs, part, n, groups); \
  }
TFQ6_PROJECT(1)
TFQ6_PROJECT(2)
TFQ6_PROJECT(3)
TFQ6_PROJECT(4)
TFQ6_PROJECT(5)
TFQ6_PROJECT(6)
TFQ6_PROJECT(7)
TFQ6_PROJECT(8)
#undef TFQ6_PROJECT
