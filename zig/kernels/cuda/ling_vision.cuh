// Ling-3.2/3.3 CUDA vision helpers: 3D M-RoPE (interleaved H/W + T) and prompt vision row splicing.
#pragma once
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// Ling 3D M-RoPE on 64 rotary dims (GPT-J pairs): pos3[p*3+axis] for p < frame_end, else p + mrope_delta.
extern "C" __global__ void __launch_bounds__(32)
    tf_ling_mrope(const __nv_bfloat16* __restrict__ x, int64_t xs, int64_t xh, __nv_bfloat16* __restrict__ out,
                  int64_t os, int64_t oh, const int* __restrict__ pos_dev, const int* __restrict__ pos3,
                  int frame_end, int mrope_delta, int hw_n, const float* __restrict__ inv_freq) {
  const int64_t r = blockIdx.x;
  const int64_t h = blockIdx.y;
  const int i = threadIdx.x;
  if (i >= 32) return;
  const int64_t seq_p = static_cast<int64_t>(pos_dev[0]) + r;
  const int axis = (hw_n > 0 && hw_n <= 32) ? (i < hw_n ? ((i & 1) == 0 ? 1 : 2) : 0) : 0;
  const int64_t rp = (pos3 != nullptr && seq_p >= 0 && seq_p < frame_end)
                         ? static_cast<int64_t>(pos3[seq_p * 3 + axis])
                         : (seq_p + static_cast<int64_t>(mrope_delta));
  const __nv_bfloat16* src = x + r * xs + h * xh + 2 * i;
  const float x0 = __bfloat162float(src[0]);
  const float x1 = __bfloat162float(src[1]);
  float s, c;
  sincosf(__fmul_rn(inv_freq[i], static_cast<float>(rp)), &s, &c);
  __nv_bfloat16* dst = out + r * os + h * oh + 2 * i;
  dst[0] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)));
  dst[1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
}

// Splice bf16 vision feature rows into embedded prompt rows x [rows][hidden] where map[r] >= 0.
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_splice_rows(const __nv_bfloat16* __restrict__ vis_rows, __nv_bfloat16* __restrict__ x,
                        const int* __restrict__ map, int rows, int hidden) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int src_r = map[r];
  if (src_r < 0) return;
  const __nv_bfloat16* src = vis_rows + static_cast<size_t>(src_r) * hidden;
  __nv_bfloat16* dst = x + static_cast<size_t>(r) * hidden;
  if ((hidden & 7) == 0) {
    const int n4 = hidden >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
  } else {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] = src[i];
  }
}
