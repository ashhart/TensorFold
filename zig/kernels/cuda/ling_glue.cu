// Ling-3.1-flash's bf16 glue at the HF model's rounding points: the residual add, the MoE sum, row copies.
#include <cuda_bf16.h>
#include <stdint.h>

#include "ling_pattn.cuh"
#include "ling_csa.cuh"
#include "ling_dspark.cuh"
#include "ling_vision.cuh"
#include "ling_fitq2.cuh"
#include "ling_llada3.cuh"

namespace ling_glue {
__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
}  // namespace ling_glue

// torch's bf16 x + y: the fp32 sum rounded once; out may alias x or y.
extern "C" __global__ void tf_ling_add(const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* out, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(__fadd_rn(ling_glue::bf(x[i]), ling_glue::bf(y[i])));
}

// moe_infer sum: bf16(sum float(y)*w over k < used) + shared, y [rows][slots][d] or by_pick [experts][rows][d].
extern "C" __global__ void tf_ling_combine(const __nv_bfloat16* y, const int* pick, const float* wts,
                                           const __nv_bfloat16* shared, __nv_bfloat16* out, int64_t rows, int64_t d,
                                           int slots, int used, int by_pick) {
  const int64_t r = blockIdx.x, c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (c >= d) return;
  float a = 0.0f;
  for (int k = 0; k < used; ++k) {
    const int64_t at = by_pick ? (static_cast<int64_t>(pick[r * slots + k]) * rows + r) * d + c : (r * slots + k) * d + c;
    a = __fadd_rn(a, __fmul_rn(ling_glue::bf(y[at]), wts[r * slots + k]));
  }
  float v = ling_glue::rbf(a);
  if (shared != nullptr) v = __fadd_rn(v, ling_glue::bf(shared[r * d + c]));
  out[r * d + c] = __float2bfloat16_rn(v);
}

// Bytes [rows][row_bytes] between pitched rows, as they are: 16 bytes a thread where every address is 16-aligned.
extern "C" __global__ void tf_ling_copy_rows(const unsigned char* __restrict__ src, long long src_pitch,
                                             unsigned char* __restrict__ dst, long long dst_pitch, int rows,
                                             int row_bytes) {
  const unsigned long long a = reinterpret_cast<unsigned long long>(src) | reinterpret_cast<unsigned long long>(dst);
  const bool wide = ((a | static_cast<unsigned long long>(src_pitch | dst_pitch | row_bytes)) & 15) == 0;
  const int step = gridDim.x * blockDim.x, at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int r = blockIdx.y; r < rows; r += gridDim.y) {
    const unsigned char* s = src + r * src_pitch;
    unsigned char* d = dst + r * dst_pitch;
    if (wide) {
      for (int c = at; c < row_bytes / 16; c += step) reinterpret_cast<uint4*>(d)[c] = reinterpret_cast<const uint4*>(s)[c];
    } else {
      for (int c = at; c < row_bytes; c += step) d[c] = s[c];
    }
  }
}
