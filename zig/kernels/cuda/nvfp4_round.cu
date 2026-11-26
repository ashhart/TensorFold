// NVFP4 round trip of bf16 rows in place for every CUDA family (host rule: core/nvfp4_round.zig), a thread a group.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/nvfp4_round.cuh"

// 16 bf16 values in place as NVFP4 (a NaN anywhere: all NaN, as the reference's amax).
__device__ __forceinline__ void round16(__nv_bfloat16* g) {
  float v[16], amax = 0.0f;
  bool nan = false;
  for (int i = 0; i < 16; ++i) {
    v[i] = __bfloat162float(g[i]);
    nan = nan || v[i] != v[i];
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float s = tf_fp4::scale_of(nan ? __int_as_float(0x7fc00000) : amax);
  for (int i = 0; i < 16; ++i) g[i] = __float2bfloat16_rn(tf_fp4::round_value(v[i], s));
}

// k (y 0) or v (y 1) rows [n, width] in place; kc / vc (or null): row r also to cache row slots[r] * ctx + pos[r].
extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_round_kv(__nv_bfloat16* k, __nv_bfloat16* v, int64_t n, int width, __nv_bfloat16* kc, __nv_bfloat16* vc,
                      const int* slots, const int* pos, int64_t ctx) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, per = width / 16;
  if (g >= n * per) return;
  const int64_t r = g / per, at = r * width + (g % per) * 16;
  __nv_bfloat16* rows = blockIdx.y ? v : k;
  __nv_bfloat16* cache = blockIdx.y ? vc : kc;
  round16(rows + at);
  if (cache) {
    const int64_t c = ((int64_t)slots[r] * ctx + pos[r]) * width + (g % per) * 16;
    for (int i = 0; i < 16; ++i) cache[c + i] = rows[at + i];
  }
}
