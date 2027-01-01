// NVFP4 round trip of bf16 rows in place for every CUDA family (host rule: core/nvfp4_round.zig), a thread a group.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/l2_policy.cuh"
#include "common/nvfp4_round.cuh"

// k (y 0) or v (y 1) rows [n, width] in place; kc / vc (or null): row r also to cache row slots[r] * ctx + pos[r].
extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_round_kv(__nv_bfloat16* k, __nv_bfloat16* v, int64_t n, int width, __nv_bfloat16* kc, __nv_bfloat16* vc,
                      const int* slots, const int* pos, int64_t ctx) {
    tf_common::pdl_launch();
    tf_common::pdl_wait();
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, per = width / 16;
  if (g >= n * per) return;
  const int64_t r = g / per, at = r * width + (g % per) * 16;
  __nv_bfloat16* rows = blockIdx.y ? v : k;
  __nv_bfloat16* cache = blockIdx.y ? vc : kc;
  tf_fp4::round16(rows + at);
  if (cache) {
    const int64_t c = ((int64_t)slots[r] * ctx + pos[r]) * width + (g % per) * 16;
    for (int i = 0; i < 16; ++i) cache[c + i] = rows[at + i];
  }
}
