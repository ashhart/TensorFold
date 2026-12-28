// GLM-5.4's rope on rows that sit at a time, a height and a width: pair i turns at pos + r + axes[r][axis i].
#pragma once

#include "glm_index_rope.cuh"
#include "glm_pdl.cuh"

// tf_mla_rope at each row's own axes, block (row, head) of 32, in place ok; `fused`: the indexer's fma pairs.
extern "C" __global__ void __launch_bounds__(32)
    tf_glm_rope_axes(const __nv_bfloat16* x, int64_t xs, int64_t xh, __nv_bfloat16* out, int64_t os, int64_t oh,
                     const int* pos, const float* inv, const int* axes, int fused) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, h = blockIdx.y;
  const int i = threadIdx.x;
  const __nv_bfloat16* src = x + r * xs + h * xh + 2 * i;
  float x0 = __bfloat162float(src[0]), x1 = __bfloat162float(src[1]);
  float s, c;
  glm_rope::turn((int64_t)pos[0] + r + axes[r * 3 + glm_rope::axis(i)], inv, i, &s, &c);
  if (fused) {
    glm_rope::apply(x0, x1, s, c);
  } else {
    const float y0 = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)), y1 = __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
    x0 = y0;
    x1 = y1;
  }
  __nv_bfloat16* dst = out + r * os + h * oh + 2 * i;
  dst[0] = __float2bfloat16_rn(x0);
  dst[1] = __float2bfloat16_rn(x1);
}
