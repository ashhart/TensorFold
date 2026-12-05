// GLM post mixing: the existing eight-column loads, BF16 stores and fixed FP32 FMA order.
#pragma once

#include "../glm_triton.cuh"

namespace glm_glue {
using namespace glm_triton;

// 8 contiguous values in one 16-byte load (bf16) or two (fp32), and 8 bf16 out in one 16-byte store.
__device__ __forceinline__ void ld8(const __nv_bfloat16* p, float v[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
  for (int j = 0; j < 8; ++j) v[j] = bf(h[j]);
}
__device__ __forceinline__ void ld8(const float* p, float v[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void st8(__nv_bfloat16* p, const float v[8]) {
  uint4 u;
  __nv_bfloat16* h = reinterpret_cast<__nv_bfloat16*>(&u);
  for (int j = 0; j < 8; ++j) h[j] = __float2bfloat16_rn(v[j]);
  *reinterpret_cast<uint4*>(p) = u;
}

// The shared hc_post tail: identical post/comb FMA order for gathered and direct-own branches.
__device__ __forceinline__ void hc_post_tail(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* post,
                                             const float* comb, int64_t d, int64_t r, int64_t c, const float branch[8]) {
  float xv[4][8];
  for (int t = 0; t < 4; ++t) glm_glue::ld8(x + r * 4 * d + t * d + c, xv[t]);
  for (int s = 0; s < 4; ++s) {
    const float* cm = comb + r * 16 + s;
    const float c0 = cm[0], c1 = cm[4], c2 = cm[8], c3 = cm[12], p = post[r * 4 + s];
    float o[8];
    for (int j = 0; j < 8; ++j) {
      float m = __fmul_rn(xv[1][j], c1);
      m = __fmaf_rn(xv[0][j], c0, m);
      m = __fmaf_rn(xv[2][j], c2, m);
      m = __fmaf_rn(xv[3][j], c3, m);
      o[j] = __fmaf_rn(rbf(branch[j]), p, m);
    }
    glm_glue::st8(xout + r * 4 * d + s * d + c, o);
  }
}

}  // namespace glm_glue
