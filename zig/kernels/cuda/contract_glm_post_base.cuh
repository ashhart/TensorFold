// Frozen GLM post arithmetic from 9f36d8d98b for the RoCE-tail replacement contract.
#pragma once
#include "glm_triton.cuh"
namespace e571_post_base {
using namespace glm_triton;
__device__ __forceinline__ int64_t col8() { return ((int64_t)blockIdx.y * blockDim.x + threadIdx.x) * 8; }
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

// The ranks' fp32 partials at i .. i + 7, rank 0 first and `rs` apart.
__device__ __forceinline__ void ranks8(const float* g, int64_t rs, int64_t i, int world, float a[8]) {
  ld8(g + i, a);
  for (int k = 1; k < world; ++k) {
    float b[8];
    ld8(g + k * rs + i, b);
    for (int j = 0; j < 8; ++j) a[j] = a[j] + b[j];
  }
}
// The shared hc_post tail: identical post/comb FMA order for gathered and direct-own branches.
__device__ __forceinline__ void hc_post_tail(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* post,
                                             const float* comb, int64_t d, int64_t c, const float branch[8]) {
  const int64_t r = blockIdx.x;
  float xv[4][8];
  for (int t = 0; t < 4; ++t) e571_post_base::ld8(x + r * 4 * d + t * d + c, xv[t]);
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
    e571_post_base::st8(xout + r * 4 * d + s * d + c, o);
  }
}

}
using namespace glm_triton;
// glue._residual_add: xout = bf16(x + bf16(the partials summed rank 0 first)), 8 columns a thread.
extern "C" __global__ void tf_ctl_glm_residual_base(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* g, int64_t rs,
                                               int64_t d, int world) {
  const int64_t c = e571_post_base::col8();
  if (c >= d) return;
  const int64_t i = blockIdx.x * d + c;
  float a[8], v[8];
  e571_post_base::ranks8(g, rs, i, world, a);
  e571_post_base::ld8(x + i, v);
  for (int j = 0; j < 8; ++j) v[j] = v[j] + rbf(a[j]);
  e571_post_base::st8(xout + i, v);
}

// glue._hc_post: stream s = bf16(post[s] branch + sum_t comb[t][s] x[t]) in LLVM's fma order; x may be xout.
extern "C" __global__ void tf_ctl_glm_hc_post_base(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* g,
                                          const float* post, const float* comb, int64_t rs, int64_t d, int world) {
  const int64_t c = e571_post_base::col8();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  float branch[8];
  e571_post_base::ranks8(g, rs, r * d + c, world, branch);
  e571_post_base::hc_post_tail(x, xout, post, comb, d, c, branch);
}


extern "C" __global__ void tf_ctl_glm_combine_base(
        const void* y, int y_f32, const float* wts, float* out, int64_t d, int slots) {
  const int64_t c = e571_post_base::col8();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  float a[8] = {};
  for (int k = 0; k < slots; ++k) {
    const int64_t i = (r * slots + k) * d + c;
    float v[8];
    if (y_f32)
      e571_post_base::ld8(static_cast<const float*>(y) + i, v);
    else
      e571_post_base::ld8(static_cast<const __nv_bfloat16*>(y) + i, v);
    const float w = wts[r * slots + k];
    for (int j = 0; j < 8; ++j) a[j] = __fmaf_rn(v[j], w, a[j]);
  }
  float* o = out + r * d + c;
  *reinterpret_cast<float4*>(o) = make_float4(a[0], a[1], a[2], a[3]);
  *reinterpret_cast<float4*>(o + 4) = make_float4(a[4], a[5], a[6], a[7]);
}
