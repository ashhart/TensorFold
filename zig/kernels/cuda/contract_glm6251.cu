// Frozen pre-6251 attention bodies, compiled only for the device contract.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "glm_triton.cuh"
#include "glm_pdl.cuh"
#include "contract_glm6251_base.cuh"

extern "C" __global__ void __launch_bounds__(256)
    tf_ref_glm6251_chunks_16(const __nv_bfloat16* q, const __nv_bfloat16* c, const int* pos, const int* tok,
                              const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads,
                              int64_t w, float scale, int sparse, const int* pt, int64_t ps) {
  glm6251_base::chunks_wide<16>(q, c, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, ps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ref_glm6251_chunks_16_fp8(const __nv_bfloat16* q, const unsigned char* c, const float* scales,
                                  const int* pos, const int* tok, const int* cnt, float* po, float* pm,
                                  float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm6251_base::chunks_wide<16, true>(q, reinterpret_cast<const __nv_bfloat16*>(c), pos, tok, cnt, po, pm, pl,
                                        rows, heads, w, scale, sparse, nullptr, 0, scales);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ref_glm6251_chunks_32(const __nv_bfloat16* q, const __nv_bfloat16* c, const int* pos, const int* tok,
                              const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads,
                              int64_t w, float scale, int sparse, const int* pt, int64_t ps) {
  glm6251_base::chunks_wide<32>(q, c, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, ps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ref_glm6251_chunks_32_fp8(const __nv_bfloat16* q, const unsigned char* c, const float* scales,
                                  const int* pos, const int* tok, const int* cnt, float* po, float* pm,
                                  float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm6251_base::chunks_wide<32, true>(q, reinterpret_cast<const __nv_bfloat16*>(c), pos, tok, cnt, po, pm, pl,
                                        rows, heads, w, scale, sparse, nullptr, 0, scales);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ref_glm6251_chunks_r16(const __nv_bfloat16* q, const __nv_bfloat16* c, const int* pos, const int* tok,
                             const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads,
                             int64_t w, float scale, int sparse, const int* pt, int64_t ps) {
  glm6251_base::chunks_wide<16, false, 64>(q, c, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, ps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ref_glm6251_chunks_split_r16(const __nv_bfloat16* q, const __nv_bfloat16* c, const int* pos,
                                   float* po, float* pm, float* pl, int64_t rows, int64_t heads,
                                   float scale, int world, int rank) {
  glm6251_base::chunks_wide<16, false, 64, true>(q, c, pos, nullptr, nullptr, po, pm, pl, rows, heads, 0, scale,
                                                0, nullptr, 0, nullptr, world, rank);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ref_glm6251_merge(const float* po, const float* pm, const float* pl, __nv_bfloat16* out, const int* cnt, int64_t rows,
                 int64_t heads, int nch, int sparse) {
  glm_pdl::enter();
  constexpr int LW = glm6251_base::LW;
  const int64_t r = blockIdx.x, h = blockIdx.y;
  if (sparse && cnt[r] == 0) return;
  const int k0 = threadIdx.x * 4;
  float m = -INFINITY, l = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < nch; ++c) {
    const int64_t base = (c * rows + r) * heads + h;
    const float cm = pm[base], cl = pl[base];
    const bool active = cl > 0.0f;
    const float nm = active ? fmaxf(m, cm) : m;
    const float b = active ? glm_triton::exp_approx(cm - nm) : 0.0f;
    if (c == 0) {
      for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(b, po[base * LW + k0 + j], 0.0f);
      l = __fmaf_rn(b, cl, 0.0f);
    } else {
      const float a = active ? (m == -INFINITY ? 0.0f : glm_triton::exp_approx(m - nm)) : 1.0f;
      for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(o[j], a, __fmul_rn(b, po[base * LW + k0 + j]));
      l = __fmaf_rn(l, a, __fmul_rn(b, cl));
    }
    m = nm;
  }
  for (int j = 0; j < 4; ++j) out[(r * heads + h) * LW + k0 + j] = __float2bfloat16_rn(glm_triton::div_full(o[j], l));
}
