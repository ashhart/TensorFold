// GLM's element-wise glue by hand: each output value alone, in the Triton kernel's order of fp32 ops.
#pragma once

#include "glm_pdl.cuh"

#include "glm_triton.cuh"
#include "common/glm_post.cuh"

namespace glm_glue {
using namespace glm_triton;

// Column c of a 2-D grid's row blockIdx.x, 256 threads a block along y.
__device__ __forceinline__ int64_t col() { return (int64_t)blockIdx.y * blockDim.x + threadIdx.x; }

// The first of a thread's 8 contiguous columns: Triton's BLOCK 1024 over 4 warps, 128 threads a block along y.
__device__ __forceinline__ int64_t col8() { return ((int64_t)blockIdx.y * blockDim.x + threadIdx.x) * 8; }

// The ranks' fp32 partials at i .. i + 7, rank 0 first and `rs` apart.
__device__ __forceinline__ void ranks8(const float* g, int64_t rs, int64_t i, int world, float a[8]) {
  ld8(g + i, a);
  for (int k = 1; k < world; ++k) {
    float b[8];
    ld8(g + k * rs + i, b);
    for (int j = 0; j < 8; ++j) a[j] = a[j] + b[j];
  }
}
// The same sum with `own` at k == me: every other rank keeps its gathered slot and FP32 addition order.
__device__ __forceinline__ void ranks8own(const float* g, const float* own, int64_t rs, int64_t i, int world, int me,
                                           float a[8]) {
  ld8(me == 0 ? own + i : g + i, a);
  for (int k = 1; k < world; ++k) {
    float b[8];
    ld8(k == me ? own + i : g + k * rs + i, b);
    for (int j = 0; j < 8; ++j) a[j] = a[j] + b[j];
  }
}

}  // namespace glm_glue

using namespace glm_triton;

// glue._residual_add: xout = bf16(x + bf16(the partials summed rank 0 first)), 8 columns a thread.
extern "C" __global__ void tf_glm_residual_add(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* g, int64_t rs,
                                               int64_t d, int world) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t i = blockIdx.x * d + c;
  float a[8], v[8];
  glm_glue::ranks8(g, rs, i, world, a);
  glm_glue::ld8(x + i, v);
  for (int j = 0; j < 8; ++j) v[j] = v[j] + rbf(a[j]);
  glm_glue::st8(xout + i, v);
}

// Split prefill's tf_glm_residual_add: rank me reads its FP32 partial in place (ranks8own), the sum's order kept.
extern "C" __global__ void tf_glm_residual_add_own(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* g, int64_t rs,
                                                   int64_t d, int world, const float* own, int me) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t i = blockIdx.x * d + c;
  float a[8], v[8];
  glm_glue::ranks8own(g, own, rs, i, world, me, a);
  glm_glue::ld8(x + i, v);
  for (int j = 0; j < 8; ++j) v[j] = v[j] + rbf(a[j]);
  glm_glue::st8(xout + i, v);
}

// glue._stream_mean: bf16 of the s streams' sum over s (div.full, as Triton divides), 8 columns a thread.
extern "C" __global__ void tf_glm_stream_mean(const __nv_bfloat16* x, __nv_bfloat16* out, int64_t d, int s) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const __nv_bfloat16* row = x + blockIdx.x * s * d + c;
  float a[8];
  glm_glue::ld8(row, a);
  for (int k = 1; k < s; ++k) {
    float b[8];
    glm_glue::ld8(row + k * d, b);
    for (int j = 0; j < 8; ++j) a[j] = a[j] + b[j];
  }
  for (int j = 0; j < 8; ++j) a[j] = div_full(a[j], (float)s);
  glm_glue::st8(out + blockIdx.x * d + c, a);
}

// glue._rank_sum: bf16 of the partials summed rank 0 first, `me` from `own`, others from `peers`, 8 columns a thread.
extern "C" __global__ void tf_glm_rank_sum(const float* own, const float* peers, __nv_bfloat16* out, int64_t rs,
                                           int64_t d, int world, int me) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t i = blockIdx.x * d + c;
  float a[8];
  glm_glue::ld8(me == 0 ? own + i : peers + i, a);
  for (int k = 1; k < world; ++k) {
    float b[8];
    glm_glue::ld8(k == me ? own + i : peers + (k > me ? k - 1 : k) * rs + i, b);
    for (int j = 0; j < 8; ++j) a[j] = a[j] + b[j];
  }
  glm_glue::st8(out + i, a);
}

// glue._hc_post: stream s = bf16(post[s] branch + sum_t comb[t][s] x[t]) in LLVM's fma order; x may be xout.
extern "C" __global__ void tf_glm_hc_post(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* g,
                                          const float* post, const float* comb, int64_t rs, int64_t d, int world) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  float branch[8];
  glm_glue::ranks8(g, rs, r * d + c, world, branch);
  glm_glue::hc_post_tail(x, xout, post, comb, d, blockIdx.x, c, branch);
}

// Split prefill: rank me reads its FP32 partial in place; all peers and the HC tail keep their original order.
extern "C" __global__ void tf_glm_hc_post_own(const __nv_bfloat16* x, __nv_bfloat16* xout, const float* g,
                                              const float* post, const float* comb, int64_t rs, int64_t d, int world,
                                              const float* own, int me) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  float branch[8];
  glm_glue::ranks8own(g, own, rs, r * d + c, world, me, branch);
  glm_glue::hc_post_tail(x, xout, post, comb, d, blockIdx.x, c, branch);
}

// glue._combine: fp32 sum over slots in order of y[r][k] wts[r][k] (fma from 0), y fp32 or bf16, 8 columns a thread.
extern "C" __global__ void tf_glm_combine(
        const void* y, int y_f32, const float* wts, float* out, int64_t d, int slots) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  float a[8] = {};
  for (int k = 0; k < slots; ++k) {
    const int64_t i = (r * slots + k) * d + c;
    float v[8];
    if (y_f32)
      glm_glue::ld8(static_cast<const float*>(y) + i, v);
    else
      glm_glue::ld8(static_cast<const __nv_bfloat16*>(y) + i, v);
    const float w = wts[r * slots + k];
    for (int j = 0; j < 8; ++j) a[j] = __fmaf_rn(v[j], w, a[j]);
  }
  float* o = out + r * d + c;
  *reinterpret_cast<float4*>(o) = make_float4(a[0], a[1], a[2], a[3]);
  *reinterpret_cast<float4*>(o + 4) = make_float4(a[4], a[5], a[6], a[7]);
}

// tf_glm_combine with the last slot apart (#3570): y [rows][slots - 1][d], tail [rows][d], fp32; its fmas in order.
extern "C" __global__ void tf_glm_combine_tail(
        const float* y, const float* tail, const float* wts, float* out, int64_t d, int slots) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col8();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  float a[8] = {};
  for (int k = 0; k < slots; ++k) {
    float v[8];
    if (k + 1 < slots)
      glm_glue::ld8(y + (r * (slots - 1) + k) * d + c, v);
    else
      glm_glue::ld8(tail + r * d + c, v);
    const float w = wts[r * slots + k];
    for (int j = 0; j < 8; ++j) a[j] = __fmaf_rn(v[j], w, a[j]);
  }
  float* o = out + r * d + c;
  *reinterpret_cast<float4*>(o) = make_float4(a[0], a[1], a[2], a[3]);
  *reinterpret_cast<float4*>(o + 4) = make_float4(a[4], a[5], a[6], a[7]);
}

// The shared down projection's logical slot is separate; routed stride and every FMA are unchanged.
extern "C" __global__ void tf_glm_combine_shared(
    const float* y, const float* shared, const float* wts, float* out, int64_t d, int slots) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, c = glm_glue::col8();
  if (c >= d) return;
  float a[8] = {};
  for (int k = 0; k < slots; ++k) {
    float v[8];
    glm_glue::ld8(k == slots - 1 ? shared + r * d + c : y + (r * slots + k) * d + c, v);
    const float w = wts[r * slots + k];
    for (int j = 0; j < 8; ++j) a[j] = __fmaf_rn(v[j], w, a[j]);
  }
  float* o = out + r * d + c;
  *reinterpret_cast<float4*>(o) = make_float4(a[0], a[1], a[2], a[3]);
  *reinterpret_cast<float4*>(o + 4) = make_float4(a[4], a[5], a[6], a[7]);
}

// glue._router_sum and qmm._reduce: ks slices of `total` fp32 added in order (fp32 or bf16 out), 8 values a thread.
extern "C" __global__ void tf_glm_slice_sum(const float* part, void* out, int64_t total, int ks, int f32) {
  glm_pdl::enter();
  const int64_t i0 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i0 >= total) return;
  const bool aligned = ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(part)) & 15) == 0;
  if (i0 + 8 <= total && (total & 3) == 0 && aligned) {
    float a[8];
    glm_glue::ld8(part + i0, a);
    for (int s = 1; s < ks; ++s) {
      float b[8];
      glm_glue::ld8(part + s * total + i0, b);
      for (int j = 0; j < 8; ++j) a[j] = a[j] + b[j];
    }
    if (f32) {
      float* o = static_cast<float*>(out) + i0;
      *reinterpret_cast<float4*>(o) = make_float4(a[0], a[1], a[2], a[3]);
      *reinterpret_cast<float4*>(o + 4) = make_float4(a[4], a[5], a[6], a[7]);
    } else {
      glm_glue::st8(static_cast<__nv_bfloat16*>(out) + i0, a);
    }
    return;
  }
  for (int64_t i = i0; i < i0 + 8 && i < total; ++i) {
    float a = part[i];
    for (int s = 1; s < ks; ++s) a = a + part[s * total + i];
    if (f32)
      static_cast<float*>(out)[i] = a;
    else
      static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(a);
  }
}

// glue._embed_b16: token ids[r]'s bf16 row into `copies` streams of d.
extern "C" __global__ void tf_glm_embed_b16(const int* ids, const __nv_bfloat16* w, __nv_bfloat16* out, int64_t d,
                                            int copies) {
  glm_pdl::enter();
  const int64_t c = glm_glue::col();
  if (c >= d) return;
  const int64_t r = blockIdx.x;
  const __nv_bfloat16 v = w[(int64_t)ids[r] * d + c];
  for (int k = 0; k < copies; ++k) out[(r * copies + k) * d + c] = v;
}

// forward._conv_shift: layer blockIdx.x's 3-row window takes rows keep .. keep + 2 of [window; projection rows].
extern "C" __global__ void tf_glm_conv_shift(__nv_bfloat16* conv, const __nv_bfloat16* proj, int64_t keep,
                                             int64_t conv_layer, int64_t proj_layer, int64_t proj_row, int64_t c) {
  glm_pdl::enter();
  const int64_t k = glm_glue::col();
  if (k >= c) return;
  const int64_t l = blockIdx.x;
  __nv_bfloat16 v[3];
  for (int j = 0; j < 3; ++j) {
    const int64_t src = keep + j;
    v[j] = src < 3 ? conv[l * conv_layer + src * c + k] : proj[l * proj_layer + (src - 3) * proj_row + k];
  }
  for (int j = 0; j < 3; ++j) conv[l * conv_layer + j * c + k] = v[j];
}

// Integer order of a bf16 logit: a NaN is 0 (never wins), -inf 0x0080, both zeros 0x8000.
__device__ __forceinline__ unsigned glm_top1_key(unsigned short w) {
  if ((w & 0x7fffu) > 0x7f80u) return 0u;
  return (w & 0x8000u) ? (0x10000u - unsigned(w)) : (unsigned(w) ^ 0x8000u);
}

// decode.sample_rows' greedy pick: first max of n bf16 logits, NaN never wins; out fp32 bits, lo+id.
template <bool sums>
__device__ __forceinline__ void glm_top1(const unsigned short* logits, int64_t n, unsigned lo, unsigned* out) {
  __shared__ unsigned sv[1024];
  __shared__ unsigned si[1024];
  const int t = threadIdx.x;
  unsigned top = 0x0080u;
  unsigned best = 0xffffffffu;
  for (int64_t i = t; i < n; i += 1024) {
    const unsigned v = glm_top1_key(logits[i]);
    if (v > top) top = v, best = static_cast<unsigned>(i);
  }
  sv[t] = top, si[t] = best;
  __syncthreads();
  for (int h = 512; h > 0; h >>= 1) {
    if (t < h) {
      const unsigned a = sv[t], b = sv[t + h];
      const unsigned ia = si[t], ib = si[t + h];
      if (b > a || (b == a && ib < ia)) sv[t] = b, si[t] = ib;
    }
    __syncthreads();
  }
  const float m = si[0] == 0xffffffffu ? -__int_as_float(0x7f800000)
                                        : __int_as_float(static_cast<int>(static_cast<unsigned>(logits[si[0]]) << 16));
  if (t == 0) {
    out[0] = __float_as_uint(m);
    out[1] = lo + (si[0] == 0xffffffffu ? 0u : si[0]);
  }
  if constexpr (sums) {
    // out[2]: the slice's sum of exp(logit - its max), fp32 bits, from which rank 0 reads the pick's chance
    float s = 0.0f;
    for (int64_t i = t; i < n; i += 1024)
      s += __expf(__int_as_float(static_cast<int>(static_cast<unsigned>(logits[i]) << 16)) - m);
    __syncthreads();
    sv[t] = __float_as_uint(s);
    __syncthreads();
    for (int h = 512; h > 0; h >>= 1) {
      if (t < h) sv[t] = __float_as_uint(__uint_as_float(sv[t]) + __uint_as_float(sv[t + h]));
      __syncthreads();
    }
    if (t == 0) out[2] = sv[0];
  }
}
extern "C" __global__ void __launch_bounds__(1024) tf_glm_top1(const unsigned short* logits, int64_t n, unsigned lo,
                                                                unsigned* out) {
  glm_pdl::enter();
  glm_top1<false>(logits, n, lo, out);
}
// The pick with its slice's softmax sum in out[2]: an MTP draft's chance (--mtp-confidence) across the ranks.
extern "C" __global__ void __launch_bounds__(1024) tf_glm_top1_sums(const unsigned short* logits, int64_t n,
                                                                     unsigned lo, unsigned* out) {
  glm_pdl::enter();
  glm_top1<true>(logits, n, lo, out);
}

#include "glm_mtp_pick_kernel.cuh"

// The leader's step for the other ranks, written to the link's buffer from launch arguments (cuda_follow's Link.send).
struct tf_glm_words {
  unsigned w[96];
};
extern "C" __global__ void tf_glm_put_words(unsigned* dst, unsigned n, tf_glm_words v) {
  glm_pdl::enter();
  for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = v.w[i];
}
