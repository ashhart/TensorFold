// Gemma 4 26B-A4B MoE CUDA kernels: router prep/top-8, 0-ULP row-invariant GeGLU experts, combine tail, fused head.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "act_round.cuh"
#include "experts.cuh"
#include "norms_tail.cuh"
#include "gemma4_moe_head.cuh"

namespace tf_gemma4_moe {

constexpr int NT = 256;
constexpr int MAX_TOPK = 8;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Exact IEEE group sum over 64 bf16 inputs across 4 lanes (16 inputs per lane), matching prefill's row_gsum64.
__device__ __forceinline__ float group_sum64(const uint4 (&v)[2]) {
  float s = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t u = comp(v[c], i);
      s = __fadd_rn(__fadd_rn(s, lo_f(u)), hi_f(u));
    }
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
  return __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
}

// Prefill counterpart of group_sum64: identical 4-lane tree order (s0 + s1) + (s2 + s3) for 0-ULP row invariance.
__device__ __forceinline__ float row_gsum64(const uint4 (&v)[8]) {
  float s[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float a = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t u = comp(v[2 * q + c], i);
        a = __fadd_rn(__fadd_rn(a, lo_f(u)), hi_f(u));
      }
    s[q] = a;
  }
  return __fadd_rn(__fadd_rn(s[0], s[1]), __fadd_rn(s[2], s[3]));
}

template <int M>
struct Stage64 {
  uint4 w[M][2], sb[M][2], xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void load_stage64(Stage64<M>& st, const uint4* blk, int g, int lane, int t,
                                             const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  constexpr int BLOCK = Geo<64>::BLOCK;
  const uint4* b = blk + static_cast<size_t>(g) * (M * BLOCK);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    st.w[m][0] = tf_common::ld_nc(b + m * BLOCK + lane);
    st.w[m][1] = tf_common::ld_nc(b + m * BLOCK + 32 + lane);
    st.sb[m][0] = tf_common::ld_nc(b + m * BLOCK + 64 + t * 2);
    st.sb[m][1] = tf_common::ld_nc(b + m * BLOCK + 64 + t * 2 + 1);
  }
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const int k0 = g * 64;
  st.xa[0] = v0 ? __ldg(reinterpret_cast<const uint4*>(x0 + k0)) : zero;
  st.xa[1] = v0 ? __ldg(reinterpret_cast<const uint4*>(x0 + k0 + 8)) : zero;
  st.xb[0] = v1 ? __ldg(reinterpret_cast<const uint4*>(x1 + k0)) : zero;
  st.xb[1] = v1 ? __ldg(reinterpret_cast<const uint4*>(x1 + k0 + 8)) : zero;
}

template <int M>
__device__ __forceinline__ void compute_stage64(float (&acc)[M][NTW][4], const Stage64<M>& st, bool hi) {
  const float xsa = group_sum64(st.xa), xsb = group_sum64(st.xb);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float p[NTW][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = comp(st.xa[ks >> 1], 2 * (ks & 1)), a2 = comp(st.xa[ks >> 1], 2 * (ks & 1) + 1);
      const uint32_t a1 = comp(st.xb[ks >> 1], 2 * (ks & 1)), a3 = comp(st.xb[ks >> 1], 2 * (ks & 1) + 1);
      const int sh = (ks & 1) ? 8 : 0;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const int wi = j * 2 + (ks >> 1);
        const uint32_t word = comp(st.w[m][wi >> 2], wi & 3);
        const uint32_t b0 = nib2(word, sh), b1 = nib2(word, sh + 4);
        if (ks == 0) qmm_frag::mma0(p[j], a0, a1, a2, a3, b0, b1);
        else qmm_frag::mma(p[j], a0, a1, a2, a3, b0, b1);
      }
    }
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
      const uint32_t sp = comp(st.sb[m][0], j), bp = comp(st.sb[m][1], j);
      const float s0 = lo_f(sp), s1 = hi_f(sp), b0 = lo_f(bp), b1 = hi_f(bp);
      float(&a)[4] = acc[m][j];
      a[0] = __fmaf_rn(xsa, b0, __fmaf_rn(p[j][0], s0, a[0]));
      a[1] = __fmaf_rn(xsa, b1, __fmaf_rn(p[j][1], s1, a[1]));
      if (hi) {
        a[2] = __fmaf_rn(xsb, b0, __fmaf_rn(p[j][2], s0, a[2]));
        a[3] = __fmaf_rn(xsb, b1, __fmaf_rn(p[j][3], s1, a[3]));
      }
    }
  }
}

template <bool GEGLU, int M>
__device__ __forceinline__ void store_expert(const float (&acc)[M][NTW][4], __nv_bfloat16* out, int N, int col0, int pr0,
                                             int pr1, bool v0, bool v1) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!(h ? v1 : v0)) continue;
    const size_t row = static_cast<size_t>(h ? pr1 : pr0) * N;
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
      float o0 = acc[0][j][2 * h], o1 = acc[0][j][2 * h + 1];
      if constexpr (GEGLU) {
        o0 = tf_act_round::geglu(bf(o0), bf(acc[1][j][2 * h]), tf_act_round::GEGLU_ALL);
        o1 = tf_act_round::geglu(bf(o1), bf(acc[1][j][2 * h + 1]), tf_act_round::GEGLU_ALL);
      }
      *reinterpret_cast<__nv_bfloat162*>(out + row + col0 + 8 * j) = __floats2bfloat162_rn(o0, o1);
    }
  }
}

template <int M, bool GEGLU, int WARPS>
__device__ __forceinline__ void decode_experts_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                    const uint4* __restrict__ W, int KG, int NB,
                                                    const int* __restrict__ items, const int* __restrict__ counts,
                                                    const int* __restrict__ members, __nv_bfloat16* __restrict__ out,
                                                    int N) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    const bool v0 = gq < cnt, v1 = gq + 8 < cnt;
    const int pr0 = v0 ? __ldg(members + first + gq) : 0, pr1 = v1 ? __ldg(members + first + gq + 8) : 0;
    const int r0 = slots ? pr0 / slots : pr0, r1 = slots ? pr1 / slots : pr1;
    const __nv_bfloat16* x0 = X + static_cast<size_t>(r0) * x_stride + t * 16;
    const __nv_bfloat16* x1 = X + static_cast<size_t>(r1) * x_stride + t * 16;
    const uint4* blk = W + (static_cast<size_t>(e) * NB + cb) * static_cast<size_t>(KG) * (M * Geo<64>::BLOCK);
    float acc[M][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.0f;
    Stage64<M> s0, s1;
    if (KG > 0) load_stage64<M>(s0, blk, 0, lane, t, x0, x1, v0, v1);
    if (KG > 1) load_stage64<M>(s1, blk, 1, lane, t, x0, x1, v0, v1);
    for (int g = 0; g < KG; g += 2) {
      compute_stage64<M>(acc, s0, v1);
      if (g + 2 < KG) load_stage64<M>(s0, blk, g + 2, lane, t, x0, x1, v0, v1);
      if (g + 1 < KG) {
        compute_stage64<M>(acc, s1, v1);
        if (g + 3 < KG) load_stage64<M>(s1, blk, g + 3, lane, t, x0, x1, v0, v1);
      }
    }
    store_expert<GEGLU, M>(acc, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1);
  }
}

template <int M, int RT, int WM, int WN, int ST>
struct Pre64 {
  static constexpr int THREADS = WM * WN * 32, BM = 16 * RT * WM, XC = 8, WB = M * Geo<64>::BLOCK;
  static constexpr int XU = BM * XC, WU = WN * WB, XSU = BM / 4, SU = XU + WU + XSU;
  static constexpr int XPT = (XU + THREADS - 1) / THREADS, STAGES = ST;
  static __device__ __forceinline__ int xslot(int r, int c) { return r * XC + (c ^ (r & 7)); }
};

template <int M, bool GEGLU, int RT, int WM, int WN, int ST>
__device__ __forceinline__ void prefill_experts_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                     const uint4* __restrict__ W, int KG, int NB,
                                                     const int* __restrict__ items, const int* __restrict__ counts,
                                                     const int* __restrict__ members, __nv_bfloat16* __restrict__ out,
                                                     int N) {
  using P = Pre64<M, RT, WM, WN, ST>;
  constexpr int BLOCK = Geo<64>::BLOCK;
  extern __shared__ uint4 sm[];
  const int nbt = (NB + WN - 1) / WN, it = blockIdx.x / nbt, cbt = blockIdx.x - it * nbt;
  if (it >= __ldg(counts)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp - wm * WN;
  const int t = lane & 3, gq = lane >> 2, cb = cbt * WN + wn, cbs = min(WN, NB - cbt * WN);
  const __nv_bfloat16* xsrc[P::XPT];
  int xdst[P::XPT];
#pragma unroll
  for (int i = 0; i < P::XPT; ++i) {
    const int q = tid + i * P::THREADS, r = q / P::XC, c = q - r * P::XC;
    xdst[i] = P::xslot(r, c);
    xsrc[i] = nullptr;
    if (q < P::XU && r < cnt) {
      const int p = __ldg(members + first + r);
      xsrc[i] = X + static_cast<size_t>(slots ? p / slots : p) * x_stride + 8 * c;
    }
  }
  const uint4* wsrc = W + (static_cast<size_t>(e) * NB + cbt * WN) * static_cast<size_t>(KG) * P::WB;
  auto stage = [&](int s, int g) {
    uint4* xs = sm + s * P::SU;
#pragma unroll
    for (int i = 0; i < P::XPT; ++i)
      if (tid + i * P::THREADS < P::XU)
        qmm_frag::cp16z(xs + xdst[i], xsrc[i] ? xsrc[i] + static_cast<size_t>(g) * 64 : X, xsrc[i] != nullptr);
    uint4* ws = xs + P::XU;
    for (int q = tid; q < cbs * P::WB; q += P::THREADS) {
      const int j = q / P::WB, o = q - j * P::WB;
      cp16(ws + q, wsrc + (static_cast<size_t>(j) * KG + g) * P::WB + o);
    }
  };
  const int base = 16 * RT * wm, nt = max(0, min(RT, (cnt - base + 15) >> 4));
  const bool active = nt > 0 && cb < NB;
  float acc[RT][M][NTW][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[r][m][j][0] = acc[r][m][j][1] = acc[r][m][j][2] = acc[r][m][j][3] = 0.0f;
#pragma unroll
  for (int s = 0; s < P::STAGES - 1; ++s) {
    if (s < KG) stage(s, s);
    cp_commit();
  }
  for (int g = 0; g < KG; ++g) {
    cp_wait<P::STAGES - 2>();
    __syncthreads();
    if (g + P::STAGES - 1 < KG) stage((g + P::STAGES - 1) % P::STAGES, g + P::STAGES - 1);
    cp_commit();
    uint4* xsg = sm + (g % P::STAGES) * P::SU;
    float* sums = reinterpret_cast<float*>(xsg + P::XU + P::WU);
    if (tid < P::BM) {
      if (tid < cnt) {
        uint4 v[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = xsg[P::xslot(tid, c)];
        sums[tid] = row_gsum64(v);
      } else sums[tid] = 0.0f;
    }
    __syncthreads();
    if (!active) continue;
    const uint4* wblk = xsg + P::XU + wn * P::WB;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 wv0 = wblk[m * BLOCK + lane], wv1 = wblk[m * BLOCK + 32 + lane];
      const uint4 sp4 = wblk[m * BLOCK + 64 + t * 2], bp4 = wblk[m * BLOCK + 64 + t * 2 + 1];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if (r >= nt) break;
        const int r0 = base + 16 * r + gq, r1 = r0 + 8;
        const uint4 xa0 = xsg[P::xslot(r0, 2 * t)], xa1 = xsg[P::xslot(r0, 2 * t + 1)];
        const uint4 xb0 = xsg[P::xslot(r1, 2 * t)], xb1 = xsg[P::xslot(r1, 2 * t + 1)];
        const float xsa = sums[r0], xsb = r1 < cnt ? sums[r1] : 0.0f;
        float p[NTW][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint4& xav = (ks >> 1) ? xa1 : xa0;
          const uint4& xbv = (ks >> 1) ? xb1 : xb0;
          const uint32_t a0 = comp(xav, 2 * (ks & 1)), a2 = comp(xav, 2 * (ks & 1) + 1);
          const uint32_t a1 = comp(xbv, 2 * (ks & 1)), a3 = comp(xbv, 2 * (ks & 1) + 1);
          const int sh = (ks & 1) ? 8 : 0;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const int wi = j * 2 + (ks >> 1);
            const uint32_t word = comp((wi >> 2) ? wv1 : wv0, wi & 3);
            const uint32_t b0 = nib2(word, sh), b1 = nib2(word, sh + 4);
            if (ks == 0) qmm_frag::mma0(p[j], a0, a1, a2, a3, b0, b1);
            else qmm_frag::mma(p[j], a0, a1, a2, a3, b0, b1);
          }
        }
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const uint32_t sp = comp(sp4, j), bp = comp(bp4, j);
          const float s0 = lo_f(sp), s1 = hi_f(sp), b0 = lo_f(bp), b1 = hi_f(bp);
          float(&a)[4] = acc[r][m][j];
          a[0] = __fmaf_rn(xsa, b0, __fmaf_rn(p[j][0], s0, a[0]));
          a[1] = __fmaf_rn(xsa, b1, __fmaf_rn(p[j][1], s1, a[1]));
          if (r1 < cnt) {
            a[2] = __fmaf_rn(xsb, b0, __fmaf_rn(p[j][2], s0, a[2]));
            a[3] = __fmaf_rn(xsb, b1, __fmaf_rn(p[j][3], s1, a[3]));
          }
        }
      }
    }
  }
  if (!active) return;
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if (r >= nt) break;
    const int m0 = base + 16 * r + gq, m1 = m0 + 8;
    const bool v0 = m0 < cnt, v1 = m1 < cnt;
    const int p0 = v0 ? __ldg(members + first + m0) : 0, p1 = v1 ? __ldg(members + first + m1) : 0;
    store_expert<GEGLU, M>(acc[r], out, N, cb * COLS + 2 * t, p0, p1, v0, v1);
  }
}

template <int MOST>
__device__ __forceinline__ void combine_tail_body(
    const __nv_bfloat16* __restrict__ y_dense, const __nv_bfloat16* __restrict__ y_moe,
    const float* __restrict__ s_wt, const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w_post1, const __nv_bfloat16* __restrict__ w_post2,
    const __nv_bfloat16* __restrict__ w_post, const __nv_bfloat16* __restrict__ scalar,
    const __nv_bfloat16* __restrict__ w_next, __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_next, float* __restrict__ xs_next, int width, int top_k, float eps) {
  const int64_t row = blockIdx.x, at = row * width;
  const int chunks = width / 8;
  float part = 0.0f;
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
    if (c < chunks) {
      float dv[8];
      tf_common::unpack8(reinterpret_cast<const uint4*>(y_dense + at)[c], dv);
#pragma unroll
      for (int i = 0; i < 8; ++i) part = __fmaf_rn(dv[i], dv[i], part);
    }
  }
  const float inv1 = tf_rms_tail::inv_rms<false>(part, width, eps);
  float v[MOST][8];
  part = 0.0f;
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[j][i] = 0.0f;
    if (c < chunks) {
      for (int s = 0; s < top_k; ++s) {
        const float wt = s_wt[s];
        float ev[8];
        tf_common::unpack8(reinterpret_cast<const uint4*>(y_moe + (row * top_k + s) * width)[c], ev);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[j][i] = __fmaf_rn(wt, ev[i], v[j][i]);
      }
      tf_common::unpack8(tf_common::pack8(v[j]), v[j]);
#pragma unroll
      for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    }
  }
  const float inv2 = tf_rms_tail::inv_rms<false>(part, width, eps);
  part = 0.0f;
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
    if (c < chunks) {
      float w1[8], w2[8], dv[8];
      tf_common::unpack8(reinterpret_cast<const uint4*>(w_post1)[c], w1);
      tf_common::unpack8(reinterpret_cast<const uint4*>(w_post2)[c], w2);
      tf_common::unpack8(reinterpret_cast<const uint4*>(y_dense + at)[c], dv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float h1 = bf(__fmul_rn(w1[i], bf(__fmul_rn(dv[i], inv1))));
        const float h2 = bf(__fmul_rn(w2[i], bf(__fmul_rn(v[j][i], inv2))));
        v[j][i] = bf(__fadd_rn(h1, h2));
        part = __fmaf_rn(v[j][i], v[j][i], part);
      }
    }
  }
  const float inv_post = tf_rms_tail::inv_rms<false>(part, width, eps);
  const float sc = __bfloat162float(*scalar);
  part = 0.0f;
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
    if (c < chunks) {
      float wp[8], rv[8];
      tf_common::unpack8(reinterpret_cast<const uint4*>(w_post)[c], wp);
      tf_common::unpack8(reinterpret_cast<const uint4*>(res + at)[c], rv);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        v[j][i] = __fmul_rn(bf(__fadd_rn(rv[i], bf(__fmul_rn(wp[i], bf(__fmul_rn(v[j][i], inv_post)))))), sc);
      const uint4 hp = tf_common::pack8(v[j]);
      reinterpret_cast<uint4*>(h_out + at)[c] = hp;
      tf_common::unpack8(hp, v[j]);
#pragma unroll
      for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    }
  }
  const float inv_next = tf_rms_tail::inv_rms<true>(part, width, eps);
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
    const bool live = c < chunks;
    float wn[8], o[8];
    if (live) tf_common::unpack8(reinterpret_cast<const uint4*>(w_next)[c], wn);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = live ? __fmul_rn(wn[i], bf(__fmul_rn(v[j][i], inv_next))) : 0.0f;
    const uint4 yp = tf_common::pack8(o);
    if (live) reinterpret_cast<uint4*>(y_next + at)[c] = yp;
    if (xs_next != nullptr && j * NT < chunks) {
      const float s = tf_common::group_sum8(yp, live);
      if (live && (c & 7) == 0) xs_next[row * (width / 64) + c / 8] = s;
    }
  }
}

__device__ __forceinline__ bool beats(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

}  // namespace tf_gemma4_moe

// Fused unweighted RMSNorm + root_size * router.scale (+ 64-group sums) and pre_feedforward_layernorm_2.
extern "C" __global__ void __launch_bounds__(256)
tf_gemma4_moe_prep(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ w_rscale,
                   const __nv_bfloat16* __restrict__ w_pre2, __nv_bfloat16* __restrict__ router_in,
                   float* __restrict__ router_xs, __nv_bfloat16* __restrict__ moe_in, int width, float root_size,
                   float eps) {
  constexpr int NT = 256, MOST = 4;
  const int64_t row = blockIdx.x, at = row * width;
  const int chunks = width / 8;
  float v[MOST][8];
  float part = 0.0f;
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
    if (c < chunks) {
      tf_common::unpack8(reinterpret_cast<const uint4*>(h + at)[c], v[j]);
#pragma unroll
      for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[j][i] = 0.0f;
    }
  }
  const float inv = tf_rms_tail::inv_rms<true>(part, width, eps);
#pragma unroll
  for (int j = 0; j < MOST; ++j) {
    const int c = threadIdx.x + j * NT;
    const bool live = c < chunks;
    float rs[8], p2[8], rout[8], mout[8];
    if (live) {
      tf_common::unpack8(reinterpret_cast<const uint4*>(w_rscale)[c], rs);
      tf_common::unpack8(reinterpret_cast<const uint4*>(w_pre2)[c], p2);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float normed = live ? tf_gemma4_moe::bf(__fmul_rn(v[j][i], inv)) : 0.0f;
      mout[i] = live ? __fmul_rn(p2[i], normed) : 0.0f;
      rout[i] = live ? __fmul_rn(tf_gemma4_moe::bf(__fmul_rn(normed, root_size)), rs[i]) : 0.0f;
    }
    const uint4 rp = tf_common::pack8(rout);
    if (live) {
      reinterpret_cast<uint4*>(moe_in + at)[c] = tf_common::pack8(mout);
      reinterpret_cast<uint4*>(router_in + at)[c] = rp;
    }
    if (router_xs != nullptr && j * NT < chunks) {
      const float s = tf_common::group_sum8(rp, live);
      if (live && (c & 7) == 0) router_xs[row * (width / 64) + c / 8] = s;
    }
  }
}

// Exact BF16 router projection fallback: scores[r, e] = bf16(dot(x[r], w[e])), 1 warp per (row, expert).
extern "C" __global__ void __launch_bounds__(128)
tf_gemma4_router_bf16(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                      __nv_bfloat16* __restrict__ scores, int rows, int width, int E) {
  const int e = blockIdx.x * 4 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
  if (r >= rows || e >= E) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * width;
  const __nv_bfloat16* we = w + static_cast<size_t>(e) * width;
  float acc = 0.0f;
  for (int k = lane; k < width; k += 32) acc = __fmaf_rn(__bfloat162float(xr[k]), __bfloat162float(we[k]), acc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
  if (lane == 0) scores[static_cast<size_t>(r) * E + e] = __float2bfloat16_rn(acc);
}

// Exact Gemma 4 router: fp32 softmax over E<=128, top-K<=8 (ties to lower id), renorm, * per_expert_scale (+ M=1 plan).
extern "C" __global__ void __launch_bounds__(128)
tf_gemma4_router_topk(const __nv_bfloat16* __restrict__ scores, const __nv_bfloat16* __restrict__ per_expert_scale,
                      int* __restrict__ picks, float* __restrict__ wts, int* __restrict__ plan_members,
                      int* __restrict__ plan_items, int* __restrict__ plan_counts, int rows, int E, int K) {
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const __nv_bfloat16* row_s = scores + static_cast<size_t>(r) * E;
  float v[4], ex[4], p[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = (lane + 32 * c) < E ? __bfloat162float(row_s[lane + 32 * c]) : -INFINITY;
  float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  float sum_l = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    ex[c] = (lane + 32 * c) < E ? expf(__fsub_rn(v[c], mx)) : 0.0f;
    sum_l = __fadd_rn(sum_l, ex[c]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_l = __fadd_rn(sum_l, __shfl_xor_sync(0xffffffffu, sum_l, off));
#pragma unroll
  for (int c = 0; c < 4; ++c) p[c] = (lane + 32 * c) < E ? __fdiv_rn(ex[c], sum_l) : -INFINITY;
  float sel_p = 0.0f;
  int sel_id = 0;
  for (int j = 0; j < K; ++j) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int e = lane + 32 * c;
      if (e < E && tf_gemma4_moe::beats(p[c], e, bv, bi)) bv = p[c], bi = e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (tf_gemma4_moe::beats(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (lane == j) sel_p = bv, sel_id = bi;
#pragma unroll
    for (int c = 0; c < 4; ++c)
      if (lane + 32 * c == bi) p[c] = -INFINITY;
  }
  float top_sum = 0.0f;
  for (int j = 0; j < K; ++j) top_sum = __fadd_rn(top_sum, __shfl_sync(0xffffffffu, sel_p, j));
  if (lane < K) {
    if (sel_id < 0 || sel_id >= E) sel_id = lane;
    picks[static_cast<size_t>(r) * K + lane] = sel_id;
    wts[static_cast<size_t>(r) * K + lane] =
        __fmul_rn(__fdiv_rn(sel_p, top_sum), __bfloat162float(per_expert_scale[sel_id]));
    if (plan_members != nullptr && rows == 1) {
      plan_members[lane] = lane;
      plan_items[3 * lane + 0] = sel_id;
      plan_items[3 * lane + 1] = lane;
      plan_items[3 * lane + 2] = 1;
      if (lane == 0) plan_counts[0] = plan_counts[1] = K;
    }
  }
}

#define TF_G4_DECODE(NAME, M, GEGLU, W) \
  extern "C" __global__ void __launch_bounds__((W) * 32) NAME( \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ wt, int KG, int NB, \
      const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, \
      __nv_bfloat16* __restrict__ out, int N) { \
    tf_gemma4_moe::decode_experts_body<M, GEGLU, W>(X, x_stride, slots, wt, KG, NB, items, counts, members, out, N); \
  }
TF_G4_DECODE(tf_gemma4_moe_up_w1, 2, true, 1)
TF_G4_DECODE(tf_gemma4_moe_up_w4, 2, true, 4)
TF_G4_DECODE(tf_gemma4_moe_down_w1, 1, false, 1)
TF_G4_DECODE(tf_gemma4_moe_down_w4, 1, false, 4)
#undef TF_G4_DECODE

#define TF_G4_PREFILL(NAME, M, GEGLU, RT, WM, WN) \
  extern "C" __global__ void __launch_bounds__(256) NAME( \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ wt, int KG, int NB, \
      const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, \
      __nv_bfloat16* __restrict__ out, int N) { \
    tf_gemma4_moe::prefill_experts_body<M, GEGLU, RT, WM, WN, 3>(X, x_stride, slots, wt, KG, NB, items, counts, \
                                                                 members, out, N); \
  }
TF_G4_PREFILL(tf_gemma4_moe_pre_up, 2, true, 1, 4, 2)
TF_G4_PREFILL(tf_gemma4_moe_pre_down, 1, false, 2, 2, 4)
#undef TF_G4_PREFILL

// Fused 8-expert combine + post_ff_norm_1/2 + add + post_ff_norm + residual + scalar + next input_norm + 64-group sums.
extern "C" __global__ void __launch_bounds__(256)
tf_gemma4_moe_combine_tail(const __nv_bfloat16* __restrict__ y_dense, const __nv_bfloat16* __restrict__ y_moe,
                           const float* __restrict__ wts, const __nv_bfloat16* __restrict__ res,
                           const __nv_bfloat16* __restrict__ w_post1, const __nv_bfloat16* __restrict__ w_post2,
                           const __nv_bfloat16* __restrict__ w_post, const __nv_bfloat16* __restrict__ scalar,
                           const __nv_bfloat16* __restrict__ w_next, __nv_bfloat16* __restrict__ h_out,
                           __nv_bfloat16* __restrict__ y_next, float* __restrict__ xs_next, int width, int top_k,
                           float eps) {
  __shared__ float s_wt[tf_gemma4_moe::MAX_TOPK];
  if (threadIdx.x < top_k) s_wt[threadIdx.x] = wts[static_cast<int64_t>(blockIdx.x) * top_k + threadIdx.x];
  __syncthreads();
  if (width <= 4096) {
    tf_gemma4_moe::combine_tail_body<2>(y_dense, y_moe, s_wt, res, w_post1, w_post2, w_post, scalar, w_next, h_out,
                                        y_next, xs_next, width, top_k, eps);
  } else {
    tf_gemma4_moe::combine_tail_body<4>(y_dense, y_moe, s_wt, res, w_post1, w_post2, w_post, scalar, w_next, h_out,
                                        y_next, xs_next, width, top_k, eps);
  }
}
