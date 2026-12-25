// Volta (sm_70) small-item NVFP4 expert decode/verify: 1-warp (8-col) CTA, multi-row weight reuse, bit-exact.
#pragma once

namespace tf_nvfp4_experts {

template <int M>
struct StageW1 {
  uint32_t w[M];
  uint32_t s0[M], s1[M];
};

template <int M>
__device__ __forceinline__ void load_w1(StageW1<M>& st, int g, int lane, int gq, int j, const uint4* blk) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    st.w[m] = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + lane) + j);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 32 + (gq >> 1));
    st.s0[m] = __ldg(sp + (j >> 1));
    st.s1[m] = __ldg(sp + 2 + (j >> 1));
  }
}

template <int M, int EPI>
__device__ __forceinline__ void emit_row1(float racc0, float racc1, int pr0, int col, int gq, int t, int e,
                                          const float* __restrict__ scale, void* __restrict__ out, int N, float limit) {
  const float gs0 = __ldg(scale + e * M);
  const float a0 = __shfl_sync(0xffffffffu, racc0, t << 3) * gs0;
  const float a1 = __shfl_sync(0xffffffffu, racc0, (t << 3) | 4) * gs0;
  if constexpr (EPI == 0) {
    if (gq == 0) {
      *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + (size_t)pr0 * N + col) = make_float2(a0, a1);
    }
  } else if constexpr (EPI == 2) {
    const float gs1 = __ldg(scale + e * M + 1);
    const float u0 = __shfl_sync(0xffffffffu, racc1, t << 3) * gs1;
    const float u1 = __shfl_sync(0xffffffffu, racc1, (t << 3) | 4) * gs1;
    if (gq == 0) {
      *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)pr0 * N + col) =
          __floats2bfloat162_rn(swiglu(a0, u0, limit), swiglu(a1, u1, limit));
    }
  }
}

// One CTA = 1 warp = one 8-column tile (cb = q >> 2, j = q & 3) for pt == 16 decode/verify items.
template <int M, int EPI>
__device__ __forceinline__ void row1_quarter_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
    float limit, int skip) {
  const int lane = threadIdx.x, gq = lane >> 2, t = lane & 3;
  const int nb4 = NB * 4;
  const int units = __ldg(counts) * nb4;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / nb4, q = unit - it * nb4;
    const int cb = q >> 2, j = q & 3;
    const int sh = (j & 1) * 16 + (gq & 1) * 8;
    const int col = cb * COLS + j * 8 + 2 * t;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip || cnt == 0) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    if (cnt == 1) {
      const int pr0 = __ldg(members + first);
      const int x0r = slots ? pr0 / slots : pr0;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      float racc[M];
#pragma unroll
      for (int m = 0; m < M; ++m) racc[m] = 0.f;
      constexpr int D = 2;
      StageW1<M> st[D];
      uint2 xa[D][2];
#pragma unroll
      for (int d = 0; d < D; ++d) {
        if (d < KG) {
          load_w1<M>(st[d], d, lane, gq, j, blk);
          const int k0 = d * 32 + 4 * t;
          xa[d][0] = __ldg(reinterpret_cast<const uint2*>(x0 + k0));
          xa[d][1] = __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16));
        }
      }
      for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
          const int g = g0 + d;
          if (g < KG) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float fa0l = __uint_as_float(xa[d][h].x << 16);
              const float fa0h = __uint_as_float(xa[d][h].x & 0xFFFF0000u);
              const float fa2l = __uint_as_float(xa[d][h].y << 16);
              const float fa2h = __uint_as_float(xa[d][h].y & 0xFFFF0000u);
#pragma unroll
              for (int m = 0; m < M; ++m) {
                const uint32_t b0 = fp4pair(st[d].w[m], 8 * h), b1 = fp4pair(st[d].w[m], 8 * h + 4);
                float p = fmaf(fa0l, __uint_as_float(b0 << 16),
                          fmaf(fa0h, __uint_as_float(b0 & 0xFFFF0000u),
                          fmaf(fa2l, __uint_as_float(b1 << 16),
                               __fmul_rn(fa2h, __uint_as_float(b1 & 0xFFFF0000u)))));
                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 2));
                const uint32_t sw = h ? st[d].s1[m] : st[d].s0[m];
                racc[m] = fmaf(p, e4m3f((sw >> sh) & 0xFFu), racc[m]);
              }
            }
            if (g + D < KG) {
              load_w1<M>(st[d], g + D, lane, gq, j, blk);
              const int k0 = (g + D) * 32 + 4 * t;
              xa[d][0] = __ldg(reinterpret_cast<const uint2*>(x0 + k0));
              xa[d][1] = __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16));
            }
          }
        }
      }
      emit_row1<M, EPI>(racc[0], M > 1 ? racc[1] : 0.f, pr0, col, gq, t, e, scale, out, N, limit);
    } else {
      // Multi-row items (verify / concurrent decode): reuse weights across up to 4 rows with identical FP32 order.
      constexpr int MR = 4;
      for (int r0 = 0; r0 < cnt; r0 += MR) {
        const int rcnt = min(MR, cnt - r0);
        int pr[MR];
        const __nv_bfloat16* xp[MR];
        float racc[MR][M];
#pragma unroll
        for (int r = 0; r < MR; ++r) {
          if (r < rcnt) {
            pr[r] = __ldg(members + first + r0 + r);
            const int xr = slots ? pr[r] / slots : pr[r];
            xp[r] = X + (size_t)xr * x_stride;
          }
#pragma unroll
          for (int m = 0; m < M; ++m) racc[r][m] = 0.f;
        }
        constexpr int D = 2;
        StageW1<M> st[D];
#pragma unroll
        for (int d = 0; d < D; ++d)
          if (d < KG) load_w1<M>(st[d], d, lane, gq, j, blk);
        for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
          for (int d = 0; d < D; ++d) {
            const int g = g0 + d;
            if (g < KG) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int k0 = g * 32 + 16 * h + 4 * t;
                uint2 xh[MR];
#pragma unroll
                for (int r = 0; r < MR; ++r)
                  if (r < rcnt) xh[r] = __ldg(reinterpret_cast<const uint2*>(xp[r] + k0));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                  const uint32_t b0 = fp4pair(st[d].w[m], 8 * h), b1 = fp4pair(st[d].w[m], 8 * h + 4);
                  const float fb0l = __uint_as_float(b0 << 16), fb0h = __uint_as_float(b0 & 0xFFFF0000u);
                  const float fb1l = __uint_as_float(b1 << 16), fb1h = __uint_as_float(b1 & 0xFFFF0000u);
                  const uint32_t sw = h ? st[d].s1[m] : st[d].s0[m];
                  const float sc = e4m3f((sw >> sh) & 0xFFu);
#pragma unroll
                  for (int r = 0; r < MR; ++r) {
                    if (r < rcnt) {
                      const float fa0l = __uint_as_float(xh[r].x << 16);
                      const float fa0h = __uint_as_float(xh[r].x & 0xFFFF0000u);
                      const float fa2l = __uint_as_float(xh[r].y << 16);
                      const float fa2h = __uint_as_float(xh[r].y & 0xFFFF0000u);
                      float p = fmaf(fa0l, fb0l, fmaf(fa0h, fb0h, fmaf(fa2l, fb1l, __fmul_rn(fa2h, fb1h))));
                      p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
                      p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 2));
                      racc[r][m] = fmaf(p, sc, racc[r][m]);
                    }
                  }
                }
              }
              if (g + D < KG) load_w1<M>(st[d], g + D, lane, gq, j, blk);
            }
          }
        }
#pragma unroll
        for (int r = 0; r < MR; ++r)
          if (r < rcnt) emit_row1<M, EPI>(racc[r][0], M > 1 ? racc[r][1] : 0.f, pr[r], col, gq, t, e, scale, out, N, limit);
      }
    }
  }
}

}  // namespace tf_nvfp4_experts

extern "C" __global__ void __launch_bounds__(32)
    tf_nvfp4_sm70_row1_up(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                          const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                          int N, float limit, int skip) {
  tf_nvfp4_experts::row1_quarter_body<2, 2>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit,
                                            skip);
}

extern "C" __global__ void __launch_bounds__(32)
    tf_nvfp4_sm70_row1_down(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                            const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                            const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                            int N, float limit, int skip) {
  tf_nvfp4_experts::row1_quarter_body<1, 0>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit,
                                            skip);
}
