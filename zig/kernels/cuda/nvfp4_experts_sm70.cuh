// Volta (sm_70) small-item NVFP4 expert decode/verify: bit-identical per-k16 tree reduction, zero spills.
#pragma once

namespace tf_nvfp4_experts {

template <int M>
struct StageQ1 {
  uint32_t w[M];
  uint32_t s0[M], s1[M];
  uint2 xa[2];
};

template <int M>
__device__ __forceinline__ void load_q1(StageQ1<M>& st, int g, int lane, int gq, int t, int j,
                                        const uint4* blk, const __nv_bfloat16* x0) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    st.w[m] = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + lane) + j);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 32 + (gq >> 1));
    st.s0[m] = __ldg(sp + (j >> 1));
    st.s1[m] = __ldg(sp + 2 + (j >> 1));
  }
  const int k0 = g * 32 + 4 * t;
  st.xa[0] = __ldg(reinterpret_cast<const uint2*>(x0 + k0));
  st.xa[1] = __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16));
}

// One CTA = 4 warps = one 32-column block (warp j computes n8 tile j) for pt == 16 decode/verify items.
template <int M, int EPI>
__device__ __forceinline__ void row1_quarter_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
    float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, j = threadIdx.x >> 5;
  const int sh = (j & 1) * 16 + (gq & 1) * 8;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip || cnt == 0) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    for (int r = 0; r < cnt; ++r) {
      const int pr0 = __ldg(members + first + r);
      const int x0r = slots ? pr0 / slots : pr0;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      float racc[M];
#pragma unroll
      for (int m = 0; m < M; ++m) racc[m] = 0.f;
      constexpr int D = 2;
      StageQ1<M> st[D];
#pragma unroll
      for (int d = 0; d < D; ++d)
        if (d < KG) load_q1<M>(st[d], d, lane, gq, t, j, blk, x0);
      for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
          const int g = g0 + d;
          if (g < KG) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float fa0l = __uint_as_float(st[d].xa[h].x << 16);
              const float fa0h = __uint_as_float(st[d].xa[h].x & 0xFFFF0000u);
              const float fa2l = __uint_as_float(st[d].xa[h].y << 16);
              const float fa2h = __uint_as_float(st[d].xa[h].y & 0xFFFF0000u);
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
            if (g + D < KG) load_q1<M>(st[d], g + D, lane, gq, t, j, blk, x0);
          }
        }
      }
      const float gs0 = __ldg(scale + e * M);
      const float a0 = __shfl_sync(0xffffffffu, racc[0], t << 3) * gs0;
      const float a1 = __shfl_sync(0xffffffffu, racc[0], (t << 3) | 4) * gs0;
      const int col = cb * COLS + j * 8 + 2 * t;
      if constexpr (EPI == 0) {
        if (gq == 0) {
          *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + (size_t)pr0 * N + col) = make_float2(a0, a1);
        }
      } else if constexpr (EPI == 2) {
        const float gs1 = __ldg(scale + e * M + 1);
        const float u0 = __shfl_sync(0xffffffffu, racc[1], t << 3) * gs1;
        const float u1 = __shfl_sync(0xffffffffu, racc[1], (t << 3) | 4) * gs1;
        if (gq == 0) {
          *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)pr0 * N + col) =
              __floats2bfloat162_rn(swiglu(a0, u0, limit), swiglu(a1, u1, limit));
        }
      }
    }
  }
}

}  // namespace tf_nvfp4_experts

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_sm70_row1_up(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                          const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                          int N, float limit, int skip) {
  tf_nvfp4_experts::row1_quarter_body<2, 2>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit,
                                            skip);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_sm70_row1_down(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                            const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                            const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                            int N, float limit, int skip) {
  tf_nvfp4_experts::row1_quarter_body<1, 0>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit,
                                            skip);
}
