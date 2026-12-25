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
  const int lane = threadIdx.x;
  const int nb4 = NB * 4;
  const int units = __ldg(counts) * nb4;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / nb4, q = unit - it * nb4;
    const int cb = q >> 2, j = q & 3;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip || cnt == 0) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && defined(TF_VOLTA_FP16_MMA)
    {
      using namespace tf_volta_tc;
      const int qp = (lane >> 2) & 3, qm = qp >> 1, qk = qp & 1;
      const int idx = (lane & 3) + (lane >= 16 ? 4 : 0);
      const int row0_in_8 = (lane & 1) + (lane >= 16 ? 4 : 0);
      const int sc_sh = (j & 1) * 16 + (idx & 1) * 8;
      const int t_col = idx >> 1;
      // Zero-SMEM, zero-barrier, 2x qm-K-parallel (h=qm) D=2 prefetched cnt==1 fast path: bit-exact with cnt>1.
      if (cnt == 1) {
        const int pr0 = __ldg(members + first);
        const __nv_bfloat16* x0 = X + (size_t)(slots ? pr0 / slots : pr0) * x_stride;
        float acc0[M][4];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int k = 0; k < 4; ++k) acc0[m][k] = 0.0f;
        uint32_t w0_c[M], w1_c[M], sd_c[M];
        uint4 xr_c = make_uint4(0u, 0u, 0u, 0u);
        auto load_g1 = [&](int g, uint32_t (&w0)[M], uint32_t (&w1)[M], uint32_t (&sd)[M], uint4& xr) {
          const uint4* b = blk + (size_t)g * (M * BLOCK4);
#pragma unroll
          for (int m = 0; m < M; ++m) {
            w0[m] = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 4 * idx + qk * 2) + j);
            w1[m] = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 4 * idx + qk * 2 + 1) + j);
            sd[m] = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 32 + t_col) + 2 * qm + (j >> 1));
          }
          xr = lane < 4 ? __ldg(reinterpret_cast<const uint4*>(x0 + (size_t)g * 32 + lane * 8)) : make_uint4(0u, 0u, 0u, 0u);
        };
        if (KG > 0) load_g1(0, w0_c, w1_c, sd_c, xr_c);
        const int sl_h = qm * 2 + qk;
        const int sh_h = qm * 8;
        for (int g = 0; g < KG; ++g) {
          uint32_t w0_n[M], w1_n[M], sd_n[M];
          uint4 xr_n = make_uint4(0u, 0u, 0u, 0u);
          if (g + 1 < KG) load_g1(g + 1, w0_n, w1_n, sd_n, xr_n);
          uint32_t umax = bf2_umax(xr_c.x, bf2_umax(xr_c.y, bf2_umax(xr_c.z, bf2_umax(xr_c.w, 0u))));
          umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 1));
          umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 2));
          const int e_r = row_exp_bf16_u(umax);
          const float inv_s = pow2f(-e_r);
          const uint4 hx = make_uint4(bf2_to_h2_mul(xr_c.x, inv_s), bf2_to_h2_mul(xr_c.y, inv_s),
                                      bf2_to_h2_mul(xr_c.z, inv_s), bf2_to_h2_mul(xr_c.w, inv_s));
          const float rsf0 = __shfl_sync(0xffffffffu, pow2f(e_r), 0);
          const uint32_t ax = __shfl_sync(0xffffffffu, hx.x, sl_h);
          const uint32_t ay = __shfl_sync(0xffffffffu, hx.y, sl_h);
          const uint32_t az = __shfl_sync(0xffffffffu, hx.z, sl_h);
          const uint32_t aw = __shfl_sync(0xffffffffu, hx.w, sl_h);
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint32_t b00 = fp4pair_h2(w0_c[m], sh_h), b01 = fp4pair_h2(w0_c[m], sh_h + 4);
            const uint32_t b10 = fp4pair_h2(w1_c[m], sh_h), b11 = fp4pair_h2(w1_c[m], sh_h + 4);
            float d[8] = {};
            mma884(d, ax, ay, b00, b01);
            mma884(d, az, aw, b10, b11);
            float sv[4];
            quadpair_s(e4m3f((sd_c[m] >> sc_sh) & 0xFFu), lane, sv);
            const float p0 = (d[0] + __shfl_xor_sync(0xffffffffu, d[0], 4)) * rsf0;
            const float p1 = (d[1] + __shfl_xor_sync(0xffffffffu, d[1], 4)) * rsf0;
            const float p2 = (d[4] + __shfl_xor_sync(0xffffffffu, d[4], 4)) * rsf0;
            const float p3 = (d[5] + __shfl_xor_sync(0xffffffffu, d[5], 4)) * rsf0;
            const float q0 = __shfl_xor_sync(0xffffffffu, p0, 8), s0 = __shfl_xor_sync(0xffffffffu, sv[0], 8);
            const float q1 = __shfl_xor_sync(0xffffffffu, p1, 8), s1 = __shfl_xor_sync(0xffffffffu, sv[1], 8);
            const float q2 = __shfl_xor_sync(0xffffffffu, p2, 8), s2 = __shfl_xor_sync(0xffffffffu, sv[2], 8);
            const float q3 = __shfl_xor_sync(0xffffffffu, p3, 8), s3 = __shfl_xor_sync(0xffffffffu, sv[3], 8);
            acc0[m][0] = fmaf(q0, s0, fmaf(p0, sv[0], acc0[m][0]));
            acc0[m][1] = fmaf(q1, s1, fmaf(p1, sv[1], acc0[m][1]));
            acc0[m][2] = fmaf(q2, s2, fmaf(p2, sv[2], acc0[m][2]));
            acc0[m][3] = fmaf(q3, s3, fmaf(p3, sv[3], acc0[m][3]));
          }
#pragma unroll
          for (int m = 0; m < M; ++m) {
            w0_c[m] = w0_n[m];
            w1_c[m] = w1_n[m];
            sd_c[m] = sd_n[m];
          }
          xr_c = xr_n;
        }
        if (qm == 0 && qk == 0 && row0_in_8 == 0) {
          float gs[M];
#pragma unroll
          for (int m = 0; m < M; ++m) gs[m] = __ldg(scale + e * M + m);
          const int n_pair = cb * COLS + j * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const size_t off = (size_t)pr0 * N + n_pair + 4 * p;
            const float a0 = acc0[0][p * 2] * gs[0], a1 = acc0[0][p * 2 + 1] * gs[0];
            if constexpr (EPI == 0) {
              *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + off) = make_float2(a0, a1);
            } else if constexpr (EPI == 2) {
              const float u0 = acc0[M - 1][p * 2] * gs[M - 1], u1 = acc0[M - 1][p * 2 + 1] * gs[M - 1];
              *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + off) =
                  __floats2bfloat162_rn(swiglu(a0, u0, limit), swiglu(a1, u1, limit));
            }
          }
        }
        continue;
      }
      __shared__ __align__(16) __half xs16[16][40];
      __shared__ float rs16[16];
      const int r0_lane = qm * 8 + row0_in_8, r1_lane = r0_lane + 2;
      for (int r0 = 0; r0 < cnt; r0 += 16) {
        const int rcnt = min(16, cnt - r0);
        float acc[M][8];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
        const int rg = lane >> 2, rc = lane & 3;
        const int pr_a = rg < rcnt ? __ldg(members + first + r0 + rg) : 0;
        const int pr_b = (rg + 8) < rcnt ? __ldg(members + first + r0 + rg + 8) : 0;
        const __nv_bfloat16* xa = rg < rcnt ? X + (size_t)(slots ? pr_a / slots : pr_a) * x_stride : nullptr;
        const __nv_bfloat16* xb = (rg + 8) < rcnt ? X + (size_t)(slots ? pr_b / slots : pr_b) * x_stride : nullptr;
        if (rcnt <= 8) {
          *reinterpret_cast<uint4*>(&xs16[rg + 8][rc * 8]) = make_uint4(0u, 0u, 0u, 0u);
          if (rc == 0) rs16[rg + 8] = 1.0f;
        }
        for (int g = 0; g < KG; ++g) {
#pragma unroll
          for (int half_r = 0; half_r < 2; ++half_r) {
            if (half_r == 1 && rcnt <= 8) continue;
            const int rr = rg + half_r * 8;
            const __nv_bfloat16* src = half_r ? xb : xa;
            const uint4 raw = src ? __ldg(reinterpret_cast<const uint4*>(src + (size_t)g * 32 + rc * 8))
                                  : make_uint4(0u, 0u, 0u, 0u);
            uint32_t umax = bf2_umax(raw.x, bf2_umax(raw.y, bf2_umax(raw.z, bf2_umax(raw.w, 0u))));
            umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 1));
            umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 2));
            const int e_r = row_exp_bf16_u(umax);
            const float inv_s = pow2f(-e_r);
            *reinterpret_cast<uint4*>(&xs16[rr][rc * 8]) = make_uint4(
                bf2_to_h2_mul(raw.x, inv_s), bf2_to_h2_mul(raw.y, inv_s),
                bf2_to_h2_mul(raw.z, inv_s), bf2_to_h2_mul(raw.w, inv_s));
            if (rc == 0) rs16[rr] = pow2f(e_r);
          }
          __syncwarp();
          const float rsf0 = rs16[r0_lane], rsf1 = rs16[r1_lane];
          const __half* xr = &xs16[qm * 8 + idx][qk * 8];
          const uint4 a0 = *reinterpret_cast<const uint4*>(xr);
          const uint4 a1 = *reinterpret_cast<const uint4*>(xr + 16);
          const uint4* b = blk + (size_t)g * (M * BLOCK4);
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 4 * idx + qk * 2) + j);
            const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(b + m * BLOCK4 + 4 * idx + qk * 2 + 1) + j);
            const uint4 sd = __ldg(b + m * BLOCK4 + 32 + t_col);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t b00 = fp4pair_h2(w0, 8 * h), b01 = fp4pair_h2(w0, 8 * h + 4);
              const uint32_t b10 = fp4pair_h2(w1, 8 * h), b11 = fp4pair_h2(w1, 8 * h + 4);
              float d[8] = {};
              const uint4 ah = h ? a1 : a0;
              mma884(d, ah.x, ah.y, b00, b01);
              mma884(d, ah.z, ah.w, b10, b11);
#pragma unroll
              for (int i = 0; i < 8; ++i) d[i] += __shfl_xor_sync(0xffffffffu, d[i], 4);
              float sv[4];
              quadpair_s(e4m3f((comp(sd, 2 * h + (j >> 1)) >> sc_sh) & 0xFFu), lane, sv);
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const int ci = (i & 1) | ((i >> 1) & 2);
                acc[m][i] = fmaf(d[i] * ((i & 2) ? rsf1 : rsf0), sv[ci], acc[m][i]);
              }
            }
          }
          __syncwarp();
        }
        if (qk == 0) {
          float gs[M];
#pragma unroll
          for (int m = 0; m < M; ++m) gs[m] = __ldg(scale + e * M + m);
          const bool v0 = r0_lane < rcnt, v1 = r1_lane < rcnt;
          const int p0 = v0 ? __ldg(members + first + r0 + r0_lane) : 0;
          const int p1 = v1 ? __ldg(members + first + r0 + r1_lane) : 0;
          const int n_pair = cb * COLS + j * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
          for (int ip = 0; ip < 8; ip += 2) {
            const bool hi_row = (ip & 2) != 0;
            if (!(hi_row ? v1 : v0)) continue;
            const int p = hi_row ? p1 : p0;
            const int out_col = n_pair + 4 * (ip >> 2);
            const size_t off = (size_t)p * N + out_col;
            const float a0 = acc[0][ip] * gs[0], a1 = acc[0][ip + 1] * gs[0];
            if constexpr (EPI == 0) {
              *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + off) = make_float2(a0, a1);
            } else if constexpr (EPI == 2) {
              const float u0 = acc[M - 1][ip] * gs[M - 1], u1 = acc[M - 1][ip + 1] * gs[M - 1];
              *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + off) =
                  __floats2bfloat162_rn(swiglu(a0, u0, limit), swiglu(a1, u1, limit));
            }
          }
        }
      }
    }
#else
    const int gq = lane >> 2, t = lane & 3;
    const int sh = (j & 1) * 16 + (gq & 1) * 8;
    const int col = cb * COLS + j * 8 + 2 * t;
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
#endif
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
