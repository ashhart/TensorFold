// Volta (sm_70) opt-in FP16 Tensor Core (mma.m8n8k4) prompt_tiles body for nvfp4_experts.cu (TF_CUDA_VOLTA_FP16=1).
#pragma once

#include "common/volta_tc_mma.cuh"

namespace tf_nvfp4_experts {

template <int M, int EPI, int RT, int WM, int WN, int NT, bool PAIR>
__device__ __forceinline__ void prompt_tiles_vtc(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ members, void* __restrict__ out, int N,
    float limit, int cbt, int e, int first, int cnt, const __nv_bfloat16* __restrict__ X_b, void* __restrict__ out_b,
    int split, float* __restrict__ rsc_all) {
  using namespace tf_volta_tc;
  using P = Prompt4<M, RT, WM, WN>;
  constexpr int STAGES = P::STAGES;
  extern __shared__ uint4 sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp - wm * WN;
  const int cb = cbt * WN + wn, cbs = min(WN, NB - cbt * WN);
  const int q = (lane >> 2) & 3;
  const int idx = (lane & 3) + (lane >= 16 ? 4 : 0);
  const int row0_in_8 = (lane & 1) + (lane >= 16 ? 4 : 0);

  const __nv_bfloat16* xsrc[P::XPT];
#pragma unroll
  for (int i = 0; i < P::XPT; ++i) {
    const int qi = tid + i * P::THREADS, r = qi >> 3;
    xsrc[i] = nullptr;
    if (qi < P::XU && r < cnt) {
      const int p = __ldg(members + first + r);
      int local = p;
      const __nv_bfloat16* base_ptr = X;
      if constexpr (PAIR) if (p >= split) { local -= split; base_ptr = X_b; }
      xsrc[i] = base_ptr + (size_t)(slots ? local / slots : local) * x_stride;
    }
  }
  const uint4* wsrc = W + ((size_t)e * NB + cbt * WN) * (size_t)KG * P::WB;

  auto stage = [&](int s, int g0) {
    const int ng = min(P::SG, KG - g0);
    uint4* xs = sm + s * P::SU;
    const int rc = tid & 7, gi_s = rc >> 2, rc4 = rc & 3;
#pragma unroll
    for (int i = 0; i < P::XPT; ++i) {
      const int qi = tid + i * P::THREADS;
      if (qi < P::XU) {
        const int r = qi >> 3;
        const bool ok = xsrc[i] != nullptr && gi_s < ng;
        const uint4 raw = ok ? __ldg(reinterpret_cast<const uint4*>(xsrc[i] + (size_t)(g0 + gi_s) * 32 + rc4 * 8))
                             : make_uint4(0u, 0u, 0u, 0u);
        float amax = 0.0f;
        bool bad = false;
        scan_bf2(raw.x, amax, bad);
        scan_bf2(raw.y, amax, bad);
        scan_bf2(raw.z, amax, bad);
        scan_bf2(raw.w, amax, bad);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        int bi = bad ? 1 : 0;
        bi |= __shfl_xor_sync(0xffffffffu, bi, 1);
        bi |= __shfl_xor_sync(0xffffffffu, bi, 2);
        const int e_r = row_exp_safe(amax, bi != 0);
        const float inv_s = pow2f(-e_r);
        xs[P::chunk(r, rc)] = make_uint4(bf2_to_h2_mul(raw.x, inv_s), bf2_to_h2_mul(raw.y, inv_s),
                                         bf2_to_h2_mul(raw.z, inv_s), bf2_to_h2_mul(raw.w, inv_s));
        if (rc4 == 0) rsc_all[(s * P::BM + r) * 2 + gi_s] = pow2f(e_r);
      }
    }
    uint4* ws = xs + P::XU;
    for (int qi = tid; qi < cbs * P::SG * P::WB; qi += P::THREADS) {
      const int j = qi / (P::SG * P::WB), o = qi - j * P::SG * P::WB;
      if (o < ng * P::WB) ws[qi] = __ldg(wsrc + ((size_t)j * KG + g0) * P::WB + o);
    }
  };

  constexpr int M8 = NT > 0 ? 2 * NT : 1;
  const int base = 16 * RT * wm;
  const bool active = NT > 0 && cb < NB;
  float acc[M][M8][8];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int t = 0; t < M8; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[m][t][i] = 0.0f;

  const int steps = (KG + P::SG - 1) / P::SG;
  if (steps > 0) stage(0, 0);
  __syncthreads();

  for (int k = 0; k < steps; ++k) {
    const int cur = k % STAGES;
    if (k + 1 < steps) stage((k + 1) % STAGES, (k + 1) * P::SG);
    if (active) {
      const uint4* xs = sm + cur * P::SU;
      const float* rs = rsc_all + cur * P::BM * 2;
#pragma unroll
      for (int gi = 0; gi < P::SG; ++gi) {
        if (k * P::SG + gi >= KG) break;
        const uint4* ws = xs + P::XU + (wn * P::SG + gi) * P::WB;
        const int t_col = idx >> 1;
        const int sc_sh = (q & 1) * 16 + (idx & 1) * 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint32_t w0 = reinterpret_cast<const uint32_t*>(ws + m * BLOCK4 + 4 * idx + 0)[q];
          const uint32_t w1 = reinterpret_cast<const uint32_t*>(ws + m * BLOCK4 + 4 * idx + 1)[q];
          const uint32_t w2 = reinterpret_cast<const uint32_t*>(ws + m * BLOCK4 + 4 * idx + 2)[q];
          const uint32_t w3 = reinterpret_cast<const uint32_t*>(ws + m * BLOCK4 + 4 * idx + 3)[q];
          const uint4 sd = ws[m * BLOCK4 + 32 + t_col];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int sh = 8 * h;
            const uint32_t b00 = fp4pair_h2(w0, sh), b01 = fp4pair_h2(w0, sh + 4);
            const uint32_t b10 = fp4pair_h2(w1, sh), b11 = fp4pair_h2(w1, sh + 4);
            const uint32_t b20 = fp4pair_h2(w2, sh), b21 = fp4pair_h2(w2, sh + 4);
            const uint32_t b30 = fp4pair_h2(w3, sh), b31 = fp4pair_h2(w3, sh + 4);
            const uint32_t sw = comp(sd, 2 * h + (q >> 1));
            float sv[4];
            quadpair_s(e4m3f((sw >> sc_sh) & 0xFFu), lane, sv);
            const int c0 = gi * 4 + h * 2;
            const int c1 = c0 + 1;
#pragma unroll
            for (int t = 0; t < 2 * NT; ++t) {
              const int r_in = base + t * 8 + idx;
              const uint4 v0 = xs[P::chunk(r_in, c0)];
              const uint4 v1 = xs[P::chunk(r_in, c1)];
              float d0[8] = {}, d1[8] = {};
              mma884(d0, v0.x, v0.y, b00, b01);
              mma884(d0, v0.z, v0.w, b10, b11);
              mma884(d1, v1.x, v1.y, b20, b21);
              mma884(d1, v1.z, v1.w, b30, b31);
              const int r0 = base + t * 8 + row0_in_8;
              const float rs0 = rs[r0 * 2 + gi], rs1 = rs[(r0 + 2) * 2 + gi];
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const float rsf = (i & 2) ? rs1 : rs0;
                const int ci = (i & 1) | ((i >> 1) & 2);
                acc[m][t][i] = fmaf((d0[i] + d1[i]) * rsf, sv[ci], acc[m][t][i]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
  if constexpr (NT > 0) {
    float gs[M];
#pragma unroll
    for (int m = 0; m < M; ++m) gs[m] = __ldg(scale + e * M + m);
    const int n_pair = cb * COLS + q * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
    for (int t = 0; t < 2 * NT; ++t) {
      const int r0 = base + t * 8 + row0_in_8, r1 = r0 + 2;
      const bool v0 = r0 < cnt, v1 = r1 < cnt;
      const int p0 = v0 ? __ldg(members + first + r0) : 0;
      const int p1 = v1 ? __ldg(members + first + r1) : 0;
#pragma unroll
      for (int ip = 0; ip < 8; ip += 2) {
        const bool hi_row = (ip & 2) != 0;
        if (!(hi_row ? v1 : v0)) continue;
        int p = hi_row ? p1 : p0;
        void* dst_out = out;
        if constexpr (PAIR) if (p >= split) { p -= split; dst_out = out_b; }
        const int col = n_pair + 4 * (ip >> 2);
        const size_t row_off = (size_t)p * N + col;
        const float a0 = acc[0][t][ip] * gs[0], a1 = acc[0][t][ip + 1] * gs[0];
        if constexpr (EPI == 0) {
          *reinterpret_cast<float2*>(reinterpret_cast<float*>(dst_out) + row_off) = make_float2(a0, a1);
        } else {
          float o0, o1;
          if constexpr (EPI == 1) {
            o0 = relu2(a0);
            o1 = relu2(a1);
          } else if constexpr (EPI == 2) {
            o0 = swiglu(a0, acc[M - 1][t][ip] * gs[M - 1], limit);
            o1 = swiglu(a1, acc[M - 1][t][ip + 1] * gs[M - 1], limit);
          } else {
            o0 = a0;
            o1 = a1;
          }
          *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(dst_out) + row_off) =
              __floats2bfloat162_rn(o0, o1);
        }
      }
    }
  }
}

}  // namespace tf_nvfp4_experts
