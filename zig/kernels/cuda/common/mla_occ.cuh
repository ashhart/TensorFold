// MLA decode attention in 16-key stages, two blocks an SM; each row's bytes are its one-row launch's (see chunks).
#pragma once

#include "common/mla.cuh"

namespace mla_occ {

using namespace glm_attn;
constexpr int RW = 64, KW = LW + RW, QD = KW / 4, STEPS = QD / 16;  // 144 query columns a warp, 9 mma steps

// S key stages, then the quarters' scores [4][16][KS] fp32, p [16][KS] bf16, and each head's m, l and alpha
template <int KS, int S>
constexpr int smem() {
  return S * KS * KW * 2 + 4 * 16 * KS * 4 + 16 * KS * 2 + 3 * 16 * 4;
}

// p's 16 rows of KS bf16: unit u of row r, swizzled so ldmatrix's eight rows hit eight banks.
template <int KS>
__device__ __forceinline__ int pat(int row, int u) {
  constexpr int U = KS / 8;
  return row * KS + ((u ^ ((row / (8 / U)) & (U - 1))) << 3);
}

// A row's chunk is 512 << shift keys, the widest leaving it 2^lg chunks; it depends on the row's own keys alone.
__device__ __forceinline__ int shift(int64_t keys, int lg) {
  int s = 0;
  while (s < 8 && ((int64_t)CH << (lg + s + 1)) <= keys) ++s;
  return s;
}

// Block (row, 16 heads, chunk): warps hold query quarters in registers; stages past a row's last key are skipped.
template <int KS, int S>
__device__ void chunks(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, float* po, float* pm,
                       float* pl, int64_t rows, int64_t heads, float scale, int lg) {
  constexpr int NT = KS * 16, CW = LW / (KS / 2);  // one thread a (head, key); CW columns a warp
  extern __shared__ __align__(16) unsigned char smem_occ[];
  __nv_bfloat16* kvs = reinterpret_cast<__nv_bfloat16*>(smem_occ);
  float* sp = reinterpret_cast<float*>(kvs + S * KS * KW);
  __nv_bfloat16* ps = reinterpret_cast<__nv_bfloat16*>(sp + 4 * 16 * KS);
  float* mrun = reinterpret_cast<float*>(ps + 16 * KS);
  float *lrun = mrun + 16, *alpha = lrun + 16;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int dq = warp & 3, kg = warp >> 2;
  const int64_t r = blockIdx.x, h0 = (int64_t)blockIdx.y * 16, c = blockIdx.z;
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  const int64_t limit = (int64_t)pos[0] + r;
  const int64_t ch = (int64_t)CH << shift(limit + 1, lg), start = c * ch;
  if (start > limit) return;
  const int tiles = (int)((min(ch, limit + 1 - start) + KS - 1) / KS);
  auto load_kv = [&](int tile) {
    __nv_bfloat16* dst = kvs + (tile % S) * KS * KW;
    const int64_t first = start + tile * KS;
    for (int idx = t; idx < KS * (KW / 8); idx += NT) {
      const int key = idx / (KW / 8), u = idx % (KW / 8);
      const bool ok = first + key <= limit;
      cp16(dst + wide<KW>(key, u), lc + (ok ? first + key : 0) * KW + u * 8, ok);
    }
  };
  float o[CW / 8][4];
  for (int j = 0; j < CW / 8; ++j)
    for (int e = 0; e < 4; ++e) o[j][e] = 0.0f;
  if (t < 16) mrun[t] = -INFINITY, lrun[t] = 0.0f;
  uint32_t qf[STEPS][4];
  {
    __nv_bfloat16* qs = kvs + (S - 1) * KS * KW;  // the queries pass through the last stage
    for (int idx = t; idx < 16 * (KW / 8); idx += NT) {
      const int hd = idx / (KW / 8), u = idx % (KW / 8);
      const bool ok = h0 + hd < heads;
      cp16(qs + wide<KW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * KW + u * 8, ok);
    }
    for (int s = 0; s < S - 1; ++s) {
      load_kv(s);
      commit();
    }
    wait<0>();
    __syncthreads();
#pragma unroll
    for (int s = 0; s < STEPS; ++s) ldm4<false>(qf[s], qs + wide<KW>(lane & 15, dq * QD / 8 + s * 2 + (lane >> 4)));
  }
  for (int tile = 0; tile < tiles; ++tile) {
    wait<S - 2>();
    __syncthreads();  // this stage landed; the stage it refills is read by everyone (and the queries taken)
    if (tile + S - 1 < tiles) load_kv(tile + S - 1);
    commit();
    const __nv_bfloat16* kv = kvs + (tile % S) * KS * KW;
    const int64_t first = start + tile * KS;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int krow = kg * 8 + (lane & 7), u0 = dq * QD / 8;
#pragma unroll
    for (int s = 0; s + 1 < STEPS; s += 2) {
      uint32_t b[4];
      ldm4<false>(b, kv + wide<KW>(krow, u0 + s * 2 + (lane >> 3)));
      glm_router::mma16816(a0, qf[s], b);
      glm_router::mma16816(a1, qf[s + 1], b + 2);
    }
    uint32_t b2[2];
    qmm_frag::ldmatrix2(b2, tf_common::smem(kv + wide<KW>(krow, u0 + (STEPS - 1) * 2 + ((lane >> 3) & 1))));
    glm_router::mma16816(a0, qf[STEPS - 1], b2);
    float* mine = sp + dq * 16 * KS + kg * 8 + q * 2;
    *reinterpret_cast<float2*>(mine + g * KS) = make_float2(a0[0] + a1[0], a0[1] + a1[1]);
    *reinterpret_cast<float2*>(mine + (g + 8) * KS) = make_float2(a0[2] + a1[2], a0[3] + a1[3]);
    __syncthreads();
    {  // thread (head hd, key kk): the quarters' sum, the head's max and sum over KS lanes, its running m and l
      const int hd = t / KS, kk = t % KS, at = hd * KS + kk;
      const bool ok = first + kk <= limit;
      const float d = (sp[at] + sp[16 * KS + at]) + (sp[32 * KS + at] + sp[48 * KS + at]);
      const float sc = ok ? __fmul_rn(d, scale) : -INFINITY;
      float mx = sc;
      for (int off = KS / 2; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float old = mrun[hd];
      const bool active = mx != -INFINITY;
      const float nm = active ? fmaxf(old, mx) : old;
      const float p = active && ok ? glm_triton::exp_approx(sc - nm) : 0.0f;
      ps[pat<KS>(hd, kk >> 3) + (kk & 7)] = __float2bfloat16_rn(p);
      float sum = p;
      for (int off = KS / 2; off > 0; off >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, off);
      if (kk == 0) {
        const float al = active ? (old == -INFINITY ? 0.0f : glm_triton::exp_approx(old - nm)) : 1.0f;
        alpha[hd] = al;
        mrun[hd] = nm;
        lrun[hd] = __fmaf_rn(lrun[hd], al, sum);
      }
    }
    __syncthreads();
    const float al[2] = {alpha[g], alpha[g + 8]};
    for (int j = 0; j < CW / 8; ++j)
      for (int e = 0; e < 4; ++e) o[j][e] = __fmul_rn(o[j][e], al[e / 2]);
#pragma unroll
    for (int k16 = 0; k16 < KS; k16 += 16) {
      uint32_t a[4];
      ldm4<false>(a, ps + pat<KS>(lane & 15, (k16 >> 3) + (lane >> 4)));
#pragma unroll
      for (int j = 0; j < CW / 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kv + wide<KW>(k16 + (lane & 15), (warp * CW + j * 8) / 8 + (lane >> 4)));
        glm_router::mma16816(o[j], a, b);
        glm_router::mma16816(o[j + 1], a, b + 2);
      }
    }
  }
  for (int e = 0; e < 4; e += 2) {
    const int64_t hd = h0 + g + (e / 2) * 8;
    if (hd >= heads) continue;
    float* row = po + ((c * rows + r) * heads + hd) * LW + warp * CW + q * 2;
    for (int j = 0; j < CW / 8; ++j) *reinterpret_cast<float2*>(row + j * 8) = make_float2(o[j][e], o[j][e + 1]);
  }
  if (t < 16 && h0 + t < heads) {
    const int64_t base = (c * rows + r) * heads + h0 + t;
    pm[base] = mrun[t];
    pl[base] = lrun[t];
  }
}

// tf_glm_merge's dense sums over a row's own chunks: block (row, head, 128 columns) of 32, PF chunks loaded ahead.
template <int PF>
__device__ __forceinline__ void merge(const float* po, const float* pm, const float* pl, __nv_bfloat16* out,
                                      int64_t rows, int64_t heads, const int* pos, int lg) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  const int64_t r = blockIdx.x, h = blockIdx.y, keys = (int64_t)pos[0] + r + 1, ch = (int64_t)CH << shift(keys, lg);
  const int nch = (int)((keys + ch - 1) / ch);
  const int k0 = blockIdx.z * 128 + threadIdx.x * 4;
  float m = -INFINITY, l = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c0 = 0; c0 < nch; c0 += PF) {
    float cm[PF], cl[PF];
    float4 v[PF];
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int64_t base = ((int64_t)min(c0 + i, nch - 1) * rows + r) * heads + h;
      cm[i] = pm[base], cl[i] = pl[base];
      v[i] = *reinterpret_cast<const float4*>(po + base * LW + k0);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int c = c0 + i;
      if (c >= nch) break;
      const float x[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
      const bool active = cl[i] > 0.0f;
      const float nm = active ? fmaxf(m, cm[i]) : m;
      const float b = active ? glm_triton::exp_approx(cm[i] - nm) : 0.0f;
      if (c == 0) {
        for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(b, x[j], 0.0f);
        l = __fmaf_rn(b, cl[i], 0.0f);
      } else {
        const float a = active ? (m == -INFINITY ? 0.0f : glm_triton::exp_approx(m - nm)) : 1.0f;
        for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(o[j], a, __fmul_rn(b, x[j]));
        l = __fmaf_rn(l, a, __fmul_rn(b, cl[i]));
      }
      m = nm;
    }
  }
  for (int j = 0; j < 4; ++j) out[(r * heads + h) * LW + k0 + j] = __float2bfloat16_rn(glm_triton::div_full(o[j], l));
}

}  // namespace mla_occ
