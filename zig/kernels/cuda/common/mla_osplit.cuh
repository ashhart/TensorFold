// chunks_wide<16, false, 64>'s bits at 32 heads a block (TF_CUDA_PREFILL_D512_OSPLIT): the roped columns in registers.
#pragma once

#include "common/mla.cuh"

namespace glm_attn {

// A 32-head block keeps only the 512-wide latent in shared memory: q, two 32-key tiles, p, the row reductions.
constexpr int OS_HB = 32, OS_RW = 64, OS_KW = LW + OS_RW;
__host__ __device__ constexpr int osplit_smem() {
  return (OS_HB * LW + 2 * KT * LW + OS_HB * KT) * 2 + (OS_HB * 4 + 2 * OS_HB) * 4;
}
static_assert(osplit_smem() == 101120 && osplit_smem() <= 101376, "a 32-head block must fit sm_120/sm_121's 99 KiB");

// Warp w scores 16 heads by 8 keys in chunks_wide's k order and keeps output columns [64w, 64w + 64) of both tiles.
__device__ void chunks_osplit(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                              const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                              float scale, int sparse, const int* pt, int64_t pstep) {
  constexpr int HB = OS_HB, MT = HB / 16, KW = OS_KW;
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* kvs = qs + HB * LW;
  __nv_bfloat16* ps = kvs + 2 * KT * LW;
  float* red = reinterpret_cast<float*>(ps + HB * KT);
  float* stat = red + HB * 4;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int kg = warp & 3, hh = warp >> 2;
  const int64_t r = blockIdx.x, h0 = (int64_t)blockIdx.y * HB, c = blockIdx.z;
  const int64_t n = sparse ? cnt[r] : 0, limit = sparse ? 0 : (int64_t)pos[0] + r;
  const int64_t start = c * CH;
  const bool live = sparse ? start < n : start <= limit;
  const __nv_bfloat16* keys_at = pt && !sparse && live ? lc + ((int64_t)pt[c] * (pstep / 2) - start * KW) : lc;
  auto key_ok = [&](int64_t ki) { return sparse ? ki < n : ki <= limit; };
  auto key_src = [&](int64_t ki) { return key_ok(ki) ? (sparse ? (int64_t)tok[r * w + ki] : ki) : (int64_t)0; };
  auto load_kv = [&](int tile) {
    __nv_bfloat16* dst = kvs + (tile & 1) * KT * LW;
    const int64_t first = start + tile * KT;
    for (int idx = t; idx < KT * (LW / 8); idx += blockDim.x) {
      const int key = idx / (LW / 8), u = idx % (LW / 8);
      const int64_t ki = first + key;
      cp16(dst + wide<LW>(key, u), keys_at + key_src(ki) * KW + u * 8, key_ok(ki));
    }
  };
  // ldmatrix's fragments of the roped columns, read in place: A rows g and g + 8 of the warp's heads, B key g's pairs.
  uint32_t qr[2][2][4];
  for (int s = 0; s < 2; ++s)
    for (int half = 0; half < 2; ++half)
      for (int f = 0; f < 4; ++f) {
        const int64_t hd = h0 + hh * 16 + g + (f & 1) * 8;
        const int col = LW + s * 32 + half * 16 + (f >> 1) * 8 + q * 2;
        qr[s][half][f] = live && hd < heads ? *reinterpret_cast<const uint32_t*>(qa + (r * heads + hd) * KW + col) : 0u;
      }
  float m[MT][2], l[MT][2], o[MT][8][4];
  for (int i = 0; i < MT; ++i)
    for (int e = 0; e < 2; ++e) m[i][e] = -INFINITY, l[i][e] = 0.0f;
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < 8; ++j)
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;
  constexpr int tiles = CH / KT;
  if (live) {
    for (int idx = t; idx < HB * (LW / 8); idx += blockDim.x) {
      const int hd = idx / (LW / 8), u = idx % (LW / 8);
      const bool ok = h0 + hd < heads;
      cp16(qs + wide<LW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * KW + u * 8, ok);
    }
    load_kv(0);
    commit();
    load_kv(1);
    commit();
  }
  for (int tile = 0; live && tile < tiles; ++tile) {
    const int64_t first = start + tile * KT;
    uint32_t kr[2][4];
    {
      const int64_t ki = first + kg * 8 + g;
      const bool ok = key_ok(ki);
      const uint32_t* row = reinterpret_cast<const uint32_t*>(keys_at + key_src(ki) * KW + LW);
      for (int s = 0; s < 2; ++s)
        for (int f = 0; f < 4; ++f) kr[s][f] = ok ? row[(s * 32 + f * 8 + q * 2) / 2] : 0u;
    }
    if (tile + 1 < tiles)
      wait<1>();
    else
      wait<0>();
    __syncthreads();
    const __nv_bfloat16* kv = kvs + (tile & 1) * KT * LW;
    float sc[4];
    {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
      for (int kk = 0; kk < LW; kk += 32) {
        uint32_t a0[4], a1[4], b[4];
        ldm4<false>(a0, qs + wide<LW>(hh * 16 + (lane & 15), (kk >> 3) + (lane >> 4)));
        ldm4<false>(a1, qs + wide<LW>(hh * 16 + (lane & 15), ((kk + 16) >> 3) + (lane >> 4)));
        ldm4<false>(b, kv + wide<LW>(kg * 8 + (lane & 7), (kk >> 3) + (lane >> 3)));
        glm_router::mma16816(acc, a0, b);
        glm_router::mma16816(acc, a1, b + 2);
      }
      for (int s = 0; s < 2; ++s) {
        glm_router::mma16816(acc, qr[s][0], kr[s]);
        glm_router::mma16816(acc, qr[s][1], kr[s] + 2);
      }
      for (int e = 0; e < 2; ++e) {
        const int64_t ki = first + kg * 8 + q * 2 + e;
        const bool ok = key_ok(ki);
        sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(hh * 16 + hf * 8 + g) * 4 + kg] = mx;
      }
    }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
      if ((t & 3) == 0) stat[t / 4] = v;
    }
    __syncthreads();
    float alpha[MT][2];
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) {
        const float tm = stat[i * 16 + hf * 8 + g];
        const bool active = tm != -INFINITY;
        const float nm = active ? fmaxf(m[i][hf], tm) : m[i][hf];
        alpha[i][hf] = active ? (m[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[i][hf] - nm)) : 1.0f;
        if (i == hh) {
          float p[2];
          for (int e = 0; e < 2; ++e) {
            const int64_t ki = first + kg * 8 + q * 2 + e;
            p[e] = active && key_ok(ki) ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
          }
          const int hr = i * 16 + hf * 8 + g, col = kg * 8 + q * 2;
          *reinterpret_cast<__nv_bfloat162*>(ps + narrow(hr, col >> 3) + (col & 7)) = __floats2bfloat162_rn(p[0], p[1]);
          const float s = quad_sum(p[0] + p[1]);
          if (q == 0) red[hr * 4 + kg] = s;
        }
        m[i][hf] = nm;
      }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 2);
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 3) == 0) stat[HB + t / 4] = v;
    }
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < 8; ++j)
        for (int e = 0; e < 4; ++e) o[i][j][e] = __fmul_rn(o[i][j][e], alpha[i][e / 2]);
#pragma unroll
    for (int k16 = 0; k16 < KT; k16 += 16) {
      uint32_t a[MT][4];
      for (int i = 0; i < MT; ++i) ldm4<false>(a[i], ps + narrow(i * 16 + (lane & 15), (k16 >> 3) + (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kv + wide<LW>(k16 + (lane & 15), ((warp * 64 + j * 8) >> 3) + (lane >> 4)));
        for (int i = 0; i < MT; ++i) {
          glm_router::mma16816(o[i][j], a[i], b);
          glm_router::mma16816(o[i][j + 1], a[i], b + 2);
        }
      }
    }
    __syncthreads();
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + i * 16 + hf * 8 + g]);
    if (tile + 2 < tiles) load_kv(tile + 2);
    commit();
  }
  for (int i = 0; i < MT; ++i)
    for (int e = 0; e < 4; ++e) {
      const int64_t hd = h0 + i * 16 + g + (e / 2) * 8;
      if (hd >= heads) continue;
      const int64_t base = (c * rows + r) * heads + hd;
      for (int j = 0; j < 8; ++j) po[base * LW + warp * 64 + j * 8 + q * 2 + e % 2] = o[i][j][e];
      if (warp == 0 && q == 0 && e % 2 == 0) {
        pm[base] = m[i][e / 2];
        pl[base] = l[i][e / 2];
      }
    }
}

}  // namespace glm_attn
