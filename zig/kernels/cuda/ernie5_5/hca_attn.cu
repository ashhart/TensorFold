// ERNIE 5.5's HCA attention: core's chunk tiles over 512-wide q and keys (a key row is its value), as listed per row.
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/mla.cuh"

// 16 heads a block, a row's listed keys 512 a chunk, partials (o, m, l) for mla's tf_mla_merge_sink; wide_smem<16>.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_hca_chunks(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                          const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                          float scale, int sparse, const int* pt, int64_t pstep) {
  glm_attn::chunks_wide<16>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, pstep);
}

namespace ernie55a {
using namespace glm_attn;

// chunks_wide<16> over one row's listed keys (at most CH), to the tile of its last key, then merge_sink's sum.
__device__ void rows16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* tok, const int* cnt, const float* sinks,
                       __nv_bfloat16* out, int64_t rows, int64_t heads, int64_t w, float scale) {
  constexpr int HB = 16, KW = LW;
  extern __shared__ __align__(16) unsigned char smem_rows[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem_rows);
  __nv_bfloat16* kvs = qs + HB * KW;
  __nv_bfloat16* ps = kvs + 2 * KT * KW;
  float* red = reinterpret_cast<float*>(ps + HB * KT);
  float* stat = red + HB * 4;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int kg = warp & 3, hh = warp >> 2;
  const int64_t r = blockIdx.x, h0 = (int64_t)blockIdx.y * HB;
  const int n = cnt[r], tiles = (n + KT - 1) / KT;
  auto load_kv = [&](int tile) {
    __nv_bfloat16* dst = kvs + (tile & 1) * KT * KW;
    for (int idx = t; idx < KT * (KW / 8); idx += blockDim.x) {
      const int key = idx / (KW / 8), u = idx % (KW / 8), ki = tile * KT + key;
      const bool ok = ki < n;
      const int64_t src = ok ? (int64_t)tok[r * w + ki] : 0;
      cp16(dst + wide<KW>(key, u), lc + src * KW + u * 8, ok);
    }
  };
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[j][e] = 0.0f;
  if (tiles > 0) {
    for (int idx = t; idx < HB * (KW / 8); idx += blockDim.x) {
      const int hd = idx / (KW / 8), u = idx % (KW / 8);
      const bool ok = h0 + hd < heads;
      cp16(qs + wide<KW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * KW + u * 8, ok);
    }
    load_kv(0);
    commit();
    if (tiles > 1) {
      load_kv(1);
      commit();
    }
  }
  for (int tile = 0; tile < tiles; ++tile) {
    if (tile + 1 < tiles) wait<1>();
    else wait<0>();
    __syncthreads();
    const __nv_bfloat16* kv = kvs + (tile & 1) * KT * KW;
    const int first = tile * KT;
    float sc[4];
    if (hh == 0) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
      for (int kk = 0; kk < KW; kk += 32) {
        uint32_t a0[4], a1[4], b[4];
        ldm4<false>(a0, qs + wide<KW>(lane & 15, (kk >> 3) + (lane >> 4)));
        ldm4<false>(a1, qs + wide<KW>(lane & 15, ((kk + 16) >> 3) + (lane >> 4)));
        ldm4<false>(b, kv + wide<KW>(kg * 8 + (lane & 7), (kk >> 3) + (lane >> 3)));
        glm_router::mma16816(acc, a0, b);
        glm_router::mma16816(acc, a1, b + 2);
      }
      for (int e = 0; e < 2; ++e) {
        const bool ok = first + kg * 8 + q * 2 + e < n;
        sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(hf * 8 + g) * 4 + kg] = mx;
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
    float alpha[2];
    for (int hf = 0; hf < 2; ++hf) {
      const float tm = stat[hf * 8 + g];
      const bool active = tm != -INFINITY;
      const float nm = active ? fmaxf(m[hf], tm) : m[hf];
      alpha[hf] = active ? (m[hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[hf] - nm)) : 1.0f;
      if (hh == 0) {
        float p[2];
        for (int e = 0; e < 2; ++e) {
          const bool ok = first + kg * 8 + q * 2 + e < n;
          p[e] = active && ok ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
        }
        const int hr = hf * 8 + g, col = kg * 8 + q * 2;
        *reinterpret_cast<__nv_bfloat162*>(ps + narrow(hr, col >> 3) + (col & 7)) = __floats2bfloat162_rn(p[0], p[1]);
        const float s = quad_sum(p[0] + p[1]);
        if (q == 0) red[hr * 4 + kg] = s;
      }
      m[hf] = nm;
    }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 2);
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 3) == 0) stat[HB + t / 4] = v;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[j][e] = __fmul_rn(o[j][e], alpha[e / 2]);
#pragma unroll
    for (int k16 = 0; k16 < KT; k16 += 16) {
      uint32_t a[4];
      ldm4<false>(a, ps + narrow(lane & 15, (k16 >> 3) + (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kv + wide<KW>(k16 + (lane & 15), ((warp * 64 + j * 8) >> 3) + (lane >> 4)));
        glm_router::mma16816(o[j], a, b);
        glm_router::mma16816(o[j + 1], a, b + 2);
      }
    }
    __syncthreads();
    for (int hf = 0; hf < 2; ++hf) l[hf] = __fmaf_rn(l[hf], alpha[hf], stat[HB + hf * 8 + g]);
    if (tile + 2 < tiles) load_kv(tile + 2);
    commit();
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int64_t hd = h0 + g + hf * 8;
    if (hd >= heads) continue;
    const float sink = sinks[hd], top = fmaxf(sink, m[hf]), p = expf(m[hf] - top);
    const float denom = __fmaf_rn(l[hf], p, expf(sink - top));
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        out[(r * heads + hd) * LW + warp * 64 + j * 8 + q * 2 + e] =
            __float2bfloat16_rn(__fmaf_rn(o[j][hf * 2 + e], p, 0.0f) / denom);
  }
}

}  // namespace ernie55a

// tf_ernie55_hca_chunks and tf_mla_merge_sink at once, for lists of at most 512 keys: bf16 out [rows][heads][512].
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_hca_rows(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* tok, const int* cnt, const float* sinks,
                        __nv_bfloat16* out, int64_t rows, int64_t heads, int64_t w, float scale) {
  ernie55a::rows16(qa, lc, tok, cnt, sinks, out, rows, heads, w, scale);
}
