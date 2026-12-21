// Fused V=262,144 affine-4 lm_head + Gemma 4 softcap + argmax (zero logit buffer write/read, 0-ULP bit-exact).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "act_round.cuh"
#include "common/qmm_frag.cuh"

namespace tf_gemma4_head {

using namespace qmm_frag;

constexpr uint32_t INVALID = 0xffffffffu;

struct PartPick {
  float val;
  uint32_t token;
  uint32_t nonfinite;
};

struct Pick {
  uint32_t token;
  uint32_t nonfinite;
};

__device__ __forceinline__ void acc_pick(float v, uint32_t id, float& bv, uint32_t& bid, uint32_t& mask) {
  if (!isfinite(v)) {
    mask |= isnan(v) ? 1u : (v > 0.0f ? 2u : 4u);
  } else if (bid == INVALID || v > bv || (v == bv && id < bid)) {
    bv = v;
    bid = id;
  }
}

__device__ __forceinline__ void merge_pick(float ov, uint32_t oid, uint32_t om, float& bv, uint32_t& bid,
                                           uint32_t& mask) {
  mask |= om;
  if (oid != INVALID && (bid == INVALID || ov > bv || (ov == bv && oid < bid))) {
    bv = ov;
    bid = oid;
  }
}

using HeadTile = LaneTile<64, 16, 64, 1, 4, 8>;

}  // namespace tf_gemma4_head

// Stage 1: persistent 64-col affine-4 GEMV + bf16 softcap + per-CTA argmax (sk=1 exact group_kernel arithmetic).
extern "C" __global__ void __launch_bounds__(128)
tf_gemma4_head_argmax_part(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs,
                           const uint32_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
                           const __nv_bfloat16* __restrict__ biases, tf_gemma4_head::PartPick* __restrict__ parts,
                           int M, int N, int K, int npad, float cap) {
  using T = tf_gemma4_head::HeadTile;
  using namespace qmm_frag;
  constexpr int GS = 64, BN = 64, STAGES = 8, NT = T::NT;
  extern __shared__ __align__(128) unsigned char buf[];
  const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5, row = lane >> 2;
  const int KG = K / GS, tiles = (N + BN - 1) / BN;
  const int mine = tiles > static_cast<int>(blockIdx.x)
                       ? (tiles - 1 - static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x) + 1
                       : 0;
  const int items = mine * KG;
  auto stage = [&](int s) { return buf + s * T::STAGE; };
  const int rows = min(16, M);
  constexpr int TILE_BYTES = 64 * GS / 2;
  constexpr int XC = (16 * T::CHUNKS + T::THREADS - 1) / T::THREADS;
  constexpr int WC = (T::W / 16 + T::THREADS - 1) / T::THREADS;
  constexpr int SC = (2 * T::S / 16 + T::THREADS - 1) / T::THREADS;
  const __nv_bfloat16* xsrc[XC];
  size_t woff[WC];
  int soff[SC], xdst[XC], wdst[WC], sdst[SC];
  bool xok[XC], wok[WC], sok[SC], sbias[SC];
#pragma unroll
  for (int j = 0; j < XC; ++j) {
    const int c = tid + j * T::THREADS, r = c / T::CHUNKS, ch = c % T::CHUNKS;
    xok[j] = c < 16 * T::CHUNKS && r < rows;
    xsrc[j] = x + static_cast<size_t>(min(r, rows - 1)) * K + ch * 8;
    xdst[j] = r * T::ROW + swz<T::CHUNKS>(r, ch) * 16;
  }
#pragma unroll
  for (int j = 0; j < WC; ++j) {
    const int c = tid + j * T::THREADS, t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
    wok[j] = c < T::W / 16;
    woff[j] = static_cast<size_t>(t) * KG * TILE_BYTES + off * 16;
    wdst[j] = T::X + c * 16;
  }
#pragma unroll
  for (int j = 0; j < SC; ++j) {
    const int c = tid + j * T::THREADS, which = c / (T::S / 16), off = c % (T::S / 16);
    sok[j] = c < 2 * (T::S / 16);
    sbias[j] = which;
    soff[j] = off * 8;
    sdst[j] = T::X + T::W + which * T::S + off * 16;
  }
  const bool xsok = tid < rows;
  const float* xssrc = xs + static_cast<size_t>(min(tid, rows - 1)) * KG;
  auto tile_of_item = [&](int i) { return static_cast<int>(blockIdx.x) + (i / KG) * static_cast<int>(gridDim.x); };
  auto load_x = [&](int s, int i) {
    const int g = i % KG;
    unsigned char* p = stage(s);
#pragma unroll
    for (int j = 0; j < XC; ++j)
      if (xok[j]) cp16(p + xdst[j], xsrc[j] + g * GS);
    if (xsok) cp4(p + T::X + T::W + 2 * T::S + tid * 4, xssrc + g);
  };
  auto load_w = [&](int s, int i) {
    const int g = i % KG, n0 = tile_of_item(i) * BN;
    unsigned char* p = stage(s);
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w) +
                              static_cast<size_t>(n0 / 64) * KG * TILE_BYTES + (n0 % 64) * GS / 2;
#pragma unroll
    for (int j = 0; j < WC; ++j)
      if (wok[j]) cp16(p + wdst[j], wb + woff[j] + static_cast<size_t>(g) * TILE_BYTES);
#pragma unroll
    for (int j = 0; j < SC; ++j)
      if (sok[j]) cp16(p + sdst[j], (sbias[j] ? biases : scales) + n0 + soff[j] + static_cast<size_t>(g) * npad);
  };
  uint32_t mask_n;
  asm volatile("mov.b32 %0, 0x000F000F;\n" : "=r"(mask_n));
  for (int c = tid; c < 16 * T::CHUNKS; c += T::THREADS)
    if (c / T::CHUNKS >= rows)
#pragma unroll
      for (int s = 0; s < STAGES; ++s)
        *reinterpret_cast<uint4*>(stage(s) + c / T::CHUNKS * T::ROW + c % T::CHUNKS * 16) = uint4{};
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < items) load_w(s, s);
    commit();
  }
  grid_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < items) load_x(s, s);
    commit();
  }
  grid_launch();
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
  float bv[2] = {-INFINITY, -INFINITY};
  uint32_t bid[2] = {tf_gemma4_head::INVALID, tf_gemma4_head::INVALID};
  uint32_t nf[2] = {0u, 0u};
  for (int it = 0; it < items; ++it) {
    wait<STAGES - 2>();
    __syncthreads();
    const int next = it + STAGES - 1;
    if (next < items) {
      load_x(next % STAGES, next);
      load_w(next % STAGES, next);
    }
    commit();
    const unsigned char* p = stage(it % STAGES);
    const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
    const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(p + T::X + T::W);
    const float* px = reinterpret_cast<const float*>(p + T::X + T::W + 2 * T::S);
    uint32_t words[NT][GS / 32];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int v = 0; v < GS / 32; ++v) words[j][v] = pw[((wn * NT + j) * 32 + lane) * (GS / 32) + v];
    float d[NT][4];
#pragma unroll
    for (int kt = 0; kt < GS / 16; ++kt) {
      uint32_t a[4];
      const int r = (lane & 7) + ((lane >> 3) & 1) * 8, ch = kt * 2 + (lane >> 4);
      ldmatrix4(a, p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint32_t b0 = pairm(words[j][kt / 2], (kt & 1) * 8, mask_n);
        const uint32_t b1 = pairm(words[j][kt / 2], (kt & 1) * 8 + 4, mask_n);
        if (kt == 0) mma0(d[j], a, b0, b1);
        else mma(d[j], a, b0, b1);
      }
    }
    const float xv[2] = {px[row], px[row + 8]};
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int col = wn * (BN / 4) + j * 8 + (lane & 3) * 2;
      const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(ps + col);
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(ps + BN + col);
      const float sv[2] = {__low2float(s2), __high2float(s2)};
      const float bv2[2] = {__low2float(b2), __high2float(b2)};
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[j][e] = __fmaf_rn(xv[e >> 1], bv2[e & 1], __fmaf_rn(d[j][e], sv[e & 1], acc[j][e]));
    }
    if (it % KG == KG - 1) {
      const int n0 = tile_of_item(it) * BN;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int col0 = n0 + wn * (BN / 4) + j * 8 + (lane & 3) * 2;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (row + h * 8 < rows) {
            if (col0 < N) {
              const float v0 = tf_act_round::bf(
                  tf_act_round::softcap(tf_act_round::bf(acc[j][2 * h]), cap, tf_act_round::SOFTCAP_ALL));
              tf_gemma4_head::acc_pick(v0, static_cast<uint32_t>(col0), bv[h], bid[h], nf[h]);
            }
            if (col0 + 1 < N) {
              const float v1 = tf_act_round::bf(
                  tf_act_round::softcap(tf_act_round::bf(acc[j][2 * h + 1]), cap, tf_act_round::SOFTCAP_ALL));
              tf_gemma4_head::acc_pick(v1, static_cast<uint32_t>(col0 + 1), bv[h], bid[h], nf[h]);
            }
          }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
      }
    }
  }
  wait<0>();
  __syncthreads();
  tf_gemma4_head::PartPick* sp = reinterpret_cast<tf_gemma4_head::PartPick*>(buf);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float v = bv[h];
    uint32_t id = bid[h], fm = nf[h];
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const uint32_t oid = __shfl_xor_sync(0xffffffffu, id, off);
      const uint32_t om = __shfl_xor_sync(0xffffffffu, fm, off);
      tf_gemma4_head::merge_pick(ov, oid, om, v, id, fm);
    }
    if ((lane & 3) == 0) sp[wn * 16 + row + h * 8] = {v, id, fm};
  }
  __syncthreads();
  if (tid < rows) {
    float v = -INFINITY;
    uint32_t id = tf_gemma4_head::INVALID, fm = 0u;
#pragma unroll
    for (int w_i = 0; w_i < 4; ++w_i) {
      const tf_gemma4_head::PartPick pp = sp[w_i * 16 + tid];
      tf_gemma4_head::merge_pick(pp.val, pp.token, pp.nonfinite, v, id, fm);
    }
    parts[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = {v, id, fm};
  }
}

// Stage 2: reduce per-CTA PartPick partials into final Pick (token, nonfinite), one block per row.
extern "C" __global__ void __launch_bounds__(256)
tf_gemma4_head_argmax_reduce(const tf_gemma4_head::PartPick* __restrict__ parts, tf_gemma4_head::Pick* __restrict__ picks,
                             int num_parts) {
  __shared__ float vals[256];
  __shared__ uint32_t ids[256], masks[256];
  const int row = blockIdx.x, lane = threadIdx.x;
  float bv = -INFINITY;
  uint32_t bid = tf_gemma4_head::INVALID, fm = 0u;
  const tf_gemma4_head::PartPick* src = parts + static_cast<size_t>(row) * num_parts;
  for (int i = lane; i < num_parts; i += 256) {
    const tf_gemma4_head::PartPick pp = src[i];
    tf_gemma4_head::merge_pick(pp.val, pp.token, pp.nonfinite, bv, bid, fm);
  }
  vals[lane] = bv;
  ids[lane] = bid;
  masks[lane] = fm;
  __syncthreads();
  for (int step = 128; step > 0; step >>= 1) {
    if (lane < step) {
      tf_gemma4_head::merge_pick(vals[lane + step], ids[lane + step], masks[lane + step], vals[lane], ids[lane],
                                 masks[lane]);
    }
    __syncthreads();
  }
  if (lane == 0) picks[row] = {masks[0] != 0u ? tf_gemma4_head::INVALID : ids[0], masks[0]};
}
