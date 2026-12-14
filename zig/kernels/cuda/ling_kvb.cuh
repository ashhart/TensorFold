// Ling's MLA prompt keys and values from latent rows through kv_b's bf16 copies on tensor cores, in a fixed order.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"

namespace ling_kvb {

constexpr int LW = 512, BM = 128, BN = 128, BK = 32, STAGES = 3, KC = BK / 8;  // a tile's keys, columns, dims
constexpr int TILE = BM * KC;                                                   // uint4 a tile of keys or of weights

// Row r's 16-byte chunk c of a 64-byte row, swizzled so 8 rows of one chunk sit in 8 different bank groups.
__device__ __forceinline__ int sw(int r, int c) { return r * KC + (c ^ ((r >> 1) & 3)); }

}  // namespace ling_kvb

// out [n][heads][nope 128 | v 128] bf16 = lat [n][ld] (the first 512 dims) through wk, wv [heads][128][512] bf16.
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_kvb(const __nv_bfloat16* __restrict__ lat, const __nv_bfloat16* __restrict__ wk,
                const __nv_bfloat16* __restrict__ wv, __nv_bfloat16* __restrict__ out, int n, int ld, int heads) {
  using namespace ling_kvb;
  using qmm_frag::cp16z;
  using qmm_frag::ldmatrix4;
  using qmm_frag::mma;
  __shared__ uint4 smem[STAGES * 2 * TILE];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
  const int wm = warp % 4, wn = warp / 4, key0 = blockIdx.x * BM, h = blockIdx.y / 2;
  const __nv_bfloat16* w = (blockIdx.y & 1 ? wv : wk) + (int64_t)h * BN * LW;
  auto stage = [&](int kt, int slot) {
    uint4* as = smem + slot * 2 * TILE;
    uint4* bs = as + TILE;
#pragma unroll
    for (int i = threadIdx.x; i < 2 * TILE; i += 256) {
      const int t = i % TILE, r = t / KC, c = t % KC, d = kt * BK + c * 8;
      if (i < TILE) {
        const bool in = key0 + r < n;
        cp16z(as + sw(r, c), lat + (int64_t)(in ? key0 + r : 0) * ld + d, in);
      } else {
        cp16z(bs + sw(r, c), w + (int64_t)r * LW + d, true);
      }
    }
    qmm_frag::commit();
  };
  float acc[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
  constexpr int KT = LW / BK;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) stage(s, s);
  for (int kt = 0; kt < KT; ++kt) {
    qmm_frag::wait<STAGES - 2>();
    __syncthreads();
    if (kt + STAGES - 1 < KT) stage(kt + STAGES - 1, (kt + STAGES - 1) % STAGES);
    else qmm_frag::commit();  // an empty group keeps the wait count
    const uint4* as = smem + (kt % STAGES) * 2 * TILE;
    const uint4* bs = as + TILE;
#pragma unroll
    for (int k = 0; k < BK / 16; ++k) {
      uint32_t a[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) ldmatrix4(a[i], as + sw(wm * 32 + i * 16 + lane % 16, 2 * k + lane / 16));
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t b[4];
        ldmatrix4(b, bs + sw(wn * 64 + 8 * (nt + mt / 2) + lane % 8, 2 * k + mt % 2));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          mma(acc[i][nt], a[i], b[0], b[1]);
          mma(acc[i][nt + 1], a[i], b[2], b[3]);
        }
      }
    }
  }
  const int64_t row = (int64_t)heads * 256;
  const int col0 = h * 256 + (blockIdx.y & 1) * 128 + wn * 64 + 2 * qd;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r0 = key0 + wm * 32 + i * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + r0 * row + col0 + nt * 8);
      if (r0 < n) o[0] = __floats2bfloat162_rn(acc[i][nt][0], acc[i][nt][1]);
      if (r1 < n) o[4 * row] = __floats2bfloat162_rn(acc[i][nt][2], acc[i][nt][3]);  // 8 rows on: 4 x row pairs
    }
  }
}
