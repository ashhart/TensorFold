// Ling-3.3 FITQ 2.0 row loader (fq2p5 fast path) and rotation scale over common/fitq2_codes.cuh.
#pragma once
#include "common/fitq2_codes.cuh"

namespace ling_fitq2 {

using namespace fitq2_codes;

__device__ __forceinline__ float inv_sqrt_pow2(uint32_t b) {
  if (b == 128u) return 0.08838834764831845f;
  if (b == 256u) return 0.0625f;
  if (b == 512u) return 0.04419417382415922f;
  if (b == 64u) return 0.125f;
  if (b == 32u) return 0.1767766952966369f;
  if (b == 16u) return 0.25f;
  return rsqrtf((float)b);
}

__device__ __forceinline__ uint4 load_row16_any(const uint8_t* wb, uint32_t code, uint32_t n_dim, uint32_t k_dim,
                                                uint32_t tk, uint32_t tile_n, uint32_t tid) {
  const uint32_t rn = tid & 15u;
  if (code == 15u) {
    return *reinterpret_cast<const uint4*>(wb + ((size_t)((tile_n << 4) + rn) * k_dim + (size_t)tk * 16u));
  }
  if (code == 7u) {
    const uint32_t half_base = tid & 16u;
    const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t)tk * (n_dim >> 4) + tile_n) * 20u;
    const uint32_t w_lo = gt[rn];
    const uint32_t w_hi = (rn < 4u) ? gt[16u + rn] : 0u;
    const uint32_t b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
    const uint32_t j0 = b0 >> 5, r0 = b0 & 31u;
    const uint32_t j1 = (j0 == 19u) ? 0u : (j0 + 1u);
    const uint32_t j2 = (j1 == 19u) ? 0u : (j1 + 1u);
    return decode_c7_words(w_lo, w_hi, (int)(half_base | (j0 & 15u)), (int)(half_base | (j0 & 3u)), j0 < 16u,
                           (int)(half_base | (j1 & 15u)), (int)(half_base | (j1 & 3u)), j1 < 16u,
                           (int)(half_base | (j2 & 15u)), (int)(half_base | (j2 & 3u)), j2 < 16u, r0);
  }
  const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t)tk * (n_dim >> 4) + tile_n) * kWords[code];
  return decode_rare(gt, code, rn);
}

}  // namespace ling_fitq2
