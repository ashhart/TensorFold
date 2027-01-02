// Hy4-flash FITQ 2.0 row loader (fq3 + fq2p5 fast paths), SwiGLU and rotation scale over common/fitq2_codes.cuh.
#pragma once
#include "../common/fitq2_codes.cuh"

namespace hy4_fitq2 {

using namespace fitq2_codes;

__device__ __forceinline__ float inv_sqrt_pow2(uint32_t b) {
  if (b == 128u) return 0.08838834764831845f;
  if (b == 256u) return 0.0625f;
  if (b == 512u) return 0.04419417382415922f;
  if (b == 64u) return 0.125f;
  if (b == 32u) return 0.1767766952966369f;
  if (b == 16u) return 0.25f;
  if (b == 8u) return 0.3535533905932738f;
  if (b == 4u) return 0.5f;
  if (b == 2u) return 0.7071067811865475f;
  return 1.0f;
}

// Hy4 pre-SiLU clamped SwiGLU (matches tf_hy4_clipped_swiglu and exl3_experts.cu act_mode == 0).
__device__ __forceinline__ float hy4_swiglu(float vg, float vu, float limit) {
  float gv = rbf(vg);
  float uv = rbf(vu);
  if (limit > 0.0f) {
    if (gv > limit) gv = limit;
    if (uv > limit) uv = limit;
    else if (uv < -limit) uv = -limit;
  }
  const float ex = expf(-fabsf(gv));
  const float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
  return rbf(__fmul_rn(silu, uv));
}

// Coalesced zero-branch warp-shuffle fq3 (code 8: W=24, wc=16, fine=8, ks=8, fbits=1, delta=8, q2) decoder.
__device__ __forceinline__ uint4 decode_c8_words(uint32_t w_c, uint32_t f_raw, int sh_prev, int sh_fine, bool hi_nib) {
  const uint32_t w0 = __shfl_sync(0xffffffffu, w_c, sh_prev);
  const uint32_t fw = __shfl_sync(0xffffffffu, f_raw, sh_fine);
  const uint32_t fv = hi_nib ? (fw >> 4) : fw;
  const uint32_t x0 = __funnelshift_l(w_c, w0, 8u);
  const uint32_t x1 = __funnelshift_l(w_c, w0, 16u);
  const uint32_t x2 = __funnelshift_l(w_c, w0, 24u);
  return make_uint4(nib(x0 * kK0[0]) + ((fv & 0x01010101u) << 3),
                    nib(x1 * kK0[1]) + ((fv & 0x02020202u) << 2),
                    nib(x2 * kK0[2]) + ((fv & 0x04040404u) << 1),
                    nib(w_c * kK0[3]) + (fv & 0x08080808u));
}

__device__ __forceinline__ uint4 load_row16_any(const uint8_t* wb, uint32_t code, uint32_t n_dim, uint32_t k_dim,
                                                uint32_t tk, uint32_t tile_n, uint32_t tid) {
  const uint32_t rn = tid & 15u;
  if (code == 15u) {
    return *reinterpret_cast<const uint4*>(wb + ((size_t)((tile_n << 4) + rn) * k_dim + (size_t)tk * 16u));
  }
  if (code == 8u) {
    const uint32_t half_base = tid & 16u;
    const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t)tk * (n_dim >> 4) + tile_n) * 24u;
    const uint32_t w_c = gt[rn];
    const uint32_t f_raw = (rn < 8u) ? gt[16u + rn] : 0u;
    return decode_c8_words(w_c, f_raw, (int)(half_base | ((rn + 15u) & 15u)), (int)(half_base | (rn >> 1)),
                           (rn & 1u) != 0u);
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

}  // namespace hy4_fitq2
