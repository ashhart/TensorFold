// Hy4-flash FITQ 2.0 CUDA device tables, FWHT, and 16-code trellis/plain8 decoders (c8/fq3 + c7/fq2p5 fast paths).
#pragma once
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace hy4_fitq2 {

struct ExpertDesc {
  uint64_t gate_w;
  uint64_t gate_s;
  uint64_t gate_os;
  uint64_t up_w;
  uint64_t up_s;
  uint64_t up_os;
  uint64_t down_w;
  uint64_t down_s;
  uint64_t down_os;
  float unit_g;
  float unit_u;
  float unit_d;
  uint32_t codes_g_u_d;  // b0=code_g, b1=code_u, b2=code_d (0..14 trellis, 15 plain8)
  uint32_t rot_log2;     // b0=log2(rot_out_g), b1=log2(rot_out_u), b2=log2(rot_in_d), b3=log2(rot_out_d)
  uint32_t pair_offset;
  uint32_t count;
  uint32_t pad0;
};
static_assert(sizeof(ExpertDesc) == 104, "hy4_fitq2::ExpertDesc ABI size mismatch");

__device__ __constant__ uint32_t kWords[15] = {4u,  6u,  8u,  10u, 12u, 14u, 16u, 20u,
                                               24u, 28u, 32u, 36u, 40u, 44u, 48u};
__device__ __constant__ uint32_t kWc[15] = {4u,  6u,  8u,  10u, 12u, 14u, 16u, 20u,
                                            16u, 12u, 16u, 20u, 16u, 12u, 16u};
__device__ __constant__ uint32_t kKs[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
__device__ __constant__ uint32_t kFbits[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
__device__ __constant__ uint32_t kSc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
__device__ __constant__ uint32_t kDelta[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
__device__ __constant__ float kCentre[16] = {1.5f,  1.0f,  7.5f,  15.0f,  15.0f,  15.0f,  22.5f,  22.5f,
                                             19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f};
__device__ __constant__ uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t sign_bit(const uint32_t* s, uint32_t i) { return (s[i >> 5] >> (i & 31u)) & 1u; }
__device__ __forceinline__ float apply_sign(float x, uint32_t s) { return s ? -x : x; }
__device__ __forceinline__ uint32_t nib(uint32_t u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
__device__ __forceinline__ float scale_row(float acc, uint32_t code, float unit, float s_row) {
  return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);
}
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

// Fast 128-point Sylvester FWHT across 128 threads (5 warp shuffles + 3 barriers).
__device__ __forceinline__ float fwht128(float v, float* sm, uint32_t tid) {
#pragma unroll
  for (uint32_t h = 1u; h < 32u; h <<= 1) {
    const float mate = __shfl_xor_sync(0xffffffffu, v, (int)h);
    v = ((tid & h) == 0u) ? (v + mate) : (mate - v);
  }
  sm[tid] = v;
  __syncthreads();
  const float m32 = sm[tid ^ 32u];
  v = ((tid & 32u) == 0u) ? (v + m32) : (m32 - v);
  __syncthreads();
  sm[tid] = v;
  __syncthreads();
  const float m64 = sm[tid ^ 64u];
  return ((tid & 64u) == 0u) ? (v + m64) : (m64 - v);
}

// General power-of-2 FWHT in shared memory over block_n elements in sub-blocks of rot (rot <= block_n <= 512).
__device__ __forceinline__ void fwht_subblocks(float* sm, uint32_t block_n, uint32_t rot, uint32_t tid,
                                               uint32_t nthreads) {
  if (rot <= 1u) return;
  const uint32_t half_total = block_n >> 1;
  const uint32_t rot_half = rot >> 1;
  for (uint32_t h = 1u; h < rot; h <<= 1) {
    for (uint32_t p = tid; p < half_total; p += nthreads) {
      const uint32_t blk = p / rot_half;
      const uint32_t lp = p - blk * rot_half;
      const uint32_t j = blk * rot + 2u * h * (lp / h) + (lp % h);
      const float a = sm[j];
      const float c = sm[j + h];
      sm[j] = a + c;
      sm[j + h] = a - c;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ uint32_t warp_excl_sum(uint32_t v, uint32_t lane) {
  uint32_t s = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, s, d);
    if (lane >= (uint32_t)d) s += n;
  }
  return s - v;
}

__device__ __forceinline__ uint32_t win_dev(const uint32_t* tile, uint32_t wc, uint32_t end) {
  const uint32_t nbits = wc << 5;
  const uint32_t b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
  const uint32_t j = b >> 5;
  const uint32_t r = b & 31u;
  const uint32_t a = tile[j];
  if (r == 0u) return a;
  const uint32_t j1 = (j + 1u == wc) ? 0u : (j + 1u);
  return __funnelshift_l(tile[j1], a, r);
}

__device__ __forceinline__ uint32_t fine_dev(const uint32_t* fine, uint32_t t, uint32_t fbits) {
  if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
  if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
  if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  const uint32_t g = 3u * (t >> 3);
  const uint32_t u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
  switch (t & 7u) {
    case 0u: return u0 & 0x07070707u;
    case 1u: return (u0 >> 3) & 0x07070707u;
    case 2u: return u1 & 0x07070707u;
    case 3u: return (u1 >> 3) & 0x07070707u;
    case 4u: return u2 & 0x07070707u;
    case 5u: return (u2 >> 3) & 0x07070707u;
    case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }
}

__device__ __forceinline__ uint4 decode_rare(const uint32_t* tile, uint32_t code, uint32_t rn) {
  const uint32_t wc = kWc[code];
  const uint32_t ks = kKs[code];
  if (code >= 5u) {
    const uint32_t fbits = kFbits[code];
    const uint32_t sc = kSc[code];
    const uint32_t delta = kDelta[code];
    const bool mask24 = (code == 9u || code == 13u);
    const bool is_q2 = (code == 5u || code == 8u || code == 9u);
    const bool is_q4 = (code == 14u);
    const uint32_t* fine = tile + wc;
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
      const uint32_t t = 4u * rn + s;
      uint32_t x = win_dev(tile, wc, (t + 1u) * ks);
      if (mask24) x &= 0x00FFFFFFu;
      uint32_t c = nib(x * kK0[t & 3u]);
      if (!is_q2) {
        const uint32_t b = x * kK1[t & 3u];
        c += is_q4 ? nib(b) : (b & 0x0F0F0F0Fu);
      }
      const uint32_t v = (fbits != 0u) ? (sc * c + delta * fine_dev(fine, t, fbits)) : c;
      if (s == 0u) o0 = v;
      else if (s == 1u) o1 = v;
      else if (s == 2u) o2 = v;
      else o3 = v;
    }
    return make_uint4(o0, o1, o2, o3);
  }
  if (code <= 1u) {
    const uint32_t t = rn;
    const uint32_t a = win_dev(tile, wc, (t + 1u) * ks) * kK0[t & 3u];
    const uint32_t u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
    return make_uint4(u & 0x03030303u, (u >> 2) & 0x03030303u, (u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u);
  }
  const uint32_t t0 = 2u * rn, t1 = t0 + 1u;
  const uint32_t x0 = win_dev(tile, wc, (t0 + 1u) * ks);
  const uint32_t a0 = x0 * kK0[t0 & 3u];
  const uint32_t x1 = win_dev(tile, wc, (t1 + 1u) * ks);
  const uint32_t a1 = x1 * kK0[t1 & 3u];
  return make_uint4((code == 2u) ? (a0 & 0x0F0F0F0Fu) : nib(a0),
                    (code == 2u) ? ((a0 >> 4) & 0x0F0F0F0Fu) : nib(x0 * kK1[t0 & 3u]),
                    (code == 2u) ? (a1 & 0x0F0F0F0Fu) : nib(a1),
                    (code == 2u) ? ((a1 >> 4) & 0x0F0F0F0Fu) : nib(x1 * kK1[t1 & 3u]));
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

// Coalesced zero-branch warp-shuffle fq2p5 (code 7: wc=20, ks=10, L=32, fam=q3) decoder.
__device__ __forceinline__ uint32_t pick_c7(uint32_t w_lo, uint32_t w_hi, int sh_lo, int sh_hi, bool is_lo) {
  const uint32_t a = __shfl_sync(0xffffffffu, w_lo, sh_lo);
  const uint32_t b = __shfl_sync(0xffffffffu, w_hi, sh_hi);
  return is_lo ? a : b;
}

__device__ __forceinline__ uint4 decode_c7_words(uint32_t w_lo, uint32_t w_hi, int sh0_lo, int sh0_hi, bool lo0,
                                                 int sh1_lo, int sh1_hi, bool lo1, int sh2_lo, int sh2_hi, bool lo2,
                                                 uint32_t r0) {
  const uint32_t w0 = pick_c7(w_lo, w_hi, sh0_lo, sh0_hi, lo0);
  const uint32_t w1 = pick_c7(w_lo, w_hi, sh1_lo, sh1_hi, lo1);
  const uint32_t w2 = pick_c7(w_lo, w_hi, sh2_lo, sh2_hi, lo2);
  const uint32_t v0 = __funnelshift_l(w1, w0, r0);
  const uint32_t v1 = __funnelshift_l(w2, w1, r0);
  const uint32_t x1 = __funnelshift_l(v1, v0, 10u);
  const uint32_t x2 = __funnelshift_l(v1, v0, 20u);
  const uint32_t x3 = __funnelshift_l(v1, v0, 30u);
  return make_uint4(nib(v0 * kK0[0]) + ((v0 * kK1[0]) & 0x0F0F0F0Fu),
                    nib(x1 * kK0[1]) + ((x1 * kK1[1]) & 0x0F0F0F0Fu),
                    nib(x2 * kK0[2]) + ((x2 * kK1[2]) & 0x0F0F0F0Fu),
                    nib(x3 * kK0[3]) + ((x3 * kK1[3]) & 0x0F0F0F0Fu));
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

__device__ __forceinline__ float dot4_u8_f32(uint32_t w, float c, float4 x, float acc) {
  acc = __fmaf_rn((float)(w & 0xFFu) - c, x.x, acc);
  acc = __fmaf_rn((float)((w >> 8) & 0xFFu) - c, x.y, acc);
  acc = __fmaf_rn((float)((w >> 16) & 0xFFu) - c, x.z, acc);
  acc = __fmaf_rn((float)(w >> 24) - c, x.w, acc);
  return acc;
}

__device__ __forceinline__ float dot16_f32(uint4 q, float c, const float* __restrict__ xp, float acc) {
  const float4* x4 = reinterpret_cast<const float4*>(xp);
  acc = dot4_u8_f32(q.x, c, x4[0], acc);
  acc = dot4_u8_f32(q.y, c, x4[1], acc);
  acc = dot4_u8_f32(q.z, c, x4[2], acc);
  acc = dot4_u8_f32(q.w, c, x4[3], acc);
  return acc;
}

}  // namespace hy4_fitq2
