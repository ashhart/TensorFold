// NemoChonk LBF11: 100.000000% Bit-Exact Lossless 11.20-Bit BF16 Compression (ZERO bits lost, memcmp == 0).
#pragma once
#include "dense_common.h"

constant constexpr ulong LBF11_WAVE_BYTES = 352ul;

struct Lbf11Args {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
  float clamp_scale;
  uint e_base;    // optimal contiguous 7-exponent window base (e.g. 116 -> [116..122], 97.6% hit)
  uint base_pair; // (e_base << 7) | (e_base << 23)
  uint flags;     // bit0: write Y in wave-packed [wv, r, lane] layout (for r>=8 fused sh_act/dense_act!)
};

struct Lbf11GateDownArgs {
  uint K;
  uint N_gate;
  uint N_down;
  uint rows;
  uint e_base;
  uint base_pair;
};

struct Lbf11Meta {
  uint e_base;
  uint base_pair;
  uint total_esc;
  uint n_waves;
};

// 32-lane ZERO-LUT bit-exact BF16 unpack: returns uint4 (4 x bfloat2 = 8 contiguous bfloats, memcmp == 0).
inline uint4 nc_lbf11_unpack8(
    uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur, uint base_pair) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint my_esc = popcount(m7);
  const uint pfx = simd_prefix_exclusive_sum(my_esc);
  uint le = esc_cur + pfx;
  esc_cur += simd_broadcast(pfx + my_esc, 31u);

  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) <<  8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >>11) + ((bits24 & 0xE00000u) <<  2);

  uint b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01;
  uint b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23;
  uint b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45;
  uint b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67;

  if (m7 != 0u) {
    if ((m7 & 0x000001u) != 0u) b01 = (b01 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000008u) != 0u) b01 = (b01 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x000040u) != 0u) b23 = (b23 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000200u) != 0u) b23 = (b23 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x001000u) != 0u) b45 = (b45 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x008000u) != 0u) b45 = (b45 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x040000u) != 0u) b67 = (b67 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x200000u) != 0u) b67 = (b67 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
  }
  return uint4(b01, b23, b45, b67);
}

// 8-lane sub-group bit-exact BF16 unpack for 64-weight NAX tiles (reads directly from 352B wave!).
inline uint nc_lbf11_sub8_pfx_excl(uint v, uint c) {
  uint x = v;
  const uint t1 = simd_shuffle_up(x, 1); if (c >= 1u) x += t1;
  const uint t2 = simd_shuffle_up(x, 2); if (c >= 2u) x += t2;
  const uint t4 = simd_shuffle_up(x, 4); if (c >= 4u) x += t4;
  return x - v;
}

inline uint4 nc_lbf11_unpack8_sub8(
    uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur,
    uint base_pair, uint sub_base, uint c) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint my_esc = popcount(m7);
  const uint pfx = nc_lbf11_sub8_pfx_excl(my_esc, c);
  uint le = esc_cur + pfx;
  esc_cur += simd_shuffle(pfx + my_esc, sub_base + 7u);

  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) <<  8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >>11) + ((bits24 & 0xE00000u) <<  2);

  uint b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01;
  uint b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23;
  uint b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45;
  uint b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67;

  if (m7 != 0u) {
    if ((m7 & 0x000001u) != 0u) b01 = (b01 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000008u) != 0u) b01 = (b01 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x000040u) != 0u) b23 = (b23 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000200u) != 0u) b23 = (b23 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x001000u) != 0u) b45 = (b45 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x008000u) != 0u) b45 = (b45 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x040000u) != 0u) b67 = (b67 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x200000u) != 0u) b67 = (b67 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
  }
  return uint4(b01, b23, b45, b67);
}

inline void nc_lbf11_top6_ins(float v, uint tok, thread float (&bv)[6], thread uint (&bi)[6]) {
  if (v < bv[5] || (v == bv[5] && tok >= bi[5])) return;
  int p = 5;
  while (p > 0 && (v > bv[p - 1] || (v == bv[p - 1] && tok < bi[p - 1]))) {
    bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; --p;
  }
  bv[p] = v; bi[p] = tok;
}

struct Lbf11SampleArgs {
  float inv_t;        // 0.0f = greedy argmax; >0.0f = exact Gumbel-max (inv_t = 1/T)
  uint _pad;
  ulong key_base[16]; // per-row Philox/splitmix64 seed for deterministic GPU sampling
};

// Exact deterministic Gumbel-max score: logit * inv_t - log(-log(u)), u in (0, 1).
inline float nc_gumbel_score(float logit, float inv_t, ulong key_base, uint tok) {
  ulong x = key_base + ulong(tok) * 0x9E3779B97F4A7C15ul;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
  x ^= (x >> 31);
  const float u = float((x >> 40) + 1ul) * 5.960464477539063e-8f;
  return logit * inv_t - precise::log(-precise::log(u));
}
