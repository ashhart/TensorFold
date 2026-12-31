// Shared helpers for lossless exact-rounded FITQ 2.0 NemoChonk bridge shaders.
#pragma once
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#include "nc_common.h"
#include "../core/fitq2_decode.h"
#include "../core/fitq2_exact_math.h"

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

constant float NC_FQ2E_INV_SQRT128 = 0.08838834764831845f;

struct NcFq2eDesc {
  ulong w_off, s_off, sin_off, sout_off;
  uint slab_idx, pad;
};

struct NcFq2ePeel { uint col; float val; };
struct NcFq2eMeta {
  int e_cut;
  uint s4_flag;
  long sum_x;
  uint fb;
  uint pad;
};

struct NcFq2eArgs {
  uint m, n, k, code, slices, split_k, dst_stride, col_off;
  uint src_stride, has_si, has_so, out_f32;
  uint top_k, num_experts, grid_y, flags;
  float clamp_scale;
  uint pad0, pad1, pad2;
};

// Manual 2D L2 tile swizzle (band of gm_max m-tiles, n-major within a band).
inline uint2 nc_fq2e_swizzle_2d(uint2 t, uint2 tgs, uint gm_max) {
  const uint lin = t.y * tgs.x + t.x;
  const uint band_tiles = gm_max * tgs.x;
  const uint band = lin / band_tiles;
  const uint m_start = band * gm_max;
  const uint gm = min(gm_max, tgs.y - m_start);
  const uint rem = lin - band * band_tiles;
  const uint tn = rem / gm;
  const uint tm = m_start + (rem - tn * gm);
  return uint2(tn, tm);
}

inline uint nc_fq2e_ksub(uint code) {
  return uint(128 - (TF_FQ2_SPECS[code].centre256 >> 8)) * 0x01010101u;
}
inline uint nc_fq2e_swar_sub(uint q, uint ksub) {
  return ((q & 0x7F7F7F7Fu) + ksub) ^ ((~q) & 0x80808080u);
}
inline void nc_fq2e_fq5_even(uint w0, uint w1, thread uint& f0, thread uint& f1,
                             thread uint& f2, thread uint& f3) {
  f0 = w0 & 0x07070707u; f1 = (w0 >> 3u) & 0x07070707u;
  f2 = w1 & 0x07070707u; f3 = (w1 >> 3u) & 0x07070707u;
}
inline void nc_fq2e_fq5_odd(uint w0, uint w1, uint w2, thread uint& f0,
                            thread uint& f1, thread uint& f2, thread uint& f3) {
  f0 = w2 & 0x07070707u; f1 = (w2 >> 3u) & 0x07070707u;
  f2 = ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
  f3 = ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
}

template <uint CODE>
inline void nc_fq2e_ns_load(const device uint* t, uint r, uint prev_r, uint w3, uint p3,
                            uint pp3, uint sh3, uint gf5, bool odd5, uint f4_idx,
                            thread uint& hi, thread uint& lo, thread uint& pp,
                            thread uint& fa, thread uint& fb, thread uint& fc) {
  pp = 0u; fa = 0u; fb = 0u; fc = 0u;
  if (CODE == 9u) {
    hi = t[w3]; lo = t[p3]; pp = (sh3 == 24u) ? t[pp3] : 0u; fa = t[12u + r];
  } else if (CODE == 12u) {
    hi = t[r]; lo = t[prev_r];
    fa = t[16u + gf5]; fb = t[17u + gf5]; fc = odd5 ? t[18u + gf5] : 0u;
  } else {
    hi = t[r]; lo = t[prev_r];
    fa = t[f4_idx]; fb = t[f4_idx + 1u];
  }
}

template <uint CODE>
inline void nc_fq2e_ns_dec_u(uint hi, uint lo, uint pp, uint fa, uint fb, uint fc,
                             uint sh3, bool odd5, thread uint& u0, thread uint& u1,
                             thread uint& u2, thread uint& u3) {
  if (CODE == 9u) {
    const ulong comb = (ulong(lo) << 32u) | ulong(hi);
    const uint s0h = (sh3 == 24u) ? (pp << 22u) : 0u;
    const uint s0 = (uint(comb >> (sh3 + 18u)) | s0h) & 0xFFFFFFu;
    const uint s1 = uint(comb >> (sh3 + 12u)) & 0xFFFFFFu;
    const uint s2 = uint(comb >> (sh3 + 6u)) & 0xFFFFFFu;
    const uint s3 = uint(comb >> sh3) & 0xFFFFFFu;
    u0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((fa << 2u) & 0x0C0C0C0Cu);
    u1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + (fa & 0x0C0C0C0Cu);
    u2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((fa >> 2u) & 0x0C0C0C0Cu);
    u3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((fa >> 4u) & 0x0C0C0C0Cu);
  } else if (CODE == 12u) {
    const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
    const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
    uint f0, f1, f2, f3;
    if (odd5) nc_fq2e_fq5_odd(fa, fb, fc, f0, f1, f2, f3);
    else nc_fq2e_fq5_even(fa, fb, f0, f1, f2, f3);
    u0 = (tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu)) * 4u + 7u * f0;
    u1 = (tf_fq2_nib(s1 * TF_FQ2_K0[1]) + ((s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu)) * 4u + 7u * f1;
    u2 = (tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu)) * 4u + 7u * f2;
    u3 = (tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu)) * 4u + 7u * f3;
  } else {
    const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
    const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
    u0 = (tf_fq2_nib(s0 * TF_FQ2_K0[0]) + tf_fq2_nib(s0 * TF_FQ2_K1[0])) * 3u + (fa & 0x0F0F0F0Fu) * 4u;
    u1 = (tf_fq2_nib(s1 * TF_FQ2_K0[1]) + tf_fq2_nib(s1 * TF_FQ2_K1[1])) * 3u + ((fa >> 4u) & 0x0F0F0F0Fu) * 4u;
    u2 = (tf_fq2_nib(s2 * TF_FQ2_K0[2]) + tf_fq2_nib(s2 * TF_FQ2_K1[2])) * 3u + (fb & 0x0F0F0F0Fu) * 4u;
    u3 = (tf_fq2_nib(s3 * TF_FQ2_K0[3]) + tf_fq2_nib(s3 * TF_FQ2_K1[3])) * 3u + ((fb >> 4u) & 0x0F0F0F0Fu) * 4u;
  }
}

inline long nc_fq2e_simd_sum_i64(long v) {
  uint slo = uint(ulong(v)), shi = uint(ulong(v) >> 32u);
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const uint olo = simd_shuffle_xor(slo, off), ohi = simd_shuffle_xor(shi, off);
    const uint nlo = slo + olo;
    shi = shi + ohi + (nlo < slo ? 1u : 0u);
    slo = nlo;
  }
  return long(ulong(slo) | (ulong(shi) << 32u));
}

inline void nc_fq2e_store_out(device uchar* Y, ulong idx, float val,
                              const device uint* so, uint col, uint has_so, uint out_f32, uint flags = 0u) {
  if ((flags & 16u) != 0u) {
    reinterpret_cast<device float*>(Y)[idx] = val;
    return;
  }
  float v = val * NC_FQ2E_INV_SQRT128;
  if (has_so != 0u && ((so[col >> 5u] >> (col & 31u)) & 1u) != 0u) v = -v;
  if (out_f32 != 0u) reinterpret_cast<device float*>(Y)[idx] = v;
  else reinterpret_cast<device bfloat*>(Y)[idx] = bfloat(v);
}

inline float nc_fq2e_round_i64(long acc_raw, long sum_x, int ec, uint code, float s_row) {
  const int cfloor = TF_FQ2_SPECS[code].centre256 >> 8;
  const uint hc = uint((TF_FQ2_SPECS[code].centre256 >> 7) & 1);
  const long acc = acc_raw - long(cfloor) * sum_x;
  const long tx2 = 2l * acc - (hc != 0u ? sum_x : 0l);
  return fq2_exact_round_i64_to_f32(tx2, ec - 1, as_type<float>(TF_FQ2_SPECS[code].unit_bits), s_row);
}

inline uint nc_fq2e_unpack_one(const device uint* W, uint n_tiles, uint nt, uint r, uint col_in, uint code) {
  const uint kt = col_in >> 4u, elem = col_in & 15u;
  const uint prev_r = (r - 1u) & 15u, gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool odd5 = (r & 1u) != 0u;
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const device uint* tile = W + (ulong(kt) * n_tiles + nt) * TF_FQ2_SPECS[code].W;
  uint hi, lo, pp, fa, fbv, fc, u0, u1, u2, u3;
  if (code == 9u) {
    nc_fq2e_ns_load<9u>(tile, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, hi, lo, pp, fa, fbv, fc);
    nc_fq2e_ns_dec_u<9u>(hi, lo, pp, fa, 0u, 0u, sh3, false, u0, u1, u2, u3);
  } else if (code == 12u) {
    nc_fq2e_ns_load<12u>(tile, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
    nc_fq2e_ns_dec_u<12u>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
  } else {
    nc_fq2e_ns_load<14u>(tile, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
    nc_fq2e_ns_dec_u<14u>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
  }
  const uint uw = (elem < 4u) ? u0 : (elem < 8u) ? u1 : (elem < 12u) ? u2 : u3;
  return (uw >> ((elem & 3u) << 3u)) & 0xFFu;
}

inline void nc_fq2e_i128_add_i64_sh(thread ulong& hi, thread ulong& lo, long val, uint sh) {
  if (val == 0l) return;
  const bool neg = (val < 0l);
  const ulong mag = neg ? (0ul - ulong(val)) : ulong(val);
  const ulong plo = (sh == 0u) ? mag : (mag << sh);
  const ulong phi = (sh == 0u) ? 0ul : (mag >> (64u - sh));
  if (!neg) {
    const ulong nlo = lo + plo;
    hi += phi + (nlo < lo ? 1ul : 0ul);
    lo = nlo;
  } else {
    const ulong nlo = lo - plo;
    hi -= phi + (lo < plo ? 1ul : 0ul);
    lo = nlo;
  }
}

