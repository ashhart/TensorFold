// Shared FITQ 2.0 Fq2p5 MoE finish and Metal 4 NAX unpack helpers for NemoChonk.
#pragma once
#include "exl3_common.h"

inline void nc_xp_fq2_finish(thread float (&v)[4], uint lane, const device float* svh_f32, uint base) {
  float s[4];
  for (uint j = 0u; j < 4u; ++j) {
    s[j] = svh_f32[base + lane + 32u * j];
    v[j] *= fabs(s[j]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    v[j] *= copysign(0.08838834764831845f, s[j]);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct NcXpFq2Raw2 {
  uint2 a0, a1;
  uint2 b0, b1;
};

struct NcXpFq2Raw1 {
  uint2 a0, a1;
};

inline uint nc_xp_fq2_k0(uint t) {
  const uint lo = 0u - (t & 1u);
  const uint hi = 0u - ((t >> 1u) & 1u);
  const uint A = 0xA4B0A0D3u, B = 0x56A38BFBu, C = 0x67BC822Du, D = 0xED744423u;
  return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}

inline uint nc_xp_fq2_k1(uint t) {
  const uint lo = 0u - (t & 1u);
  const uint hi = 0u - ((t >> 1u) & 1u);
  const uint A = 0xCA260199u, B = 0xE0A3BAE7u, C = 0x30541CA5u, D = 0x6764AA37u;
  return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}

inline void nc_xp_fq2_k2p5_idx(uint hx, uint hy, thread uint& p0, thread uint& p1,
                               thread uint& rs, thread bool& turned0) {
  const uint t0 = 4u * hy + (hx >> 2u);
  const uint fb = (t0 * 10u + 618u) % 640u;
  const uint w0 = fb >> 5u;
  const uint w1 = (w0 + 1u == 20u) ? 0u : (w0 + 1u);
  const uint q0 = (w0 < 10u) ? (2u * w0) : (2u * (w0 - 10u) + 1u);
  const uint q1 = (w1 < 10u) ? (2u * w1) : (2u * (w1 - 10u) + 1u);
  p0 = q0 & ~1u;
  p1 = q1 & ~1u;
  turned0 = (q0 & 1u) != 0u;
  rs = 32u - (fb & 31u);
}

inline void nc_xp_fq2_pref2_k2p5(const device uint* t0, uint p0, uint p1, thread NcXpFq2Raw2& r) {
  const device uint* t1 = t0 + 20u;
  r.a0 = *(const device uint2*)(t0 + p0);
  r.a1 = *(const device uint2*)(t0 + p1);
  r.b0 = *(const device uint2*)(t1 + p0);
  r.b1 = *(const device uint2*)(t1 + p1);
}

inline void nc_xp_fq2_pref1_k2p5(const device uint* t0, uint p0, uint p1, thread NcXpFq2Raw1& r) {
  r.a0 = *(const device uint2*)(t0 + p0);
  r.a1 = *(const device uint2*)(t0 + p1);
}

template <typename R>
inline void nc_xp_fq2_unpack2_k2p5(NcXpFq2Raw2 r, uint rs, bool turned0, uint k0, uint k1, thread R& right) {
  const uint aw0_lo = turned0 ? r.a0.y : r.a0.x;
  const uint aw0_hi = turned0 ? r.a0.x : r.a0.y;
  const uint ax_lo = uint(as_type<ulong>(uint2(r.a1.x, aw0_lo)) >> rs);
  const uint ax_hi = uint(as_type<ulong>(uint2(r.a1.y, aw0_hi)) >> rs);
  const uint aA_lo = ax_lo * k0, aB_lo = ax_lo * k1;
  const uint aA_hi = ax_hi * k0, aB_hi = ax_hi * k1;
  const uint aq_lo = (aA_lo - 15u * ((aA_lo >> 4u) & 0x0F0F0F0Fu)) + (aB_lo & 0x0F0F0F0Fu);
  const uint aq_hi = (aA_hi - 15u * ((aA_hi >> 4u) & 0x0F0F0F0Fu)) + (aB_hi & 0x0F0F0F0Fu);
  const half4 ah0 = half4(as_type<uchar4>(aq_lo)) - half(22.5h);
  const half4 ah1 = half4(as_type<uchar4>(aq_hi)) - half(22.5h);

  const uint bw0_lo = turned0 ? r.b0.y : r.b0.x;
  const uint bw0_hi = turned0 ? r.b0.x : r.b0.y;
  const uint bx_lo = uint(as_type<ulong>(uint2(r.b1.x, bw0_lo)) >> rs);
  const uint bx_hi = uint(as_type<ulong>(uint2(r.b1.y, bw0_hi)) >> rs);
  const uint bA_lo = bx_lo * k0, bB_lo = bx_lo * k1;
  const uint bA_hi = bx_hi * k0, bB_hi = bx_hi * k1;
  const uint bq_lo = (bA_lo - 15u * ((bA_lo >> 4u) & 0x0F0F0F0Fu)) + (bB_lo & 0x0F0F0F0Fu);
  const uint bq_hi = (bA_hi - 15u * ((bA_hi >> 4u) & 0x0F0F0F0Fu)) + (bB_hi & 0x0F0F0F0Fu);
  const half4 bh0 = half4(as_type<uchar4>(bq_lo)) - half(22.5h);
  const half4 bh1 = half4(as_type<uchar4>(bq_hi)) - half(22.5h);

  right[0]  = ah0[0]; right[1]  = ah0[1]; right[2]  = ah0[2]; right[3]  = ah0[3];
  right[4]  = ah1[0]; right[5]  = ah1[1]; right[6]  = ah1[2]; right[7]  = ah1[3];
  right[8]  = bh0[0]; right[9]  = bh0[1]; right[10] = bh0[2]; right[11] = bh0[3];
  right[12] = bh1[0]; right[13] = bh1[1]; right[14] = bh1[2]; right[15] = bh1[3];
}

inline void nc_xp_fq2_unpack1_k2p5(NcXpFq2Raw1 r, uint rs, bool turned0, uint k0, uint k1, thread half (&w)[8]) {
  const uint aw0_lo = turned0 ? r.a0.y : r.a0.x;
  const uint aw0_hi = turned0 ? r.a0.x : r.a0.y;
  const uint ax_lo = uint(as_type<ulong>(uint2(r.a1.x, aw0_lo)) >> rs);
  const uint ax_hi = uint(as_type<ulong>(uint2(r.a1.y, aw0_hi)) >> rs);
  const uint aA_lo = ax_lo * k0, aB_lo = ax_lo * k1;
  const uint aA_hi = ax_hi * k0, aB_hi = ax_hi * k1;
  const uint aq_lo = (aA_lo - 15u * ((aA_lo >> 4u) & 0x0F0F0F0Fu)) + (aB_lo & 0x0F0F0F0Fu);
  const uint aq_hi = (aA_hi - 15u * ((aA_hi >> 4u) & 0x0F0F0F0Fu)) + (aB_hi & 0x0F0F0F0Fu);
  const half4 ah0 = half4(as_type<uchar4>(aq_lo)) - half(22.5h);
  const half4 ah1 = half4(as_type<uchar4>(aq_hi)) - half(22.5h);
  w[0] = ah0[0]; w[1] = ah0[1]; w[2] = ah0[2]; w[3] = ah0[3];
  w[4] = ah1[0]; w[5] = ah1[1]; w[6] = ah1[2]; w[7] = ah1[3];
}

#endif
