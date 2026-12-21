// Shared structs and fast parallel-half2 MXFP4 dot/dequant helpers for NemoChonk routed experts.
#pragma once
#include "nc_common.h"

struct ExpertPtrs {
  device const uchar* w1p;
  device const uchar* w1s;
  device const uchar* w2p;
  device const uchar* w2s;
};

struct PlanArgs {
  uint pairs;
  uint experts;
  uint I;
  uint L;
};

struct XpArgs {
  uint K;
  uint N;
  uint topk;
  uint rows;
  float clamp_scale;
};

// Contiguous 16B-aligned Private-slab expert args (zero ExpertPtrs indirection, zero alignment branch).
struct XpSlabArgs {
  uint K;
  uint N;
  uint topk;
  uint rows;
  float clamp_scale;
  ulong w1p_stride;
  ulong w1s_stride;
  ulong w2p_stride;
  ulong w2s_stride;
};

constant constexpr uint NOWHERE = 0xFFFFFFFFu;
constant constexpr uint XP_TM = 32u;
constant constexpr uint XP_TM_P4 = 128u;

inline float nc_fp4_dot4_us(ushort u, float4 x, float acc) {
  const float2 f0 = nc_fp4_pair(u & 0xFFu);
  const float2 f1 = nc_fp4_pair(u >> 8);
  acc = fma(x.x, f0.x, acc); acc = fma(x.y, f0.y, acc);
  acc = fma(x.z, f1.x, acc); acc = fma(x.w, f1.y, acc);
  return acc;
}

// Bit-exact parallel half2 E2M1 decode for 4 bytes (8 weights, zero integer multiply).
inline float nc_xp_fp4_dot8(uint word, float4 xa, float4 xb, float acc) {
  const half2 h04 = as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12));
  const half2 h15 = as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8));
  const uint w8 = word >> 8;
  const half2 h26 = as_type<half2>(((w8 & 0x00070007u) << 9) | ((w8 & 0x00080008u) << 12));
  const half2 h37 = as_type<half2>(((w8 & 0x00700070u) << 5) | ((w8 & 0x00800080u) << 8));
  acc += dot(xa, float4(float(h04.x), float(h15.x), float(h26.x), float(h37.x)))
       + dot(xb, float4(float(h04.y), float(h15.y), float(h26.y), float(h37.y)));
  return acc;
}

inline void nc_xp_fp4_unpack8(uint word, thread float4& wa, thread float4& wb) {
  const half2 h04 = as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12));
  const half2 h15 = as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8));
  const uint w8 = word >> 8;
  const half2 h26 = as_type<half2>(((w8 & 0x00070007u) << 9) | ((w8 & 0x00080008u) << 12));
  const half2 h37 = as_type<half2>(((w8 & 0x00700070u) << 5) | ((w8 & 0x00800080u) << 8));
  wa = float4(float(h04.x), float(h15.x), float(h26.x), float(h37.x));
  wb = float4(float(h04.y), float(h15.y), float(h26.y), float(h37.y));
}

inline void nc_xp_fp4_dequant8_bf(uint word, float sc, threadgroup bfloat4& o0, threadgroup bfloat4& o1) {
  const half2 h04 = as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12));
  const half2 h15 = as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8));
  const uint w8 = word >> 8;
  const half2 h26 = as_type<half2>(((w8 & 0x00070007u) << 9) | ((w8 & 0x00080008u) << 12));
  const half2 h37 = as_type<half2>(((w8 & 0x00700070u) << 5) | ((w8 & 0x00800080u) << 8));
  o0 = bfloat4(bfloat(float(h04.x) * sc), bfloat(float(h15.x) * sc),
               bfloat(float(h26.x) * sc), bfloat(float(h37.x) * sc));
  o1 = bfloat4(bfloat(float(h04.y) * sc), bfloat(float(h15.y) * sc),
               bfloat(float(h26.y) * sc), bfloat(float(h37.y) * sc));
}

// Branchless 2-byte-aligned 32-weight MXFP4 dot from packed_ushort4 (safe on raw mmap shards).
inline float nc_fp4_dot32_us(device const uchar* wp16, device const uint4* xq) {
  const ushort4 a = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp16));
  const ushort4 b = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp16 + 8));
  float g = 0.0f;
  const uint w0 = uint(a.x) | (uint(a.y) << 16);
  const uint w1 = uint(a.z) | (uint(a.w) << 16);
  const uint w2 = uint(b.x) | (uint(b.y) << 16);
  const uint w3 = uint(b.z) | (uint(b.w) << 16);
  { const uint4 xv = xq[0]; g = nc_xp_fp4_dot8(w0, nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g); }
  { const uint4 xv = xq[1]; g = nc_xp_fp4_dot8(w1, nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g); }
  { const uint4 xv = xq[2]; g = nc_xp_fp4_dot8(w2, nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g); }
  { const uint4 xv = xq[3]; g = nc_xp_fp4_dot8(w3, nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g); }
  return g;
}

// 16-byte-aligned 32-weight MXFP4 dot (single uint4 load on 16B-aligned Private buffers).
inline float nc_fp4_dot32_u16(device const uchar* wp16, device const uint4* xq) {
  const uint4 q = *reinterpret_cast<device const uint4*>(wp16);
  float g = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    const uint4 xv = xq[j];
    g = nc_xp_fp4_dot8(q[j], nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g);
  }
  return g;
}

inline void nc_fp4_dot32_us_2r(device const uchar* wp0, device const uchar* wp1, device const uint4* xq,
                               thread float& g0, thread float& g1) {
  const ushort4 a0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp0));
  const ushort4 b0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp0 + 8));
  const ushort4 a1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp1));
  const ushort4 b1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp1 + 8));
  const uint q0[4] = { uint(a0.x)|(uint(a0.y)<<16), uint(a0.z)|(uint(a0.w)<<16),
                       uint(b0.x)|(uint(b0.y)<<16), uint(b0.z)|(uint(b0.w)<<16) };
  const uint q1[4] = { uint(a1.x)|(uint(a1.y)<<16), uint(a1.z)|(uint(a1.w)<<16),
                       uint(b1.x)|(uint(b1.y)<<16), uint(b1.z)|(uint(b1.w)<<16) };
  g0 = 0.0f; g1 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    const uint4 xv = xq[j];
    const float4 xa = nc_bf16x4(xv.xy), xb = nc_bf16x4(xv.zw);
    g0 = nc_xp_fp4_dot8(q0[j], xa, xb, g0);
    g1 = nc_xp_fp4_dot8(q1[j], xa, xb, g1);
  }
}

inline void nc_fp4_dot32_u16_2r(device const uchar* wp0, device const uchar* wp1, device const uint4* xq,
                                thread float& g0, thread float& g1) {
  const uint4 q0 = *reinterpret_cast<device const uint4*>(wp0);
  const uint4 q1 = *reinterpret_cast<device const uint4*>(wp1);
  g0 = 0.0f; g1 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    const uint4 xv = xq[j];
    const float4 xa = nc_bf16x4(xv.xy), xb = nc_bf16x4(xv.zw);
    g0 = nc_xp_fp4_dot8(q0[j], xa, xb, g0);
    g1 = nc_xp_fp4_dot8(q1[j], xa, xb, g1);
  }
}

template <int RN>
inline void nc_fp4_dot8_rn(uint word, device const bfloat* const thread (&xp)[RN], uint k_off, thread float (&grp)[RN]) {
  float4 wa, wb;
  nc_xp_fp4_unpack8(word, wa, wb);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const uint4 xv = *reinterpret_cast<device const uint4*>(xp[r] + k_off);
    grp[r] += dot(nc_bf16x4(xv.xy), wa) + dot(nc_bf16x4(xv.zw), wb);
  }
}

template <int RN>
inline void nc_fp4_dot32_us_rn(device const uchar* wp16, float sc,
                               device const bfloat* const thread (&xp)[RN], uint k0, thread float (&acc)[RN]) {
  const ushort4 a = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp16));
  const ushort4 b = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp16 + 8));
  float grp[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) grp[r] = 0.0f;
  nc_fp4_dot8_rn<RN>(uint(a.x) | (uint(a.y) << 16), xp, k0 + 0u,  grp);
  nc_fp4_dot8_rn<RN>(uint(a.z) | (uint(a.w) << 16), xp, k0 + 8u,  grp);
  nc_fp4_dot8_rn<RN>(uint(b.x) | (uint(b.y) << 16), xp, k0 + 16u, grp);
  nc_fp4_dot8_rn<RN>(uint(b.z) | (uint(b.w) << 16), xp, k0 + 24u, grp);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = fma(grp[r], sc, acc[r]);
}

template <int RN>
inline void nc_fp4_dot32_u16_rn(device const uchar* wp16, float sc,
                                device const bfloat* const thread (&xp)[RN], uint k0, thread float (&acc)[RN]) {
  const uint4 q = *reinterpret_cast<device const uint4*>(wp16);
  float grp[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) grp[r] = 0.0f;
  nc_fp4_dot8_rn<RN>(q.x, xp, k0 + 0u,  grp);
  nc_fp4_dot8_rn<RN>(q.y, xp, k0 + 8u,  grp);
  nc_fp4_dot8_rn<RN>(q.z, xp, k0 + 16u, grp);
  nc_fp4_dot8_rn<RN>(q.w, xp, k0 + 24u, grp);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = fma(grp[r], sc, acc[r]);
}

template <int RN>
inline void nc_fp4_dot8_seq_rn(uint word, device const bfloat* x0, uint K, uint k_off, thread float (&grp)[RN]) {
  float4 wa, wb;
  nc_xp_fp4_unpack8(word, wa, wb);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const uint4 xv = *reinterpret_cast<device const uint4*>(x0 + ulong(r) * K + k_off);
    grp[r] += dot(nc_bf16x4(xv.xy), wa) + dot(nc_bf16x4(xv.zw), wb);
  }
}

template <int RN>
inline void nc_fp4_dot32_u16_seq_rn(device const uchar* wp16, float sc, device const bfloat* x0,
                                    uint K, uint k0, thread float (&acc)[RN]) {
  const uint4 q = *reinterpret_cast<device const uint4*>(wp16);
  float grp[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) grp[r] = 0.0f;
  nc_fp4_dot8_seq_rn<RN>(q.x, x0, K, k0 + 0u,  grp);
  nc_fp4_dot8_seq_rn<RN>(q.y, x0, K, k0 + 8u,  grp);
  nc_fp4_dot8_seq_rn<RN>(q.z, x0, K, k0 + 16u, grp);
  nc_fp4_dot8_seq_rn<RN>(q.w, x0, K, k0 + 24u, grp);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = fma(grp[r], sc, acc[r]);
}

inline float nc_fp4_dot32_u16_tg(device const uchar* wp16, threadgroup const uint4* xq) {
  const uint4 q = *reinterpret_cast<device const uint4*>(wp16);
  float g = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    const uint4 xv = xq[j];
    g = nc_xp_fp4_dot8(q[j], nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g);
  }
  return g;
}

template <int RN>
inline void nc_fp4_dot32_u16_tg_rn(device const uchar* wp16, float sc,
                                   threadgroup const uint4* sm_x, uint k_u4, uint k_g4, thread float (&acc)[RN]) {
  const uint4 q = *reinterpret_cast<device const uint4*>(wp16);
  float grp[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) grp[r] = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    float4 wa, wb;
    nc_xp_fp4_unpack8(q[j], wa, wb);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RN; ++r) {
      const uint4 xv = sm_x[r * k_u4 + k_g4 + j];
      grp[r] += dot(nc_bf16x4(xv.xy), wa) + dot(nc_bf16x4(xv.zw), wb);
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = fma(grp[r], sc, acc[r]);
}

constant constexpr uint2 NC_E2M1_BF2_LUT[256] = {
  uint2(0x00000000u,0x00000000u), uint2(0x00000000u,0x00000001u), uint2(0x00000080u,0x00000001u), uint2(0x000000c0u,0x00000001u),
  uint2(0x00000100u,0x00000001u), uint2(0x00000140u,0x00000001u), uint2(0x00000180u,0x00000001u), uint2(0x000001c0u,0x00000001u),
  uint2(0x00008000u,0x00000000u), uint2(0x00008000u,0x00000001u), uint2(0x00008080u,0x00000001u), uint2(0x000080c0u,0x00000001u),
  uint2(0x00008100u,0x00000001u), uint2(0x00008140u,0x00000001u), uint2(0x00008180u,0x00000001u), uint2(0x000081c0u,0x00000001u),
  uint2(0x00000000u,0x00010000u), uint2(0x00000000u,0x00010001u), uint2(0x00000080u,0x00010001u), uint2(0x000000c0u,0x00010001u),
  uint2(0x00000100u,0x00010001u), uint2(0x00000140u,0x00010001u), uint2(0x00000180u,0x00010001u), uint2(0x000001c0u,0x00010001u),
  uint2(0x00008000u,0x00010000u), uint2(0x00008000u,0x00010001u), uint2(0x00008080u,0x00010001u), uint2(0x000080c0u,0x00010001u),
  uint2(0x00008100u,0x00010001u), uint2(0x00008140u,0x00010001u), uint2(0x00008180u,0x00010001u), uint2(0x000081c0u,0x00010001u),
  uint2(0x00800000u,0x00010000u), uint2(0x00800000u,0x00010001u), uint2(0x00800080u,0x00010001u), uint2(0x008000c0u,0x00010001u),
  uint2(0x00800100u,0x00010001u), uint2(0x00800140u,0x00010001u), uint2(0x00800180u,0x00010001u), uint2(0x008001c0u,0x00010001u),
  uint2(0x00808000u,0x00010000u), uint2(0x00808000u,0x00010001u), uint2(0x00808080u,0x00010001u), uint2(0x008080c0u,0x00010001u),
  uint2(0x00808100u,0x00010001u), uint2(0x00808140u,0x00010001u), uint2(0x00808180u,0x00010001u), uint2(0x008081c0u,0x00010001u),
  uint2(0x00c00000u,0x00010000u), uint2(0x00c00000u,0x00010001u), uint2(0x00c00080u,0x00010001u), uint2(0x00c000c0u,0x00010001u),
  uint2(0x00c00100u,0x00010001u), uint2(0x00c00140u,0x00010001u), uint2(0x00c00180u,0x00010001u), uint2(0x00c001c0u,0x00010001u),
  uint2(0x00c08000u,0x00010000u), uint2(0x00c08000u,0x00010001u), uint2(0x00c08080u,0x00010001u), uint2(0x00c080c0u,0x00010001u),
  uint2(0x00c08100u,0x00010001u), uint2(0x00c08140u,0x00010001u), uint2(0x00c08180u,0x00010001u), uint2(0x00c081c0u,0x00010001u),
  uint2(0x01000000u,0x00010000u), uint2(0x01000000u,0x00010001u), uint2(0x01000080u,0x00010001u), uint2(0x010000c0u,0x00010001u),
  uint2(0x01000100u,0x00010001u), uint2(0x01000140u,0x00010001u), uint2(0x01000180u,0x00010001u), uint2(0x010001c0u,0x00010001u),
  uint2(0x01008000u,0x00010000u), uint2(0x01008000u,0x00010001u), uint2(0x01008080u,0x00010001u), uint2(0x010080c0u,0x00010001u),
  uint2(0x01008100u,0x00010001u), uint2(0x01008140u,0x00010001u), uint2(0x01008180u,0x00010001u), uint2(0x010081c0u,0x00010001u),
  uint2(0x01400000u,0x00010000u), uint2(0x01400000u,0x00010001u), uint2(0x01400080u,0x00010001u), uint2(0x014000c0u,0x00010001u),
  uint2(0x01400100u,0x00010001u), uint2(0x01400140u,0x00010001u), uint2(0x01400180u,0x00010001u), uint2(0x014001c0u,0x00010001u),
  uint2(0x01408000u,0x00010000u), uint2(0x01408000u,0x00010001u), uint2(0x01408080u,0x00010001u), uint2(0x014080c0u,0x00010001u),
  uint2(0x01408100u,0x00010001u), uint2(0x01408140u,0x00010001u), uint2(0x01408180u,0x00010001u), uint2(0x014081c0u,0x00010001u),
  uint2(0x01800000u,0x00010000u), uint2(0x01800000u,0x00010001u), uint2(0x01800080u,0x00010001u), uint2(0x018000c0u,0x00010001u),
  uint2(0x01800100u,0x00010001u), uint2(0x01800140u,0x00010001u), uint2(0x01800180u,0x00010001u), uint2(0x018001c0u,0x00010001u),
  uint2(0x01808000u,0x00010000u), uint2(0x01808000u,0x00010001u), uint2(0x01808080u,0x00010001u), uint2(0x018080c0u,0x00010001u),
  uint2(0x01808100u,0x00010001u), uint2(0x01808140u,0x00010001u), uint2(0x01808180u,0x00010001u), uint2(0x018081c0u,0x00010001u),
  uint2(0x01c00000u,0x00010000u), uint2(0x01c00000u,0x00010001u), uint2(0x01c00080u,0x00010001u), uint2(0x01c000c0u,0x00010001u),
  uint2(0x01c00100u,0x00010001u), uint2(0x01c00140u,0x00010001u), uint2(0x01c00180u,0x00010001u), uint2(0x01c001c0u,0x00010001u),
  uint2(0x01c08000u,0x00010000u), uint2(0x01c08000u,0x00010001u), uint2(0x01c08080u,0x00010001u), uint2(0x01c080c0u,0x00010001u),
  uint2(0x01c08100u,0x00010001u), uint2(0x01c08140u,0x00010001u), uint2(0x01c08180u,0x00010001u), uint2(0x01c081c0u,0x00010001u),
  uint2(0x80000000u,0x00000000u), uint2(0x80000000u,0x00000001u), uint2(0x80000080u,0x00000001u), uint2(0x800000c0u,0x00000001u),
  uint2(0x80000100u,0x00000001u), uint2(0x80000140u,0x00000001u), uint2(0x80000180u,0x00000001u), uint2(0x800001c0u,0x00000001u),
  uint2(0x80008000u,0x00000000u), uint2(0x80008000u,0x00000001u), uint2(0x80008080u,0x00000001u), uint2(0x800080c0u,0x00000001u),
  uint2(0x80008100u,0x00000001u), uint2(0x80008140u,0x00000001u), uint2(0x80008180u,0x00000001u), uint2(0x800081c0u,0x00000001u),
  uint2(0x80000000u,0x00010000u), uint2(0x80000000u,0x00010001u), uint2(0x80000080u,0x00010001u), uint2(0x800000c0u,0x00010001u),
  uint2(0x80000100u,0x00010001u), uint2(0x80000140u,0x00010001u), uint2(0x80000180u,0x00010001u), uint2(0x800001c0u,0x00010001u),
  uint2(0x80008000u,0x00010000u), uint2(0x80008000u,0x00010001u), uint2(0x80008080u,0x00010001u), uint2(0x800080c0u,0x00010001u),
  uint2(0x80008100u,0x00010001u), uint2(0x80008140u,0x00010001u), uint2(0x80008180u,0x00010001u), uint2(0x800081c0u,0x00010001u),
  uint2(0x80800000u,0x00010000u), uint2(0x80800000u,0x00010001u), uint2(0x80800080u,0x00010001u), uint2(0x808000c0u,0x00010001u),
  uint2(0x80800100u,0x00010001u), uint2(0x80800140u,0x00010001u), uint2(0x80800180u,0x00010001u), uint2(0x808001c0u,0x00010001u),
  uint2(0x80808000u,0x00010000u), uint2(0x80808000u,0x00010001u), uint2(0x80808080u,0x00010001u), uint2(0x808080c0u,0x00010001u),
  uint2(0x80808100u,0x00010001u), uint2(0x80808140u,0x00010001u), uint2(0x80808180u,0x00010001u), uint2(0x808081c0u,0x00010001u),
  uint2(0x80c00000u,0x00010000u), uint2(0x80c00000u,0x00010001u), uint2(0x80c00080u,0x00010001u), uint2(0x80c000c0u,0x00010001u),
  uint2(0x80c00100u,0x00010001u), uint2(0x80c00140u,0x00010001u), uint2(0x80c00180u,0x00010001u), uint2(0x80c001c0u,0x00010001u),
  uint2(0x80c08000u,0x00010000u), uint2(0x80c08000u,0x00010001u), uint2(0x80c08080u,0x00010001u), uint2(0x80c080c0u,0x00010001u),
  uint2(0x80c08100u,0x00010001u), uint2(0x80c08140u,0x00010001u), uint2(0x80c08180u,0x00010001u), uint2(0x80c081c0u,0x00010001u),
  uint2(0x81000000u,0x00010000u), uint2(0x81000000u,0x00010001u), uint2(0x81000080u,0x00010001u), uint2(0x810000c0u,0x00010001u),
  uint2(0x81000100u,0x00010001u), uint2(0x81000140u,0x00010001u), uint2(0x81000180u,0x00010001u), uint2(0x810001c0u,0x00010001u),
  uint2(0x81008000u,0x00010000u), uint2(0x81008000u,0x00010001u), uint2(0x81008080u,0x00010001u), uint2(0x810080c0u,0x00010001u),
  uint2(0x81008100u,0x00010001u), uint2(0x81008140u,0x00010001u), uint2(0x81008180u,0x00010001u), uint2(0x810081c0u,0x00010001u),
  uint2(0x81400000u,0x00010000u), uint2(0x81400000u,0x00010001u), uint2(0x81400080u,0x00010001u), uint2(0x814000c0u,0x00010001u),
  uint2(0x81400100u,0x00010001u), uint2(0x81400140u,0x00010001u), uint2(0x81400180u,0x00010001u), uint2(0x814001c0u,0x00010001u),
  uint2(0x81408000u,0x00010000u), uint2(0x81408000u,0x00010001u), uint2(0x81408080u,0x00010001u), uint2(0x814080c0u,0x00010001u),
  uint2(0x81408100u,0x00010001u), uint2(0x81408140u,0x00010001u), uint2(0x81408180u,0x00010001u), uint2(0x814081c0u,0x00010001u),
  uint2(0x81800000u,0x00010000u), uint2(0x81800000u,0x00010001u), uint2(0x81800080u,0x00010001u), uint2(0x818000c0u,0x00010001u),
  uint2(0x81800100u,0x00010001u), uint2(0x81800140u,0x00010001u), uint2(0x81800180u,0x00010001u), uint2(0x818001c0u,0x00010001u),
  uint2(0x81808000u,0x00010000u), uint2(0x81808000u,0x00010001u), uint2(0x81808080u,0x00010001u), uint2(0x818080c0u,0x00010001u),
  uint2(0x81808100u,0x00010001u), uint2(0x81808140u,0x00010001u), uint2(0x81808180u,0x00010001u), uint2(0x818081c0u,0x00010001u),
  uint2(0x81c00000u,0x00010000u), uint2(0x81c00000u,0x00010001u), uint2(0x81c00080u,0x00010001u), uint2(0x81c000c0u,0x00010001u),
  uint2(0x81c00100u,0x00010001u), uint2(0x81c00140u,0x00010001u), uint2(0x81c00180u,0x00010001u), uint2(0x81c001c0u,0x00010001u),
  uint2(0x81c08000u,0x00010000u), uint2(0x81c08000u,0x00010001u), uint2(0x81c08080u,0x00010001u), uint2(0x81c080c0u,0x00010001u),
  uint2(0x81c08100u,0x00010001u), uint2(0x81c08140u,0x00010001u), uint2(0x81c08180u,0x00010001u), uint2(0x81c081c0u,0x00010001u),
};

// 0-ULP bit-exact integer E2M1->BF16 dequant (32 weights -> 4 uint4 TGSM stores, zero FP/half ops!).
inline void nc_xp_fp4_dequant32_bf_fast(uint4 q, uchar e, threadgroup bfloat* dst_bf) {
  if (e >= 2u && e <= 252u) {
    const uint eb = (uint(e) - 1u) << 7;
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst_bf);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint w = q[j];
      const uint2 t0 = NC_E2M1_BF2_LUT[w & 0xFFu];
      const uint2 t1 = NC_E2M1_BF2_LUT[(w >> 8) & 0xFFu];
      const uint2 t2 = NC_E2M1_BF2_LUT[(w >> 16) & 0xFFu];
      const uint2 t3 = NC_E2M1_BF2_LUT[w >> 24];
      d4[j] = uint4(t0.x + eb * t0.y, t1.x + eb * t1.y, t2.x + eb * t2.y, t3.x + eb * t3.y);
    }
    return;
  }
  const float sc = nc_e8m0_fp4(e);
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(dst_bf);
  nc_xp_fp4_dequant8_bf(q.x, sc, dst[0], dst[1]);
  nc_xp_fp4_dequant8_bf(q.y, sc, dst[2], dst[3]);
  nc_xp_fp4_dequant8_bf(q.z, sc, dst[4], dst[5]);
  nc_xp_fp4_dequant8_bf(q.w, sc, dst[6], dst[7]);
}

// Per-expert metadata for experimental c4x2 compacted MXFP4 routed experts (48 bytes).
struct CompMeta {
  uint live_I;
  uint n_ch4;
  uint w2_row_bytes;
  uint g_lut_off;
  ulong w1p_off;
  ulong w1s_off;
  ulong w2p_off;
  ulong w2s_off;
};

template <int RN>
inline void nc_w1_comp_1r_run(device const bfloat* const thread (&xp)[RN], device const uchar* wp, device const uchar* ws,
                              device bfloat* act, uint groups, uint N, uint first_r0, uint n, uint c, float cs) {
  float acc[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = 0.0f;
  if (c < groups) {
    uint4 q = *reinterpret_cast<device const uint4*>(wp + c * 16u);
    uchar sc = ws[c];
    for (uint g = c; g < groups; g += 8u) {
      uint4 nq = q; uchar nsc = sc;
      if (g + 8u < groups) { nq = *reinterpret_cast<device const uint4*>(wp + (g + 8u) * 16u); nsc = ws[g + 8u]; }
      const float s = nc_e8m0_fp4(sc);
      float ga[RN];
      #pragma clang loop unroll(full)
      for (int r = 0; r < RN; ++r) ga[r] = 0.0f;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        float4 wa, wb; nc_xp_fp4_unpack8(q[j], wa, wb);
        const uint k_off = (g << 5) + (j << 3);
        #pragma clang loop unroll(full)
        for (int r = 0; r < RN; ++r) {
          const uint4 xv = *reinterpret_cast<device const uint4*>(xp[r] + k_off);
          ga[r] += dot(nc_bf16x4(xv.xy), wa) + dot(nc_bf16x4(xv.zw), wb);
        }
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < RN; ++r) acc[r] = fma(ga[r], s, acc[r]);
      q = nq; sc = nsc;
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const float v = nc_tree8(acc[r]);
    if (c == 0u) act[ulong(first_r0 + uint(r)) * N + n] = bfloat(nc_clamped_relu2(v, cs));
  }
}
