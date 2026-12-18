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
