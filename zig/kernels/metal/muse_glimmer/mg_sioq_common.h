// Shared types, tables, and inline helpers for Muse Glimmer 1.5 SiOQ v0.9.8 Metal kernels.
#ifndef MG_SIOQ_COMMON_H
#define MG_SIOQ_COMMON_H

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
using namespace mpp::tensor_ops;
#endif

#ifndef HINT_UNROLL
#define HINT_UNROLL _Pragma("clang loop unroll(full)")
#endif

struct MgSioqV09GemmArgs {
  uint M;
  uint N;
  uint K;
  uint rate_q4;
};

inline float mg_sioq_half_simd_sum_f(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float2 mg_sioq_half_simd_sum2_f(float2 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float4 mg_sioq_half_simd_sum4_f(float4 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline void mg_sioq_fwht128_exact_simd4(thread float4& v, uint lane) {
  { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
  { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
  { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
  { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
  #pragma unroll
  for (uint m = 1u; m <= 16u; m <<= 1u) {
    const bool hi = (lane & m) != 0u;
    const float4 p = simd_shuffle_xor(v, ushort(m));
    v = hi ? (p - v) : (v + p);
  }
  constexpr float inv_sqrt128 = 0.088388347648318443f;
  v *= inv_sqrt128;
}

struct MgSioqQuantArgs {
  uint M;
  uint K;
  uint x_stride;
  uint flags; // bit 0: use_rot (signs + FWHT-128), bit 1: blk128 (1=I8_BLK128, 0=I8_ROT)
};

struct MgSioqCastArgs {
  uint M;
  uint N;
  uint y_stride;
  uint pad;
};

struct MgSioqHsq4Args {
  uint M;
  uint N;
  uint K;
  uint blk128; // 0 = I8_ROT (per-row scale), 1 = I8_BLK128 (per-128 block scale)
};

struct MgSioqDequantArgs {
  uint row0;
  uint want_rows;
  uint total_N;
  uint K;
  uint use_rot; // 0 = ROT_NONE, 1 = inverse FWHT-128 + rot_signs
};

// Exact 16x16 = 256-byte lookup table for HSQ4_GAUSS_G16 matching sioq_hsq4_gauss_g16_to_i8 bit-for-bit: MG_SIOQ_HSQ4_
constant int8_t MG_SIOQ_HSQ4_G16_TAB[256] = {
  -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
  -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
  -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
  -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
  -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
  -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
  -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
  -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
  -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
  -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
  -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
  -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

struct MgSioqQuantBatchArgs {
  uint M;
  uint K;
  uint x_stride;
  uint n_targets;     // 1..4
  uint flags[4];      // bit 0: use_rot, bit 1: blk128, bit 2: skip (reuse earlier slot)
  uint act_i8_off[4]; // byte offset into act_i8
  uint act_sc_off[4]; // byte offset into act_scales (4-byte aligned)
};

struct MgSioqGemmBf16Args {
  uint M;
  uint N;
  uint K;
  uint y_stride;
};

struct MgSioqQkvgArgs {
  uint M;
  uint K;
  uint kind[4];       // 1 = HI6_LUT64, 2 = HSQ4_GAUSS_G16
  uint blk128[4];     // 0 = I8_ROT, 1 = I8_BLK128
  uint N[4];
  uint y_stride[4];
  uint act_i8_off[4]; // byte offset into act_i8
  uint act_sc_off[4]; // byte offset into act_scales
  uint tg_end[4];     // cumulative threadgroup end index per slot
};

struct MgSioqKvgPrefillArgs {
  uint M;
  uint K;
  uint N[3];
  uint y_stride[3];
  uint act_i8_off[3];
  uint act_sc_off[3];
  uint tg_end[3];     // cumulative BN=64 threadgroup end index per slot (k, v, g)
};

struct MgSioqGuSwigluArgs {
  uint M;
  uint N;
  uint K;
  uint y_stride;
  uint g_act_i8_off;
  uint g_act_sc_off;
  uint u_act_i8_off;
  uint u_act_sc_off;
};

inline void mg_sioq_hsq4_g16_unpack8_f4(
    uint32_t w32,
    const constant int8_t* rl,
    thread float4& w0,
    thread float4& w1) {
  w0 = float4(
      float(rl[(w32 >>  0u) & 0x0Fu]),
      float(rl[(w32 >>  4u) & 0x0Fu]),
      float(rl[(w32 >>  8u) & 0x0Fu]),
      float(rl[(w32 >> 12u) & 0x0Fu]));
  w1 = float4(
      float(rl[(w32 >> 16u) & 0x0Fu]),
      float(rl[(w32 >> 20u) & 0x0Fu]),
      float(rl[(w32 >> 24u) & 0x0Fu]),
      float(rl[(w32 >> 28u) & 0x0Fu]));
}

// Matches core/sioq_hi6_lut64.metal; kept local to avoid re-including its [[kernel]] entrypoints.
inline void mg_sioq_hi6_lut64_unpack_f4(
    const device int8_t* lut,
    uint32_t l32,
    uint32_t h16,
    thread float4& w0,
    thread float4& w1) {
  w0 = float4(
      float(lut[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)]),
      float(lut[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)]),
      float(lut[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)]),
      float(lut[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]));
  w1 = float4(
      float(lut[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)]),
      float(lut[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)]),
      float(lut[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)]),
      float(lut[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]));
}

inline void mg_sioq_load_a_tile32x32(
    const device int8_t* act_i8,
    threadgroup half*    dst_a,
    uint                 row0,
    uint                 M,
    uint                 K,
    uint                 k_off,
    uint                 tid) {
  const uint ar_loc = tid >> 2u;         // 0..31
  const uint ac_loc = (tid & 3u) << 3u;  // 0, 8, 16, 24
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst_a + ar_loc * 32u + ac_loc);
  if (row0 + ar_loc < M) {
    const uint2 u = *reinterpret_cast<const device uint2*>(
        act_i8 + size_t(row0 + ar_loc) * K + k_off + ac_loc);
    d4[0] = half4(as_type<char4>(u.x));
    d4[1] = half4(as_type<char4>(u.y));
  } else {
    d4[0] = half4(0.0h);
    d4[1] = half4(0.0h);
  }
}

inline void mg_sioq_load_hi6_w_tile64x32(
    const device uint8_t*  codes,
    const threadgroup half* tg_lut,
    threadgroup half*      dst_w,
    uint                   col0,
    uint                   N,
    uint                   K,
    uint                   kb,
    uint                   sub,
    uint                   tid) {
  const uint wr_loc = tid >> 1u;  // 0..63
  const uint w_half = tid & 1u;   // 0 (cols 0..15), 1 (cols 16..31)
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst_w + wr_loc * 32u + w_half * 16u);
  if (col0 + wr_loc < N) {
    const uint lo_bytes = K >> 1u;
    const uint row_bytes = lo_bytes + (K >> 2u);
    const device uint8_t* lo_row = codes + size_t(col0 + wr_loc) * row_bytes;
    const device uint8_t* hi_row = lo_row + lo_bytes;
    const uint2 lq = *reinterpret_cast<const device uint2*>(
        lo_row + size_t(kb) * 64u + sub * 16u + w_half * 8u);
    const uint32_t hq = *reinterpret_cast<const device uint32_t*>(
        hi_row + size_t(kb) * 32u + sub * 8u + w_half * 4u);
    const uint32_t l0 = lq.x;
    const uint32_t h0 = hq & 0xFFFFu;
    const uint32_t l1 = lq.y;
    const uint32_t h1 = hq >> 16u;
    d4[0] = half4(
        tg_lut[((l0 >>  0u) & 15u) | (((h0 >>  0u) & 3u) << 4u)],
        tg_lut[((l0 >>  4u) & 15u) | (((h0 >>  2u) & 3u) << 4u)],
        tg_lut[((l0 >>  8u) & 15u) | (((h0 >>  4u) & 3u) << 4u)],
        tg_lut[((l0 >> 12u) & 15u) | (((h0 >>  6u) & 3u) << 4u)]);
    d4[1] = half4(
        tg_lut[((l0 >> 16u) & 15u) | (((h0 >>  8u) & 3u) << 4u)],
        tg_lut[((l0 >> 20u) & 15u) | (((h0 >> 10u) & 3u) << 4u)],
        tg_lut[((l0 >> 24u) & 15u) | (((h0 >> 12u) & 3u) << 4u)],
        tg_lut[((l0 >> 28u) & 15u) | (((h0 >> 14u) & 3u) << 4u)]);
    d4[2] = half4(
        tg_lut[((l1 >>  0u) & 15u) | (((h1 >>  0u) & 3u) << 4u)],
        tg_lut[((l1 >>  4u) & 15u) | (((h1 >>  2u) & 3u) << 4u)],
        tg_lut[((l1 >>  8u) & 15u) | (((h1 >>  4u) & 3u) << 4u)],
        tg_lut[((l1 >> 12u) & 15u) | (((h1 >>  6u) & 3u) << 4u)]);
    d4[3] = half4(
        tg_lut[((l1 >> 16u) & 15u) | (((h1 >>  8u) & 3u) << 4u)],
        tg_lut[((l1 >> 20u) & 15u) | (((h1 >> 10u) & 3u) << 4u)],
        tg_lut[((l1 >> 24u) & 15u) | (((h1 >> 12u) & 3u) << 4u)],
        tg_lut[((l1 >> 28u) & 15u) | (((h1 >> 14u) & 3u) << 4u)]);
  } else {
    d4[0] = half4(0.0h);
    d4[1] = half4(0.0h);
    d4[2] = half4(0.0h);
    d4[3] = half4(0.0h);
  }
}

inline void mg_sioq_load_hsq4_w_tile64x32(
    const device uint8_t*   codes,
    const device uint8_t*   sub_u4,
    const threadgroup half* tg_tab,
    threadgroup half*       dst_w,
    uint                    col0,
    uint                    N,
    uint                    K,
    uint                    kb,
    uint                    sub,
    uint                    tid) {
  const uint wr_loc = tid >> 1u;  // 0..63
  const uint w_half = tid & 1u;   // 0 (cols 0..15), 1 (cols 16..31)
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst_w + wr_loc * 32u + w_half * 16u);
  if (col0 + wr_loc < N) {
    const uint wr = col0 + wr_loc;
    const uint2 w64 = *reinterpret_cast<const device uint2*>(
        codes + size_t(wr) * (K >> 1u) + size_t(kb) * 64u + sub * 16u + w_half * 8u);
    const uint sb = uint(sub_u4[size_t(wr) * (K >> 5u) + size_t(kb) * 4u + sub]);
    const uint mg4 = (w_half != 0u) ? (sb >> 4u) : (sb & 0x0Fu);
    const threadgroup half* rl = tg_tab + (mg4 << 4u);
    const uint32_t w0 = w64.x;
    const uint32_t w1 = w64.y;
    d4[0] = half4(rl[(w0 >>  0u) & 15u], rl[(w0 >>  4u) & 15u], rl[(w0 >>  8u) & 15u], rl[(w0 >> 12u) & 15u]);
    d4[1] = half4(rl[(w0 >> 16u) & 15u], rl[(w0 >> 20u) & 15u], rl[(w0 >> 24u) & 15u], rl[(w0 >> 28u) & 15u]);
    d4[2] = half4(rl[(w1 >>  0u) & 15u], rl[(w1 >>  4u) & 15u], rl[(w1 >>  8u) & 15u], rl[(w1 >> 12u) & 15u]);
    d4[3] = half4(rl[(w1 >> 16u) & 15u], rl[(w1 >> 20u) & 15u], rl[(w1 >> 24u) & 15u], rl[(w1 >> 28u) & 15u]);
  } else {
    d4[0] = half4(0.0h);
    d4[1] = half4(0.0h);
    d4[2] = half4(0.0h);
    d4[3] = half4(0.0h);
  }
}

#endif // MG_SIOQ_COMMON_H
