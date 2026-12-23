// GLM-5.4 (glm_loop) shared Metal helpers: exact OCP MXFP8 (E4M3FN + UE8M0) decode, BF16 loads, activations.
#pragma once
#include <metal_stdlib>
using namespace metal;

inline float gl_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
inline float gl_silu(float x) { return x * gl_sigmoid(x); }

inline float gl_gelu_exact(float x) {
  const float z = abs(x) * 0.7071067811865475f;
  const float t = 1.0f / (1.0f + 0.3275911f * z);
  const float poly =
      ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float erf_abs = 1.0f - poly * precise::exp(-(z * z));
  return 0.5f * x * (1.0f + ((x < 0.0f) ? -erf_abs : erf_abs));
}

// 2-byte-aligned 4-bf16 load (safe for arbitrary safetensors offsets).
inline float4 gl_load_bf4(device const bfloat* p) {
  const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
  return float4(float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)), float(as_type<bfloat>(u.z)),
                float(as_type<bfloat>(u.w)));
}

inline uchar4 gl_load_u4(device const uchar* p) {
  return uchar4(*reinterpret_cast<device const packed_uchar4*>(p));
}

// Alignment-safe 16-byte load: fast packed_uint4 when 4B-aligned, packed_ushort4 when 2B-aligned.
inline uint4 gl_load_u32x4(device const uchar* p) {
  if ((ulong(p) & 3u) == 0u) return uint4(*reinterpret_cast<device const packed_uint4*>(p));
  const uint2 lo = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(p)));
  const uint2 hi = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(p + 8u)));
  return uint4(lo.x, lo.y, hi.x, hi.y);
}

inline uint2 gl_pack_bf4(float4 v) {
  return uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
               as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}

inline void gl_store_bf4(device bfloat* p, float4 v) {
  *reinterpret_cast<device packed_ushort4*>(p) =
      packed_ushort4(as_type<ushort>(bfloat(v.x)), as_type<ushort>(bfloat(v.y)),
                     as_type<ushort>(bfloat(v.z)), as_type<ushort>(bfloat(v.w)));
}

// Exact OCP FP8 E4M3FN decode via half bit-placement (zero LUT, zero constant cache traffic).
inline float gl_e4m3(uchar code) {
  const uint u = uint(code);
  const float v = float(as_type<half>(ushort((u & 0x7Fu) << 7))) * 256.0f;
  const float s = (u & 0x80u) ? -v : v;
  return (u & 0x7Fu) == 0x7Fu ? NAN : s;
}

// Two finite E4M3FN codes (bytes 0 and 2 of word) as half2 = value / 256 (sign included, exact).
inline half2 gl_e4m3_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

inline float gl_bf16_u(uint bits) { return as_type<float>(bits << 16); }

// Exact OCP UE8M0 scale decode: 2^(e - 127), with 0 -> 2^-127 and 255 -> NaN.
inline float gl_e8m0(uchar e) {
  if (e == 255u) return NAN;
  return as_type<float>(e == 0u ? 0x00400000u : (uint(e) << 23));
}

inline float4 gl_e4m3x4(uchar4 c, float sc) {
  return float4(gl_e4m3(c.x), gl_e4m3(c.y), gl_e4m3(c.z), gl_e4m3(c.w)) * sc;
}

// Exact 32-weight MXFP8 block dot product with 32 BF16 activations (branchless half2 fast path).
inline float gl_block32_dot(uint4 w0, uint4 w1, uchar sc, uint4 x0, uint4 x1, uint4 x2, uint4 x3, float acc) {
  const uint4 m0 = (w0 & 0x7F7F7F7Fu) + 0x01010101u;
  const uint4 m1 = (w1 & 0x7F7F7F7Fu) + 0x01010101u;
  const uint4 ws[2] = {w0, w1};
  const uint4 xs[4] = {x0, x1, x2, x3};
  if (sc <= 247u && !any(((m0 | m1) & 0x80808080u) != 0u)) {
    const float x256 = gl_e8m0(sc) * 256.0f;
    _Pragma("clang loop unroll(full)") for (uint h = 0u; h < 2u; ++h) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const half2 a2 = gl_e4m3_h2(ws[h][j]), b2 = gl_e4m3_h2(ws[h][j] >> 8u);
        const uint xw0 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u];
        const uint xw1 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u + 1u];
        acc = fma(gl_bf16_u(xw0 & 0xFFFFu), float(a2.x) * x256, acc);
        acc = fma(gl_bf16_u(xw0 >> 16u), float(b2.x) * x256, acc);
        acc = fma(gl_bf16_u(xw1 & 0xFFFFu), float(a2.y) * x256, acc);
        acc = fma(gl_bf16_u(xw1 >> 16u), float(b2.y) * x256, acc);
      }
    }
    return acc;
  }
  const float scale = gl_e8m0(sc);
  for (uint h = 0u; h < 2u; ++h) {
    for (uint j = 0u; j < 4u; ++j) {
      const uint xw0 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u];
      const uint xw1 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u + 1u];
      acc = fma(gl_bf16_u(xw0 & 0xFFFFu), gl_e4m3(uchar(ws[h][j])) * scale, acc);
      acc = fma(gl_bf16_u(xw0 >> 16u), gl_e4m3(uchar(ws[h][j] >> 8u)) * scale, acc);
      acc = fma(gl_bf16_u(xw1 & 0xFFFFu), gl_e4m3(uchar(ws[h][j] >> 16u)) * scale, acc);
      acc = fma(gl_bf16_u(xw1 >> 16u), gl_e4m3(uchar(ws[h][j] >> 24u)) * scale, acc);
    }
  }
  return acc;
}

// Exact 16-weight MXFP8 dequant to threadgroup bfloat[16] (every finite E4M3*E8M0 is exact in bfloat16).
inline void gl_stage16_mxfp8(threadgroup bfloat* dst, uint4 w, uchar sc) {
  const uint4 m = (w & 0x7F7F7F7Fu) + 0x01010101u;
  if (sc <= 247u && !any((m & 0x80808080u) != 0u)) {
    const float x256 = gl_e8m0(sc) * 256.0f;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const half2 a2 = gl_e4m3_h2(w[j]), b2 = gl_e4m3_h2(w[j] >> 8u);
      *reinterpret_cast<threadgroup bfloat4*>(dst + 4u * j) =
          bfloat4(bfloat(float(a2.x) * x256), bfloat(float(b2.x) * x256),
                  bfloat(float(a2.y) * x256), bfloat(float(b2.y) * x256));
    }
    return;
  }
  const float scale = gl_e8m0(sc);
  for (uint j = 0u; j < 4u; ++j) {
    dst[4u * j] = bfloat(gl_e4m3(uchar(w[j])) * scale);
    dst[4u * j + 1u] = bfloat(gl_e4m3(uchar(w[j] >> 8u)) * scale);
    dst[4u * j + 2u] = bfloat(gl_e4m3(uchar(w[j] >> 16u)) * scale);
    dst[4u * j + 3u] = bfloat(gl_e4m3(uchar(w[j] >> 24u)) * scale);
  }
}

inline float gl_simd_sum(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}
