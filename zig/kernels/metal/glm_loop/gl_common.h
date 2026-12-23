// GLM-5.4 (glm_loop) shared Metal helpers: exact OCP MXFP8 (E4M3FN + UE8M0) decode, BF16 loads, activations.
#pragma once
#include <metal_stdlib>
using namespace metal;

inline float gl_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

inline float gl_silu(float x) {
  return x * gl_sigmoid(x);
}

inline float gl_gelu_exact(float x) {
  // Exact erf-based GELU matching PyTorch F.gelu(x, approximate="none").
  const float inv_sqrt2 = 0.7071067811865475f;
  const float z = abs(x) * inv_sqrt2;
  // Abramowitz & Stegun 7.1.26 (max error 1.5e-7).
  const float t = 1.0f / (1.0f + 0.3275911f * z);
  const float poly =
      ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float erf_abs = 1.0f - poly * precise::exp(-(z * z));
  const float erf_val = (x < 0.0f) ? -erf_abs : erf_abs;
  return 0.5f * x * (1.0f + erf_val);
}

// 2-byte-aligned 4-bf16 load (safe for arbitrary safetensors offsets).
inline float4 gl_load_bf4(device const bfloat* p) {
  const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
  return float4(float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)), float(as_type<bfloat>(u.z)),
                float(as_type<bfloat>(u.w)));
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

// Exact OCP FP8 E4M3FN decode (all 256 byte values: sign, subnormals, normals, NaN).
inline float gl_e4m3(uchar code) {
  const uint u = uint(code);
  const uint mag = u & 0x7Fu;
  const uint e = mag >> 3;
  const uint m = mag & 7u;
  const float norm = as_type<float>(((e + 120u) << 23) | (m << 20));
  const float sub = float(m) * (1.0f / 512.0f);
  const float val = (mag == 0x7Fu) ? NAN : ((e == 0u) ? sub : norm);
  return (u & 0x80u) ? -val : val;
}

// Exact OCP UE8M0 scale decode: 2^(e - 127), with 0 -> 2^-127 and 255 -> NaN.
inline float gl_e8m0(uchar e) {
  if (e == 255u) return NAN;
  return as_type<float>(e == 0u ? 0x00400000u : (uint(e) << 23));
}

inline float gl_simd_sum(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}
