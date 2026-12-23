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

inline uchar4 gl_load_u4(device const uchar* p) {
  return uchar4(*reinterpret_cast<device const packed_uchar4*>(p));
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

// Exact OCP FP8 E4M3FN magnitude LUT (0..126 finite, 127 NaN; sign bit applied branchlessly).
constant float GL_E4M3_MAG[128] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN
};

inline float gl_e4m3(uchar code) {
  const float v = GL_E4M3_MAG[code & 0x7Fu];
  return as_type<float>(as_type<uint>(v) | ((uint(code) & 0x80u) << 24));
}

inline float4 gl_e4m3x4(uchar4 c, float sc) {
  return float4(gl_e4m3(c.x), gl_e4m3(c.y), gl_e4m3(c.z), gl_e4m3(c.w)) * sc;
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
