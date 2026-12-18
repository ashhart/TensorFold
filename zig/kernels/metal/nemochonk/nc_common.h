// NemoChonk (Mistral 5 Nano) shared Metal helpers: exact BF16 loads, checkpoint OCP MXFP4 decode, activations.
#pragma once
#include <metal_stdlib>
using namespace metal;

inline float nc_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

inline float nc_silu(float x) {
  return x * nc_sigmoid(x);
}

inline float nc_softplus(float x) {
  return x <= 20.0f ? precise::log(1.0f + precise::exp(x)) : x;
}

// Clamped squared ReLU matching Mistral 5 Nano reference (including BF16 rounding after tanh clamp).
inline float nc_clamped_relu2(float x, float clamp_scale) {
  const float c = float(bfloat(clamp_scale * precise::tanh(x / clamp_scale)));
  const float r = c > 0.0f ? c : 0.0f;
  return r * r;
}

// Four bf16 values from 8-byte aligned uint2.
inline float4 nc_bf16x4(uint2 w) {
  return float4(float2(as_type<bfloat2>(w.x)), float2(as_type<bfloat2>(w.y)));
}

// 2-byte-aligned 4-bf16 loads (safe for raw safetensors shards at offset % 8 == 2 or 6).
inline float4 nc_load_bf16x4(device const bfloat* p) {
  const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
  return float4(float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)), float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
}

inline bfloat4 nc_load_bf4(device const bfloat* p) {
  const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
  return bfloat4(as_type<bfloat>(u.x), as_type<bfloat>(u.y), as_type<bfloat>(u.z), as_type<bfloat>(u.w));
}

// Two OCP E2M1 FP4 codes of a byte as half2 scaled by 2^-14 (low nibble first = even index).
inline float2 nc_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

// UE8M0 scale 2^(e-127) * 2^14 undoing nc_fp4_pair 2^-14 factor.
inline float nc_e8m0_fp4(uchar e) {
  if (e == 255u) return NAN;
  if (e == 0u) return as_type<float>(14u << 23) * as_type<float>(0x00400000u);
  return as_type<float>((uint(e) + 14u) << 23);
}

// UE8M0 scale 2^(e-127) as float32.
inline float nc_e8m0(uchar e) {
  if (e == 255u) return NAN;
  return as_type<float>(e == 0u ? 0x00400000u : uint(e) << 23);
}

inline float nc_tree8(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  return v;
}
