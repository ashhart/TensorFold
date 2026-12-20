// Muse Glimmer 1.5 shared Metal helpers and argument structs.
#pragma once
#include <metal_stdlib>
using namespace metal;

inline float mg_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

inline float mg_silu(float x) {
  return x * mg_sigmoid(x);
}

// Four bf16 values from 8-byte aligned uint2 (safe for 8-byte aligned safetensors).
inline float4 mg_bf16x4(uint2 w) {
  return float4(float2(as_type<bfloat2>(w.x)), float2(as_type<bfloat2>(w.y)));
}

// 2-byte-aligned 4-bf16 loads.
inline float4 mg_load_bf16x4(device const bfloat* p) {
  const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
  return float4(
      float(as_type<bfloat>(u.x)),
      float(as_type<bfloat>(u.y)),
      float(as_type<bfloat>(u.z)),
      float(as_type<bfloat>(u.w)));
}

// Byte-aligned 4-bf16 loads (safe for zero-copy mmap of unaligned safetensors shards).
inline uint2 mg_load_unaligned_u16x4(device const uchar* p) {
  const uint w0 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
  const uint w1 = uint(p[4]) | (uint(p[5]) << 8) | (uint(p[6]) << 16) | (uint(p[7]) << 24);
  return uint2(w0, w1);
}

inline float4 mg_load_unaligned_bf16x4(device const uchar* p) {
  return mg_bf16x4(mg_load_unaligned_u16x4(p));
}

inline uint2 mg_pack_bf4(float4 v) {
  return uint2(
      as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
      as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}

struct DenseArgs {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
};

struct NormArgs {
  uint D;
  uint rows;
  uint x_stride;
  uint y_stride;
  float eps;
};

struct RowMeta {
  uint slot;
  uint pos;
};

struct QkRopeArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint head_dim;
  uint kv_stride_slot; // max_ctx for full layers, ring_size for sliding layers
  uint ring_mask;      // 0 for full layers, ring_size - 1 (power of 2) for sliding
  float eps;
  float qk_scale;
  float theta;         // 0.0 for NoPE (full layers), > 0 for RoPE (sliding layers)
};

struct AttnArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint head_dim;
  uint kv_stride_slot;
  uint ring_mask;      // 0 for full layers, ring_size - 1 for sliding
  uint window;         // sliding_window (2048) if ring_mask != 0, else 0
  uint splits;
  float sm_scale;      // 1 / sqrt(head_dim) (qk_scale already applied to Q)
};

struct SoftcapArgs {
  uint vocab;
  uint rows;
  float out_mult;
  float softcap;
};
