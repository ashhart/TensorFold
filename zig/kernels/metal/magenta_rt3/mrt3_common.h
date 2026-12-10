// Magenta RealTime 3 Metal helpers: bf16 conversions (round-to-nearest-even), reductions, GELU, ELU and softcap.
#ifndef MRT3_COMMON_H
#define MRT3_COMMON_H
#include <metal_stdlib>
using namespace metal;

typedef ushort bf16;

inline float b2f(bf16 x) { return as_type<float>(uint(x) << 16); }

inline bf16 f2b(float x) {
  const uint u = as_type<uint>(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return bf16((u >> 16) | 0x40u);
  return bf16((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float rb(float x) { return b2f(f2b(x)); }

inline float4 bf4(uint2 w) {
  return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xFFFF0000u), as_type<float>(w.y << 16),
                as_type<float>(w.y & 0xFFFF0000u));
}

// Tanh-approximate GELU matching mlx.nn.gelu_approx (0.79788456 = sqrt(2 / pi)).
inline float mrt3_gelu_approx(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + precise::tanh(inner));
}

inline float mrt3_elu(float x) { return x > 0.0f ? x : (precise::exp(x) - 1.0f); }

inline float mrt3_softcap(float x, float cap) { return cap * precise::tanh(x / cap); }

// Sum over `n` simdgroups using 32-float threadgroup scratch; every thread receives the total.
inline float group_sum(float v, threadgroup float* scratch, uint sg, uint lane, uint n) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = 0; i < n; ++i) s += scratch[i];
  return s;
}

inline float group_max(float v, threadgroup float* scratch, uint sg, uint lane, uint n) {
  v = simd_max(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = -INFINITY;
  for (uint i = 0; i < n; ++i) s = max(s, scratch[i]);
  return s;
}
#endif
