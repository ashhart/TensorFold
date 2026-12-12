// Shared Metal math helpers for ACE-Music-V1-Flash (bfloat16/float32, warp and block reductions).
#include <metal_stdlib>
using namespace metal;

typedef bfloat bf16;

inline float b2f(bf16 x) { return float(x); }
inline bf16 f2b(float x) { return bf16(x); }

inline float am_exp(float x) { return precise::exp(x); }
inline float am_log(float x) { return precise::log(x); }
inline float am_sin(float x) { return precise::sin(x); }
inline float am_cos(float x) { return precise::cos(x); }
inline float am_rsqrt(float x) { return precise::rsqrt(x); }
inline float am_sigmoid(float x) { return 1.0f / (1.0f + am_exp(-x)); }
inline float am_silu(float x) { return x * am_sigmoid(x); }

inline float am_softplus(float x) {
  if (x > 20.0f) return x;
  return am_log(1.0f + am_exp(x));
}

inline float am_block_sum(float v, threadgroup float* part, uint groups, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (sg == 0) {
    float x = (lane < groups) ? part[lane] : 0.0f;
    total = simd_sum(x);
    if (lane == 0) part[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float res = part[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}
