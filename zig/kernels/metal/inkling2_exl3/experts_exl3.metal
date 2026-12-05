// EXL3 routed experts' BF16 combine and capped SwiGLU.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#define INK_EXL3_THREADS 256u

struct InkExl3CombineArgs {
  uint rows;
  uint topk;
  uint hidden;
  uint experts;
};

struct InkExl3SwigluArgs {
  uint pairs;
  uint inter;
  float gate_cap;
  float up_cap;
};

inline float ink_exl3_swiglu(float gate, float up, float gate_cap, float up_cap) {
  const float sigmoid = precise::divide(1.0f, 1.0f + precise::exp(-gate));
  gate = precise::tanh(precise::divide(gate, gate_cap)) * gate_cap;
  up = precise::tanh(precise::divide(up, up_cap)) * up_cap;
  return (gate * sigmoid) * up;
}

inline uint ink_exl3_route_order(const device uint* ids, uint topk, uint experts) {
  uint order = 0xffffffffu;
  uint remaining = (1u << topk) - 1u;
  uint shift = 0u;
  // Pack active slots in ascending expert order with stable ties; 0xf marks the end.
  while (remaining != 0u) {
    uint expert = experts;
    uint slot = 0u;
    for (uint slots = remaining; slots != 0u; slots &= slots - 1u) {
      const uint j = ctz(slots);
      const uint id = ids[j];
      if (id < expert) { expert = id; slot = j; }
    }
    if (expert == experts) break;
    order ^= (0xfu ^ slot) << shift;
    shift += 4u;
    remaining &= ~(1u << slot);
  }
  return order;
}

[[kernel, max_total_threads_per_threadgroup(INK_EXL3_THREADS)]]
void inkling2_exp_combine(const device bfloat* down [[buffer(0)]], const device uint* ids [[buffer(1)]],
                          const device float* gammas [[buffer(2)]], device bfloat* out [[buffer(3)]],
                          constant InkExl3CombineArgs& a [[buffer(4)]], uint2 at [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  if (at.x >= a.hidden || at.y >= a.rows) return;
  const ulong routes = ulong(at.y) * a.topk;
  const ulong first = routes * a.hidden + at.x;
  // The hidden width is a multiple of 32, so a SIMDgroup shares one token's order.
  const uint order = simd_broadcast(lane == 0u ? ink_exl3_route_order(ids + routes, a.topk, a.experts) : 0u, 0);
  float sum = 0.0f;
  for (uint rank = 0u; rank < a.topk; ++rank) {
    const uint slot = (order >> (4u * rank)) & 0xfu;
    if (slot == 0xfu) break;
    sum += float(down[first + slot * a.hidden]) * gammas[routes + slot];
  }
  out[ulong(at.y) * a.hidden + at.x] = bfloat(sum);
}

// The EXL3 store's activation: capped SwiGLU of one gate/up BF16 pair.
[[kernel, max_total_threads_per_threadgroup(INK_EXL3_THREADS)]]
void inkling2_exp_swiglu(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                         device bfloat* out [[buffer(2)]], constant InkExl3SwigluArgs& a [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
  const ulong total = ulong(a.pairs) * a.inter;
  if (idx >= total) return;
  const float g = float(gate[idx]);
  const float u = float(up[idx]);
  out[idx] = bfloat(ink_exl3_swiglu(g, u, a.gate_cap, a.up_cap));
}
