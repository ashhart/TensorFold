// The MTP head's expert choice (mlx-lm's compiled group_expert_select, n_group 1) in one launch, MLX 0.32.3's bits.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
// tf:header

// MLX's Sigmoid fusion on fp32: y = 1 / (1 + precise exp(|x|)), then y or 1 - y by the sign.
inline float tf_sigmoid(float x) {
  const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// Order-preserving key for ascending sort of -score: numbers <= 0xff800000, NaN = 0xfffffffe, dead = 0xffffffff.
inline uint tf_route_key(float v) {
  if (isnan(v)) return 0xfffffffeu;
  const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

// tf:kernel tf_route_topk inputs=G,BIAS,C,P outputs=IDS,WT
[[kernel]] void tf_route_topk(
  const device bfloat16_t* G [[buffer(0)]],
  const device float* BIAS [[buffer(1)]],
  const constant float* C [[buffer(2)]],
  const constant int32_t* P [[buffer(3)]],
  device uint32_t* IDS [[buffer(4)]],
  device float* WT [[buffer(5)]],
  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
  uint3 threads_per_threadgroup [[threads_per_threadgroup]],
  uint lane [[thread_index_in_simdgroup]],
  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_k[32];
  threadgroup uint sg_i[32];
  threadgroup uint sg_p[32];
  threadgroup uint pick[64];
  threadgroup float pick_p[64];
  const int n = P[0], k = P[1], t = int(thread_position_in_threadgroup.x), tn = int(threads_per_threadgroup.x);
  const uint nsg = uint((tn + 31) / 32);
  const long row = threadgroup_position_in_grid.y;
  if (tn >= n) {
    float p = 0.0f;
    uint cur_k = 0xffffffffu;
    if (t < n) {
      p = tf_sigmoid(static_cast<float>(G[row * n + t]));
      cur_k = tf_route_key(-(p + BIAS[t]));
    }
    const uint pbits = as_type<uint>(p);
    for (int j = 0; j < k; ++j) {
      const uint sk = simd_min(cur_k);
      const uint si = simd_min(cur_k == sk ? uint(t) : 0xffffffffu);
      const uint sp = simd_or(uint(t) == si ? pbits : 0u);
      if (lane == 0u) {
        sg_k[sg] = sk;
        sg_i[sg] = si;
        sg_p[sg] = sp;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const bool act = lane < nsg;
        const uint lk = act ? sg_k[lane] : 0xffffffffu;
        const uint li = act ? sg_i[lane] : 0xffffffffu;
        const uint lp = act ? sg_p[lane] : 0u;
        const uint gk = simd_min(lk);
        const uint gi = simd_min(lk == gk ? li : 0xffffffffu);
        const uint gp = simd_or(li == gi ? lp : 0u);
        if (lane == 0u) {
          pick[j] = gi;
          pick_p[j] = as_type<float>(gp);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (uint(t) == pick[j]) cur_k = 0xffffffffu;
    }
  } else {
    uint prev_k = 0u, prev_i = 0xffffffffu;
    for (int j = 0; j < k; ++j) {
      uint best_k = 0xffffffffu, best_i = 0xffffffffu, best_p = 0u;
      for (int i = t; i < n; i += tn) {
        const float p = tf_sigmoid(static_cast<float>(G[row * n + i]));
        const uint uk = tf_route_key(-(p + BIAS[i]));
        if (j > 0 && (uk < prev_k || (uk == prev_k && uint(i) <= prev_i))) continue;
        if (uk < best_k || (uk == best_k && uint(i) < best_i)) {
          best_k = uk;
          best_i = uint(i);
          best_p = as_type<uint>(p);
        }
      }
      const uint sk = simd_min(best_k);
      const uint si = simd_min(best_k == sk ? best_i : 0xffffffffu);
      const uint sp = simd_or(best_i == si ? best_p : 0u);
      if (lane == 0u) {
        sg_k[sg] = sk;
        sg_i[sg] = si;
        sg_p[sg] = sp;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const bool act = lane < nsg;
        const uint lk = act ? sg_k[lane] : 0xffffffffu;
        const uint li = act ? sg_i[lane] : 0xffffffffu;
        const uint lp = act ? sg_p[lane] : 0u;
        const uint gk = simd_min(lk);
        const uint gi = simd_min(lk == gk ? li : 0xffffffffu);
        const uint gp = simd_or(li == gi ? lp : 0u);
        if (lane == 0u) {
          sg_k[0] = gk;
          pick[j] = gi;
          pick_p[j] = as_type<float>(gp);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      prev_k = sg_k[0];
      prev_i = pick[j];
    }
  }
  if (t != 0) return;
  float total = 0;
  for (int j = 0; j < k; ++j) total = pick_p[j] + total;
  const float den = total + C[0];
  for (int j = 0; j < k; ++j) {
    const float q = pick_p[j] / den;
    IDS[row * k + j] = pick[j];
    WT[row * k + j] = q * C[1];
  }
}
