//! Fused 1-pass prefill router (scores + top-8 pick) and vec4 paired gate/up EXL3 rotate_in (0-ULP exact).
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(fast)

struct InkRotPairArgs {
  uint rows, k, signs, pad;
};

inline float rp_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline float4 rp_hadamard_vec4(float4 v, uint lane) {
  v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
  for (uint step = 1u; step <= 16u; step <<= 1u) {
    const float4 p = float4(simd_shuffle_xor(v.x, ushort(step)), simd_shuffle_xor(v.y, ushort(step)),
                            simd_shuffle_xor(v.z, ushort(step)), simd_shuffle_xor(v.w, ushort(step)));
    v = (lane & step) ? (p - v) : (v + p);
  }
  return v;
}

// Single-pass vec4 gate+up EXL3 input rotation: 8 SGs x 4 rows/SG = 32 rows/TG, 0 B TG, 0-ULP exact.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_rotate_in_pair_vec4(
    const device bfloat* x [[buffer(0)]], const device ushort* su_g [[buffer(1)]],
    const device ushort* su_u [[buffer(2)]], device half* rot_g [[buffer(3)]],
    device half* rot_u [[buffer(4)]], constant InkRotPairArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u;
  const uint row_start = tg.y * 32u + sg * 4u;
  if (base >= a.k || row_start >= a.rows) return;
  const uint k0 = base + 4u * lane;
  float4 sg_v, su_v;
  for (uint j = 0u; j < 4u; ++j) {
    sg_v[j] = rp_exl3_scale(su_g, k0 + j, a.signs);
    su_v[j] = rp_exl3_scale(su_u, k0 + j, a.signs);
  }
  const uint nr = min(4u, a.rows - row_start);
  const float inv_sqrt128 = 0.08838834764831845f;
  if (nr == 4u) {
    const ulong off0 = ulong(row_start) * a.k + k0;
    const ulong stride = ulong(a.k);
    const float4 x0 = float4(*(const device bfloat4*)(x + off0));
    const float4 x1 = float4(*(const device bfloat4*)(x + off0 + stride));
    const float4 x2 = float4(*(const device bfloat4*)(x + off0 + 2ul * stride));
    const float4 x3 = float4(*(const device bfloat4*)(x + off0 + 3ul * stride));
    *(device half4*)(rot_g + off0) = half4(rp_hadamard_vec4(x0 * sg_v, lane) * inv_sqrt128);
    *(device half4*)(rot_u + off0) = half4(rp_hadamard_vec4(x0 * su_v, lane) * inv_sqrt128);
    *(device half4*)(rot_g + off0 + stride) = half4(rp_hadamard_vec4(x1 * sg_v, lane) * inv_sqrt128);
    *(device half4*)(rot_u + off0 + stride) = half4(rp_hadamard_vec4(x1 * su_v, lane) * inv_sqrt128);
    *(device half4*)(rot_g + off0 + 2ul * stride) = half4(rp_hadamard_vec4(x2 * sg_v, lane) * inv_sqrt128);
    *(device half4*)(rot_u + off0 + 2ul * stride) = half4(rp_hadamard_vec4(x2 * su_v, lane) * inv_sqrt128);
    *(device half4*)(rot_g + off0 + 3ul * stride) = half4(rp_hadamard_vec4(x3 * sg_v, lane) * inv_sqrt128);
    *(device half4*)(rot_u + off0 + 3ul * stride) = half4(rp_hadamard_vec4(x3 * su_v, lane) * inv_sqrt128);
  } else {
    for (uint r = 0u; r < nr; ++r) {
      const ulong off = ulong(row_start + r) * a.k + k0;
      const float4 xv = float4(*(const device bfloat4*)(x + off));
      *(device half4*)(rot_g + off) = half4(rp_hadamard_vec4(xv * sg_v, lane) * inv_sqrt128);
      *(device half4*)(rot_u + off) = half4(rp_hadamard_vec4(xv * su_v, lane) * inv_sqrt128);
    }
  }
}

#pragma METAL fp contract(off)

constant constexpr uint RP_H = 2304u;

struct InkRouterFusedArgs {
  uint rows;
};

inline float rp_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline uint rp_order_key(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

inline void rp_pick_top8(
    const threadgroup float* scores, const device float* bias, device uint* ids,
    device float* weights, uint row, uint lane) {
  float sc[4], key[4];
  bool lane_nan = false;
  for (uint k = 0u; k < 4u; ++k) {
    const uint e = lane + 32u * k;
    sc[k] = scores[e];
    key[k] = sc[k] + bias[e];
    lane_nan = lane_nan || isnan(key[k]);
  }
  uint picked[8];
  float chosen[8];
  if (!simd_any(lane_nan)) {
    uint okey[4];
    for (uint k = 0u; k < 4u; ++k) okey[k] = rp_order_key(key[k]);
    uint taken = 0u;
    for (uint r = 0u; r < 8u; ++r) {
      uint best = 0u, at = 0xFFFFFFFFu;
      for (uint k = 0u; k < 4u; ++k) {
        if (((taken >> k) & 1u) == 0u && okey[k] > best) {
          best = okey[k];
          at = lane + 32u * k;
        }
      }
      const uint top = simd_max(best);
      const uint winner = simd_min(best == top ? at : 0xFFFFFFFFu);
      float s = 0.0f;
      if ((winner & 31u) == lane) {
        const uint k = winner >> 5u;
        taken |= 1u << k;
        s = sc[k];
      }
      picked[r] = winner;
      chosen[r] = simd_shuffle(s, ushort(winner & 31u));
    }
  } else if (lane == 0u) {
    bool used[128] = {};
    for (uint j = 0u; j < 8u; ++j) {
      uint best = 128u;
      for (uint e = 0u; e < 128u; ++e) if (!used[e]) {
        const float ke = scores[e] + bias[e];
        const float kb = best == 128u ? 0.0f : scores[best] + bias[best];
        if (best == 128u || ke > kb) best = e;
      }
      used[best] = true;
      picked[j] = best;
      chosen[j] = scores[best];
    }
  }
  if (lane == 0u) {
    for (uint j = 1u; j < 8u; ++j) {
      const uint id = picked[j];
      const float score = chosen[j];
      uint k = j;
      while (k > 0u && picked[k - 1u] > id) {
        picked[k] = picked[k - 1u];
        chosen[k] = chosen[k - 1u];
        --k;
      }
      picked[k] = id;
      chosen[k] = score;
    }
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    for (uint j = 0u; j < 8u; ++j) {
      ids[row * 8u + j] = picked[j];
      weights[row * 8u + j] = precise::divide(chosen[j], den) * 8.0f;
    }
  }
}

// Fused 1-pass 8-row x 128-expert router (512 thr = 16 SGs, 4 KB TG, 0-ULP match to glue router).
[[max_total_threads_per_threadgroup(512)]]
kernel void tf_inkling2_router_fused_8x128(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], constant InkRouterFusedArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg * 8u;
  if (row0 >= a.rows) return;
  const uint nr = min(8u, a.rows - row0);
  const device bfloat* xb = x + size_t(row0) * RP_H;
  threadgroup float tg_scores[8][128];
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint e0 = pass * 64u + sg * 4u;
    float acc[4][8] = {};
    if (nr == 8u) {
      for (uint i = 8u * lane; i < RP_H; i += 256u) {
        float4 w0[4], w1[4];
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 4u; ++e) {
          const device bfloat* wp = weight + size_t(e0 + e) * RP_H + i;
          w0[e] = float4(*(const device bfloat4*)wp);
          w1[e] = float4(*(const device bfloat4*)(wp + 4u));
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; r += 2u) {
          const device bfloat* vr0 = xb + size_t(r) * RP_H + i;
          const device bfloat* vr1 = xb + size_t(r + 1u) * RP_H + i;
          const float4 va0 = float4(*(const device bfloat4*)vr0);
          const float4 va1 = float4(*(const device bfloat4*)(vr0 + 4u));
          const float4 vb0 = float4(*(const device bfloat4*)vr1);
          const float4 vb1 = float4(*(const device bfloat4*)(vr1 + 4u));
          #pragma clang loop unroll(full)
          for (uint e = 0u; e < 4u; ++e) {
            acc[e][r] += dot(w0[e], va0) + dot(w1[e], va1);
            acc[e][r + 1u] += dot(w0[e], vb0) + dot(w1[e], vb1);
          }
        }
      }
    } else {
      for (uint i = 8u * lane; i < RP_H; i += 256u) {
        bfloat4 w0[4], w1[4];
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 4u; ++e) {
          const device bfloat* wp = weight + size_t(e0 + e) * RP_H + i;
          w0[e] = *(const device bfloat4*)wp;
          w1[e] = *(const device bfloat4*)(wp + 4u);
        }
        for (uint r = 0u; r < nr; ++r) {
          const device bfloat* vr = xb + size_t(r) * RP_H + i;
          const float4 v0 = float4(*(const device bfloat4*)vr);
          const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
          #pragma clang loop unroll(full)
          for (uint e = 0u; e < 4u; ++e) acc[e][r] += dot(float4(w0[e]), v0) + dot(float4(w1[e]), v1);
        }
      }
    }
    for (uint r = 0u; r < nr; ++r) {
      for (uint e = 0u; e < 4u; ++e) {
        const float s = simd_sum(acc[e][r]);
        if (lane == 0u) tg_scores[r][e0 + e] = rp_sigmoid(s);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < nr) rp_pick_top8(tg_scores[sg], bias, ids, weights, row0 + sg, lane);
}
