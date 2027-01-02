// Muse Glimmer 1.5 0-ULP 1-pass GQA-4 HPT=4 lane-parallel exp sliding tree attention (Metal 3.2+, 8320 B TG).
#include "mg_common.h"

constant float MG_TGB_INV_SQRT128 = 0.08838834764831845f;

struct TreeGqaBlockRowMeta { uint slot, rope_pos, cache_pos, anc_mask; };
struct TreeGqaBlockAttnArgs {
  uint rows, n_heads, n_kv, head_dim, kv_stride_slot, ring_mask, window, splits;
  float sm_scale;
  uint base_pos;
};

inline float4 mg_tgb_exl3_scale4(device const ushort* p, uint idx, uint signs) {
  if (!signs) return float4(half4(*reinterpret_cast<device const packed_half4*>(p + idx)));
  const uint bits = (p[idx >> 4] >> (idx & 15u)) & 15u;
  return float4(
      (bits & 1u) ? -1.0f : 1.0f, (bits & 2u) ? -1.0f : 1.0f,
      (bits & 4u) ? -1.0f : 1.0f, (bits & 8u) ? -1.0f : 1.0f);
}

inline void mg_tgb_hadamard_contig(thread float (&v)[4], uint lane) {
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
  #pragma clang loop unroll(full)
  for (uint s = 1u; s < 32u; s <<= 1u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(s));
      v[j] = (lane & s) ? (peer - v[j]) : (v[j] + peer);
    }
  }
}

// Exact 0-ULP scalar step matching mg_tree_gqa_step<4u> (no FMA contraction on non-max path).
inline void mg_tgb_step4(
    thread const float4 (&qv)[4], float4 kv, float4 vv, float sm_scale,
    thread float4 (&acc)[4], thread float (&m_val)[4], thread float (&l_val)[4]) {
  float sc[4];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    if (sc[i] > m_val[i]) {
      const float eo = (m_val[i] == -INFINITY) ? 0.0f : precise::exp(m_val[i] - sc[i]);
      acc[i] = acc[i] * eo + vv;
      l_val[i] = l_val[i] * eo + 1.0f;
      m_val[i] = sc[i];
    } else {
      const float ec = precise::exp(sc[i] - m_val[i]);
      {
        #pragma clang fp contract(off)
        acc[i] = acc[i] + vv * ec;
      }
      l_val[i] = l_val[i] + ec;
    }
  }
}

// Exact 0-ULP 8-key lane-parallel precise::exp block (8 keys x 4 heads = 32 lanes, 4-key K/V load prefetch).
inline void mg_tgb_block8(
    thread const float4 (&qv)[4], device const bfloat* k_cache, device const bfloat* v_cache,
    ulong slot_base, ulong step_stride, uint k_base, uint ring_mask, bool is_sliding,
    float sm_scale, uint lane,
    thread float4 (&acc)[4], thread float (&m_val)[4], thread float (&l_val)[4]) {
  static_assert(sizeof(qv) / sizeof(qv[0]) == 4u, "mg_tgb_block8 lane packing requires HPT == 4");
  uint gt_bits = 0u;
  float my_arg = 0.0f;
  bool my_zero = false;
  #pragma clang loop unroll(full)
  for (uint half_j = 0u; half_j < 8u; half_j += 4u) {
    const uint p0 = k_base + half_j, p1 = p0 + 1u, p2 = p0 + 2u, p3 = p0 + 3u;
    const ulong o0 = slot_base + ulong(is_sliding ? (p0 & ring_mask) : p0) * step_stride;
    const ulong o1 = slot_base + ulong(is_sliding ? (p1 & ring_mask) : p1) * step_stride;
    const ulong o2 = slot_base + ulong(is_sliding ? (p2 & ring_mask) : p2) * step_stride;
    const ulong o3 = slot_base + ulong(is_sliding ? (p3 & ring_mask) : p3) * step_stride;
    const uint2 rk[4] = {
        reinterpret_cast<device const uint2*>(k_cache + o0)[lane],
        reinterpret_cast<device const uint2*>(k_cache + o1)[lane],
        reinterpret_cast<device const uint2*>(k_cache + o2)[lane],
        reinterpret_cast<device const uint2*>(k_cache + o3)[lane]};
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint j = half_j + k;
      const float4 kv = mg_bf16x4(rk[k]);
      float sc[4];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint idx = j * 4u + i;
        const bool gt = (sc[i] > m_val[i]);
        if (lane == idx) {
          my_zero = gt && (m_val[i] == -INFINITY);
          my_arg = gt ? (m_val[i] - sc[i]) : (sc[i] - m_val[i]);
        }
        if (gt) {
          gt_bits |= (1u << idx);
          m_val[i] = sc[i];
        }
      }
    }
  }
  const float my_e = my_zero ? 0.0f : precise::exp(my_arg);
  if (gt_bits == 0u) {
    #pragma clang loop unroll(full)
    for (uint half_j = 0u; half_j < 8u; half_j += 4u) {
      const uint p0 = k_base + half_j, p1 = p0 + 1u, p2 = p0 + 2u, p3 = p0 + 3u;
      const ulong o0 = slot_base + ulong(is_sliding ? (p0 & ring_mask) : p0) * step_stride;
      const ulong o1 = slot_base + ulong(is_sliding ? (p1 & ring_mask) : p1) * step_stride;
      const ulong o2 = slot_base + ulong(is_sliding ? (p2 & ring_mask) : p2) * step_stride;
      const ulong o3 = slot_base + ulong(is_sliding ? (p3 & ring_mask) : p3) * step_stride;
      const uint2 rv[4] = {
          reinterpret_cast<device const uint2*>(v_cache + o0)[lane],
          reinterpret_cast<device const uint2*>(v_cache + o1)[lane],
          reinterpret_cast<device const uint2*>(v_cache + o2)[lane],
          reinterpret_cast<device const uint2*>(v_cache + o3)[lane]};
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        const uint j = half_j + k;
        const float4 vv = mg_bf16x4(rv[k]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float e = simd_shuffle(my_e, ushort(j * 4u + i));
          {
            #pragma clang fp contract(off)
            acc[i] = acc[i] + vv * e;
          }
          l_val[i] = l_val[i] + e;
        }
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint half_j = 0u; half_j < 8u; half_j += 4u) {
      const uint p0 = k_base + half_j, p1 = p0 + 1u, p2 = p0 + 2u, p3 = p0 + 3u;
      const ulong o0 = slot_base + ulong(is_sliding ? (p0 & ring_mask) : p0) * step_stride;
      const ulong o1 = slot_base + ulong(is_sliding ? (p1 & ring_mask) : p1) * step_stride;
      const ulong o2 = slot_base + ulong(is_sliding ? (p2 & ring_mask) : p2) * step_stride;
      const ulong o3 = slot_base + ulong(is_sliding ? (p3 & ring_mask) : p3) * step_stride;
      const uint2 rv[4] = {
          reinterpret_cast<device const uint2*>(v_cache + o0)[lane],
          reinterpret_cast<device const uint2*>(v_cache + o1)[lane],
          reinterpret_cast<device const uint2*>(v_cache + o2)[lane],
          reinterpret_cast<device const uint2*>(v_cache + o3)[lane]};
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        const uint j = half_j + k;
        const float4 vv = mg_bf16x4(rv[k]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = j * 4u + i;
          const float e = simd_shuffle(my_e, ushort(idx));
          if ((gt_bits & (1u << idx)) != 0u) {
            acc[i] = acc[i] * e + vv;
            l_val[i] = l_val[i] * e + 1.0f;
          } else {
            {
              #pragma clang fp contract(off)
              acc[i] = acc[i] + vv * e;
            }
            l_val[i] = l_val[i] + e;
          }
        }
      }
    }
  }
}

// 0-ULP 1-pass 4-partition GQA-4 (HPT=4, BK=8 lane-exp) tree attn + OutGate + rot_in (TG=128, 8320 B TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_attn_1pass_gqa4_rot_in(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const TreeGqaBlockRowMeta* tm [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]], device const ushort* o_su [[buffer(5)]],
    device half* rot_o [[buffer(6)]], constant TreeGqaBlockAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 sm_o[4][4][32];
  threadgroup float sm_m[4][4];
  threadgroup float sm_l[4][4];
  const uint h0 = tg.x * 4u;
  const uint r = tg.y;
  if (r >= a.rows || h0 + 3u >= a.n_heads) return;

  const uint kvh = h0 / (a.n_heads / a.n_kv);
  const TreeGqaBlockRowMeta meta = tm[r];
  uchar anc_rows[16];
  uint n_anc = 0u;
  const uint row_lim = min(a.rows, 16u);
  for (uint j = 0u; j < row_lim; ++j) if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);

  const bool is_sliding = (a.ring_mask != 0u);
  const uint pos = meta.rope_pos;
  const uint k_min = (is_sliding && (pos + 1u) > a.window) ? (pos + 1u - a.window) : 0u;
  const uint k_len = (pos + 1u) - k_min;
  const uint chunk = (k_len + 3u) >> 2;
  const uint s_lo = min(k_len, sg * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);

  float4 qv[4];
  float4 acc[4];
  float m_val[4];
  float l_val[4];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    qv[i] = mg_bf16x4(reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h0 + i) * 128u)[lane]);
    acc[i] = float4(0.0f);
    m_val[i] = -INFINITY;
    l_val[i] = 0.0f;
  }

  const ulong slot_base = ulong(meta.slot) * a.kv_stride_slot * a.n_kv * 128u + ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;
  const uint pre_lim = (a.base_pos > k_min) ? min(s_hi, a.base_pos - k_min) : s_lo;

  uint t = s_lo;
  for (; t + 7u < pre_lim; t += 8u) {
    mg_tgb_block8(qv, k_cache, v_cache, slot_base, step_stride, k_min + t, a.ring_mask, is_sliding,
        a.sm_scale, lane, acc, m_val, l_val);
  }
  for (; t < pre_lim; ++t) {
    const uint kp = k_min + t;
    const ulong kv_off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
    mg_tgb_step4(qv, mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + kv_off)[lane]),
        mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + kv_off)[lane]), a.sm_scale, acc, m_val, l_val);
  }
  for (uint u = max(s_lo, pre_lim); u < s_hi; ++u) {
    const uint kp = a.base_pos + uint(anc_rows[min((k_min + u) - a.base_pos, n_anc - 1u)]);
    const ulong kv_off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
    mg_tgb_step4(qv, mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + kv_off)[lane]),
        mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + kv_off)[lane]), a.sm_scale, acc, m_val, l_val);
  }

  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    sm_o[sg][i][lane] = acc[i];
    if (lane == 0u) { sm_m[sg][i] = m_val[i]; sm_l[sg][i] = l_val[i]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max = -INFINITY;
  float l_tot = 0.0f;
  float4 tot_o = float4(0.0f);
  for (uint sp = 0u; sp < 4u; ++sp) m_max = max(m_max, sm_m[sp][sg]);
  for (uint sp = 0u; sp < 4u; ++sp) {
    const float ms = sm_m[sp][sg];
    const float ls = sm_l[sp][sg];
    if (isnan(ls) || isnan(ms)) {
      tot_o = float4(NAN);
      l_tot = NAN;
    } else if (ls > 0.0f && ms > -INFINITY) {
      const float w = precise::exp(ms - m_max);
      tot_o += sm_o[sp][sg][lane] * w;
      l_tot += ls * w;
    }
  }

  const uint h = h0 + sg;
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : (isnan(l_tot) ? NAN : 0.0f);
  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  const float4 gv = mg_bf16x4(reinterpret_cast<device const uint2*>(gate + head_base)[lane]);
  const float4 av = float4(bfloat4(tot_o * inv_l));
  const float4 gated_bf = float4(bfloat4(float4(
      mg_sigmoid(gv.x) * av.x, mg_sigmoid(gv.y) * av.y, mg_sigmoid(gv.z) * av.z, mg_sigmoid(gv.w) * av.w)));
  const uint k0 = h * 128u + lane * 4u;
  const float4 p4 = gated_bf * mg_tgb_exl3_scale4(o_su, k0, a.splits);
  float v[4] = {p4.x, p4.y, p4.z, p4.w};
  mg_tgb_hadamard_contig(v, lane);
  *reinterpret_cast<device half4*>(rot_o + head_base + lane * 4u) = half4(
      half(v[0] * MG_TGB_INV_SQRT128), half(v[1] * MG_TGB_INV_SQRT128),
      half(v[2] * MG_TGB_INV_SQRT128), half(v[3] * MG_TGB_INV_SQRT128));
}
