// Muse Glimmer 1.5 0-ULP GQA=16 multi-row KV-sharing Split-K tree & linear attention (Metal 3.2+, 4096 B TG SRAM).
#include "mg_common.h"

struct Gqa16TreeRowMeta { uint slot, rope_pos, cache_pos, anc_mask; };
struct Gqa16TreeAttnArgs {
  uint rows, n_heads, n_kv, head_dim, kv_stride_slot, ring_mask, window, splits;
  float sm_scale;
  uint base_pos;
};

// Exact 0-ULP tree step matching mg_tree_gqa_step<4u> (no FMA contraction on non-max path).
template <uint HPT>
inline void mg_gqa16_tree_step(
    thread const float4 (&qv)[HPT], float4 kv, float4 vv, float sm_scale,
    thread float4 (&acc)[HPT], thread float (&m_val)[HPT], thread float (&l_val)[HPT]) {
  float sc[HPT];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < HPT; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < HPT; ++i) {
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

// Exact 0-ULP linear decode step matching mg_attn_decode_split (same FP32 FMA & IEEE NaN/Inf semantics).
template <uint HPT>
inline void mg_gqa16_linear_step(
    thread const float4 (&qv)[HPT], float4 kv, float4 vv, float sm_scale,
    thread float4 (&acc)[HPT], thread float (&m_val)[HPT], thread float (&l_val)[HPT]) {
  float sc[HPT];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < HPT; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < HPT; ++i) {
    const float new_m = max(m_val[i], sc[i]);
    const bool fin_eq = isfinite(new_m);
    const float exp_old = (m_val[i] == -INFINITY)
        ? 0.0f
        : ((fin_eq && m_val[i] == new_m) ? 1.0f : precise::exp(m_val[i] - new_m));
    const float exp_cur = (fin_eq && sc[i] == new_m) ? 1.0f : precise::exp(sc[i] - new_m);
    acc[i] = acc[i] * exp_old + vv * exp_cur;
    l_val[i] = l_val[i] * exp_old + exp_cur;
    m_val[i] = new_m;
  }
}

// Lane-parallel precise::exp over an 8-key tile (8 keys x 4 heads = 32 lanes; 0-ULP vs 8x mg_gqa16_tree_step).
template <uint HPT>
inline void mg_gqa16_tree_block8(
    thread const float4 (&qv)[HPT], threadgroup const uint2 (&sm_k)[8][32],
    threadgroup const uint2 (&sm_v)[8][32], float sm_scale, uint lane,
    thread float4 (&acc)[HPT], thread float (&m_val)[HPT], thread float (&l_val)[HPT]) {
  static_assert(HPT == 4u, "block8 lane packing requires HPT == 4");
  uint gt_bits = 0u;
  float my_arg = 0.0f;
  bool my_zero = false;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    const float4 kv = mg_bf16x4(sm_k[j][lane]);
    float sc[HPT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < HPT; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < HPT; ++i) {
      const uint idx = j * HPT + i;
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
  const float my_e = my_zero ? 0.0f : precise::exp(my_arg);
  if (gt_bits == 0u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const float4 vv = mg_bf16x4(sm_v[j][lane]);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < HPT; ++i) {
        const float e = simd_shuffle(my_e, ushort(j * HPT + i));
        {
          #pragma clang fp contract(off)
          acc[i] = acc[i] + vv * e;
        }
        l_val[i] = l_val[i] + e;
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const float4 vv = mg_bf16x4(sm_v[j][lane]);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < HPT; ++i) {
        const uint idx = j * HPT + i;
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

// Lane-parallel precise::exp over an 8-key tile for linear decode (0-ULP vs 8x mg_gqa16_linear_step).
template <uint HPT>
inline void mg_gqa16_linear_block8(
    thread const float4 (&qv)[HPT], threadgroup const uint2 (&sm_k)[8][32],
    threadgroup const uint2 (&sm_v)[8][32], float sm_scale, uint lane,
    thread float4 (&acc)[HPT], thread float (&m_val)[HPT], thread float (&l_val)[HPT]) {
  static_assert(HPT == 4u, "block8 lane packing requires HPT == 4");
  float m_save[HPT];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < HPT; ++i) m_save[i] = m_val[i];
  uint old_eq_bits = 0u;
  uint cur_eq_bits = 0u;
  bool any_nonfin = false;
  float my_arg = 0.0f;
  bool my_zero = false;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    const float4 kv = mg_bf16x4(sm_k[j][lane]);
    float sc[HPT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < HPT; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < HPT; ++i) {
      const uint idx = j * HPT + i;
      const float new_m = max(m_val[i], sc[i]);
      if (!isfinite(new_m)) any_nonfin = true;
      const bool old_eq = (m_val[i] == new_m);
      const bool cur_eq = (sc[i] == new_m);
      if (old_eq) old_eq_bits |= (1u << idx);
      if (cur_eq) cur_eq_bits |= (1u << idx);
      if (lane == idx) {
        my_zero = !old_eq && (m_val[i] == -INFINITY);
        my_arg = old_eq ? (sc[i] - new_m) : (m_val[i] - new_m);
      }
      m_val[i] = new_m;
    }
  }
  if (any_nonfin) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < HPT; ++i) m_val[i] = m_save[i];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      mg_gqa16_linear_step<HPT>(qv, mg_bf16x4(sm_k[j][lane]), mg_bf16x4(sm_v[j][lane]), sm_scale, acc, m_val, l_val);
    }
    return;
  }
  const float my_e = my_zero ? 0.0f : precise::exp(my_arg);
  // Matches mg_attn_decode_split (fma(acc, 1.0f, vv * e) == acc + (vv * e)) without contracting acc + vv * e.
  if (old_eq_bits == 0xFFFFFFFFu && cur_eq_bits == 0u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const float4 vv = mg_bf16x4(sm_v[j][lane]);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < HPT; ++i) {
        const float e = simd_shuffle(my_e, ushort(j * HPT + i));
        {
          #pragma clang fp contract(off)
          acc[i] = acc[i] + vv * e;
        }
        l_val[i] = l_val[i] + e;
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const float4 vv = mg_bf16x4(sm_v[j][lane]);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < HPT; ++i) {
        const uint idx = j * HPT + i;
        const float e = simd_shuffle(my_e, ushort(idx));
        const float exp_old = ((old_eq_bits & (1u << idx)) != 0u) ? 1.0f : e;
        const float exp_cur = ((cur_eq_bits & (1u << idx)) != 0u) ? 1.0f : e;
        acc[i] = acc[i] * exp_old + vv * exp_cur;
        l_val[i] = l_val[i] * exp_old + exp_cur;
      }
    }
  }
}

// 1. 0-ULP GQA=16 R=2 tree Split-K (2 rows x 16 heads share 4096 B KV, BK=8; exact vs mg_tree_attn_split_gqa4).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_tree_attn_split_gqa16(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const Gqa16TreeRowMeta* tm [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]], constant Gqa16TreeAttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint2 sm_k[8][32];
  threadgroup uint2 sm_v[8][32];

  const uint kvh = tg.x;
  const uint r0 = tg.y * 2u;
  const uint sp = tg.z;
  if (kvh >= a.n_kv || r0 >= a.rows || sp >= a.splits) return;

  const uint lr = sg >> 2;
  const uint g = sg & 3u;
  const uint r = r0 + lr;
  const bool active = (r < a.rows);
  const bool r1_active = (r0 + 1u < a.rows);
  const uint h0 = kvh * 16u + g * 4u;
  const bool is_sliding = (a.ring_mask != 0u);
  const ulong step_stride = ulong(a.n_kv) * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;

  const Gqa16TreeRowMeta m0 = tm[r0];
  const Gqa16TreeRowMeta m1 = r1_active ? tm[r0 + 1u] : m0;
  const bool same_slot = (m0.slot == m1.slot);

  const uint k_min0 = (is_sliding && (m0.rope_pos + 1u) > a.window) ? (m0.rope_pos + 1u - a.window) : 0u;
  const uint k_len0 = (m0.rope_pos + 1u) - k_min0;
  const uint chunk0 = (k_len0 + a.splits - 1u) / a.splits;
  const uint s_lo0 = min(k_len0, sp * chunk0);
  const uint s_hi0 = min(k_len0, s_lo0 + chunk0);
  const uint pre_lim0 = (a.base_pos > k_min0) ? min(s_hi0, a.base_pos - k_min0) : s_lo0;

  const uint k_min1 = (is_sliding && (m1.rope_pos + 1u) > a.window) ? (m1.rope_pos + 1u - a.window) : 0u;
  const uint k_len1 = (m1.rope_pos + 1u) - k_min1;
  const uint chunk1 = (k_len1 + a.splits - 1u) / a.splits;
  const uint s_lo1 = min(k_len1, sp * chunk1);
  const uint s_hi1 = min(k_len1, s_lo1 + chunk1);
  const uint pre_lim1 = (a.base_pos > k_min1) ? min(s_hi1, a.base_pos - k_min1) : s_lo1;

  const uint p_lo0 = k_min0 + s_lo0, p_hi0 = k_min0 + pre_lim0;
  const uint p_lo1 = k_min1 + s_lo1, p_hi1 = k_min1 + pre_lim1;
  const bool share_r1 = r1_active && same_slot;
  const uint sh_lo = share_r1 ? max(p_lo0, p_lo1) : p_lo0;
  const uint sh_hi = share_r1 ? min(p_hi0, p_hi1) : p_hi0;
  const uint sh_hi8 = (sh_hi > sh_lo) ? (sh_lo + ((sh_hi - sh_lo) & ~7u)) : sh_lo;

  const Gqa16TreeRowMeta meta = (lr == 0u) ? m0 : m1;
  const uint k_min = (lr == 0u) ? k_min0 : k_min1;
  const uint s_lo = (lr == 0u) ? s_lo0 : s_lo1;
  const uint s_hi = (lr == 0u) ? s_hi0 : s_hi1;
  const uint pre_lim = (lr == 0u) ? pre_lim0 : pre_lim1;
  const uint p_lo = (lr == 0u) ? p_lo0 : p_lo1;
  const uint p_hi = (lr == 0u) ? p_hi0 : p_hi1;
  const bool in_shared = active && (sh_hi8 > sh_lo) && ((lr == 0u) || share_r1);

  float4 qv[4];
  float4 acc[4];
  float m_val[4];
  float l_val[4];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    qv[i] = active
        ? mg_bf16x4(reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h0 + i) * 128u)[lane])
        : float4(0.0f);
    acc[i] = float4(0.0f);
    m_val[i] = -INFINITY;
    l_val[i] = 0.0f;
  }

  const ulong slot_base0 = ulong(m0.slot) * a.kv_stride_slot * step_stride + kvh_off;
  const ulong slot_base = ulong(meta.slot) * a.kv_stride_slot * step_stride + kvh_off;

  // Prologue: keys before shared window (or entire prefix if this row does not participate in shared body).
  if (active) {
    const uint pro_hi = in_shared ? sh_lo : p_hi;
    for (uint kp = p_lo; kp < pro_hi; ++kp) {
      const ulong off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
      mg_gqa16_tree_step<4u>(
          qv,
          mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + off)[lane]),
          mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + off)[lane]),
          a.sm_scale, acc, m_val, l_val);
    }
  }

  // Uniform shared cooperative body: all 8 simdgroups load K[0..7] and V[0..7] once per 8 keys.
  for (uint kp = sh_lo; kp < sh_hi8; kp += 8u) {
    const uint kk = kp + sg;
    const ulong off = slot_base0 + ulong(is_sliding ? (kk & a.ring_mask) : kk) * step_stride;
    sm_k[sg][lane] = reinterpret_cast<device const uint2*>(k_cache + off)[lane];
    sm_v[sg][lane] = reinterpret_cast<device const uint2*>(v_cache + off)[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_shared) mg_gqa16_tree_block8<4u>(qv, sm_k, sm_v, a.sm_scale, lane, acc, m_val, l_val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!active) return;

  // Epilogue: trailing prefix keys + exact tree-ancestor suffix loop.
  if (in_shared) {
    for (uint kp = sh_hi8; kp < p_hi; ++kp) {
      const ulong off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
      mg_gqa16_tree_step<4u>(
          qv,
          mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + off)[lane]),
          mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + off)[lane]),
          a.sm_scale, acc, m_val, l_val);
    }
  }
  const uint suf_lo = max(s_lo, pre_lim);
  if (suf_lo < s_hi) {
    uchar anc_rows[16];
    uint n_anc = 0u;
    const uint row_lim = min(a.rows, 16u);
    for (uint j = 0u; j < row_lim; ++j) if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);
    for (uint u = suf_lo; u < s_hi; ++u) {
      const uint kp = a.base_pos + uint(anc_rows[min((k_min + u) - a.base_pos, n_anc - 1u)]);
      const ulong off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
      mg_gqa16_tree_step<4u>(
          qv,
          mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + off)[lane]),
          mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + off)[lane]),
          a.sm_scale, acc, m_val, l_val);
    }
  }

  const uint d0 = lane * 4u;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const ulong idx = (ulong(r) * a.n_heads + h0 + i) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc[i].x; po[1] = acc[i].y; po[2] = acc[i].z; po[3] = acc[i].w;
    if (lane == 0u) { part_m[idx] = m_val[i]; part_l[idx] = l_val[i]; }
  }
}

// 2. 0-ULP GQA=16 R=1 linear Split-K (1 row x 16 heads share 4096 B KV, BK=8; exact vs mg_attn_decode_split).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_decode_split_gqa16(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const RowMeta* mrows [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint2 sm_k[8][32];
  threadgroup uint2 sm_v[8][32];

  const uint kvh = tg.x;
  const uint r = tg.y;
  const uint sp = tg.z;
  if (kvh >= a.n_kv || r >= a.rows || sp >= a.splits) return;

  const uint h0 = kvh * 16u + sg * 4u;
  const RowMeta meta = mrows[r];
  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min = (is_sliding && (meta.pos + 1u) > a.window) ? (meta.pos + 1u - a.window) : 0u;
  const uint k_len = (meta.pos + 1u) - k_min;
  const uint chunk = (k_len + a.splits - 1u) / a.splits;
  const uint s_lo = min(k_len, sp * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);
  const uint p_lo = k_min + s_lo;
  const uint p_hi = k_min + s_hi;
  const uint p_hi8 = (p_hi > p_lo) ? (p_lo + ((p_hi - p_lo) & ~7u)) : p_lo;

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

  const ulong step_stride = ulong(a.n_kv) * 128u;
  const ulong slot_base = ulong(meta.slot) * a.kv_stride_slot * step_stride + ulong(kvh) * 128u;

  for (uint kp = p_lo; kp < p_hi8; kp += 8u) {
    const uint k0 = kp + sg;
    const uint k1 = k0 + 4u;
    const ulong off0 = slot_base + ulong(is_sliding ? (k0 & a.ring_mask) : k0) * step_stride;
    const ulong off1 = slot_base + ulong(is_sliding ? (k1 & a.ring_mask) : k1) * step_stride;
    sm_k[sg][lane] = reinterpret_cast<device const uint2*>(k_cache + off0)[lane];
    sm_v[sg][lane] = reinterpret_cast<device const uint2*>(v_cache + off0)[lane];
    sm_k[sg + 4u][lane] = reinterpret_cast<device const uint2*>(k_cache + off1)[lane];
    sm_v[sg + 4u][lane] = reinterpret_cast<device const uint2*>(v_cache + off1)[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mg_gqa16_linear_block8<4u>(qv, sm_k, sm_v, a.sm_scale, lane, acc, m_val, l_val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint kp = p_hi8; kp < p_hi; ++kp) {
    const ulong off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
    mg_gqa16_linear_step<4u>(
        qv,
        mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + off)[lane]),
        mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + off)[lane]),
        a.sm_scale, acc, m_val, l_val);
  }

  const uint d0 = lane * 4u;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const ulong idx = (ulong(r) * a.n_heads + h0 + i) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc[i].x; po[1] = acc[i].y; po[2] = acc[i].z; po[3] = acc[i].w;
    if (lane == 0u) { part_m[idx] = m_val[i]; part_l[idx] = l_val[i]; }
  }
}

// 3. 0-ULP GQA=16 R=2 linear Split-K (2 same-slot rows x 16 heads share 4096 B KV, BK=8; exact vs decode_split).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_attn_decode_split_gqa16_r2(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const RowMeta* mrows [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint2 sm_k[8][32];
  threadgroup uint2 sm_v[8][32];

  const uint kvh = tg.x;
  const uint r0 = tg.y * 2u;
  const uint sp = tg.z;
  if (kvh >= a.n_kv || r0 >= a.rows || sp >= a.splits) return;

  const uint lr = sg >> 2;
  const uint g = sg & 3u;
  const uint r = r0 + lr;
  const bool active = (r < a.rows);
  const bool r1_active = (r0 + 1u < a.rows);
  const uint h0 = kvh * 16u + g * 4u;
  const bool is_sliding = (a.ring_mask != 0u);
  const ulong step_stride = ulong(a.n_kv) * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;

  const RowMeta m0 = mrows[r0];
  const RowMeta m1 = r1_active ? mrows[r0 + 1u] : m0;
  const bool same_slot = (m0.slot == m1.slot);

  const uint k_min0 = (is_sliding && (m0.pos + 1u) > a.window) ? (m0.pos + 1u - a.window) : 0u;
  const uint k_len0 = (m0.pos + 1u) - k_min0;
  const uint chunk0 = (k_len0 + a.splits - 1u) / a.splits;
  const uint s_lo0 = min(k_len0, sp * chunk0);
  const uint s_hi0 = min(k_len0, s_lo0 + chunk0);

  const uint k_min1 = (is_sliding && (m1.pos + 1u) > a.window) ? (m1.pos + 1u - a.window) : 0u;
  const uint k_len1 = (m1.pos + 1u) - k_min1;
  const uint chunk1 = (k_len1 + a.splits - 1u) / a.splits;
  const uint s_lo1 = min(k_len1, sp * chunk1);
  const uint s_hi1 = min(k_len1, s_lo1 + chunk1);

  const uint p_lo0 = k_min0 + s_lo0, p_hi0 = k_min0 + s_hi0;
  const uint p_lo1 = k_min1 + s_lo1, p_hi1 = k_min1 + s_hi1;
  const bool share_r1 = r1_active && same_slot;
  const uint sh_lo = share_r1 ? max(p_lo0, p_lo1) : p_lo0;
  const uint sh_hi = share_r1 ? min(p_hi0, p_hi1) : p_hi0;
  const uint sh_hi8 = (sh_hi > sh_lo) ? (sh_lo + ((sh_hi - sh_lo) & ~7u)) : sh_lo;

  const RowMeta meta = (lr == 0u) ? m0 : m1;
  const uint p_lo = (lr == 0u) ? p_lo0 : p_lo1;
  const uint p_hi = (lr == 0u) ? p_hi0 : p_hi1;
  const bool in_shared = active && (sh_hi8 > sh_lo) && ((lr == 0u) || share_r1);

  float4 qv[4];
  float4 acc[4];
  float m_val[4];
  float l_val[4];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    qv[i] = active
        ? mg_bf16x4(reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h0 + i) * 128u)[lane])
        : float4(0.0f);
    acc[i] = float4(0.0f);
    m_val[i] = -INFINITY;
    l_val[i] = 0.0f;
  }

  const ulong slot_base0 = ulong(m0.slot) * a.kv_stride_slot * step_stride + kvh_off;
  const ulong slot_base = ulong(meta.slot) * a.kv_stride_slot * step_stride + kvh_off;

  if (active) {
    const uint pro_hi = in_shared ? sh_lo : p_hi;
    for (uint kp = p_lo; kp < pro_hi; ++kp) {
      const ulong off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
      mg_gqa16_linear_step<4u>(
          qv,
          mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + off)[lane]),
          mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + off)[lane]),
          a.sm_scale, acc, m_val, l_val);
    }
  }

  for (uint kp = sh_lo; kp < sh_hi8; kp += 8u) {
    const uint kk = kp + sg;
    const ulong off = slot_base0 + ulong(is_sliding ? (kk & a.ring_mask) : kk) * step_stride;
    sm_k[sg][lane] = reinterpret_cast<device const uint2*>(k_cache + off)[lane];
    sm_v[sg][lane] = reinterpret_cast<device const uint2*>(v_cache + off)[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_shared) mg_gqa16_linear_block8<4u>(qv, sm_k, sm_v, a.sm_scale, lane, acc, m_val, l_val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!active) return;

  if (in_shared) {
    for (uint kp = sh_hi8; kp < p_hi; ++kp) {
      const ulong off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
      mg_gqa16_linear_step<4u>(
          qv,
          mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + off)[lane]),
          mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + off)[lane]),
          a.sm_scale, acc, m_val, l_val);
    }
  }

  const uint d0 = lane * 4u;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const ulong idx = (ulong(r) * a.n_heads + h0 + i) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc[i].x; po[1] = acc[i].y; po[2] = acc[i].z; po[3] = acc[i].w;
    if (lane == 0u) { part_m[idx] = m_val[i]; part_l[idx] = l_val[i]; }
  }
}
