// Muse Glimmer 1.5 Speculative Tree-DFlash2 Metal 3.2+ kernels (0-ULP bit-exact with serial decode1).
#include "mg_common.h"

constant float MG_TREE_INV_SQRT128 = 0.08838834764831845f;

struct TreeRowMeta { uint slot, rope_pos, cache_pos, anc_mask; };
struct TreeExl3QkvgRopeArgs { uint rows, n_heads, n_kv, kv_stride_slot, ring_mask, sv_signs_mask, rope_mode; float eps, qk_scale, theta; };
struct TreeAttnArgs { uint rows, n_heads, n_kv, head_dim, kv_stride_slot, ring_mask, window, splits; float sm_scale; uint base_pos; };
struct TreeDfQkRopeArgs { uint rows, n_heads, n_kv, head_dim, ring_size, ring_mask, slot, pos0, mode; float eps, theta; };
struct TreeCompactArgs { uint slot, kv_stride_slot, ring_mask, n_kv, head_dim, base_pos, path_len, path[16]; };
struct DfTreeEdgesArgs { uint slots, rank, top, vocab, anchor_tok; };

inline float mg_tree_exl3_scale(device const ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline float4 mg_tree_exl3_scale4(device const ushort* p, uint idx, uint signs) {
  if (!signs) return float4(half4(*reinterpret_cast<device const packed_half4*>(p + idx)));
  const uint bits = (p[idx >> 4] >> (idx & 15u)) & 15u;
  return float4(
      (bits & 1u) ? -1.0f : 1.0f, (bits & 2u) ? -1.0f : 1.0f,
      (bits & 4u) ? -1.0f : 1.0f, (bits & 8u) ? -1.0f : 1.0f);
}

inline void mg_tree_exl3_hadamard(thread float (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (uint d = 1u; d < 32u; d <<= 1u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline void mg_tree_exl3_hadamard_contig(thread float (&v)[4], uint lane) {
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

// 1. Tree QK-norm + qk_scale + NeoX RoPE(rope_pos) + KV store(cache_pos) (BF16/unfused, TG=64, 8 B TG mem).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_tree_qk_norm_rope_kv(
    device bfloat* q [[buffer(0)]], device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]], device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]], device const TreeRowMeta* tm [[buffer(5)]],
    constant QkRopeArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2];
  const uint h = tg.x, r = tg.y, half_d = a.head_dim >> 1;
  if (r >= a.rows || h >= a.n_heads + a.n_kv || tid >= half_d) return;

  const TreeRowMeta meta = tm[r];
  const bool is_q = (h < a.n_heads);
  float x0, x1;
  if (is_q) {
    device bfloat* qh = q + (ulong(r) * a.n_heads + h) * a.head_dim;
    x0 = float(qh[tid]); x1 = float(qh[tid + half_d]);
  } else {
    device const bfloat* kh = k_in + (ulong(r) * a.n_kv + (h - a.n_heads)) * a.head_dim;
    x0 = float(kh[tid]); x1 = float(kh[tid + half_d]);
  }
  float ss = simd_sum(x0 * x0 + x1 * x1);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((part[0] + part[1]) / float(a.head_dim) + a.eps);
  const float scale = is_q ? (rstd * a.qk_scale) : rstd;
  float y0 = float(bfloat(x0 * scale)), y1 = float(bfloat(x1 * scale));

  if (a.theta > 0.0f) {
    const float inv_freq = exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta));
    const float ang = float(meta.rope_pos) * inv_freq;
    const float c = precise::cos(ang), s = precise::sin(ang);
    const float ry0 = y0 * c - y1 * s, ry1 = y1 * c + y0 * s;
    y0 = ry0; y1 = ry1;
  }
  if (is_q) {
    device bfloat* qh = q + (ulong(r) * a.n_heads + h) * a.head_dim;
    qh[tid] = bfloat(y0); qh[tid + half_d] = bfloat(y1);
  } else {
    const uint kvh = h - a.n_heads;
    const uint cpos = (a.ring_mask != 0u) ? (meta.cache_pos & a.ring_mask) : meta.cache_pos;
    const ulong dst_off = ((ulong(meta.slot) * a.kv_stride_slot + cpos) * a.n_kv + kvh) * a.head_dim;
    k_cache[dst_off + tid] = bfloat(y0); k_cache[dst_off + tid + half_d] = bfloat(y1);
    device const bfloat* vh = v_in + (ulong(r) * a.n_kv + kvh) * a.head_dim;
    v_cache[dst_off + tid] = vh[tid]; v_cache[dst_off + tid + half_d] = vh[tid + half_d];
  }
}

// 2. Fused EXL3 tree QKVG rotate_out + QK-norm + RoPE(rope_pos) + KV store(cache_pos) (TG=32, 0 B TG mem).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_tree_exl3_qkvg_rot_out_rope_kv(
    device const float* q_sums [[buffer(0)]], device const float* k_sums [[buffer(1)]],
    device const float* v_sums [[buffer(2)]], device const float* g_sums [[buffer(3)]],
    device const ushort* q_sv [[buffer(4)]], device const ushort* k_sv [[buffer(5)]],
    device const ushort* v_sv [[buffer(6)]], device const ushort* g_sv [[buffer(7)]],
    device bfloat* q_out [[buffer(8)]], device bfloat* g_out [[buffer(9)]],
    device bfloat* k_cache [[buffer(10)]], device bfloat* v_cache [[buffer(11)]],
    device const TreeRowMeta* tm [[buffer(12)]], constant TreeExl3QkvgRopeArgs& a [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint u = tg.x, r = tg.y, total_units = 2u * a.n_heads + a.n_kv;
  if (r >= a.rows || u >= total_units) return;
  const uint q_dim = a.n_heads * 128u, kv_dim = a.n_kv * 128u;

  if (u >= a.n_heads + a.n_kv) {
    const uint h = u - a.n_heads - a.n_kv;
    const uint k0 = h * 128u + lane * 4u;
    const ulong off = ulong(r) * q_dim + k0;
    const float4 g4 = *reinterpret_cast<device const float4*>(g_sums + off);
    float vg[4] = {g4.x, g4.y, g4.z, g4.w};
    mg_tree_exl3_hadamard_contig(vg, lane);
    const float4 gsc = mg_tree_exl3_scale4(g_sv, k0, (a.sv_signs_mask >> 3u) & 1u);
    *reinterpret_cast<device uint2*>(g_out + off) = mg_pack_bf4(float4(
        (vg[0] * MG_TREE_INV_SQRT128) * gsc.x, (vg[1] * MG_TREE_INV_SQRT128) * gsc.y,
        (vg[2] * MG_TREE_INV_SQRT128) * gsc.z, (vg[3] * MG_TREE_INV_SQRT128) * gsc.w));
    return;
  }

  const TreeRowMeta meta = tm[r];
  const bool is_q = (u < a.n_heads);
  const uint h = is_q ? u : (u - a.n_heads);
  const uint base = h * 128u;
  const ulong src_base = ulong(r) * (is_q ? q_dim : kv_dim) + base;
  device const float* sums = is_q ? q_sums : k_sums;
  device const ushort* sv = is_q ? q_sv : k_sv;
  const uint signs = is_q ? ((a.sv_signs_mask >> 0u) & 1u) : ((a.sv_signs_mask >> 1u) & 1u);

  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[src_base + lane + 32u * j];
  mg_tree_exl3_hadamard(v, lane);

  float x[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = base + lane + 32u * j;
    x[j] = float(bfloat((v[j] * MG_TREE_INV_SQRT128) * mg_tree_exl3_scale(sv, idx, signs)));
  }

  const float part0 = simd_sum(x[0] * x[0] + x[2] * x[2]);
  const float part1 = simd_sum(x[1] * x[1] + x[3] * x[3]);
  const float rstd = rsqrt((part0 + part1) / 128.0f + a.eps);
  const float scale = is_q ? (rstd * a.qk_scale) : rstd;

  float y0a = float(bfloat(x[0] * scale));
  float y1a = float(bfloat(x[2] * scale));
  float y0b = float(bfloat(x[1] * scale));
  float y1b = float(bfloat(x[3] * scale));

  if (a.theta > 0.0f) {
    const float exp_a = -float(2u * lane) / 128.0f;
    const float inv_a = (a.rope_mode != 0u) ? exp2(exp_a * log2(a.theta)) : precise::pow(a.theta, exp_a);
    const float ang_a = float(meta.rope_pos) * inv_a;
    const float ca = precise::cos(ang_a), sa = precise::sin(ang_a);
    const float r0a = y0a * ca - y1a * sa, r1a = y1a * ca + y0a * sa;
    y0a = r0a; y1a = r1a;

    const float exp_b = -float(2u * (lane + 32u)) / 128.0f;
    const float inv_b = (a.rope_mode != 0u) ? exp2(exp_b * log2(a.theta)) : precise::pow(a.theta, exp_b);
    const float ang_b = float(meta.rope_pos) * inv_b;
    const float cb = precise::cos(ang_b), sb = precise::sin(ang_b);
    const float r0b = y0b * cb - y1b * sb, r1b = y1b * cb + y0b * sb;
    y0b = r0b; y1b = r1b;
  }

  if (is_q) {
    device bfloat* qh = q_out + src_base;
    qh[lane] = bfloat(y0a); qh[lane + 32u] = bfloat(y0b);
    qh[lane + 64u] = bfloat(y1a); qh[lane + 96u] = bfloat(y1b);
  } else {
    const uint cpos = (a.ring_mask != 0u) ? (meta.cache_pos & a.ring_mask) : meta.cache_pos;
    const ulong dst_off = ((ulong(meta.slot) * a.kv_stride_slot + cpos) * a.n_kv + h) * 128u;
    k_cache[dst_off + lane] = bfloat(y0a); k_cache[dst_off + lane + 32u] = bfloat(y0b);
    k_cache[dst_off + lane + 64u] = bfloat(y1a); k_cache[dst_off + lane + 96u] = bfloat(y1b);

    const uint k0 = base + lane * 4u;
    const float4 v4 = *reinterpret_cast<device const float4*>(v_sums + src_base + lane * 4u);
    float vv[4] = {v4.x, v4.y, v4.z, v4.w};
    mg_tree_exl3_hadamard_contig(vv, lane);
    const float4 vsc = mg_tree_exl3_scale4(v_sv, k0, (a.sv_signs_mask >> 2u) & 1u);
    *reinterpret_cast<device uint2*>(v_cache + dst_off + lane * 4u) = mg_pack_bf4(float4(
        (vv[0] * MG_TREE_INV_SQRT128) * vsc.x, (vv[1] * MG_TREE_INV_SQRT128) * vsc.y,
        (vv[2] * MG_TREE_INV_SQRT128) * vsc.z, (vv[3] * MG_TREE_INV_SQRT128) * vsc.w));
  }
}

// 3. Tree Split-K GQA FlashDecoding with 32-bit ancestor mask (0-ULP with mg_attn_decode_split, TG=128, 0 B TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_attn_split(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const TreeRowMeta* tm [[buffer(3)]],
    device bfloat* out [[buffer(4)]], device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]], device float* part_l [[buffer(7)]],
    device const bfloat* gate [[buffer(8)]], constant TreeAttnArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg, r = tg.y, sp = tg.z;
  if (r >= a.rows || h >= a.n_heads || sp >= a.splits) return;
  const uint kvh = h / (a.n_heads / a.n_kv);
  const TreeRowMeta meta = tm[r];
  const uint pos = meta.rope_pos, slot = meta.slot;

  uchar anc_rows[16];
  uint n_anc = 0u;
  const uint row_lim = min(a.rows, 16u);
  for (uint j = 0u; j < row_lim; ++j) {
    if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);
  }

  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min = (is_sliding && (pos + 1u) > a.window) ? (pos + 1u - a.window) : 0u;
  const uint k_len = (pos + 1u) - k_min;
  const uint chunk = (k_len + a.splits - 1u) / a.splits;
  const uint s_lo = min(k_len, sp * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);

  const uint d0 = lane * 4u;
  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  device const uint2* q_ptr = reinterpret_cast<device const uint2*>(q + head_base);
  const float4 qv = mg_bf16x4(q_ptr[lane]);

  float4 acc = float4(0.0f);
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint t = s_lo; t < s_hi; ++t) {
    const uint logical_pos = k_min + t;
    const uint k_pos = (logical_pos < a.base_pos)
        ? logical_pos
        : (a.base_pos + uint(anc_rows[min(logical_pos - a.base_pos, n_anc - 1u)]));
    const uint cpos = is_sliding ? (k_pos & a.ring_mask) : k_pos;
    const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
    device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
    device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
    const float4 kv = mg_bf16x4(kp[lane]);
    const float4 vv = mg_bf16x4(vp[lane]);

    const float score = simd_sum(dot(qv, kv)) * a.sm_scale;
    const float new_m = max(m_val, score);
    const float exp_old = (m_val == -INFINITY) ? 0.0f : precise::exp(m_val - new_m);
    const float exp_cur = precise::exp(score - new_m);
    acc = acc * exp_old + vv * exp_cur;
    l_val = l_val * exp_old + exp_cur;
    m_val = new_m;
  }

  if (a.splits == 1u) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device const uint2* gp = reinterpret_cast<device const uint2*>(gate + head_base);
    const float4 gv = mg_bf16x4(gp[lane]);
    const float4 av = float4(bfloat4(acc * inv_l));
    const float4 gated = float4(
        mg_sigmoid(gv.x) * av.x, mg_sigmoid(gv.y) * av.y,
        mg_sigmoid(gv.z) * av.z, mg_sigmoid(gv.w) * av.w);
    device uint2* op = reinterpret_cast<device uint2*>(out + head_base);
    op[lane] = mg_pack_bf4(gated);
  } else {
    const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc.x; po[1] = acc.y; po[2] = acc.z; po[3] = acc.w;
    if (lane == 0u) { part_m[idx] = m_val; part_l[idx] = l_val; }
  }
}

// 3b. Shared 0-ULP GQA-HPT 1-exp uniform-branch + BLOCK=4 prefetched accumulator (no FMA contraction -> 0-ULP exact).
template <uint HPT>
inline void mg_tree_gqa_step(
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

template <uint HPT>
inline void mg_tree_gqa_accum(
    device const bfloat* q, device const bfloat* k_cache, device const bfloat* v_cache,
    TreeRowMeta meta, constant TreeAttnArgs& a, uint h0, uint r, uint sp, uint n_splits, uint lane,
    thread float4 (&acc)[HPT], thread float (&m_val)[HPT], thread float (&l_val)[HPT]) {
  const uint kvh = h0 / (a.n_heads / a.n_kv);
  uchar anc_rows[16];
  uint n_anc = 0u;
  const uint row_lim = min(a.rows, 16u);
  for (uint j = 0u; j < row_lim; ++j) if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);

  const bool is_sliding = (a.ring_mask != 0u);
  const uint pos = meta.rope_pos;
  const uint k_min = (is_sliding && (pos + 1u) > a.window) ? (pos + 1u - a.window) : 0u;
  const uint k_len = (pos + 1u) - k_min;
  const uint chunk = (k_len + n_splits - 1u) / n_splits;
  const uint s_lo = min(k_len, sp * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);

  float4 qv[HPT];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < HPT; ++i) {
    qv[i] = mg_bf16x4(reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h0 + i) * 128u)[lane]);
    acc[i] = float4(0.0f); m_val[i] = -INFINITY; l_val[i] = 0.0f;
  }

  const ulong slot_base = ulong(meta.slot) * a.kv_stride_slot * a.n_kv * 128u + ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;
  const uint pre_lim = (a.base_pos > k_min) ? min(s_hi, a.base_pos - k_min) : s_lo;

  uint t = s_lo;
  for (; t + 3u < pre_lim; t += 4u) {
    const uint p0 = k_min + t, p1 = p0 + 1u, p2 = p0 + 2u, p3 = p0 + 3u;
    const ulong o0 = slot_base + ulong(is_sliding ? (p0 & a.ring_mask) : p0) * step_stride;
    const ulong o1 = slot_base + ulong(is_sliding ? (p1 & a.ring_mask) : p1) * step_stride;
    const ulong o2 = slot_base + ulong(is_sliding ? (p2 & a.ring_mask) : p2) * step_stride;
    const ulong o3 = slot_base + ulong(is_sliding ? (p3 & a.ring_mask) : p3) * step_stride;
    const uint2 rk0 = reinterpret_cast<device const uint2*>(k_cache + o0)[lane];
    const uint2 rk1 = reinterpret_cast<device const uint2*>(k_cache + o1)[lane];
    const uint2 rk2 = reinterpret_cast<device const uint2*>(k_cache + o2)[lane];
    const uint2 rk3 = reinterpret_cast<device const uint2*>(k_cache + o3)[lane];
    const uint2 rv0 = reinterpret_cast<device const uint2*>(v_cache + o0)[lane];
    const uint2 rv1 = reinterpret_cast<device const uint2*>(v_cache + o1)[lane];
    const uint2 rv2 = reinterpret_cast<device const uint2*>(v_cache + o2)[lane];
    const uint2 rv3 = reinterpret_cast<device const uint2*>(v_cache + o3)[lane];
    mg_tree_gqa_step<HPT>(qv, mg_bf16x4(rk0), mg_bf16x4(rv0), a.sm_scale, acc, m_val, l_val);
    mg_tree_gqa_step<HPT>(qv, mg_bf16x4(rk1), mg_bf16x4(rv1), a.sm_scale, acc, m_val, l_val);
    mg_tree_gqa_step<HPT>(qv, mg_bf16x4(rk2), mg_bf16x4(rv2), a.sm_scale, acc, m_val, l_val);
    mg_tree_gqa_step<HPT>(qv, mg_bf16x4(rk3), mg_bf16x4(rv3), a.sm_scale, acc, m_val, l_val);
  }
  for (; t < pre_lim; ++t) {
    const uint kp = k_min + t;
    const ulong kv_off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
    mg_tree_gqa_step<HPT>(qv, mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + kv_off)[lane]),
        mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + kv_off)[lane]), a.sm_scale, acc, m_val, l_val);
  }
  for (uint u = max(s_lo, pre_lim); u < s_hi; ++u) {
    const uint kp = a.base_pos + uint(anc_rows[min((k_min + u) - a.base_pos, n_anc - 1u)]);
    const ulong kv_off = slot_base + ulong(is_sliding ? (kp & a.ring_mask) : kp) * step_stride;
    mg_tree_gqa_step<HPT>(qv, mg_bf16x4(reinterpret_cast<device const uint2*>(k_cache + kv_off)[lane]),
        mg_bf16x4(reinterpret_cast<device const uint2*>(v_cache + kv_off)[lane]), a.sm_scale, acc, m_val, l_val);
  }
}

inline void mg_tree_epilogue_rot_in(
    float4 tot_o, float l_tot, device const bfloat* gate, device const ushort* o_su,
    device half* rot_o, uint r, uint h, uint n_heads, uint su_signs, uint lane) {
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : (isnan(l_tot) ? NAN : 0.0f);
  const ulong head_base = (ulong(r) * n_heads + h) * 128u;
  const float4 gv = mg_bf16x4(reinterpret_cast<device const uint2*>(gate + head_base)[lane]);
  const float4 av = float4(bfloat4(tot_o * inv_l));
  const float4 gated_bf = float4(bfloat4(float4(
      mg_sigmoid(gv.x) * av.x, mg_sigmoid(gv.y) * av.y, mg_sigmoid(gv.z) * av.z, mg_sigmoid(gv.w) * av.w)));
  const uint k0 = h * 128u + lane * 4u;
  const float4 p4 = gated_bf * mg_tree_exl3_scale4(o_su, k0, su_signs);
  float v[4] = {p4.x, p4.y, p4.z, p4.w};
  mg_tree_exl3_hadamard_contig(v, lane);
  *reinterpret_cast<device half4*>(rot_o + head_base + lane * 4u) = half4(
      half(v[0] * MG_TREE_INV_SQRT128), half(v[1] * MG_TREE_INV_SQRT128),
      half(v[2] * MG_TREE_INV_SQRT128), half(v[3] * MG_TREE_INV_SQRT128));
}

// 3c. 0-ULP One-pass 4-partition GQA-2 BLOCK=4 tree attention + OutGate + o_proj rot_in (SWA, TG=128, 4160 B TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_attn_1pass_rot_in(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const TreeRowMeta* tm [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]], device const ushort* o_su [[buffer(5)]],
    device half* rot_o [[buffer(6)]], constant TreeAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 sm_o[4][2][32]; threadgroup float sm_m[4][2]; threadgroup float sm_l[4][2];
  const uint h0 = tg.x * 2u, r = tg.y;
  if (r >= a.rows || h0 + 1u >= a.n_heads) return;
  float4 acc[2]; float m_val[2]; float l_val[2];
  mg_tree_gqa_accum<2u>(q, k_cache, v_cache, tm[r], a, h0, r, sg, 4u, lane, acc, m_val, l_val);
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 2u; ++i) {
    sm_o[sg][i][lane] = acc[i];
    if (lane == 0u) { sm_m[sg][i] = m_val[i]; sm_l[sg][i] = l_val[i]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 2u) return;
  float m_max = -INFINITY, l_tot = 0.0f; float4 tot_o = float4(0.0f);
  for (uint sp = 0u; sp < 4u; ++sp) m_max = max(m_max, sm_m[sp][sg]);
  for (uint sp = 0u; sp < 4u; ++sp) {
    const float ms = sm_m[sp][sg], ls = sm_l[sp][sg];
    if (isnan(ls) || isnan(ms)) { tot_o = float4(NAN); l_tot = NAN; }
    else if (ls > 0.0f && ms > -INFINITY) { const float w = precise::exp(ms - m_max); tot_o += sm_o[sp][sg][lane] * w; l_tot += ls * w; }
  }
  mg_tree_epilogue_rot_in(tot_o, l_tot, gate, o_su, rot_o, r, h0 + sg, a.n_heads, a.splits, lane);
}

// 3d. 0-ULP 1-pass 16-part GQA-2 BLOCK=4 tree attn + OutGate + rot_in (Full <=4K, TG=512, 16640 B TG).
[[kernel, max_total_threads_per_threadgroup(512)]] void mg_tree_attn_1pass16_rot_in(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const TreeRowMeta* tm [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]], device const ushort* o_su [[buffer(5)]],
    device half* rot_o [[buffer(6)]], constant TreeAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 sm_o[16][2][32]; threadgroup float sm_m[16][2]; threadgroup float sm_l[16][2];
  const uint h0 = tg.x * 2u, r = tg.y;
  if (r >= a.rows || h0 + 1u >= a.n_heads) return;
  float4 acc[2]; float m_val[2]; float l_val[2];
  mg_tree_gqa_accum<2u>(q, k_cache, v_cache, tm[r], a, h0, r, sg, 16u, lane, acc, m_val, l_val);
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 2u; ++i) {
    sm_o[sg][i][lane] = acc[i];
    if (lane == 0u) { sm_m[sg][i] = m_val[i]; sm_l[sg][i] = l_val[i]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 2u) return;
  float m_max = -INFINITY, l_tot = 0.0f; float4 tot_o = float4(0.0f);
  for (uint sp = 0u; sp < 16u; ++sp) m_max = max(m_max, sm_m[sp][sg]);
  for (uint sp = 0u; sp < 16u; ++sp) {
    const float ms = sm_m[sp][sg], ls = sm_l[sp][sg];
    if (isnan(ls) || isnan(ms)) { tot_o = float4(NAN); l_tot = NAN; }
    else if (ls > 0.0f && ms > -INFINITY) { const float w = precise::exp(ms - m_max); tot_o += sm_o[sp][sg][lane] * w; l_tot += ls * w; }
  }
  mg_tree_epilogue_rot_in(tot_o, l_tot, gate, o_su, rot_o, r, h0 + sg, a.n_heads, a.splits, lane);
}

// 3e. 0-ULP Split-K GQA-4 BLOCK=4 tree attention (4 splits/TG, 4 Q heads/SG share KV, Full >4K, TG=128, 0 B TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_attn_split_gqa4(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const TreeRowMeta* tm [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]], constant TreeAttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h0 = tg.x * 4u, r = tg.y, sp = tg.z * 4u + sg;
  if (r >= a.rows || h0 + 3u >= a.n_heads || sp >= a.splits) return;
  float4 acc[4]; float m_val[4]; float l_val[4];
  mg_tree_gqa_accum<4u>(q, k_cache, v_cache, tm[r], a, h0, r, sp, a.splits, lane, acc, m_val, l_val);
  const uint d0 = lane * 4u;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const ulong idx = (ulong(r) * a.n_heads + h0 + i) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc[i].x; po[1] = acc[i].y; po[2] = acc[i].z; po[3] = acc[i].w;
    if (lane == 0u) { part_m[idx] = m_val[i]; part_l[idx] = l_val[i]; }
  }
}

// 4. Tree DFlash-2 context K/V norm + NeoX RoPE(rope_pos) + ring store(cache_pos) (TG=64, 8 B TG mem).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_tree_df_qk_norm_rope_kv(
    device const bfloat* k_in [[buffer(0)]], device const bfloat* v_in [[buffer(1)]],
    device const bfloat* kw [[buffer(2)]], device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]], device const TreeRowMeta* tm [[buffer(5)]],
    constant TreeDfQkRopeArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2];
  const uint head = tg.x, r = tg.y, half_d = a.head_dim >> 1;
  if (r >= a.rows || head >= a.n_kv || tid >= half_d) return;
  const TreeRowMeta meta = tm[r];
  device const bfloat* kp = k_in + (ulong(r) * a.n_kv + head) * a.head_dim;
  const float x0 = float(kp[tid]), x1 = float(kp[tid + half_d]);
  const float ss = simd_sum(x0 * x0 + x1 * x1);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((part[0] + part[1]) / float(a.head_dim) + a.eps);
  const float y0 = float(bfloat(float(kw[tid]) * float(bfloat(x0 * rstd))));
  const float y1 = float(bfloat(float(kw[tid + half_d]) * float(bfloat(x1 * rstd))));
  const float inv_freq = exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta));
  const float ang = float(meta.rope_pos) * inv_freq;
  const float c = precise::cos(ang), s = precise::sin(ang);
  const float ry0 = y0 * c - y1 * s, ry1 = y1 * c + y0 * s;
  const uint cpos = meta.cache_pos & a.ring_mask;
  const ulong dst_off = ((ulong(meta.slot) * a.ring_size + cpos) * a.n_kv + head) * a.head_dim;
  k_cache[dst_off + tid] = bfloat(ry0); k_cache[dst_off + tid + half_d] = bfloat(ry1);
  device const bfloat* vp = v_in + (ulong(r) * a.n_kv + head) * a.head_dim;
  v_cache[dst_off + tid] = vp[tid]; v_cache[dst_off + tid + half_d] = vp[tid + half_d];
}

// 5. Race-free in-place KV compaction along strictly increasing winning tree path (TG=128, 0 B TG mem).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_tree_compact_kv(
    device bfloat* k_cache [[buffer(0)]], device bfloat* v_cache [[buffer(1)]],
    constant TreeCompactArgs& a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint kvh = tg;
  if (kvh >= a.n_kv) return;
  const ulong slot_base = ulong(a.slot) * a.kv_stride_slot * a.n_kv * a.head_dim;
  const ulong step_stride = ulong(a.n_kv) * a.head_dim, kvh_off = ulong(kvh) * a.head_dim;
  const uint n = min(a.path_len, 16u);
  for (uint j = 0u; j < n; ++j) {
    const uint src_r = a.path[j];
    if (src_r == j) continue;
    const uint src_pos = a.base_pos + src_r, dst_pos = a.base_pos + j;
    const uint src_c = (a.ring_mask != 0u) ? (src_pos & a.ring_mask) : src_pos;
    const uint dst_c = (a.ring_mask != 0u) ? (dst_pos & a.ring_mask) : dst_pos;
    const ulong src_off = slot_base + ulong(src_c) * step_stride + kvh_off;
    const ulong dst_off = slot_base + ulong(dst_c) * step_stride + kvh_off;
    for (uint d = tid; d < a.head_dim; d += 128u) {
      k_cache[dst_off + d] = k_cache[src_off + d]; v_cache[dst_off + d] = v_cache[src_off + d];
    }
  }
}

// 6. DFlash-2 CandidateSelector conditional softmax lattice edge_probs[slots][top][top] (TG=256, 1088 B TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_tree_edges(
    device const float* uv [[buffer(0)]], device const uint* ui [[buffer(1)]],
    device const bfloat* sg_h [[buffer(2)]], device const bfloat* pred_cb [[buffer(3)]],
    device const bfloat* succ_cb [[buffer(4)]], device float* edge_probs [[buffer(5)]],
    constant DfTreeEdgesArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ah_tg[256];
  threadgroup float scores[16];
  const uint p = tg.x, e = tg.y;
  if (e >= a.slots || p >= a.top) return;
  const ulong out_base = (ulong(e) * a.top + p) * a.top;
  if (e == 0u && p > 0u) { if (tid < a.top) edge_probs[out_base + tid] = 0.0f; return; }
  const uint prev = (e == 0u) ? a.anchor_tok : ui[ulong(e - 1u) * a.top + p];
  if (prev >= a.vocab) { if (tid < a.top) edge_probs[out_base + tid] = 0.0f; return; }

  ah_tg[tid] = float(bfloat(float(pred_cb[ulong(prev) * 256u + tid]) * float(sg_h[ulong(e) * 256u + tid])));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_off = ulong(e) * a.top;
  #pragma unroll
  for (uint ci = 0u; ci < 2u; ++ci) {
    const uint c = sg * 2u + ci;
    if (c < a.top) {
      const uint cand = ui[row_off + c];
      if (cand < a.vocab) {
        device const bfloat* brow = succ_cb + ulong(cand) * 256u + lane * 8u;
        const float4 b0 = mg_load_bf16x4(brow), b1 = mg_load_bf16x4(brow + 4u);
        const float4 a0 = float4(ah_tg[lane * 8u], ah_tg[lane * 8u + 1u], ah_tg[lane * 8u + 2u], ah_tg[lane * 8u + 3u]);
        const float4 a1 = float4(ah_tg[lane * 8u + 4u], ah_tg[lane * 8u + 5u], ah_tg[lane * 8u + 6u], ah_tg[lane * 8u + 7u]);
        const float pair = simd_sum(dot(a0, b0) + dot(a1, b1));
        if (lane == 0u) scores[c] = uv[row_off + c] + pair;
      } else if (lane == 0u) {
        scores[c] = -INFINITY;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const bool valid = (lane < a.top);
    const float s = valid ? scores[lane] : -INFINITY;
    const float m = simd_max(s);
    const float ex = (valid && isfinite(m) && isfinite(s)) ? precise::exp(s - m) : 0.0f;
    const float tot = simd_sum(ex);
    if (valid) edge_probs[out_base + lane] = (tot > 0.0f) ? (ex / tot) : 0.0f;
  }
}
