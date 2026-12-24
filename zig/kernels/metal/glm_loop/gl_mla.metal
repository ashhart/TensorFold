// GLM-5.4 (glm_loop) interleaved MRoPE, DSA WHT indexer, and absorbed dual-bank sparse MLA kernels.
#include "gl_common.h"

constant constexpr uint GL_A_SPLITS = 16u;
constant constexpr uint GL_TOT_SPLITS = 17u; // 0..15 = Bank A (Cycle 0 / full), 16 = Bank B (Cycle 1 SWA)

struct RowMeta {
  uint slot, seq_pos, pos_t, pos_h, pos_w, pad0, pad1, pad2;
};

struct IndexArgs {
  uint rows, ih, id, rope, topk, max_ctx, score_stride, pad0;
  float eps, key_scale, head_scale;
  uint pad1;
};

struct MlaArgs {
  uint rows, heads, nope, rope, v_dim, kv_lora, kv_width, kvb_scale_cols;
  uint max_ctx, swa_window, topk, is_dual, is_swa_store;
  float eps, scale;
  uint swa_cap;
};

inline float2 gl_mrope(float even, float odd, RowMeta rm, device const float* inv_freq,
                       device const uint* axis_map, uint pair_idx) {
  const uint axis = axis_map[pair_idx];
  const uint pos = (axis == 0u) ? rm.pos_t : ((axis == 1u) ? rm.pos_h : rm.pos_w);
  const float a = float(pos) * inv_freq[pair_idx];
  const float c = precise::cos(a);
  const float s = precise::sin(a);
  return float2(fma(even, c, -(odd * s)), fma(odd, c, even * s));
}

// Orthonormal Walsh-Hadamard transform on threadgroup array `vals[0..id)` (id power of 2 <= 128).
inline void gl_wht_inplace(threadgroup float* vals, uint id, uint t) {
  for (uint stride = 1u; stride < id; stride <<= 1u) {
    if (t < id) {
      const bool is_left = ((t & stride) == 0u);
      const float self_v = vals[t];
      const float mate_v = vals[t ^ stride];
      const float next_v = is_left ? (self_v + mate_v) : (mate_v - self_v);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vals[t] = next_v;
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Indexer K: LayerNorm(eps=1e-6) -> interleaved MRoPE on [0..rope) -> WHT basis -> BF16 into index_cache.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_index_key(
    device const bfloat* wk_out [[buffer(0)]], device const bfloat* kn_w [[buffer(1)]],
    device const bfloat* kn_b [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]], device const RowMeta* rows [[buffer(5)]],
    device bfloat* cache [[buffer(6)]], constant IndexArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float tmp[128];
  threadgroup float basis[128];
  const uint id = a.id;
  device const bfloat* src = wk_out + ulong(r) * id;
  tmp[t] = (t < id) ? float(src[t]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float mean_s, rstd_s;
  if (t == 0u) {
    float s = 0.0f;
    for (uint i = 0u; i < id; ++i) s += tmp[i];
    const float mean = s / float(id);
    float v = 0.0f;
    for (uint i = 0u; i < id; ++i) {
      const float d = tmp[i] - mean;
      v = fma(d, d, v);
    }
    mean_s = mean;
    rstd_s = precise::rsqrt(v / float(id) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < id) {
    tmp[t] = float(bfloat(fma((tmp[t] - mean_s) * rstd_s, float(kn_w[t]), float(kn_b[t]))));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const RowMeta rm = rows[r];
  const uint half_r = a.rope >> 1;
  if (t < half_r) {
    const float2 rot = gl_mrope(tmp[2u * t], tmp[2u * t + 1u], rm, inv_freq, axis_map, t);
    basis[t] = float(bfloat(rot.x));
    basis[half_r + t] = float(bfloat(rot.y));
  } else if (t >= a.rope && t < id) {
    basis[t] = tmp[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gl_wht_inplace(basis, id, t);
  if (t < id) {
    const float norm = precise::rsqrt(float(id));
    cache[(ulong(rm.slot) * a.max_ctx + rm.seq_pos) * id + t] = bfloat(basis[t] * norm);
  }
}

// Indexer Q: interleaved MRoPE + WHT -> q_idx[r, h, id] (grid (ih, rows, 1), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_index_q_prep(
    device const bfloat* wqb_out [[buffer(0)]], device const float* inv_freq [[buffer(1)]],
    device const uint* axis_map [[buffer(2)]], device const RowMeta* rows [[buffer(3)]],
    device bfloat* q_idx [[buffer(4)]], constant IndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x;
  const uint r = tg.y;
  if (h >= a.ih || r >= a.rows) return;
  threadgroup float basis[128];
  const uint id = a.id;
  const RowMeta rm = rows[r];
  device const bfloat* src = wqb_out + (ulong(r) * a.ih + h) * id;
  const uint half_r = a.rope >> 1;
  if (t < half_r) {
    const float2 rot = gl_mrope(float(src[2u * t]), float(src[2u * t + 1u]), rm, inv_freq, axis_map, t);
    basis[t] = float(bfloat(rot.x));
    basis[half_r + t] = float(bfloat(rot.y));
  } else if (t >= a.rope && t < id) {
    basis[t] = float(src[t]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gl_wht_inplace(basis, id, t);
  if (t < id) {
    const float norm = precise::rsqrt(float(id));
    q_idx[(ulong(r) * a.ih + h) * id + t] = bfloat(basis[t] * norm);
  }
}

// Indexer scores: 1 simdgroup per key j (grid (ceil(keys/8), rows), tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_scores(
    device const bfloat* q_idx [[buffer(0)]], device const float* weights_proj [[buffer(1)]],
    device const bfloat* cache [[buffer(2)]], device const RowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]], constant IndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y;
  if (r >= a.rows) return;
  const RowMeta rm = rows[r];
  const uint j = tg.x * 8u + sg;
  threadgroup float ws[64];
  if (t < a.ih) ws[t] = weights_proj[ulong(r) * a.ih + t] * a.head_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j > rm.seq_pos) return;
  device const bfloat* k = cache + (ulong(rm.slot) * a.max_ctx + j) * a.id;
  device const bfloat* qr = q_idx + ulong(r) * a.ih * a.id;
  float total = 0.0f;
  if (a.id == 128u) {
    const uint c = lane << 2;
    const float4 kv = gl_load_bf4(k + c);
    for (uint h = 0u; h < a.ih; ++h) {
      const float4 qv = gl_load_bf4(qr + ulong(h) * 128u + c);
      float d = fma(qv.w, kv.w, fma(qv.z, kv.z, fma(qv.y, kv.y, qv.x * kv.x)));
      const float sc = gl_simd_sum(d) * a.key_scale;
      if (sc > 0.0f) total = fma(sc, ws[h], total);
    }
  } else {
    float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = lane + 32u * i;
      if (c < a.id) kv[i] = float(k[c]);
    }
    for (uint h = 0u; h < a.ih; ++h) {
      device const bfloat* qh = qr + ulong(h) * a.id;
      float d = 0.0f;
      for (uint i = 0u; i < 4u; ++i) {
        const uint c = lane + 32u * i;
        if (c < a.id) d = fma(float(qh[c]), kv[i], d);
      }
      const float sc = gl_simd_sum(d) * a.key_scale;
      if (sc > 0.0f) total = fma(sc, ws[h], total);
    }
  }
  if (lane == 0u) scores[ulong(r) * a.score_stride + j] = total;
}

inline uint gl_f32_to_ord(float v) {
  if (isnan(v)) return 0u;
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Deterministic causal Top-K via 4-pass radix select + ordered ascending compaction (tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_topk(
    device const float* scores [[buffer(0)]], device const RowMeta* rows [[buffer(1)]],
    device uint* topk_out [[buffer(2)]], device uint* nkeys_out [[buffer(3)]],
    constant IndexArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const RowMeta rm = rows[r];
  const uint total = rm.seq_pos + 1u;
  device uint* dst = topk_out + ulong(r) * a.topk;
  if (total <= a.topk) {
    for (uint j = t; j < total; j += 256u) dst[j] = j;
    if (t == 0u) nkeys_out[r] = total;
    return;
  }
  device const float* sr = scores + ulong(r) * a.score_stride;
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix_val, rem_k, sg_eq[8], sg_sel[8];
  if (t == 0u) { prefix_val = 0u; rem_k = a.topk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint mask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pref = prefix_val;
    for (uint j = t; j < total; j += 256u) {
      const uint ord = gl_f32_to_ord(sr[j]);
      if ((ord & mask) == pref) {
        atomic_fetch_add_explicit(&hist[(ord >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint need = rem_k;
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cnt >= need) { prefix_val = pref | (uint(b) << uint(shift)); rem_k = need; break; }
        need -= cnt;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mask |= (0xFFu << uint(shift));
  }
  const uint thresh = prefix_val, eq_need = rem_k;
  uint eq_taken = 0u, out_cur = 0u;
  for (uint base = 0u; base < total && out_cur < a.topk; base += 256u) {
    const uint j = base + t;
    const bool ok = (j < total);
    const uint ord = ok ? gl_f32_to_ord(sr[j]) : 0u;
    const uint is_gt = (ok && ord > thresh) ? 1u : 0u;
    const uint is_eq = (ok && ord == thresh) ? 1u : 0u;
    const uint eq_l = simd_prefix_exclusive_sum(is_eq);
    if (lane == 31u) sg_eq[sg] = eq_l + is_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_o = 0u, eq_t = 0u;
    for (uint s = 0u; s < 8u; ++s) { if (s < sg) eq_o += sg_eq[s]; eq_t += sg_eq[s]; }
    const uint sel = is_gt | ((is_eq != 0u && (eq_taken + eq_o + eq_l) < eq_need) ? 1u : 0u);
    const uint sel_l = simd_prefix_exclusive_sum(sel);
    if (lane == 31u) sg_sel[sg] = sel_l + sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sel_o = 0u, sel_t = 0u;
    for (uint s = 0u; s < 8u; ++s) { if (s < sg) sel_o += sg_sel[s]; sel_t += sg_sel[s]; }
    if (sel != 0u && (out_cur + sel_o + sel_l) < a.topk) dst[out_cur + sel_o + sel_l] = j;
    eq_taken += eq_t;
    out_cur += sel_t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0u) nkeys_out[r] = a.topk;
}

// Store KV latent (kv_a_layernorm) + roped k_pe into full bank or Cycle-1 SWA ring bank.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_kv_store(
    device const bfloat* kv_a_out [[buffer(0)]], device const bfloat* kv_norm_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]], device const uint* axis_map [[buffer(3)]],
    device const RowMeta* rows [[buffer(4)]], device bfloat* kv_cache [[buffer(5)]],
    constant MlaArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device const bfloat* src = kv_a_out + ulong(r) * a.kv_width;
  float ss = 0.0f;
  for (uint d = t; d < a.kv_lora; d += 256u) {
    const float v = float(src[d]);
    ss = fma(v, v, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.kv_lora) + a.eps);
  const RowMeta rm = rows[r];
  const uint slot_keys = a.is_swa_store ? a.swa_cap : a.max_ctx;
  const uint cache_pos = a.is_swa_store ? (rm.seq_pos % a.swa_cap) : rm.seq_pos;
  device bfloat* dst = kv_cache + (ulong(rm.slot) * slot_keys + cache_pos) * a.kv_width;
  for (uint d = t; d < a.kv_lora; d += 256u) {
    dst[d] = bfloat(float(src[d]) * rstd * float(kv_norm_w[d]));
  }
  const uint half_r = a.rope >> 1;
  if (t < half_r) {
    const float2 rot = gl_mrope(float(src[a.kv_lora + 2u * t]), float(src[a.kv_lora + 2u * t + 1u]),
                                rm, inv_freq, axis_map, t);
    dst[a.kv_lora + 2u * t] = bfloat(rot.x);
    dst[a.kv_lora + 2u * t + 1u] = bfloat(rot.y);
  }
}

// Q absorb (MXFP8 kv_b_proj) + MRoPE -> q_lat, q_rope (8-row tile, grid (ceil(kv_lora/256), heads, ceil(rows/8))).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_q_absorb_mxfp8(
    device const bfloat* q_b_out [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]], device const RowMeta* rows [[buffer(5)]],
    device float* q_lat [[buffer(6)]], device float* q_rope [[buffer(7)]], constant MlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint c = tg.x * 256u + t;
  const uint h = tg.y;
  const uint r0 = tg.z * 8u;
  if (h >= a.heads || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const uint qk_dim = a.nope + a.rope;
  threadgroup float qs[8][256];
  if (t < a.nope) {
    for (uint i = 0u; i < nr; ++i) qs[i][t] = float(q_b_out[(ulong(r0 + i) * a.heads + h) * qk_dim + t]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c < a.kv_lora) {
    const uint head_row0 = h * (a.nope + a.v_dim), sblk = c >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (nr == 1u) {
      for (uint d = 0u; d < a.nope; ++d) {
        const ulong ri = ulong(head_row0 + d);
        a0 = fma(qs[0][d], gl_e4m3(kvb_w[ri * a.kv_lora + c]) * gl_e8m0(kvb_s[ri * a.kvb_scale_cols + sblk]), a0);
      }
      q_lat[(ulong(r0) * a.heads + h) * a.kv_lora + c] = float(bfloat(a0));
    } else {
      for (uint d = 0u; d < a.nope; ++d) {
        const ulong ri = ulong(head_row0 + d);
        const float wf = gl_e4m3(kvb_w[ri * a.kv_lora + c]) * gl_e8m0(kvb_s[ri * a.kvb_scale_cols + sblk]);
        a0 = fma(qs[0][d], wf, a0);
        if (nr > 1u) a1 = fma(qs[1][d], wf, a1); if (nr > 2u) a2 = fma(qs[2][d], wf, a2);
        if (nr > 3u) a3 = fma(qs[3][d], wf, a3); if (nr > 4u) a4 = fma(qs[4][d], wf, a4);
        if (nr > 5u) a5 = fma(qs[5][d], wf, a5); if (nr > 6u) a6 = fma(qs[6][d], wf, a6);
        if (nr > 7u) a7 = fma(qs[7][d], wf, a7);
      }
      const ulong qs_s = ulong(a.heads) * a.kv_lora;
      device float* ql = q_lat + (ulong(r0) * a.heads + h) * a.kv_lora + c;
      ql[0] = float(bfloat(a0));
      if (nr > 1u) ql[qs_s] = float(bfloat(a1)); if (nr > 2u) ql[2u * qs_s] = float(bfloat(a2));
      if (nr > 3u) ql[3u * qs_s] = float(bfloat(a3)); if (nr > 4u) ql[4u * qs_s] = float(bfloat(a4));
      if (nr > 5u) ql[5u * qs_s] = float(bfloat(a5)); if (nr > 6u) ql[6u * qs_s] = float(bfloat(a6));
      if (nr > 7u) ql[7u * qs_s] = float(bfloat(a7));
    }
  }
  const uint half_r = a.rope >> 1;
  if (tg.x == 0u && t < half_r) {
    for (uint i = 0u; i < nr; ++i) {
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_mrope(float(qh[a.nope + 2u * t]), float(qh[a.nope + 2u * t + 1u]), rows[r0 + i], inv_freq, axis_map, t);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * t] = float(bfloat(rot.x));
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * t + 1u] = float(bfloat(rot.y));
    }
  }
}

// Q absorb (BF16 kv_b_proj, 8-row tile): for BF16 checkpoints and synthetic parity tests.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_q_absorb_bf16(
    device const bfloat* q_b_out [[buffer(0)]], device const bfloat* kvb_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]], device const uint* axis_map [[buffer(3)]],
    device const RowMeta* rows [[buffer(4)]], device float* q_lat [[buffer(5)]],
    device float* q_rope [[buffer(6)]], constant MlaArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint c = tg.x * 256u + t;
  const uint h = tg.y;
  const uint r0 = tg.z * 8u;
  if (h >= a.heads || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const uint qk_dim = a.nope + a.rope;
  threadgroup float qs[8][256];
  if (t < a.nope) {
    for (uint i = 0u; i < nr; ++i) qs[i][t] = float(q_b_out[(ulong(r0 + i) * a.heads + h) * qk_dim + t]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c < a.kv_lora) {
    const uint head_row0 = h * (a.nope + a.v_dim);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint d = 0u; d < a.nope; ++d) {
      const float wf = float(kvb_w[ulong(head_row0 + d) * a.kv_lora + c]);
      for (uint i = 0u; i < nr; ++i) acc[i] = fma(qs[i][d], wf, acc[i]);
    }
    for (uint i = 0u; i < nr; ++i) q_lat[(ulong(r0 + i) * a.heads + h) * a.kv_lora + c] = float(bfloat(acc[i]));
  }
  const uint half_r = a.rope >> 1;
  if (tg.x == 0u && t < half_r) {
    for (uint i = 0u; i < nr; ++i) {
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_mrope(float(qh[a.nope + 2u * t]), float(qh[a.nope + 2u * t + 1u]), rows[r0 + i], inv_freq, axis_map, t);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * t] = float(bfloat(rot.x));
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * t + 1u] = float(bfloat(rot.y));
    }
  }
}

inline uint2 gl_split_span(uint n, uint s) {
  const uint span = 128u * ((n + 128u * GL_A_SPLITS - 1u) / (128u * GL_A_SPLITS));
  return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// Split-K MLA attention over Bank A (0..15) + Bank B SWA (16) (4 simdgroups/tg).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_mla_attend(
    device const float* q_lat [[buffer(0)]], device const float* q_rope [[buffer(1)]],
    device const RowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]], constant MlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint s = tg.y;
  const uint r = tg.z;
  if (h >= a.heads || r >= a.rows) return;
  const RowMeta rm = rows[r];
  const uint pstride = a.kv_lora + 2u;
  device float* out = partial + ((ulong(r) * a.heads + h) * GL_TOT_SPLITS + s) * pstride;
  const bool is_bank_b = (s == GL_A_SPLITS);
  uint k_begin = 0u, k_end = 0u;
  if (is_bank_b) { if (!a.is_dual) return; k_end = min(rm.seq_pos + 1u, a.swa_window); } else { const uint2 sp = gl_split_span(nkeys_a[r], s); k_begin = sp.x; k_end = sp.y; }
  if (k_begin >= k_end) { if (lane == 0u) { out[0] = -INFINITY; out[1] = 0.0f; } return; }
  float m = -INFINITY, l = 0.0f;
  const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
  device const bfloat* base_a = cache_a + ulong(rm.slot) * a.max_ctx * a.kv_width;
  device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * a.kv_width;
  if (a.kv_lora == 512u && a.rope == 64u) {
    device const float* qp = q_lat + (ulong(r) * a.heads + h) * 512u + lane * 4u;
    device const float* qrp = q_rope + (ulong(r) * a.heads + h) * 64u;
    const float4 q0 = *reinterpret_cast<device const packed_float4*>(qp);
    const float4 q1 = *reinterpret_cast<device const packed_float4*>(qp + 128u);
    const float4 q2 = *reinterpret_cast<device const packed_float4*>(qp + 256u);
    const float4 q3 = *reinterpret_cast<device const packed_float4*>(qp + 384u);
    const float qr0 = qrp[lane], qr1 = qrp[32u + lane];
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    for (uint idx = k_begin; idx < k_end; ++idx) {
      device const bfloat* kv = is_bank_b ? (base_b + ulong((start_b + idx) % a.swa_cap) * a.kv_width)
                                          : (base_a + ulong(keys_a[ulong(r) * a.topk + idx]) * a.kv_width);
      const float4 k0 = gl_load_bf4(kv + lane * 4u), k1 = gl_load_bf4(kv + 128u + lane * 4u);
      const float4 k2 = gl_load_bf4(kv + 256u + lane * 4u), k3 = gl_load_bf4(kv + 384u + lane * 4u);
      float4 dp = fma(q3, k3, fma(q2, k2, fma(q1, k1, q0 * k0)));
      float p = (dp.x + dp.y) + (dp.z + dp.w);
      p = fma(qr0, float(kv[512u + lane]), p);
      p = fma(qr1, float(kv[544u + lane]), p);
      const float sc = gl_simd_sum(p) * a.scale;
      const float mn = max(m, sc);
      const float corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      o0 = fma(float4(e), k0, o0 * corr); o1 = fma(float4(e), k1, o1 * corr);
      o2 = fma(float4(e), k2, o2 * corr); o3 = fma(float4(e), k3, o3 * corr);
      m = mn;
    }
    if (lane == 0u) { out[0] = m; out[1] = l; }
    *reinterpret_cast<device packed_float4*>(out + 2u + lane * 4u) = o0;
    *reinterpret_cast<device packed_float4*>(out + 130u + lane * 4u) = o1;
    *reinterpret_cast<device packed_float4*>(out + 258u + lane * 4u) = o2;
    *reinterpret_cast<device packed_float4*>(out + 386u + lane * 4u) = o3;
    return;
  }
  float qv[16], qr[2], ov[16];
  for (uint i = 0u; i < 16u; ++i) { const uint c = lane + 32u * i; qv[i] = (c < a.kv_lora) ? q_lat[(ulong(r) * a.heads + h) * a.kv_lora + c] : 0.0f; ov[i] = 0.0f; }
  for (uint i = 0u; i < 2u; ++i) { const uint c = lane + 32u * i; qr[i] = (c < a.rope) ? q_rope[(ulong(r) * a.heads + h) * a.rope + c] : 0.0f; }
  for (uint idx = k_begin; idx < k_end; ++idx) {
    device const bfloat* kv = is_bank_b ? (base_b + ulong((start_b + idx) % a.swa_cap) * a.kv_width)
                                        : (base_a + ulong(keys_a[ulong(r) * a.topk + idx]) * a.kv_width);
    float kc[16]; float p = 0.0f;
    for (uint i = 0u; i < 16u; ++i) { const uint c = lane + 32u * i; kc[i] = (c < a.kv_lora) ? float(kv[c]) : 0.0f; p = fma(qv[i], kc[i], p); }
    for (uint i = 0u; i < 2u; ++i) { const uint c = lane + 32u * i; if (c < a.rope) p = fma(qr[i], float(kv[a.kv_lora + c]), p); }
    const float sc = gl_simd_sum(p) * a.scale;
    const float mn = max(m, sc); const float corr = precise::exp(m - mn), e = precise::exp(sc - mn);
    l = fma(l, corr, e);
    for (uint i = 0u; i < 16u; ++i) ov[i] = fma(e, kc[i], ov[i] * corr);
    m = mn;
  }
  if (lane == 0u) { out[0] = m; out[1] = l; }
  for (uint i = 0u; i < 16u; ++i) { const uint c = lane + 32u * i; if (c < a.kv_lora) out[2u + c] = ov[i]; }
}

// Merge Bank A (0..15) and Bank B (16) partials via exact FP32 LSE (grid (heads, rows)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_merge(
    device const float* partial [[buffer(0)]], device float* o_lat [[buffer(1)]], constant MlaArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x;
  const uint r = tg.y;
  if (h >= a.heads || r >= a.rows) return;
  const uint pstride = a.kv_lora + 2u;
  const uint nsplits = a.is_dual ? GL_TOT_SPLITS : GL_A_SPLITS;
  device const float* base = partial + (ulong(r) * a.heads + h) * GL_TOT_SPLITS * pstride;
  float M = -INFINITY;
  for (uint s = 0u; s < nsplits; ++s) {
    const float ms = base[ulong(s) * pstride];
    if (base[ulong(s) * pstride + 1u] > 0.0f) M = max(M, ms);
  }
  float L = 0.0f;
  for (uint s = 0u; s < nsplits; ++s) {
    const float ls = base[ulong(s) * pstride + 1u];
    if (ls > 0.0f) L = fma(ls, precise::exp(base[ulong(s) * pstride] - M), L);
  }
  for (uint c = t; c < a.kv_lora; c += 256u) {
    float acc = 0.0f;
    for (uint s = 0u; s < nsplits; ++s) {
      const float ls = base[ulong(s) * pstride + 1u];
      if (ls > 0.0f) {
        const float f = precise::exp(base[ulong(s) * pstride] - M);
        acc = fma(base[ulong(s) * pstride + 2u + c], f, acc);
      }
    }
    o_lat[(ulong(r) * a.heads + h) * a.kv_lora + c] = (L > 0.0f) ? float(bfloat(precise::divide(acc, L))) : 0.0f;
  }
}

inline float gl_dot_f4(device const float* p, float4 wf, float acc) {
  const float4 ov = *reinterpret_cast<device const packed_float4*>(p);
  return fma(ov.w, wf.w, fma(ov.z, wf.z, fma(ov.y, wf.y, fma(ov.x, wf.x, acc))));
}

// V up-projection (MXFP8 kv_b_proj, 8-row tile) -> o_v[r, h, vd] (grid (ceil(v_dim/8), heads, ceil(rows/8))).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_v_up_mxfp8(
    device const float* o_lat [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device bfloat* o_v [[buffer(3)]], constant MlaArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint vd = tg.x * 8u + sg;
  const uint h = tg.y;
  const uint r0 = tg.z * 8u;
  if (vd >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + vd);
  const uint nblks = a.kv_lora >> 5;
  device const uchar* wr = kvb_w + row_idx * a.kv_lora;
  device const uchar* sr = kvb_s + row_idx * a.kvb_scale_cols;
  const ulong rstride = ulong(a.heads) * a.kv_lora;
  device const float* ol0 = o_lat + (ulong(r0) * a.heads + h) * a.kv_lora;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if ((a.kv_lora & 127u) == 0u) {
    const uint sub = lane >> 3, off = (lane & 7u) << 2, steps = a.kv_lora >> 7;
    if (nr == 1u) {
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wf = gl_e4m3x4(gl_load_u4(wr + col), gl_e8m0(sr[blk]));
        const float4 ov = *reinterpret_cast<device const packed_float4*>(ol0 + col);
        a0 = fma(ov.w, wf.w, fma(ov.z, wf.z, fma(ov.y, wf.y, fma(ov.x, wf.x, a0))));
      }
      a0 = gl_simd_sum(a0);
      if (lane == 0u) o_v[(ulong(r0) * a.heads + h) * a.v_dim + vd] = bfloat(a0);
      return;
    }
    for (uint st = 0u; st < steps; ++st) {
      const uint blk = (st << 2) + sub, col = (blk << 5) + off;
      const float4 wf = gl_e4m3x4(gl_load_u4(wr + col), gl_e8m0(sr[blk]));
      a0 = gl_dot_f4(ol0 + col, wf, a0);
      if (nr > 1u) a1 = gl_dot_f4(ol0 + rstride + col, wf, a1); if (nr > 2u) a2 = gl_dot_f4(ol0 + 2u * rstride + col, wf, a2);
      if (nr > 3u) a3 = gl_dot_f4(ol0 + 3u * rstride + col, wf, a3); if (nr > 4u) a4 = gl_dot_f4(ol0 + 4u * rstride + col, wf, a4);
      if (nr > 5u) a5 = gl_dot_f4(ol0 + 5u * rstride + col, wf, a5); if (nr > 6u) a6 = gl_dot_f4(ol0 + 6u * rstride + col, wf, a6);
      if (nr > 7u) a7 = gl_dot_f4(ol0 + 7u * rstride + col, wf, a7);
    }
  } else {
    for (uint blk = 0u; blk < nblks; ++blk) {
      const uint c = (blk << 5) + lane;
      const float wf = gl_e4m3(wr[c]) * gl_e8m0(sr[blk]);
      a0 = fma(ol0[c], wf, a0);
      if (nr > 1u) a1 = fma(ol0[rstride + c], wf, a1); if (nr > 2u) a2 = fma(ol0[2u * rstride + c], wf, a2);
      if (nr > 3u) a3 = fma(ol0[3u * rstride + c], wf, a3); if (nr > 4u) a4 = fma(ol0[4u * rstride + c], wf, a4);
      if (nr > 5u) a5 = fma(ol0[5u * rstride + c], wf, a5); if (nr > 6u) a6 = fma(ol0[6u * rstride + c], wf, a6);
      if (nr > 7u) a7 = fma(ol0[7u * rstride + c], wf, a7);
    }
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2); if (nr > 3u) a3 = gl_simd_sum(a3);
  if (nr > 4u) a4 = gl_simd_sum(a4); if (nr > 5u) a5 = gl_simd_sum(a5); if (nr > 6u) a6 = gl_simd_sum(a6);
  if (nr > 7u) a7 = gl_simd_sum(a7);
  if (lane == 0u) {
    const ulong ov_s = ulong(a.heads) * a.v_dim;
    device bfloat* ovp = o_v + (ulong(r0) * a.heads + h) * a.v_dim + vd;
    ovp[0] = bfloat(a0);
    if (nr > 1u) ovp[ov_s] = bfloat(a1); if (nr > 2u) ovp[2u * ov_s] = bfloat(a2);
    if (nr > 3u) ovp[3u * ov_s] = bfloat(a3); if (nr > 4u) ovp[4u * ov_s] = bfloat(a4);
    if (nr > 5u) ovp[5u * ov_s] = bfloat(a5); if (nr > 6u) ovp[6u * ov_s] = bfloat(a6);
    if (nr > 7u) ovp[7u * ov_s] = bfloat(a7);
  }
}

// V up-projection (BF16 kv_b_proj, 8-row tile).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_v_up_bf16(
    device const float* o_lat [[buffer(0)]], device const bfloat* kvb_w [[buffer(1)]],
    device bfloat* o_v [[buffer(2)]], constant MlaArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint vd = tg.x * 8u + sg;
  const uint h = tg.y;
  const uint r0 = tg.z * 8u;
  if (vd >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + vd);
  device const bfloat* wr = kvb_w + row_idx * a.kv_lora;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint c = lane; c < a.kv_lora; c += 32u) {
    const float wf = float(wr[c]);
    for (uint i = 0u; i < nr; ++i) acc[i] = fma(o_lat[(ulong(r0 + i) * a.heads + h) * a.kv_lora + c], wf, acc[i]);
  }
  for (uint i = 0u; i < nr; ++i) {
    const float sum = gl_simd_sum(acc[i]);
    if (lane == 0u) o_v[(ulong(r0 + i) * a.heads + h) * a.v_dim + vd] = bfloat(sum);
  }
}
