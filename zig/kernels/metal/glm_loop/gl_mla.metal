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
    device const bfloat* wk_out [[buffer(0)]],
    device const bfloat* kn_w [[buffer(1)]],
    device const bfloat* kn_b [[buffer(2)]],
    device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]],
    device const RowMeta* rows [[buffer(5)]],
    device bfloat* cache [[buffer(6)]],
    constant IndexArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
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
    device const bfloat* wqb_out [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device const uint* axis_map [[buffer(2)]],
    device const RowMeta* rows [[buffer(3)]],
    device bfloat* q_idx [[buffer(4)]],
    constant IndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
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

// Indexer scores: sum_h (w/sqrt(ih)) * relu(dot(q, k)/sqrt(id)) (grid (ceil(keys/256), rows)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_scores(
    device const bfloat* q_idx [[buffer(0)]],
    device const float* weights_proj [[buffer(1)]],
    device const bfloat* cache [[buffer(2)]],
    device const RowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant IndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  if (r >= a.rows) return;
  const RowMeta rm = rows[r];
  const uint j = tg.x * 256u + t;
  threadgroup float ws[64];
  if (t < a.ih) ws[t] = weights_proj[ulong(r) * a.ih + t] * a.head_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j > rm.seq_pos) return;
  device const bfloat* k = cache + (ulong(rm.slot) * a.max_ctx + j) * a.id;
  device const bfloat* qr = q_idx + ulong(r) * a.ih * a.id;
  float total = 0.0f;
  for (uint h = 0u; h < a.ih; ++h) {
    device const bfloat* qh = qr + ulong(h) * a.id;
    float d = 0.0f;
    for (uint c = 0u; c < a.id; ++c) d = fma(float(qh[c]), float(k[c]), d);
    const float sc = d * a.key_scale;
    if (sc > 0.0f) total = fma(sc, ws[h], total);
  }
  scores[ulong(r) * a.score_stride + j] = total;
}

inline uint gl_f32_to_ord(float v) {
  if (isnan(v)) return 0u;
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Deterministic causal Top-K via 4-pass 8-bit radix selection (grid (rows, 1, 1), tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_topk(
    device const float* scores [[buffer(0)]],
    device const RowMeta* rows [[buffer(1)]],
    device uint* topk_out [[buffer(2)]],
    device uint* nkeys_out [[buffer(3)]],
    constant IndexArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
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
  threadgroup uint prefix_val;
  threadgroup uint rem_k;
  threadgroup atomic_uint out_gt;
  if (t == 0u) {
    prefix_val = 0u;
    rem_k = a.topk;
    atomic_store_explicit(&out_gt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint mask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pref = prefix_val;
    for (uint j = t; j < total; j += 256u) {
      const uint ord = gl_f32_to_ord(sr[j]);
      if ((ord & mask) == pref) {
        const uint b = (ord >> uint(shift)) & 0xFFu;
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint need = rem_k;
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cnt >= need) {
          prefix_val = pref | (uint(b) << uint(shift));
          rem_k = need;
          break;
        }
        need -= cnt;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mask |= (0xFFu << uint(shift));
  }

  const uint thresh = prefix_val;
  for (uint j = t; j < total; j += 256u) {
    const uint ord = gl_f32_to_ord(sr[j]);
    if (ord > thresh) {
      const uint pos = atomic_fetch_add_explicit(&out_gt, 1u, memory_order_relaxed);
      if (pos < a.topk) dst[pos] = j;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    uint pos = atomic_load_explicit(&out_gt, memory_order_relaxed);
    for (uint j = 0u; j < total && pos < a.topk; ++j) {
      if (gl_f32_to_ord(sr[j]) == thresh) dst[pos++] = j;
    }
    nkeys_out[r] = a.topk;
  }
}

// Store KV latent (kv_a_layernorm) + roped k_pe into full bank or Cycle-1 SWA ring bank.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_kv_store(
    device const bfloat* kv_a_out [[buffer(0)]],
    device const bfloat* kv_norm_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const uint* axis_map [[buffer(3)]],
    device const RowMeta* rows [[buffer(4)]],
    device bfloat* kv_cache [[buffer(5)]],
    constant MlaArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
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

// Q absorb (MXFP8 kv_b_proj) + MRoPE -> q_lat, q_rope (grid (ceil(kv_lora/256), heads, rows)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_q_absorb_mxfp8(
    device const bfloat* q_b_out [[buffer(0)]],
    device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]],
    device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]],
    device const RowMeta* rows [[buffer(5)]],
    device float* q_lat [[buffer(6)]],
    device float* q_rope [[buffer(7)]],
    constant MlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint c = tg.x * 256u + t;
  const uint h = tg.y;
  const uint r = tg.z;
  if (h >= a.heads || r >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  device const bfloat* qh = q_b_out + (ulong(r) * a.heads + h) * qk_dim;

  threadgroup float qs[256];
  if (t < a.nope) qs[t] = float(qh[t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (c < a.kv_lora) {
    const uint head_row0 = h * (a.nope + a.v_dim);
    const uint sblk = c >> 5;
    float acc = 0.0f;
    for (uint d = 0u; d < a.nope; ++d) {
      const ulong row_idx = ulong(head_row0 + d);
      const float wf = gl_e4m3(kvb_w[row_idx * a.kv_lora + c]) * gl_e8m0(kvb_s[row_idx * a.kvb_scale_cols + sblk]);
      acc = fma(qs[d], wf, acc);
    }
    q_lat[(ulong(r) * a.heads + h) * a.kv_lora + c] = float(bfloat(acc));
  }
  const uint half_r = a.rope >> 1;
  if (tg.x == 0u && t < half_r) {
    const float2 rot = gl_mrope(float(qh[a.nope + 2u * t]), float(qh[a.nope + 2u * t + 1u]),
                                rows[r], inv_freq, axis_map, t);
    q_rope[(ulong(r) * a.heads + h) * a.rope + 2u * t] = float(bfloat(rot.x));
    q_rope[(ulong(r) * a.heads + h) * a.rope + 2u * t + 1u] = float(bfloat(rot.y));
  }
}

// Q absorb (BF16 kv_b_proj): for BF16 checkpoints and synthetic parity tests.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_q_absorb_bf16(
    device const bfloat* q_b_out [[buffer(0)]],
    device const bfloat* kvb_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const uint* axis_map [[buffer(3)]],
    device const RowMeta* rows [[buffer(4)]],
    device float* q_lat [[buffer(5)]],
    device float* q_rope [[buffer(6)]],
    constant MlaArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint c = tg.x * 256u + t;
  const uint h = tg.y;
  const uint r = tg.z;
  if (h >= a.heads || r >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  device const bfloat* qh = q_b_out + (ulong(r) * a.heads + h) * qk_dim;

  threadgroup float qs[256];
  if (t < a.nope) qs[t] = float(qh[t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (c < a.kv_lora) {
    const uint head_row0 = h * (a.nope + a.v_dim);
    float acc = 0.0f;
    for (uint d = 0u; d < a.nope; ++d) {
      acc = fma(qs[d], float(kvb_w[ulong(head_row0 + d) * a.kv_lora + c]), acc);
    }
    q_lat[(ulong(r) * a.heads + h) * a.kv_lora + c] = float(bfloat(acc));
  }
  const uint half_r = a.rope >> 1;
  if (tg.x == 0u && t < half_r) {
    const float2 rot = gl_mrope(float(qh[a.nope + 2u * t]), float(qh[a.nope + 2u * t + 1u]),
                                rows[r], inv_freq, axis_map, t);
    q_rope[(ulong(r) * a.heads + h) * a.rope + 2u * t] = float(bfloat(rot.x));
    q_rope[(ulong(r) * a.heads + h) * a.rope + 2u * t + 1u] = float(bfloat(rot.y));
  }
}

inline uint2 gl_split_span(uint n, uint s) {
  const uint span = 128u * ((n + 128u * GL_A_SPLITS - 1u) / (128u * GL_A_SPLITS));
  return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// Split-K MLA attention over Bank A (0..15) + Bank B SWA (16) (4 simdgroups/tg).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_mla_attend(
    device const float* q_lat [[buffer(0)]],
    device const float* q_rope [[buffer(1)]],
    device const RowMeta* rows [[buffer(2)]],
    device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]],
    device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]],
    device float* partial [[buffer(7)]],
    constant MlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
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
  if (is_bank_b) {
    if (!a.is_dual) return;
    k_end = min(rm.seq_pos + 1u, a.swa_window);
    k_begin = 0u;
  } else {
    const uint2 sp = gl_split_span(nkeys_a[r], s);
    k_begin = sp.x;
    k_end = sp.y;
  }
  if (k_begin >= k_end) {
    if (lane == 0u) {
      out[0] = -INFINITY;
      out[1] = 0.0f;
    }
    return;
  }

  float qv[16], qr[2], ov[16];
  for (uint i = 0u; i < 16u; ++i) {
    const uint c = lane + 32u * i;
    qv[i] = (c < a.kv_lora) ? q_lat[(ulong(r) * a.heads + h) * a.kv_lora + c] : 0.0f;
    ov[i] = 0.0f;
  }
  for (uint i = 0u; i < 2u; ++i) {
    const uint c = lane + 32u * i;
    qr[i] = (c < a.rope) ? q_rope[(ulong(r) * a.heads + h) * a.rope + c] : 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;
  const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
  device const bfloat* base_a = cache_a + ulong(rm.slot) * a.max_ctx * a.kv_width;
  device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * a.kv_width;

  for (uint idx = k_begin; idx < k_end; ++idx) {
    device const bfloat* kv;
    if (is_bank_b) {
      const uint pos_j = start_b + idx;
      kv = base_b + ulong(pos_j % a.swa_cap) * a.kv_width;
    } else {
      const uint pos_j = keys_a[ulong(r) * a.topk + idx];
      kv = base_a + ulong(pos_j) * a.kv_width;
    }
    float p = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      const uint c = lane + 32u * i;
      if (c < a.kv_lora) p = fma(qv[i], float(kv[c]), p);
    }
    for (uint i = 0u; i < 2u; ++i) {
      const uint c = lane + 32u * i;
      if (c < a.rope) p = fma(qr[i], float(kv[a.kv_lora + c]), p);
    }
    const float sc = gl_simd_sum(p) * a.scale;
    const float mn = max(m, sc);
    const float corr = precise::exp(m - mn);
    const float e = precise::exp(sc - mn);
    l = fma(l, corr, e);
    for (uint i = 0u; i < 16u; ++i) {
      const uint c = lane + 32u * i;
      if (c < a.kv_lora) ov[i] = fma(e, float(kv[c]), ov[i] * corr);
    }
    m = mn;
  }

  if (lane == 0u) {
    out[0] = m;
    out[1] = l;
  }
  for (uint i = 0u; i < 16u; ++i) {
    const uint c = lane + 32u * i;
    if (c < a.kv_lora) out[2u + c] = ov[i];
  }
}

// Merge Bank A (0..15) and Bank B (16) partials via exact FP32 LSE (grid (heads, rows)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_merge(
    device const float* partial [[buffer(0)]],
    device float* o_lat [[buffer(1)]],
    constant MlaArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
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

// V up-projection (MXFP8 kv_b_proj) -> o_v[r, h, vd] (grid (ceil(v_dim/8), heads, rows)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_v_up_mxfp8(
    device const float* o_lat [[buffer(0)]],
    device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]],
    device bfloat* o_v [[buffer(3)]],
    constant MlaArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint vd = tg.x * 8u + sg;
  const uint h = tg.y;
  const uint r = tg.z;
  if (vd >= a.v_dim || h >= a.heads || r >= a.rows) return;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + vd);
  const uint nblks = a.kv_lora >> 5;
  device const float* ol = o_lat + (ulong(r) * a.heads + h) * a.kv_lora;
  device const uchar* wr = kvb_w + row_idx * a.kv_lora;
  device const uchar* sr = kvb_s + row_idx * a.kvb_scale_cols;

  float acc = 0.0f;
  for (uint blk = 0u; blk < nblks; ++blk) {
    const uint c = (blk << 5) + lane;
    const float wf = gl_e4m3(wr[c]) * gl_e8m0(sr[blk]);
    acc = fma(ol[c], wf, acc);
  }
  acc = gl_simd_sum(acc);
  if (lane == 0u) o_v[(ulong(r) * a.heads + h) * a.v_dim + vd] = bfloat(acc);
}

// V up-projection (BF16 kv_b_proj).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_v_up_bf16(
    device const float* o_lat [[buffer(0)]],
    device const bfloat* kvb_w [[buffer(1)]],
    device bfloat* o_v [[buffer(2)]],
    constant MlaArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint vd = tg.x * 8u + sg;
  const uint h = tg.y;
  const uint r = tg.z;
  if (vd >= a.v_dim || h >= a.heads || r >= a.rows) return;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + vd);
  device const float* ol = o_lat + (ulong(r) * a.heads + h) * a.kv_lora;
  device const bfloat* wr = kvb_w + row_idx * a.kv_lora;

  float acc = 0.0f;
  for (uint c = lane; c < a.kv_lora; c += 32u) acc = fma(ol[c], float(wr[c]), acc);
  acc = gl_simd_sum(acc);
  if (lane == 0u) o_v[(ulong(r) * a.heads + h) * a.v_dim + vd] = bfloat(acc);
}
