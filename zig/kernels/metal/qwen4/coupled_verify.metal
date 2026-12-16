#include <metal_stdlib>
using namespace metal;

constant constexpr uint Q4_TG = 256u;
constant constexpr uint Q4_NSG = Q4_TG / 32u;
constant constexpr uint Q4_C = 256u;
constant constexpr uint Q4_MAX_WINDOW = 16u;
constant constexpr uint Q4_NAN_SENTINEL = 0xFFFFFFFFu;
constant constexpr float Q4_NEVER = 24.0f;

struct Q4CoupledPenalty {
  uint row;
  uint tok;
  uint count;
  uint pad;
  float presence;
  float frequency;
  float repetition;
  float pad2;
};

struct Q4CoupledRow {
  uint seed_lo;
  uint seed_hi;
  uint stream_lo;
  uint stream_hi;
  uint abs_pos;
  uint top_k;
  uint is_greedy;
  uint pad;
  float inv_t;
  float top_p;
  float min_log;
  float pad2;
};

struct Q4CoupledWindow {
  uint row_offset;
  uint draft_offset;
  uint draft_count;
  uint pad;
};

struct Q4CoupledResult {
  uint accepted_count;
  uint committed_count;
  uint bonus_token;
  uint status;
  uint committed_tokens[Q4_MAX_WINDOW];
};

inline uint q4_key(float v) {
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float q4_val(uint k) {
  const uint b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return as_type<float>(b);
}

inline ulong q4_mix64(ulong x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9UL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

inline ulong q4_key_base(ulong seed, ulong stream_id, uint abs_pos) {
  ulong h = q4_mix64(seed + 0x9E3779B97F4A7C15UL);
  if (stream_id != 0UL) {
    h = q4_mix64(h ^ (stream_id * 0x9E3779B97F4A7C15UL + 0x2545F4914F6CDD1DUL));
  }
  return q4_mix64(h ^ (ulong(abs_pos) * 0xD1B54A32D192ED03UL));
}

inline float q4_uniform24(ulong base, uint vocab_id) {
  const ulong x = q4_mix64(base ^ ulong(vocab_id));
  const float u = (float(uint(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return min(u, as_type<float>(0x3F7FFFFFu));
}

struct Q4Mark {
  uint key;
  uint id;
};

constant constexpr Q4Mark Q4_END = {0u, 0xFFFFFFFFu};
constant constexpr Q4Mark Q4_START = {0xFFFFFFFFu, 0xFFFFFFFFu};

inline bool q4_at_or_before(uint k, uint i, Q4Mark m) {
  return k > m.key || (k == m.key && i <= m.id);
}

inline bool q4_after(uint k, uint i, Q4Mark m) {
  return k < m.key || (k == m.key && i > m.id);
}

inline bool q4_beats(float s, uint k, uint i, float bs, uint bk, uint bi) {
  return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));
}

struct Q4RowView {
  const device bfloat* L;
  ulong base;
  uint V;
  float inv_t;
  uint t;
  uint lane;
  uint sg;

  float raw(uint i) const { return float(L[base + ulong(i)]); }
  float scaled(uint i) const { return float(L[base + ulong(i)]) * inv_t; }
};

struct Q4Shared {
  threadgroup float* fsh;
  threadgroup uint* ush;
  threadgroup uint* ush2;
  threadgroup atomic_uint* hist;
  threadgroup uint* st;
  threadgroup uint* ck;
  threadgroup uint* ci;
  threadgroup atomic_uint* fill;
};

// Fixed FP32 sum order: 256 strided lanes, 32-lane xor butterfly, then simdgroups 0..7 in ascending order.
inline float q4_group_sum(float x, thread const Q4RowView& r, thread const Q4Shared& s) {
  for (ushort off = 16; off > 0; off >>= 1) {
    x += simd_shuffle_xor(x, off);
  }
  if (r.lane == 0u) s.fsh[r.sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint g = 0u; g < Q4_NSG; ++g) z += s.fsh[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return z;
}

struct Q4Top {
  uint key;
  uint above;
  uint need;
  uint idcut;
};

inline Q4Top q4_top_keys(thread const Q4RowView& r, uint want, thread const Q4Shared& s) {
  const uint t = r.t;
  uint prefix = 0u, pmask = 0u, need = min(want, r.V), above = 0u, ties = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < r.V; i += Q4_TG) {
      const uint k = q4_key(r.scaled(i));
      if ((k & pmask) == prefix) atomic_fetch_add_explicit(&s.hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint cum = 0u;
      int b = 255;
      for (; b > 0; --b) {
        const uint c = atomic_load_explicit(&s.hist[b], memory_order_relaxed);
        if (cum + c >= need) break;
        cum += c;
      }
      s.st[0] = uint(b);
      s.st[1] = cum;
      s.st[2] = atomic_load_explicit(&s.hist[b], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= s.st[0] << shift;
    pmask |= 255u << shift;
    above += s.st[1];
    need -= s.st[1];
    ties = s.st[2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint idcut = 0xFFFFFFFFu;
  if (ties > need) {
    uint ipre = 0u, imask = 0u, ineed = need;
    for (int shift = 24; shift >= 0; shift -= 8) {
      atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = t; i < r.V; i += Q4_TG) {
        if (q4_key(r.scaled(i)) == prefix && (i & imask) == ipre) {
          atomic_fetch_add_explicit(&s.hist[(i >> shift) & 255u], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t == 0u) {
        uint cum = 0u;
        uint b = 0u;
        for (; b < 255u; ++b) {
          const uint c = atomic_load_explicit(&s.hist[b], memory_order_relaxed);
          if (cum + c >= ineed) break;
          cum += c;
        }
        s.st[0] = b;
        s.st[1] = cum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      ipre |= s.st[0] << shift;
      imask |= 255u << shift;
      ineed -= s.st[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    idcut = ipre;
  }
  return {prefix, above, need, idcut};
}

inline uint q4_first_block(thread const Q4RowView& r, uint want, thread const Q4Shared& s) {
  const uint t = r.t;
  s.ck[t] = 0u;
  s.ci[t] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const Q4Top top = q4_top_keys(r, want, s);
  if (t == 0u) {
    atomic_store_explicit(&s.fill[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&s.fill[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < r.V; i += Q4_TG) {
    const uint k = q4_key(r.scaled(i));
    if (k > top.key) {
      const uint at = atomic_fetch_add_explicit(&s.fill[0], 1u, memory_order_relaxed);
      s.ck[at] = k;
      s.ci[at] = i;
    } else if (k == top.key && i <= top.idcut) {
      const uint at = top.above + atomic_fetch_add_explicit(&s.fill[1], 1u, memory_order_relaxed);
      s.ck[at] = k;
      s.ci[at] = i;
    }
  }
  const uint n_cand = min(top.above + top.need, Q4_C);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2u; k <= Q4_C; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint p = t ^ j;
      if (p > t) {
        const uint ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
        const bool a_first = (ka > kb) || (ka == kb && ia < ib);
        if (a_first != ((t & k) == 0u)) {
          s.ck[t] = kb;
          s.ck[p] = ka;
          s.ci[t] = ib;
          s.ci[p] = ia;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  return n_cand;
}

inline float q4_mass(thread const Q4RowView& r, float m, float norm, float lo, Q4Mark b, Q4Mark top, Q4Mark cut,
                     bool strict, thread const Q4Shared& s) {
  float x = 0.0f;
  for (uint i = r.t; i < r.V; i += Q4_TG) {
    const float v = r.scaled(i);
    if (!(v >= lo)) continue;
    const uint k = q4_key(v);
    const bool inside = strict ? (k > cut.key || (k == cut.key && i < cut.id)) : q4_at_or_before(k, i, cut);
    if (q4_after(k, i, b) && q4_at_or_before(k, i, top) && inside) {
      x += metal::exp(v - m) / norm;
    }
  }
  return q4_group_sum(x, r, s);
}

inline Q4Mark q4_extend(thread const Q4RowView& r, float m, float norm, float lo, float top_p, float cum, Q4Mark b,
                        Q4Mark top, thread const Q4Shared& s) {
  if (!(cum + q4_mass(r, m, norm, lo, b, top, Q4_END, false, s) >= top_p)) return Q4_END;
  uint key = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint cand = key | (1u << bit);
    if (cum + q4_mass(r, m, norm, lo, b, top, Q4Mark{cand, 0xFFFFFFFFu}, false, s) >= top_p) key = cand;
  }
  uint id = 0u;
  const int hi_bit = (r.V > 1u) ? (31 - int(clz(r.V - 1u))) : -1;
  for (int bit = hi_bit; bit >= 0; --bit) {
    const uint cand = id | (1u << bit);
    if (cand >= r.V) continue;
    if (cum + q4_mass(r, m, norm, lo, b, top, Q4Mark{key, cand}, true, s) < top_p) id = cand;
  }
  return Q4Mark{key, id};
}

inline Q4Mark q4_nucleus(thread const Q4RowView& r, float m, float lo, float top_p, uint kc, Q4Mark top,
                         thread const Q4Shared& s) {
  const float norm = q4_mass(r, m, 1.0f, -INFINITY, Q4_START, top, Q4_END, false, s);
  const uint want = (kc != 0u && kc < Q4_C) ? min(kc, r.V) : min(Q4_C, r.V);
  const uint n = q4_first_block(r, want, s);
  if (r.t == 0u) {
    float cum = 0.0f;
    uint keep = 0u;
    for (uint j = 0u; j < n; ++j) {
      cum += metal::exp(q4_val(s.ck[j]) - m) / norm;
      if (cum >= top_p) {
        keep = j + 1u;
        break;
      }
    }
    s.st[0] = keep;
    s.fsh[0] = cum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint keep = s.st[0];
  const float cum = s.fsh[0];
  const Q4Mark last = (keep > 0u) ? Q4Mark{s.ck[keep - 1u], s.ci[keep - 1u]} : Q4Mark{s.ck[n - 1u], s.ci[n - 1u]};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (keep > 0u) return last;
  if (kc != 0u && kc <= n) return last;
  return q4_extend(r, m, norm, lo, top_p, cum, last, top, s);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void q4_coupled_apply_penalties(
    device bfloat* logits [[buffer(0)]],
    const device Q4CoupledPenalty* entries [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= dims.y) return;
  const Q4CoupledPenalty p = entries[i];
  device bfloat* slot = logits + ulong(p.row) * ulong(dims.x) + ulong(p.tok);
  float x = float(*slot);
  // a non-finite logit (masked -inf, NaN) keeps its exact bytes; only finite values are penalized and rounded
  if (!isfinite(x)) return;
  if (p.repetition != 1.0f) {
    x = (x > 0.0f) ? (x / p.repetition) : (x * p.repetition);
  }
  x = x - (p.presence + p.frequency * float(p.count));
  *slot = bfloat(x);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void q4_coupled_sample_rows(
    const device bfloat* logits [[buffer(0)]],
    const device Q4CoupledRow* rows [[buffer(1)]],
    device uint* out_tokens [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  threadgroup float fsh[Q4_NSG];
  threadgroup uint ush[Q4_NSG];
  threadgroup uint ush2[Q4_NSG];
  threadgroup atomic_uint hist[256];
  threadgroup uint st[4];
  threadgroup uint ck[Q4_C];
  threadgroup uint ci[Q4_C];
  threadgroup atomic_uint fill[2];
  const Q4Shared s = {fsh, ush, ush2, hist, st, ck, ci, fill};
  const Q4CoupledRow cfg = rows[row];
  const Q4RowView r = {logits, ulong(row) * ulong(vocab), vocab, cfg.inv_t, tid, lane, sg};

  bool has_nan = false;
  float best_val = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  for (uint i = tid; i < vocab; i += Q4_TG) {
    const float raw_v = r.raw(i);
    if (isnan(raw_v)) {
      has_nan = true;
    } else if (cfg.is_greedy != 0u) {
      if (raw_v > best_val || (raw_v == best_val && i < best_id)) {
        best_val = raw_v;
        best_id = i;
      }
    } else {
      const float sv = raw_v * cfg.inv_t;
      if (isnan(sv)) {
        has_nan = true;
      } else if (sv > best_val || (sv == best_val && i < best_id)) {
        best_val = sv;
        best_id = i;
      }
    }
  }
  uint nan_flag = has_nan ? 1u : 0u;
  for (ushort off = 16; off > 0; off >>= 1) {
    nan_flag |= simd_shuffle_xor(nan_flag, off);
    const float ov = simd_shuffle_xor(best_val, off);
    const uint oi = simd_shuffle_xor(best_id, off);
    if (ov > best_val || (ov == best_val && oi < best_id)) {
      best_val = ov;
      best_id = oi;
    }
  }
  if (lane == 0u) {
    fsh[sg] = best_val;
    ush[sg] = best_id;
    ush2[sg] = nan_flag;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any_nan = 0u;
  float m = -INFINITY;
  uint argmax_id = 0xFFFFFFFFu;
  for (uint g = 0u; g < Q4_NSG; ++g) {
    any_nan |= ush2[g];
    if (fsh[g] > m || (fsh[g] == m && ush[g] < argmax_id)) {
      m = fsh[g];
      argmax_id = ush[g];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (any_nan != 0u) {
    if (tid == 0u) out_tokens[row] = Q4_NAN_SENTINEL;
    return;
  }
  if (cfg.is_greedy != 0u || !isfinite(m)) {
    if (tid == 0u) out_tokens[row] = (argmax_id < vocab) ? argmax_id : 0u;
    return;
  }

  const float lo = max(m + cfg.min_log, m - Q4_NEVER);
  Q4Mark top = Q4_END;
  if (cfg.top_k != 0u && cfg.top_k < vocab) {
    const Q4Top tk = q4_top_keys(r, cfg.top_k, s);
    top = Q4Mark{tk.key, tk.idcut};
  }
  const Q4Mark cut = (cfg.top_p > 0.0f && cfg.top_p < 1.0f) ? q4_nucleus(r, m, lo, cfg.top_p, cfg.top_k, top, s) : Q4_END;
  const ulong seed = ulong(cfg.seed_lo) | (ulong(cfg.seed_hi) << 32);
  const ulong stream_id = ulong(cfg.stream_lo) | (ulong(cfg.stream_hi) << 32);
  const ulong key_base = q4_key_base(seed, stream_id, cfg.abs_pos);

  float bs = -INFINITY;
  uint bk = 0u;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < vocab; i += Q4_TG) {
    const float v = r.scaled(i);
    if (!(v >= lo)) continue;
    const uint k = q4_key(v);
    if (!q4_at_or_before(k, i, top) || !q4_at_or_before(k, i, cut)) continue;
    const float u = q4_uniform24(key_base, i);
    const float score = v - metal::log(-metal::log(u));
    if (q4_beats(score, k, i, bs, bk, bi)) {
      bs = score;
      bk = k;
      bi = i;
    }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float os = simd_shuffle_xor(bs, off);
    const uint ok = simd_shuffle_xor(bk, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (q4_beats(os, ok, oi, bs, bk, bi)) {
      bs = os;
      bk = ok;
      bi = oi;
    }
  }
  if (lane == 0u) {
    fsh[sg] = bs;
    ush[sg] = bk;
    ush2[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    for (uint g = 0u; g < Q4_NSG; ++g) {
      if (q4_beats(fsh[g], ush[g], ush2[g], bs, bk, bi)) {
        bs = fsh[g];
        bk = ush[g];
        bi = ush2[g];
      }
    }
    out_tokens[row] = min(bi, vocab - 1u);
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void q4_coupled_accept_windows(
    const device uint* sampled_tokens [[buffer(0)]],
    const device uint* draft_tokens [[buffer(1)]],
    const device Q4CoupledWindow* windows [[buffer(2)]],
    device Q4CoupledResult* results [[buffer(3)]],
    constant uint& vocab [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint win_idx [[threadgroup_position_in_grid]]) {
  if (lane != 0u) return;
  const Q4CoupledWindow w = windows[win_idx];
  Q4CoupledResult res;
  res.accepted_count = 0u;
  res.committed_count = 0u;
  res.bonus_token = Q4_NAN_SENTINEL;
  res.status = 0u;
  for (uint j = 0u; j < Q4_MAX_WINDOW; ++j) res.committed_tokens[j] = 0u;

  if (w.draft_count >= Q4_MAX_WINDOW) {
    res.status = 2u;
    results[win_idx] = res;
    return;
  }
  const uint total_rows = w.draft_count + 1u;
  for (uint r = 0u; r < total_rows; ++r) {
    if (sampled_tokens[w.row_offset + r] >= vocab) {
      res.status = 1u;
      results[win_idx] = res;
      return;
    }
  }
  uint accepted = 0u;
  for (uint k = 0u; k < w.draft_count; ++k) {
    const uint s_tok = sampled_tokens[w.row_offset + k];
    res.committed_tokens[k] = s_tok;
    if (s_tok == draft_tokens[w.draft_offset + k]) {
      accepted = k + 1u;
    } else {
      break;
    }
  }
  if (accepted == w.draft_count) {
    res.committed_tokens[accepted] = sampled_tokens[w.row_offset + accepted];
  }
  res.accepted_count = accepted;
  res.committed_count = accepted + 1u;
  res.bonus_token = res.committed_tokens[accepted];
  results[win_idx] = res;
}
