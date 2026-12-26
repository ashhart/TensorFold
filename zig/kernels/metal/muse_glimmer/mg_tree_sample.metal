// GPU FP32 grammar bitmask, argmax, and full keyed Gumbel-Max sampler (stride-aware, bit-exact with lanes.gpu_full).
#include "mg_tree_sample.h"

struct TreeGrammarMaskArgs {
  uint vocab;
  uint stride;
  uint words;
  uint rows;
};

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_tree_grammar_mask_f32(
    device float* logits [[buffer(0)]],
    device const uint* bits [[buffer(1)]],
    constant TreeGrammarMaskArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint w = tg.x * 256u + tid;
  const uint r = tg.y;
  if (w >= a.words || r >= a.rows) return;
  const uint allowed = bits[ulong(r) * a.words + w];
  if (allowed == 0xFFFFFFFFu) return;
  device float* row = logits + ulong(r) * a.stride;
  for (uint b = 0u; b < 32u; ++b) {
    const uint t = w * 32u + b;
    if (t < a.vocab && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;
  }
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void mg_tree_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* tokens [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tpos [[thread_position_in_threadgroup]],
    uint3 gpos [[threadgroup_position_in_grid]]) {
  threadgroup float fsh[32];
  threadgroup uint ush[32];
  const uint row = gpos.x;
  const uint t = tpos.x;
  const uint V = dims.x;
  const uint stride = dims.y;
  device const float* L = logits + ulong(row) * stride;

  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = t; i < V; i += 1024u) {
    const float v = L[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    fsh[sg] = bv;
    ush[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint g = 0u; g < 32u; ++g) {
      const float gv = fsh[g];
      const uint gi = ush[g];
      if (gv > bv || (gv == bv && gi < bi)) {
        bv = gv;
        bi = gi;
      }
    }
    tokens[row] = (bi == 0xFFFFFFFFu) ? 0u : bi;
  }
}

inline float mg_s_row_max(thread const MgSRow& r, thread const MgSShared& s) {
  float lm = -INFINITY;
  for (uint i = r.t; i < r.V; i += MG_S_TG) lm = max(lm, r.v(i));
  lm = simd_max(lm);
  if (r.lane == 0u) s.fsh[r.sg] = lm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint i = 0u; i < MG_S_NSG; ++i) m = max(m, s.fsh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return m;
}

struct MgSTop {
  uint key;
  uint above;
  uint need;
  uint idcut;
};

inline MgSTop mg_s_top_keys(thread const MgSRow& r, uint want, thread const MgSShared& s) {
  const uint t = r.t;
  uint prefix = 0u, pmask = 0u, need = min(want, r.V), above = 0u, ties = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256u) atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < r.V; i += MG_S_TG) {
      const uint k = mg_s_key(r.v(i));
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
    for (int shift = 16; shift >= 0; shift -= 8) {
      if (t < 256u) atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = t; i < r.V; i += MG_S_TG) {
        if (mg_s_key(r.v(i)) == prefix && (i & imask) == ipre)
          atomic_fetch_add_explicit(&s.hist[(i >> shift) & 255u], 1u, memory_order_relaxed);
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

inline uint mg_s_first_block(thread const MgSRow& r, float m, float top_p, float near, uint kw, thread float& z, thread const MgSShared& s) {
  const uint t = r.t;
  float ls = 0.0f, lnear[3] = {0.0f, 0.0f, 0.0f};
  uint near_count[3] = {0u, 0u, 0u};
  for (uint i = t; i < r.V; i += MG_S_TG) {
    const float v = r.v(i);
    const float e = precise::exp(v - m);
    ls += e;
    for (int w = 0; w < 3; ++w) {
      if (v >= m - near / float(1 << w)) {
        lnear[w] += e;
        near_count[w]++;
      }
    }
  }
  z = mg_s_group_sum(ls, r, s);
  int window = -1;
  uint offset = 0u, n_near = 0u;
  for (int w = 0; w < 3; ++w) {
    const float znear_part = simd_sum(lnear[w]);
    const uint before_in_simd = simd_prefix_exclusive_sum(near_count[w]);
    const uint simd_count = simd_sum(near_count[w]);
    if (r.lane == 0u) {
      s.fsh2[r.sg] = znear_part;
      s.ush[r.sg] = simd_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float znear = 0.0f;
    uint off = before_in_simd, count = 0u;
    for (uint g = 0u; g < MG_S_NSG; ++g) {
      znear += s.fsh2[g];
      if (g < r.sg) off += s.ush[g];
      count += s.ush[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool holds = count <= MG_S_C && (kw == 0u
        ? (top_p > 0.0f && top_p < 1.0f && znear >= (top_p + 1e-4f) * z)
        : count >= min(kw, uint(MG_S_C)));
    if (window < 0 && holds) {
      window = w;
      offset = off;
      n_near = count;
    }
  }
  const float floor_v = window < 0 ? INFINITY : m - near / float(1 << window);
  uint n_cand = 0u;
  uint sort_n = MG_S_C;
  s.ck[t] = 0u;
  s.ci[t] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (window >= 0) {
    uint at = offset;
    for (uint i = t; i < r.V; i += MG_S_TG) {
      const float v = r.v(i);
      if (v >= floor_v) {
        s.ck[at] = mg_s_key(v);
        s.ci[at] = i;
        at++;
      }
    }
    n_cand = n_near;
    sort_n = 32u;
    while (sort_n < n_near) sort_n <<= 1u;
  } else {
    const MgSTop top = mg_s_top_keys(r, MG_S_C, s);
    if (t == 0u) {
      atomic_store_explicit(&s.fill[0], 0u, memory_order_relaxed);
      atomic_store_explicit(&s.fill[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < r.V; i += MG_S_TG) {
      const uint k = mg_s_key(r.v(i));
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
    n_cand = top.above + top.need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2u; k <= sort_n; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint p = t ^ j;
      if (p > t && p < sort_n) {
        const uint ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
        const bool a_first = ka > kb || (ka == kb && ia < ib);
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
  return min(n_cand, MG_S_C);
}

inline float mg_s_mass(thread const MgSRow& r, float m, float norm, float lo, MgSMark b, MgSMark top, MgSMark cut, bool strict, thread const MgSShared& s) {
  float x = 0.0f;
  for (uint i = r.t; i < r.V; i += MG_S_TG) {
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = mg_s_key(v);
    const bool inside = strict ? (k > cut.key || (k == cut.key && i < cut.id)) : mg_s_at_or_before(k, i, cut);
    if (mg_s_after(k, i, b) && mg_s_at_or_before(k, i, top) && inside) x += precise::exp(v - m) / norm;
  }
  return mg_s_group_sum(x, r, s);
}

inline MgSMark mg_s_extend(thread const MgSRow& r, float m, float norm, float lo, float top_p, float cum, MgSMark b, MgSMark top, thread const MgSShared& s) {
  if (!(cum + mg_s_mass(r, m, norm, lo, b, top, MG_S_END, false, s) >= top_p)) return MG_S_END;
  uint key = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint cand = key | (1u << bit);
    if (cum + mg_s_mass(r, m, norm, lo, b, top, MgSMark{cand, 0xFFFFFFFFu}, false, s) >= top_p) key = cand;
  }
  uint id = 0u;
  for (int bit = 31 - int(clz(r.V - 1u)); bit >= 0; --bit) {
    const uint cand = id | (1u << bit);
    if (cand >= r.V) continue;
    if (cum + mg_s_mass(r, m, norm, lo, b, top, MgSMark{key, cand}, true, s) < top_p) id = cand;
  }
  return MgSMark{key, id};
}

inline MgSMark mg_s_nucleus(thread const MgSRow& r, float m, float lo, float top_p, float near, uint kc, bool whole, MgSMark top, thread const MgSShared& s) {
  float z = 0.0f;
  const uint n = mg_s_first_block(r, m, top_p, near, whole ? 0u : kc, z, s);
  const float norm = whole ? z : mg_s_mass(r, m, 1.0f, -INFINITY, MgSMark{0xFFFFFFFFu, 0xFFFFFFFFu}, top, MG_S_END, false, s);
  if (r.t == 0u) {
    float cum = 0.0f;
    uint keep = 0u;
    for (uint j = 0u; j < n; ++j) {
      cum += precise::exp(mg_s_val(s.ck[j]) - m) / norm;
      if (cum >= top_p) {
        keep = j + 1u;
        break;
      }
    }
    s.st[0] = keep;
    s.fsh2[0] = cum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint keep = s.st[0];
  const float cum = s.fsh2[0];
  const MgSMark last = keep > 0u ? MgSMark{s.ck[keep - 1u], s.ci[keep - 1u]} : MgSMark{s.ck[n - 1u], s.ci[n - 1u]};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return keep > 0u ? last : mg_s_extend(r, m, norm, lo, top_p, cum, last, top, s);
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void mg_tree_sample_full_f32(
    device const float* L [[buffer(0)]],
    device const uint* seeds [[buffer(1)]],
    device const uint* positions [[buffer(2)]],
    device const float* cfg [[buffer(3)]],
    device const uint* kcap [[buffer(4)]],
    device uint* TOK [[buffer(5)]],
    constant uint2& dims [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tpos [[thread_position_in_threadgroup]],
    uint3 gpos [[threadgroup_position_in_grid]]) {
  threadgroup float fsh[MG_S_NSG], fsh2[MG_S_NSG];
  threadgroup uint ush[MG_S_NSG], ush2[MG_S_NSG];
  threadgroup atomic_uint hist[256];
  threadgroup uint st[4], ck[MG_S_C], ci[MG_S_C];
  threadgroup atomic_uint fill[2];
  const MgSShared s = {fsh, fsh2, ush, ush2, hist, st, ck, ci, fill};
  const uint row = gpos.x;
  const uint V = dims.x;
  const uint stride = dims.y;
  const MgSRow r = {L, size_t(row) * stride, V, cfg[4u * row], tpos.x, lane, sg};
  const float top_p = cfg[4u * row + 1u];
  const float near = cfg[4u * row + 2u];
  const float min_log = cfg[4u * row + 3u];
  const uint kc = kcap[row];
  const ulong seed = ulong(seeds[2u * row]) | (ulong(seeds[2u * row + 1u]) << 32);
  const float m = mg_s_row_max(r, s);
  const float lo = max(m + min_log, m - MG_S_NEVER);
  const bool whole = (kc == 0u || kc >= V);
  MgSMark top = MG_S_END;
  if (!whole) {
    const MgSTop u = mg_s_top_keys(r, kc, s);
    top = MgSMark{u.key, u.idcut};
  }
  const MgSMark cut = (top_p > 0.0f && top_p < 1.0f) ? mg_s_nucleus(r, m, lo, top_p, near, kc, whole, top, s) : MG_S_END;
  const uint position = positions[row];
  float bs = -INFINITY;
  uint bk = 0u, bi = 0xFFFFFFFFu;
  for (uint i = r.t; i < r.V; i += MG_S_TG) {
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = mg_s_key(v);
    if (!mg_s_at_or_before(k, i, top) || !mg_s_at_or_before(k, i, cut)) continue;
    const float score = v - precise::log(-precise::log(mg_s_race_uniform(seed, position, i)));
    if (mg_s_beats(score, k, i, bs, bk, bi)) {
      bs = score;
      bk = k;
      bi = i;
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float os = simd_shuffle_xor(bs, off);
    const uint ok = simd_shuffle_xor(bk, off), oi = simd_shuffle_xor(bi, off);
    if (mg_s_beats(os, ok, oi, bs, bk, bi)) {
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
  if (r.t == 0u) {
    for (uint g = 0u; g < MG_S_NSG; ++g) {
      if (mg_s_beats(fsh[g], ush[g], ush2[g], bs, bk, bi)) {
        bs = fsh[g];
        bk = ush[g];
        bi = ush2[g];
      }
    }
    TOK[row] = min(bi, V - 1u);
  }
}
