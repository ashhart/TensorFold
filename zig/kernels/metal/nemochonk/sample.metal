// 100% 0-ULP bit-exact GPU sampling kernels matching lanes.gpu_full.sample() and greedy(), with optional grammar mask.
#include <metal_stdlib>
using namespace metal;

struct SampleRowMeta {
  ulong seed;
  uint pos;
  uint top_k;
  float inv_t;    // <= 0.0f => greedy argmax; > 0.0f => 1.0f / max(T, 1e-6)
  float top_p;
  float near;
  float min_log;  // ln(min_p), or -INFINITY when off
  uint has_mask;  // 1 if row has bitmask in masks[row * words ..]
  uint _pad;
};

constant constexpr uint S_TG = 1024u;
constant constexpr uint S_NSG = S_TG / 32u;
constant constexpr uint S_C = 1024u;
constant constexpr float S_NEVER = 24.0f;

inline uint nc_tf_key(float v) {
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
inline float nc_tf_val(uint k) {
  const uint b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return as_type<float>(b);
}
inline ulong nc_tf_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9UL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}
inline ulong nc_tf_key_base(ulong seed, uint pos) {
  return nc_tf_mix(nc_tf_mix(seed + 0x9E3779B97F4A7C15UL) ^ (ulong(pos) * 0xD1B54A32D192ED03UL));
}
inline float nc_tf_race_uniform_base(ulong kb, uint id) {
  const ulong x = nc_tf_mix(kb ^ ulong(id));
  const float u = (float(uint(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return min(u, as_type<float>(0x3F7FFFFFu));
}

struct NcMark { uint key; uint id; };
constant constexpr NcMark NC_END = {0u, 0xFFFFFFFFu};

inline bool nc_at_or_before(uint k, uint i, NcMark m) { return k > m.key || (k == m.key && i <= m.id); }
inline bool nc_after(uint k, uint i, NcMark m) { return k < m.key || (k == m.key && i > m.id); }
inline bool nc_tf_beats(float s, uint k, uint i, float bs, uint bk, uint bi) {
  return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));
}

// 1. Apply per-row xgrammar bitmask directly to FP32 logits in place (Grid: ((V+1023)/1024, rows, 1), TG: 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_apply_mask_f32(
    device float* logits [[buffer(0)]],
    device const uint* masks [[buffer(1)]],
    device const SampleRowMeta* meta [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  if (meta[r].has_mask == 0u) return;
  const uint words = (V + 31u) >> 5;
  device const uint* mr = masks + ulong(r) * words;
  device float* lr = logits + ulong(r) * V;
  const uint base = tg.x * 1024u;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 4u; ++k) {
    const uint i = base + k * 256u + t;
    if (i < V) {
      if (((mr[i >> 5] >> (i & 31u)) & 1u) == 0u) lr[i] = -INFINITY;
    }
  }
}

// 2A. Multi-TG fast max / greedy argmax stage 1 (Grid: (64, rows, 1), TG: 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_sample_fast_max(
    device const float* logits [[buffer(0)]],
    device const SampleRowMeta* meta [[buffer(1)]],
    device uint2* parts [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_id[8];
  const uint p = tg.x, r = tg.y;
  const float inv_t = meta[r].inv_t;
  const bool greedy = (inv_t <= 0.0f);
  const uint chunk = (V + 63u) >> 6;
  const uint lo = p * chunk;
  const uint hi = min(V, lo + chunk);
  device const float* row = logits + ulong(r) * V;
  float bv = -INFINITY;
  uint bid = 0xFFFFFFFFu;
  if (greedy) {
    for (uint i = lo + t; i < hi; i += 256u) {
      const float v = row[i];
      if (v > bv || (v == bv && i < bid)) { bv = v; bid = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oid = simd_shuffle_down(bid, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
    }
    if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float v = -INFINITY; uint id = 0xFFFFFFFFu;
      for (uint g = 0u; g < 8u; ++g) {
        if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
      }
      parts[ulong(r) * 64u + p] = uint2(as_type<uint>(v), id);
    }
  } else {
    for (uint i = lo + t; i < hi; i += 256u) bv = max(bv, row[i] * inv_t);
    bv = simd_max(bv);
    if (lane == 0u) sg_val[sg] = bv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float v = -INFINITY;
      for (uint g = 0u; g < 8u; ++g) v = max(v, sg_val[g]);
      parts[ulong(r) * 64u + p] = uint2(as_type<uint>(v), 0u);
    }
  }
}

// 2B. Multi-TG fast max / greedy argmax join (Grid: (rows, 1, 1), TG: 64).
[[kernel, max_total_threads_per_threadgroup(64)]] void nc_sample_fast_max_join(
    device const uint2* parts [[buffer(0)]],
    device const SampleRowMeta* meta [[buffer(1)]],
    device float* row_max [[buffer(2)]],
    device uint* out_tok [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[2];
  threadgroup uint sg_id[2];
  const bool greedy = (meta[r].inv_t <= 0.0f);
  const uint2 pr = parts[ulong(r) * 64u + t];
  float bv = as_type<float>(pr.x);
  uint bid = pr.y;
  if (greedy) {
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oid = simd_shuffle_down(bid, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
    }
    if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float v = sg_val[0]; uint id = sg_id[0];
      if (sg_val[1] > v || (sg_val[1] == v && sg_id[1] < id)) { v = sg_val[1]; id = sg_id[1]; }
      row_max[r] = v;
      out_tok[r] = (id == 0xFFFFFFFFu) ? 0u : id;
    }
  } else {
    bv = simd_max(bv);
    if (lane == 0u) sg_val[sg] = bv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) row_max[r] = max(sg_val[0], sg_val[1]);
  }
}

// 2C. Multi-TG fast Gumbel+min_p race stage 1 (Grid: (64, rows, 1), TG: 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_sample_fast_race(
    device const float* logits [[buffer(0)]],
    device const SampleRowMeta* meta [[buffer(1)]],
    device const float* row_max [[buffer(2)]],
    device uint4* parts [[buffer(3)]],
    constant uint& V [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_s[8];
  threadgroup uint sg_k[8];
  threadgroup uint sg_i[8];
  const uint p = tg.x, r = tg.y;
  const SampleRowMeta mr = meta[r];
  if (mr.inv_t <= 0.0f) return;
  const float m = row_max[r];
  const float lo_v = max(m + mr.min_log, m - S_NEVER);
  const ulong kb = nc_tf_key_base(mr.seed, mr.pos);
  const uint chunk = (V + 63u) >> 6;
  const uint lo = p * chunk;
  const uint hi = min(V, lo + chunk);
  device const float* row = logits + ulong(r) * V;
  float bs = -INFINITY;
  uint bk = 0u, bi = 0xFFFFFFFFu;
  for (uint i = lo + t; i < hi; i += 256u) {
    const float v = row[i] * mr.inv_t;
    if (!(v >= lo_v)) continue;
    const uint k = nc_tf_key(v);
    const float u = nc_tf_race_uniform_base(kb, i);
    const float score = v - precise::log(-precise::log(u));
    if (nc_tf_beats(score, k, i, bs, bk, bi)) { bs = score; bk = k; bi = i; }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float os = simd_shuffle_down(bs, off);
    const uint ok = simd_shuffle_down(bk, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (nc_tf_beats(os, ok, oi, bs, bk, bi)) { bs = os; bk = ok; bi = oi; }
  }
  if (lane == 0u) { sg_s[sg] = bs; sg_k[sg] = bk; sg_i[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float rs = -INFINITY; uint rk = 0u, ri = 0xFFFFFFFFu;
    for (uint g = 0u; g < 8u; ++g) {
      if (nc_tf_beats(sg_s[g], sg_k[g], sg_i[g], rs, rk, ri)) { rs = sg_s[g]; rk = sg_k[g]; ri = sg_i[g]; }
    }
    parts[ulong(r) * 64u + p] = uint4(as_type<uint>(rs), rk, ri, 0u);
  }
}

// 2D. Multi-TG fast Gumbel+min_p race join (Grid: (rows, 1, 1), TG: 64).
[[kernel, max_total_threads_per_threadgroup(64)]] void nc_sample_fast_join(
    device const uint4* parts [[buffer(0)]],
    device const SampleRowMeta* meta [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_s[2];
  threadgroup uint sg_k[2];
  threadgroup uint sg_i[2];
  if (meta[r].inv_t <= 0.0f) return;
  const uint4 pr = parts[ulong(r) * 64u + t];
  float bs = as_type<float>(pr.x);
  uint bk = pr.y, bi = pr.z;
  for (ushort off = 16; off > 0; off >>= 1) {
    const float os = simd_shuffle_down(bs, off);
    const uint ok = simd_shuffle_down(bk, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (nc_tf_beats(os, ok, oi, bs, bk, bi)) { bs = os; bk = ok; bi = oi; }
  }
  if (lane == 0u) { sg_s[sg] = bs; sg_k[sg] = bk; sg_i[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float rs = sg_s[0]; uint rk = sg_k[0], ri = sg_i[0];
    if (nc_tf_beats(sg_s[1], sg_k[1], sg_i[1], rs, rk, ri)) { rs = sg_s[1]; rk = sg_k[1]; ri = sg_i[1]; }
    out_tok[r] = min(ri, V - 1u);
  }
}

// 3. Full bit-exact GPU sampler (supports arbitrary top_p, top_k, min_p, T, and greedy rows).
struct NcSampleRow {
  device const float* L;
  size_t base;
  uint V;
  float inv_t;
  uint t, lane, sg;
  float v(uint i) const { return L[base + i] * inv_t; }
};

struct NcSampleShared {
  threadgroup float* fsh;
  threadgroup float* fsh2;
  threadgroup uint* ush;
  threadgroup uint* ush2;
  threadgroup atomic_uint* hist;
  threadgroup uint* st;
  threadgroup uint* ck;
  threadgroup uint* ci;
  threadgroup atomic_uint* fill;
};

inline float nc_group_sum(float x, thread const NcSampleRow& r, thread const NcSampleShared& s) {
  x = simd_sum(x);
  if (r.lane == 0u) s.fsh[r.sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint i = 0u; i < S_NSG; ++i) z += s.fsh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return z;
}

inline float nc_row_max(thread const NcSampleRow& r, thread const NcSampleShared& s) {
  float lm = -INFINITY;
  for (uint i = r.t; i < r.V; i += S_TG) lm = max(lm, r.v(i));
  lm = simd_max(lm);
  if (r.lane == 0u) s.fsh[r.sg] = lm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint i = 0u; i < S_NSG; ++i) m = max(m, s.fsh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return m;
}

struct NcTop { uint key; uint above; uint need; uint idcut; };

inline NcTop nc_top_keys(thread const NcSampleRow& r, uint want, thread const NcSampleShared& s) {
  const uint t = r.t;
  uint prefix = 0u, pmask = 0u, need = min(want, r.V), above = 0u, ties = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256u) atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < r.V; i += S_TG) {
      const uint k = nc_tf_key(r.v(i));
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
      s.st[0] = uint(b); s.st[1] = cum; s.st[2] = atomic_load_explicit(&s.hist[b], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= s.st[0] << shift; pmask |= 255u << shift;
    above += s.st[1]; need -= s.st[1]; ties = s.st[2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint idcut = 0xFFFFFFFFu;
  if (ties > need) {
    uint ipre = 0u, imask = 0u, ineed = need;
    for (int shift = 16; shift >= 0; shift -= 8) {
      if (t < 256u) atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = t; i < r.V; i += S_TG) {
        if (nc_tf_key(r.v(i)) == prefix && (i & imask) == ipre)
          atomic_fetch_add_explicit(&s.hist[(i >> shift) & 255u], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t == 0u) {
        uint cum = 0u, b = 0u;
        for (; b < 255u; ++b) {
          const uint c = atomic_load_explicit(&s.hist[b], memory_order_relaxed);
          if (cum + c >= ineed) break;
          cum += c;
        }
        s.st[0] = b; s.st[1] = cum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      ipre |= s.st[0] << shift; imask |= 255u << shift; ineed -= s.st[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    idcut = ipre;
  }
  return {prefix, above, need, idcut};
}

inline uint nc_first_block(thread const NcSampleRow& r, float m, float top_p, float near, uint kw, thread float& z, thread const NcSampleShared& s) {
  const uint t = r.t;
  float ls = 0.0f, lnear[3] = {0.0f, 0.0f, 0.0f};
  uint near_count[3] = {0u, 0u, 0u};
  for (uint i = t; i < r.V; i += S_TG) {
    const float v = r.v(i);
    const float e = precise::exp(v - m);
    ls += e;
    for (int w = 0; w < 3; ++w) {
      if (v >= m - near / float(1 << w)) { lnear[w] += e; near_count[w]++; }
    }
  }
  z = nc_group_sum(ls, r, s);
  int window = -1;
  uint offset = 0u, n_near = 0u;
  for (int w = 0; w < 3; ++w) {
    const float znear_part = simd_sum(lnear[w]);
    const uint before_in_simd = simd_prefix_exclusive_sum(near_count[w]);
    const uint simd_count = simd_sum(near_count[w]);
    if (r.lane == 0u) { s.fsh2[r.sg] = znear_part; s.ush[r.sg] = simd_count; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float znear = 0.0f;
    uint off = before_in_simd, count = 0u;
    for (uint g = 0u; g < S_NSG; ++g) {
      znear += s.fsh2[g];
      if (g < r.sg) off += s.ush[g];
      count += s.ush[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool holds = count <= S_C && (kw == 0u
        ? (top_p > 0.0f && top_p < 1.0f && znear >= (top_p + 1e-4f) * z)
        : count >= min(kw, uint(S_C)));
    if (window < 0 && holds) { window = w; offset = off; n_near = count; }
  }
  const float floor_v = window < 0 ? INFINITY : m - near / float(1 << window);
  uint n_cand = 0u, sort_n = S_C;
  s.ck[t] = 0u;
  s.ci[t] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (window >= 0) {
    uint at = offset;
    for (uint i = t; i < r.V; i += S_TG) {
      const float v = r.v(i);
      if (v >= floor_v) { s.ck[at] = nc_tf_key(v); s.ci[at] = i; at++; }
    }
    n_cand = n_near;
    sort_n = 32u;
    while (sort_n < n_near) sort_n <<= 1;
  } else {
    const NcTop top = nc_top_keys(r, S_C, s);
    if (t == 0u) {
      atomic_store_explicit(&s.fill[0], 0u, memory_order_relaxed);
      atomic_store_explicit(&s.fill[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < r.V; i += S_TG) {
      const uint k = nc_tf_key(r.v(i));
      if (k > top.key) {
        const uint at = atomic_fetch_add_explicit(&s.fill[0], 1u, memory_order_relaxed);
        s.ck[at] = k; s.ci[at] = i;
      } else if (k == top.key && i <= top.idcut) {
        const uint at = top.above + atomic_fetch_add_explicit(&s.fill[1], 1u, memory_order_relaxed);
        s.ck[at] = k; s.ci[at] = i;
      }
    }
    n_cand = top.above + top.need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2u; k <= sort_n; k <<= 1) {
    for (uint j = k >> 1; j > 0u; j >>= 1) {
      const uint p = t ^ j;
      if (p > t && p < sort_n) {
        const uint ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
        const bool a_first = ka > kb || (ka == kb && ia < ib);
        if (a_first != ((t & k) == 0u)) { s.ck[t] = kb; s.ck[p] = ka; s.ci[t] = ib; s.ci[p] = ia; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  return min(n_cand, S_C);
}

inline float nc_mass(thread const NcSampleRow& r, float m, float norm, float lo, NcMark b, NcMark top, NcMark cut, bool strict, thread const NcSampleShared& s) {
  float x = 0.0f;
  for (uint i = r.t; i < r.V; i += S_TG) {
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = nc_tf_key(v);
    const bool inside = strict ? (k > cut.key || (k == cut.key && i < cut.id)) : nc_at_or_before(k, i, cut);
    if (nc_after(k, i, b) && nc_at_or_before(k, i, top) && inside) x += precise::exp(v - m) / norm;
  }
  return nc_group_sum(x, r, s);
}

inline NcMark nc_extend(thread const NcSampleRow& r, float m, float norm, float lo, float top_p, float cum, NcMark b, NcMark top, thread const NcSampleShared& s) {
  if (!(cum + nc_mass(r, m, norm, lo, b, top, NC_END, false, s) >= top_p)) return NC_END;
  uint key = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint cand = key | (1u << bit);
    if (cum + nc_mass(r, m, norm, lo, b, top, NcMark{cand, 0xFFFFFFFFu}, false, s) >= top_p) key = cand;
  }
  uint id = 0u;
  for (int bit = 31 - int(clz(r.V - 1u)); bit >= 0; --bit) {
    const uint cand = id | (1u << bit);
    if (cand >= r.V) continue;
    if (cum + nc_mass(r, m, norm, lo, b, top, NcMark{key, cand}, true, s) < top_p) id = cand;
  }
  return NcMark{key, id};
}

inline NcMark nc_nucleus(thread const NcSampleRow& r, float m, float lo, float top_p, float near, uint kc, bool whole, NcMark top, thread const NcSampleShared& s) {
  float z = 0.0f;
  const uint n = nc_first_block(r, m, top_p, near, whole ? 0u : kc, z, s);
  const float norm = whole ? z : nc_mass(r, m, 1.0f, -INFINITY, NcMark{0xFFFFFFFFu, 0xFFFFFFFFu}, top, NC_END, false, s);
  if (r.t == 0u) {
    float cum = 0.0f;
    uint keep = 0u;
    for (uint j = 0u; j < n; ++j) {
      cum += precise::exp(nc_tf_val(s.ck[j]) - m) / norm;
      if (cum >= top_p) { keep = j + 1u; break; }
    }
    s.st[0] = keep;
    s.fsh2[0] = cum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint keep = s.st[0];
  const float cum = s.fsh2[0];
  const NcMark last = keep > 0u ? NcMark{s.ck[keep - 1u], s.ci[keep - 1u]} : NcMark{s.ck[n - 1u], s.ci[n - 1u]};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return keep > 0u ? last : nc_extend(r, m, norm, lo, top_p, cum, last, top, s);
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void nc_sample_full_f32(
    device const float* L [[buffer(0)]],
    device const SampleRowMeta* meta [[buffer(1)]],
    device uint* TOK [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  threadgroup float fsh[S_NSG], fsh2[S_NSG];
  threadgroup uint ush[S_NSG], ush2[S_NSG];
  threadgroup atomic_uint hist[256];
  threadgroup uint st[4], ck[S_C], ci[S_C];
  threadgroup atomic_uint fill[2];
  const SampleRowMeta mr = meta[row];
  if (mr.inv_t <= 0.0f) {
    device const float* lr = L + size_t(row) * V;
    float bv = -INFINITY;
    uint bid = 0xFFFFFFFFu;
    for (uint i = t; i < V; i += S_TG) {
      const float v = lr[i];
      if (v > bv || (v == bv && i < bid)) { bv = v; bid = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oid = simd_shuffle_xor(bid, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
    }
    if (lane == 0u) { fsh[sg] = bv; ush[sg] = bid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float rv = -INFINITY; uint rid = 0xFFFFFFFFu;
      for (uint g = 0u; g < S_NSG; ++g) {
        if (fsh[g] > rv || (fsh[g] == rv && ush[g] < rid)) { rv = fsh[g]; rid = ush[g]; }
      }
      TOK[row] = (rid == 0xFFFFFFFFu) ? 0u : rid;
    }
    return;
  }
  const NcSampleShared s = {fsh, fsh2, ush, ush2, hist, st, ck, ci, fill};
  const NcSampleRow r = {L, size_t(row) * V, V, mr.inv_t, t, lane, sg};
  const float m = nc_row_max(r, s);
  const float lo = max(m + mr.min_log, m - S_NEVER);
  const bool whole = (mr.top_k == 0u || mr.top_k >= V);
  NcMark top = NC_END;
  if (!whole) {
    const NcTop u = nc_top_keys(r, mr.top_k, s);
    top = NcMark{u.key, u.idcut};
  }
  const NcMark cut = (mr.top_p > 0.0f && mr.top_p < 1.0f)
      ? nc_nucleus(r, m, lo, mr.top_p, mr.near, mr.top_k, whole, top, s)
      : NC_END;
  const ulong kb = nc_tf_key_base(mr.seed, mr.pos);
  float bs = -INFINITY;
  uint bk = 0u, bi = 0xFFFFFFFFu;
  for (uint i = t; i < V; i += S_TG) {
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = nc_tf_key(v);
    if (!nc_at_or_before(k, i, top) || !nc_at_or_before(k, i, cut)) continue;
    const float score = v - precise::log(-precise::log(nc_tf_race_uniform_base(kb, i)));
    if (nc_tf_beats(score, k, i, bs, bk, bi)) { bs = score; bk = k; bi = i; }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float os = simd_shuffle_xor(bs, off);
    const uint ok = simd_shuffle_xor(bk, off), oi = simd_shuffle_xor(bi, off);
    if (nc_tf_beats(os, ok, oi, bs, bk, bi)) { bs = os; bk = ok; bi = oi; }
  }
  if (lane == 0u) { fsh[sg] = bs; ush[sg] = bk; ush2[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint g = 0u; g < S_NSG; ++g) {
      if (nc_tf_beats(fsh[g], ush[g], ush2[g], bs, bk, bi)) { bs = fsh[g]; bk = ush[g]; bi = ush2[g]; }
    }
    TOK[row] = min(bi, V - 1u);
  }
}
