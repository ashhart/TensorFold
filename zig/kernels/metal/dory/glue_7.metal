inline ulong dory_s_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9UL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

inline float dory_s_uniform(ulong seed, uint pos, uint id) {
  ulong x = dory_s_mix(seed + 0x9E3779B97F4A7C15UL);
  x = dory_s_mix(x ^ (ulong(pos) * 0xD1B54A32D192ED03UL));
  x = dory_s_mix(x ^ ulong(id));
  return (float(uint(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

inline float dory_s_race_uniform(ulong seed, uint pos, uint id) {
  return min(dory_s_uniform(seed, pos, id), as_type<float>(0x3F7FFFFFu));
}

inline bool dory_s_at_or_before(uint k, uint i, dory_s_mark m) {
  return k > m.key || (k == m.key && i <= m.id);
}

inline bool dory_s_after(uint k, uint i, dory_s_mark m) {
  return k < m.key || (k == m.key && i > m.id);
}

inline bool dory_s_beats(float s, uint k, uint i, float bs, uint bk, uint bi) {
  return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));
}

inline bool dory_s_greedy_beats(float v, uint i, float bv, uint bi) {
  if (i == 0xFFFFFFFFu) return false;
  if (bi == 0xFFFFFFFFu) return true;
  return v > bv || (v == bv && i < bi);
}

inline bool dory_s_rule_beats(float s, uint j, float bs, uint bj) {
  if (j == 0xFFFFFFFFu) return false;
  if (bj == 0xFFFFFFFFu) return true;
  return s > bs || (s == bs && j < bj);
}

struct dory_s_row {
  const device bfloat* raw;
  const device float* logit_eff;
  const device uint* row_mask;
  size_t base;
  uint V;
  uint mask_words;
  float inv_t;
  uint t, lane, sg;

  inline float v(uint i) const {
    if (mask_words > 0u && (((row_mask[i >> 5u] >> (i & 31u)) & 1u) == 0u)) return -INFINITY;
    return (float(raw[base + i]) * logit_eff[i]) * inv_t;
  }
};

struct dory_s_sh {
  threadgroup float* fsh;
  threadgroup float* fsh2;
  threadgroup uint* ush;
  threadgroup uint* ush2;
  threadgroup atomic_uint* hist;
  threadgroup uint* st;
  threadgroup uint* ck_tg;
  threadgroup uint* ci_tg;
  threadgroup atomic_uint* fill;
};

inline float dory_s_group_sum(float x, thread const dory_s_row& r, thread const dory_s_sh& s) {
  for (ushort off = 16u; off > 0u; off >>= 1u) x += simd_shuffle_xor(x, off);
  if (r.lane == 0u) s.fsh[r.sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint i = 0u; i < 32u; ++i) z += s.fsh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return z;
}

inline float dory_s_row_max(thread const dory_s_row& r, thread const dory_s_sh& s) {
  float lm = -INFINITY;
  for (uint i = r.t; i < r.V; i += 1024u) lm = max(lm, r.v(i));
  lm = simd_max(lm);
  if (r.lane == 0u) s.fsh[r.sg] = lm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint i = 0u; i < 32u; ++i) m = max(m, s.fsh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return m;
}

inline dory_s_top dory_s_top_keys(thread const dory_s_row& r, uint want, thread const dory_s_sh& s) {
  const uint t = r.t;
  uint prefix = 0u, pmask = 0u, need = min(want, r.V), above = 0u, ties = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256u) atomic_store_explicit(&s.hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < r.V; i += 1024u) {
      const uint k = dory_s_key(r.v(i));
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
      for (uint i = t; i < r.V; i += 1024u) {
        if (dory_s_key(r.v(i)) == prefix && (i & imask) == ipre) {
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
  return { prefix, above, need, idcut };
}

inline uint dory_s_first_block(
    thread const dory_s_row& r,
    float m,
    float top_p,
    float near,
    uint kw,
    thread float& z,
    thread bool& use_dev,
    thread const dory_s_sh& s,
    device uint* ck_dev,
    device uint* ci_dev) {
  const uint t = r.t;
  float ls = 0.0f;
  float lnear[3] = { 0.0f, 0.0f, 0.0f };
  uint near_count[3] = { 0u, 0u, 0u };
  for (uint i = t; i < r.V; i += 1024u) {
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
  z = dory_s_group_sum(ls, r, s);

  const uint target_k = (kw == 0u) ? 0u : min(r.V, min(kw, 1024u));
  int window = -1;
  uint offset = 0u, n_near = 0u;
  for (int w = 0; w < 3; ++w) {
    float znear_part = lnear[w];
    for (ushort off = 16u; off > 0u; off >>= 1u) znear_part += simd_shuffle_xor(znear_part, off);
    const uint before_in_simd = simd_prefix_exclusive_sum(near_count[w]);
    const uint simd_count = simd_sum(near_count[w]);
    if (r.lane == 0u) {
      s.fsh2[r.sg] = znear_part;
      s.ush[r.sg] = simd_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float znear = 0.0f;
    uint off = before_in_simd, count = 0u;
    for (uint g = 0u; g < 32u; ++g) {
      znear += s.fsh2[g];
      if (g < r.sg) off += s.ush[g];
      count += s.ush[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool holds = count > 0u && count <= 1024u && (kw == 0u
        ? (top_p > 0.0f && top_p < 1.0f && znear >= (top_p + 1e-4f) * z)
        : (count >= target_k));
    if (window < 0 && holds) {
      window = w;
      offset = off;
      n_near = count;
    }
  }

  uint n_cand = 0u;
  uint sort_n = 32u;
  if (window >= 0) {
    const float floor_v = m - near / float(1 << window);
    n_cand = n_near;
    use_dev = (n_near > 512u);
    while (sort_n < n_near) sort_n <<= 1u;
    if (!use_dev) {
      if (t < 512u) { s.ck_tg[t] = 0u; s.ci_tg[t] = 0xFFFFFFFFu; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint at = offset;
      for (uint i = t; i < r.V; i += 1024u) {
        const float v = r.v(i);
        if (v >= floor_v) {
          s.ck_tg[at] = dory_s_key(v);
          s.ci_tg[at] = i;
          at++;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      ck_dev[t] = 0u;
      ci_dev[t] = 0xFFFFFFFFu;
      threadgroup_barrier(mem_flags::mem_device);
      uint at = offset;
      for (uint i = t; i < r.V; i += 1024u) {
        const float v = r.v(i);
        if (v >= floor_v) {
          ck_dev[at] = dory_s_key(v);
          ci_dev[at] = i;
          at++;
        }
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
  } else {
    const uint want_c = (kw == 0u) ? min(r.V, 1024u) : target_k;
    const dory_s_top top = dory_s_top_keys(r, want_c, s);
    n_cand = top.above + top.need;
    use_dev = (n_cand > 512u);
    while (sort_n < n_cand) sort_n <<= 1u;
    if (t == 0u) {
      atomic_store_explicit(&s.fill[0], 0u, memory_order_relaxed);
      atomic_store_explicit(&s.fill[1], 0u, memory_order_relaxed);
    }
    if (!use_dev) {
      if (t < 512u) { s.ck_tg[t] = 0u; s.ci_tg[t] = 0xFFFFFFFFu; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = t; i < r.V; i += 1024u) {
        const uint k = dory_s_key(r.v(i));
        if (k > top.key) {
          const uint at = atomic_fetch_add_explicit(&s.fill[0], 1u, memory_order_relaxed);
          s.ck_tg[at] = k;
          s.ci_tg[at] = i;
        } else if (k == top.key && i <= top.idcut) {
          const uint at = top.above + atomic_fetch_add_explicit(&s.fill[1], 1u, memory_order_relaxed);
          s.ck_tg[at] = k;
          s.ci_tg[at] = i;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      ck_dev[t] = 0u;
      ci_dev[t] = 0xFFFFFFFFu;
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      for (uint i = t; i < r.V; i += 1024u) {
        const uint k = dory_s_key(r.v(i));
        if (k > top.key) {
          const uint at = atomic_fetch_add_explicit(&s.fill[0], 1u, memory_order_relaxed);
          ck_dev[at] = k;
          ci_dev[at] = i;
        } else if (k == top.key && i <= top.idcut) {
          const uint at = top.above + atomic_fetch_add_explicit(&s.fill[1], 1u, memory_order_relaxed);
          ck_dev[at] = k;
          ci_dev[at] = i;
        }
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
  }

  if (!use_dev) {
    for (uint k = 2u; k <= sort_n; k <<= 1u) {
      for (uint j = k >> 1u; j > 0u; j >>= 1u) {
        const uint p = t ^ j;
        if (t < sort_n && p > t && p < sort_n) {
          const uint ka = s.ck_tg[t], kb = s.ck_tg[p], ia = s.ci_tg[t], ib = s.ci_tg[p];
          const bool a_first = ka > kb || (ka == kb && ia < ib);
          if (a_first != ((t & k) == 0u)) {
            s.ck_tg[t] = kb; s.ck_tg[p] = ka;
            s.ci_tg[t] = ib; s.ci_tg[p] = ia;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint k = 2u; k <= sort_n; k <<= 1u) {
      for (uint j = k >> 1u; j > 0u; j >>= 1u) {
        const uint p = t ^ j;
        if (t < sort_n && p > t && p < sort_n) {
          const uint ka = ck_dev[t], kb = ck_dev[p], ia = ci_dev[t], ib = ci_dev[p];
          const bool a_first = ka > kb || (ka == kb && ia < ib);
          if (a_first != ((t & k) == 0u)) {
            ck_dev[t] = kb; ck_dev[p] = ka;
            ci_dev[t] = ib; ci_dev[p] = ia;
          }
        }
        threadgroup_barrier(mem_flags::mem_device);
      }
    }
  }
  return min(n_cand, 1024u);
}

inline float dory_s_mass(
    thread const dory_s_row& r,
    float m,
    float norm,
    float lo,
    dory_s_mark b,
    dory_s_mark top,
    dory_s_mark cut,
    bool strict,
    thread const dory_s_sh& s) {
  float x = 0.0f;
  for (uint i = r.t; i < r.V; i += 1024u) {
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = dory_s_key(v);
    const bool inside = strict ? (k > cut.key || (k == cut.key && i < cut.id)) : dory_s_at_or_before(k, i, cut);
    if (dory_s_after(k, i, b) && dory_s_at_or_before(k, i, top) && inside) {
      x += precise::divide(precise::exp(v - m), norm);
    }
  }
  return dory_s_group_sum(x, r, s);
}

inline dory_s_mark dory_s_extend(
    thread const dory_s_row& r,
    float m,
    float norm,
    float lo,
    float top_p,
    float cum,
    dory_s_mark b,
    dory_s_mark top,
    thread const dory_s_sh& s) {
  if (!(cum + dory_s_mass(r, m, norm, lo, b, top, DORY_S_END, false, s) >= top_p)) return DORY_S_END;
  uint key = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint cand = key | (1u << bit);
    if (cum + dory_s_mass(r, m, norm, lo, b, top, dory_s_mark{ cand, 0xFFFFFFFFu }, false, s) >= top_p) key = cand;
  }
  uint id = 0u;
  for (int bit = 31 - int(clz(r.V - 1u)); bit >= 0; --bit) {
    const uint cand = id | (1u << bit);
    if (cand >= r.V) continue;
    if (cum + dory_s_mass(r, m, norm, lo, b, top, dory_s_mark{ key, cand }, true, s) < top_p) id = cand;
  }
  return dory_s_mark{ key, id };
}

inline void dory_s_race_reduce(
    float bs,
    uint bk,
    uint bi,
    uint V,
    uint row,
    device uint* tok,
    thread const dory_s_row& r,
    thread const dory_s_sh& s) {
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float os = simd_shuffle_xor(bs, off);
    const uint ok = simd_shuffle_xor(bk, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (dory_s_beats(os, ok, oi, bs, bk, bi)) { bs = os; bk = ok; bi = oi; }
  }
  if (r.lane == 0u) {
    s.fsh[r.sg] = bs;
    s.ush[r.sg] = bk;
    s.ush2[r.sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (r.t == 0u) {
    for (uint g = 0u; g < 32u; ++g) {
      if (dory_s_beats(s.fsh[g], s.ush[g], s.ush2[g], bs, bk, bi)) {
        bs = s.fsh[g]; bk = s.ush[g]; bi = s.ush2[g];
      }
    }
    tok[row] = min(bi, V - 1u);
  }
}
