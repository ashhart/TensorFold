[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_sample_full(
    const device bfloat* raw [[buffer(0)]],
    const device float* logit_eff [[buffer(1)]],
    const device uint* seeds [[buffer(2)]],
    const device uint* positions [[buffer(3)]],
    const device float* cfg [[buffer(4)]],
    const device uint* kcap [[buffer(5)]],
    const device uint* mask [[buffer(6)]],
    device uint* scratch [[buffer(7)]],
    device uint* tok [[buffer(8)]],
    constant dory_sample_args& a [[buffer(9)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tpos [[thread_position_in_threadgroup]],
    uint3 gpos [[threadgroup_position_in_grid]]) {
  // Total TG memory: 4 * 128 + 16 + 8 + 4096 = 4,632 B (<= 8,192 B Metal 3 contract).
  threadgroup float fsh[32], fsh2[32];
  threadgroup uint ush[32], ush2[32];
  threadgroup uint st[4];
  threadgroup atomic_uint fill[2];
  threadgroup uint buf[1024];

  const dory_s_sh s = {
    fsh,
    fsh2,
    ush,
    ush2,
    reinterpret_cast<threadgroup atomic_uint*>(buf),
    st,
    buf,
    buf + 512,
    fill,
  };

  const uint row = gpos.x;
  const uint t = tpos.x;
  const uint V = a.vocab;
  const uint mask_words = a.mask_words;
  const device uint* row_mask = (mask_words > 0u) ? (mask + size_t(row) * mask_words) : nullptr;
  const size_t base = size_t(row) * V;
  const float inv_t = cfg[4u * row];

  // Greedy (or masked greedy) row when inv_t == 0.
  if (inv_t == 0.0f) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = t; i < V; i += 1024u) {
      if (mask_words > 0u && (((row_mask[i >> 5u] >> (i & 31u)) & 1u) == 0u)) continue;
      const float v = float(raw[base + i]) * logit_eff[i];
      if (dory_s_greedy_beats(v, i, bv, bi)) { bv = v; bi = i; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oi = simd_shuffle_xor(bi, off);
      if (dory_s_greedy_beats(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { fsh[sg] = bv; ush[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      for (uint g = 0u; g < 32u; ++g) {
        if (dory_s_greedy_beats(fsh[g], ush[g], bv, bi)) { bv = fsh[g]; bi = ush[g]; }
      }
      tok[row] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
    return;
  }

  const dory_s_row r = { raw, logit_eff, row_mask, base, V, mask_words, inv_t, t, lane, sg };
  const float top_p = cfg[4u * row + 1u];
  const float near = cfg[4u * row + 2u];
  const float min_log = cfg[4u * row + 3u];
  const uint kc = kcap[row];
  const ulong seed = ulong(seeds[2u * row]) | (ulong(seeds[2u * row + 1u]) << 32u);
  const uint pos = positions[row];
  device uint* ck_dev = scratch + size_t(row) * 2048u;
  device uint* ci_dev = ck_dev + 1024u;

  const float m = dory_s_row_max(r, s);
  if (!isfinite(m)) {
    if (t == 0u) tok[row] = 0u;
    return;
  }

  // Case 1: top_k in [1, 1024] -> exact lanes.gpu_rule.sample semantics.
  if (kc >= 1u && kc <= 1024u) {
    const uint want = min(V, kc);
    float z = 0.0f;
    bool use_dev = false;
    const uint n = dory_s_first_block(r, m, top_p, near, want, z, use_dev, s, ck_dev, ci_dev);
    const uint count = min(n, want);
    if (count == 0u) {
      if (t == 0u) tok[row] = 0u;
      return;
    }
    if (t == 0u) {
      float norm = 0.0f;
      for (uint j = 0u; j < count; ++j) {
        const uint k = use_dev ? ck_dev[j] : s.ck_tg[j];
        norm += precise::exp(dory_s_val(k) - m);
      }
      uint keep = count;
      if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (uint j = 0u; j < count; ++j) {
          const uint k = use_dev ? ck_dev[j] : s.ck_tg[j];
          cum += precise::divide(precise::exp(dory_s_val(k) - m), norm);
          if (cum >= top_p) { keep = j + 1u; break; }
        }
      }
      if (min_log > -INFINITY) {
        const float floor_v = m + min_log;
        uint j = 0u;
        while (j < keep && dory_s_val(use_dev ? ck_dev[j] : s.ck_tg[j]) >= floor_v) ++j;
        keep = j;
      }
      s.st[0] = keep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint keep = s.st[0];
    if (keep == 0u) {
      if (t == 0u) tok[row] = use_dev ? ci_dev[0] : s.ci_tg[0];
      return;
    }
    float bs = -INFINITY;
    uint bj = 0xFFFFFFFFu;
    if (t < keep) {
      const uint k = use_dev ? ck_dev[t] : s.ck_tg[t];
      const uint id = use_dev ? ci_dev[t] : s.ci_tg[t];
      bs = dory_s_val(k) - precise::log(-precise::log(dory_s_uniform(seed, pos, id)));
      bj = t;
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float os = simd_shuffle_xor(bs, off);
      const uint oj = simd_shuffle_xor(bj, off);
      if (dory_s_rule_beats(os, oj, bs, bj)) { bs = os; bj = oj; }
    }
    if (lane == 0u) { fsh[sg] = bs; ush[sg] = bj; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      for (uint g = 0u; g < 32u; ++g) {
        if (dory_s_rule_beats(fsh[g], ush[g], bs, bj)) { bs = fsh[g]; bj = ush[g]; }
      }
      const uint win = (bj == 0xFFFFFFFFu) ? 0u : bj;
      tok[row] = use_dev ? ci_dev[win] : s.ci_tg[win];
    }
    return;
  }

  // Case 2: top_k == 0 or top_k > 1024 -> exact lanes.gpu_full.sample semantics.
  const float lo = max(m + min_log, m - DORY_S_NEVER);
  const bool whole = (kc == 0u || kc >= V);
  dory_s_mark top = DORY_S_END;
  if (!whole) {
    const dory_s_top u = dory_s_top_keys(r, kc, s);
    top = dory_s_mark{ u.key, u.idcut };
  }

  dory_s_mark cut = DORY_S_END;
  if (top_p > 0.0f && top_p < 1.0f) {
    float z = 0.0f;
    bool use_dev = false;
    const uint n = dory_s_first_block(r, m, top_p, near, whole ? 0u : kc, z, use_dev, s, ck_dev, ci_dev);
    if (n > 0u) {
      const float norm = whole ? z : dory_s_mass(r, m, 1.0f, -INFINITY, dory_s_mark{ 0xFFFFFFFFu, 0xFFFFFFFFu }, top, DORY_S_END, false, s);
      if (t == 0u) {
        float cum = 0.0f;
        uint keep = 0u;
        for (uint j = 0u; j < n; ++j) {
          const uint k = use_dev ? ck_dev[j] : s.ck_tg[j];
          cum += precise::divide(precise::exp(dory_s_val(k) - m), norm);
          if (cum >= top_p) { keep = j + 1u; break; }
        }
        s.st[0] = keep;
        s.fsh2[0] = cum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint keep = s.st[0];
      const float cum = s.fsh2[0];
      if (keep > 0u) {
        // Fast exact race directly over sorted kept block (eliminates full-vocab 4th pass).
        float bs = -INFINITY;
        uint bk = 0u, bi = 0xFFFFFFFFu;
        if (t < keep) {
          const uint k = use_dev ? ck_dev[t] : s.ck_tg[t];
          const uint id = use_dev ? ci_dev[t] : s.ci_tg[t];
          const float v = dory_s_val(k);
          if (v >= lo) {
            const float score = v - precise::log(-precise::log(dory_s_race_uniform(seed, pos, id)));
            bs = score; bk = k; bi = id;
          }
        }
        dory_s_race_reduce(bs, bk, bi, V, row, tok, r, s);
        return;
      }
      const dory_s_mark last = use_dev
          ? dory_s_mark{ ck_dev[n - 1u], ci_dev[n - 1u] }
          : dory_s_mark{ s.ck_tg[n - 1u], s.ci_tg[n - 1u] };
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cut = dory_s_extend(r, m, norm, lo, top_p, cum, last, top, s);
    }
  }

  // Full-vocabulary race when top_p is disabled or nucleus extends past 1,024 candidates.
  float bs = -INFINITY;
  uint bk = 0u, bi = 0xFFFFFFFFu;
  for (uint i = t; i < V; i += 1024u) {
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = dory_s_key(v);
    if (!dory_s_at_or_before(k, i, top) || !dory_s_at_or_before(k, i, cut)) continue;
    const float score = v - precise::log(-precise::log(dory_s_race_uniform(seed, pos, i)));
    if (dory_s_beats(score, k, i, bs, bk, bi)) { bs = score; bk = k; bi = i; }
  }
  dory_s_race_reduce(bs, bk, bi, V, row, tok, r, s);
}
