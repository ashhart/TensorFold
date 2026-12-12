
struct Df2WalkSampleArgs {
  uint slots, rank, top, vocab, pos0;
  uint seed_lo, seed_hi, top_k;
  float inv_t, top_p, min_log, softcap, alpha;
};

inline ulong df2_sm64(ulong x) {
  x ^= x >> 30u;
  x *= 0xbf58476d1ce4e5b9UL;
  x ^= x >> 27u;
  x *= 0x94d049bb133111ebUL;
  return x ^ (x >> 31u);
}

inline ulong df2_key_base(ulong seed, uint pos) {
  const ulong a = df2_sm64(seed + 0x9e3779b97f4a7c15UL);
  return df2_sm64(a ^ (ulong(pos) * 0xd1b54a32d192ed03UL));
}

inline float df2_race_uniform(ulong kb, uint id) {
  const ulong x = df2_sm64(kb ^ ulong(id));
  const float u = (float(uint(x >> 40u)) + 0.5f) * (1.0f / 16777216.0f);
  return min(u, as_type<float>(0x3f7fffffu));
}

// Keyed Gumbel-coupled selector walk for sampled streams (pos = pos0 + e, exact SplitMix64 match to core gpu_full).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_df2_walk_sample(
    const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device bfloat* A [[buffer(3)]],
    const device bfloat* B [[buffer(4)]], constant Df2WalkSampleArgs& a [[buffer(5)]],
    device uint* seq [[buffer(6)]], uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][DF2_MAX_K];
  threadgroup uint prev;
  if (t == 0u) prev = seq[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong seed = (ulong(a.seed_hi) << 32u) | ulong(a.seed_lo);
  const uint lim = min(a.top, DF2_MAX_K);
  for (uint e = 0u; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0u) seq[1u + e] = 0xffffffffu;
      continue;
    }
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(H[(size_t)e * a.rank + t])));
    for (uint c = 0u; c < lim; ++c) {
      const uint cand = UI[e * a.top + c];
      const float bv = cand < a.vocab ? float(B[(size_t)cand * a.rank + t]) : 0.0f;
      const float s = simd_sum(ah * bv);
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float sz[DF2_MAX_K];
      uint st[DF2_MAX_K];
      uint n = 0u;
      for (uint c = 0u; c < lim; ++c) {
        const uint tok = UI[e * a.top + c];
        if (tok >= a.vocab) continue;
        float raw = UV[e * a.top + c];
        for (uint k = 0u; k < a.rank / 32u; ++k) raw += part[k][c];
        const float sc = (a.softcap > 0.0f) ? (a.softcap * precise::tanh(raw / a.softcap)) : raw;
        const float z = sc * a.inv_t;
        if (!isfinite(z)) continue;
        bool dup = false;
        for (uint j = 0u; j < n; ++j) {
          if (st[j] == tok) { dup = true; break; }
        }
        if (dup) continue;
        uint ins = n;
        while (ins > 0u && (z > sz[ins - 1u] || (z == sz[ins - 1u] && tok < st[ins - 1u]))) {
          sz[ins] = sz[ins - 1u];
          st[ins] = st[ins - 1u];
          --ins;
        }
        sz[ins] = z;
        st[ins] = tok;
        ++n;
      }
      if (n == 0u) {
        prev = 0xffffffffu;
        seq[1u + e] = prev;
      } else {
        uint keep = n;
        if (a.top_k > 0u && a.top_k < keep) keep = a.top_k;
        const float eff_top_p = (a.top_p > 0.0f && a.top_p < 1.0f) ? min(1.0f, a.top_p + 0.03f) : a.top_p;
        if (eff_top_p > 0.0f && eff_top_p < 1.0f) {
          float w[DF2_MAX_K];
          float total = 0.0f;
          for (uint j = 0u; j < keep; ++j) {
            w[j] = precise::exp(sz[j] - sz[0]);
            total += w[j];
          }
          if (total > 0.0f && isfinite(total)) {
            float cum = 0.0f;
            uint below = 0u;
            for (uint j = 0u; j < keep; ++j) {
              cum += w[j] / total;
              if (cum < eff_top_p) ++below;
            }
            keep = min(keep, below + 1u);
          }
        }
        if (isfinite(a.min_log)) {
          const float fl = sz[0] + a.min_log;
          uint m = 0u;
          for (uint j = 0u; j < keep; ++j) {
            if (sz[j] >= fl) ++m; else break;
          }
          keep = max(1u, m);
        }
        const ulong kb = df2_key_base(seed, a.pos0 + e);
        float best_s = -INFINITY;
        uint best_tok = st[0];
        for (uint j = 0u; j < keep; ++j) {
          const float u = df2_race_uniform(kb, st[j]);
          const float g = -precise::log(-precise::log(u));
          const float score = sz[j] + a.alpha * g;
          if (j == 0u || score > best_s) {
            best_s = score;
            best_tok = st[j];
          }
        }
        prev = best_tok;
        seq[1u + e] = prev;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
