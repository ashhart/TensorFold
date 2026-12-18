// Shared Nemotron GPU top-k/top-p sampler (full vocabulary or candidate IDS table under TF_SAMPLE_IDS).
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
typedef half float16_t;

inline uint tf_key(float v) { uint b = as_type<uint>(v); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
inline float tf_val(uint k) { uint b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k; return as_type<float>(b); }
inline ulong tf_mix(ulong x) {
  x ^= x >> 30; x *= 0xBF58476D1CE4E5B9UL; x ^= x >> 27; x *= 0x94D049BB133111EBUL; return x ^ (x >> 31);
}
inline float tf_uniform(ulong seed, uint pos, uint id) {
  ulong x = tf_mix(seed + 0x9E3779B97F4A7C15UL);
  x = tf_mix(x ^ (ulong(pos) * 0xD1B54A32D192ED03UL));
  x = tf_mix(x ^ ulong(id));
  return (float(uint(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

[[max_total_threads_per_threadgroup(1024)]]
[[kernel]] void TF_SAMPLE_FN(
  const device bfloat16_t* L [[buffer(0)]],
  const device uint32_t* seeds [[buffer(1)]],
  const device uint32_t* positions [[buffer(2)]],
  const device float* cfg [[buffer(3)]],
  const device uint32_t* kcap [[buffer(4)]],
#ifdef TF_SAMPLE_IDS
  const device uint32_t* IDS [[buffer(5)]],
  device uint32_t* TOK [[buffer(6)]],
#else
  device uint32_t* TOK [[buffer(5)]],
#endif
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
#ifdef TF_SAMPLE_IDS
  constexpr int V = 49152;
#else
  constexpr int V = 131072;
#endif
  constexpr int C = 1024;

  constexpr uint TG = 1024;
  constexpr uint NSG = TG / 32;
  const uint t = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const size_t base = size_t(row) * V;
  const float inv_t = cfg[4 * row];
  const float top_p = cfg[4 * row + 1];
  const float near = cfg[4 * row + 2];
  const float min_log = cfg[4 * row + 3];
  const uint kc = kcap[row];
  const uint cap = (kc == 0u || kc > C) ? C : kc;
  const ulong seed = ulong(seeds[2 * row]) | (ulong(seeds[2 * row + 1]) << 32);
  const uint position = positions[row];

  threadgroup float fsh[NSG];
  threadgroup float fsh2[NSG];
  threadgroup uint ush[NSG];
  threadgroup atomic_uint hist[256];
  threadgroup uint st[4];
  threadgroup uint ck[C];
  threadgroup uint ci[C];
  threadgroup atomic_uint fill_hi;
  threadgroup atomic_uint fill_tie;

  float lm = -INFINITY;
  for (uint i = t; i < V; i += TG) lm = max(lm, float(L[base + i]) * inv_t);
  lm = simd_max(lm);
  if (lane == 0) fsh[sg] = lm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint s = 0; s < NSG; s++) m = max(m, fsh[s]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ls = 0.0f, lnear[3] = {0.0f, 0.0f, 0.0f};
  uint near_count[3] = {0u, 0u, 0u};
  for (uint i = t; i < V; i += TG) {
    const float v = float(L[base + i]) * inv_t;
    const float e = metal::exp(v - m);
    ls += e;
    for (int w = 0; w < 3; w++) {
      if (v >= m - near / float(1 << w)) { lnear[w] += e; near_count[w]++; }
    }
  }
  ls = simd_sum(ls);
  if (lane == 0) fsh[sg] = ls;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint s = 0; s < NSG; s++) z += fsh[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int window = -1;
  uint offset = 0u, n_near = 0u;
  for (int w = 0; w < 3; w++) {
    const float znear_part = simd_sum(lnear[w]);
    const uint before_in_simd = simd_prefix_exclusive_sum(near_count[w]);
    const uint simd_count = simd_sum(near_count[w]);
    if (lane == 0) { fsh2[sg] = znear_part; ush[sg] = simd_count; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float znear = 0.0f;
    uint off = before_in_simd, count = 0u;
    for (uint s = 0; s < NSG; s++) {
      znear += fsh2[s];
      if (s < sg) off += ush[s];
      count += ush[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool holds = count <= C && (kc == 0u
        ? (top_p > 0.0f && top_p < 1.0f && znear >= (top_p + 1e-4f) * z)
        : count >= min(kc, uint(C)));
    if (window < 0 && holds) { window = w; offset = off; n_near = count; }
  }
  const float floor_v = window < 0 ? INFINITY : m - near / float(1 << window);

  const bool fast = window >= 0;
  uint n_cand = 0u;
  uint sort_n = C;
  ck[t] = 0u;
  ci[t] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (fast) {
    uint at = offset;
    for (uint i = t; i < V; i += TG) {
      const float v = float(L[base + i]) * inv_t;
      if (v >= floor_v) { ck[at] = tf_key(v); ci[at] = i; at++; }
    }
    n_cand = n_near;
    sort_n = 32u;
    while (sort_n < n_near) sort_n <<= 1;
  } else {
    uint prefix = 0u, pmask = 0u, need = min(uint(C), uint(V)), above = 0u, ties = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (t < 256) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = t; i < V; i += TG) {
        const uint k = tf_key(float(L[base + i]) * inv_t);
        if ((k & pmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t == 0) {
        uint cum = 0u;
        int b = 255;
        for (; b > 0; b--) {
          const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
          if (cum + c >= need) break;
          cum += c;
        }
        st[0] = uint(b); st[1] = cum; st[2] = atomic_load_explicit(&hist[b], memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      prefix |= st[0] << shift; pmask |= 255u << shift;
      above += st[1]; need -= st[1]; ties = st[2];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint idcut = 0xFFFFFFFFu;
    if (ties > need) {
      uint ipre = 0u, imask = 0u, ineed = need;
      for (int shift = 16; shift >= 0; shift -= 8) {
        if (t < 256) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < V; i += TG) {
          if (tf_key(float(L[base + i]) * inv_t) == prefix && (i & imask) == ipre)
            atomic_fetch_add_explicit(&hist[(i >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
          uint cum = 0u;
          uint b = 0u;
          for (; b < 255u; b++) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (cum + c >= ineed) break;
            cum += c;
          }
          st[0] = b; st[1] = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ipre |= st[0] << shift; imask |= 255u << shift; ineed -= st[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      idcut = ipre;
    }
    if (t == 0) {
      atomic_store_explicit(&fill_hi, 0u, memory_order_relaxed);
      atomic_store_explicit(&fill_tie, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < V; i += TG) {
      const uint k = tf_key(float(L[base + i]) * inv_t);
      if (k > prefix) {
        const uint s = atomic_fetch_add_explicit(&fill_hi, 1u, memory_order_relaxed);
        ck[s] = k; ci[s] = i;
      } else if (k == prefix && i <= idcut) {
        const uint s = above + atomic_fetch_add_explicit(&fill_tie, 1u, memory_order_relaxed);
        ck[s] = k; ci[s] = i;
      }
    }
    n_cand = above + need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k = 2; k <= sort_n; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      const uint p = t ^ j;
      if (p > t && p < sort_n) {
        const uint ka = ck[t], kb = ck[p], ia = ci[t], ib = ci[p];
        const bool a_first = ka > kb || (ka == kb && ia < ib);
        if (a_first != ((t & k) == 0)) { ck[t] = kb; ck[p] = ka; ci[t] = ib; ci[p] = ia; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (t == 0) {
    const uint n = min(n_cand, cap);
    float norm = z;
    if (kc != 0u) {
      norm = 0.0f;
      for (uint j = 0; j < n; j++) norm += metal::exp(tf_val(ck[j]) - m);
    }
    uint keep = n;
    if (top_p > 0.0f && top_p < 1.0f) {
      float cum = 0.0f;
      for (uint j = 0; j < n; j++) {
        cum += metal::exp(tf_val(ck[j]) - m) / norm;
        if (cum >= top_p) { keep = j + 1; break; }
      }
    }
    if (min_log > -INFINITY) {
      const float floor_p = m + min_log;
      uint j = 0;
      while (j < keep && tf_val(ck[j]) >= floor_p) j++;
      keep = j;
    }
    st[0] = keep;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint keep = st[0];

  float score = -INFINITY;
  uint best = 0xFFFFFFFFu;
  if (t < keep) {
#ifdef TF_SAMPLE_IDS
    score = tf_val(ck[t]) - metal::log(-metal::log(tf_uniform(seed, position, IDS[ci[t]])));
#else
    score = tf_val(ck[t]) - metal::log(-metal::log(tf_uniform(seed, position, ci[t])));
#endif
    best = t;
  }
  const float sm = simd_max(score);
  const uint pick = simd_min(score == sm ? best : 0xFFFFFFFFu);
  if (lane == 0) { fsh[sg] = sm; ush[sg] = pick; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float bs = -INFINITY;
    uint bj = 0xFFFFFFFFu;
    for (uint s = 0; s < NSG; s++) {
      if (fsh[s] > bs || (fsh[s] == bs && ush[s] < bj)) { bs = fsh[s]; bj = ush[s]; }
    }
#ifdef TF_SAMPLE_IDS
    TOK[row] = IDS[ci[bj]];
#else
    TOK[row] = ci[bj];
#endif
  }

}
