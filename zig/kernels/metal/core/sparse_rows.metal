// Kolibri 1.1's index scores, exact top-k, lists and masks on a linear cache (rule: core/index_rows.zig).
#pragma METAL fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif
// plants: 1 Q unrounded, 2 heads last to first, 3 ties to the higher ID, 4 bf16 top-k, 5 lists a pick short

constant constexpr uint TF_SEL_D = 128u, TF_SEL_HEADS = 16u, TF_SEL_KEYS = 64u, TF_SEL_T = 256u;

struct TfScoresArgs {
  uint ld, heads, qs, ks; // scores ld apart; q rows qs elements apart (first `heads` heads); key rows ks apart
  uint sink, local, round_q;
  float scale;
};

// 16 bf16 in threadgroup memory as NVFP4 (a NaN anywhere: all NaN), as tf_nvfp4_round's group.
inline void tf_sel_round16(threadgroup bfloat* g) {
  float v[16], amax = 0.0f;
  bool nan = false;
  for (uint i = 0; i < 16u; ++i) {
    v[i] = float(g[i]);
    nan = nan || isnan(v[i]);
    amax = fmax(amax, abs(v[i]));
  }
  const float s = tf_fp4_scale(nan ? NAN : amax);
  for (uint i = 0; i < 16u; ++i) g[i] = bfloat(tf_fp4_value(v[i], s));
}

// grid (ceil(ld / 64), rows) of 64: row r scores keys sink + j, j < pos[r] + 1 - sink - local (at most ld); its count.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_index_scores_rows(const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]], const device uint* pos [[buffer(2)]], constant TfScoresArgs& a [[buffer(3)]],
    device float* out [[buffer(4)]], device int* counts [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  threadgroup bfloat qs[TF_SEL_HEADS * TF_SEL_D];
  const uint t = tid.x; // uint2: Metal wants a kernel's thread attributes all scalar or all the same vector
  const uint r = tg.y;
  const long c0 = long(pos[r]) + 1 - long(a.sink) - long(a.local);
  const uint n = c0 < 0 ? 0u : (c0 > long(a.ld) ? a.ld : uint(c0));
  if (tg.x == 0 && t == 0) counts[r] = int(n);
  if (tg.x * TF_SEL_KEYS >= n) return; // past the row's keys: top-k reads only counts[r] of them
  for (uint i = t; i < a.heads * TF_SEL_D; i += TF_SEL_KEYS) qs[i] = q[(size_t)r * a.qs + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.round_q != 0 && TF_CTL != 1) { // the routing query as NVFP4; attention reads its own unrounded copy
    for (uint g = t; g < a.heads * TF_SEL_D / 16u; g += TF_SEL_KEYS) tf_sel_round16(qs + g * 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint j = tg.x * TF_SEL_KEYS + t;
  if (j >= n) return;
  const device bfloat* kp = k + (size_t)(a.sink + j) * a.ks;
  float acc = 0.0f;
  for (uint i = 0; i < a.heads; ++i) {
    const uint h = TF_CTL == 2 ? a.heads - 1u - i : i;
    float dot = 0.0f;
    for (uint e = 0; e < TF_SEL_D; ++e) dot = fma(float(qs[h * TF_SEL_D + e]), float(kp[e]), dot);
    if (dot < 0.0f) dot = 0.0f; // NaN stays NaN
    acc = i == 0 ? dot : acc + dot;
  }
  out[(size_t)r * a.ld + j] = acc * a.scale;
}

// A score's order key: -0 as +0, every NaN one key above +inf.
inline uint tf_sel_key(float s) {
  if (TF_CTL == 4) s = float(bfloat(s));
  if (isnan(s)) return 0xffffffffu;
  const uint b = as_type<uint>(s == 0.0f ? 0.0f : s);
  return (b >> 31) != 0 ? ~b : (b | 0x80000000u);
}

// The threadgroup's (256 threads, simd width 32) exclusive prefix of v in thread order; its total into `all`.
inline uint tf_sel_scan(uint v, threadgroup uint* part, uint t, thread uint& all) {
  const uint lane = t & 31u, sg = t >> 5;
  const uint pre = simd_prefix_exclusive_sum(v);
  if (lane == 31u) part[sg] = pre + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = pre;
  all = 0;
  for (uint w = 0; w < TF_SEL_T / 32u; ++w) {
    const uint x = part[w];
    before += w < sg ? x : 0u;
    all += x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return before;
}

struct TfTopkArgs {
  uint ld, k;
};

// A row a group: min(k, n) best of counts[r] = n scores, ties to the lower index, ascending; -1 after; picked[r].
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_topk_rows(const device float* scores [[buffer(0)]],
    const device int* counts [[buffer(1)]], constant TfTopkArgs& a [[buffer(2)]], device int* out [[buffer(3)]],
    device int* picked [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup uint part[TF_SEL_T / 32u], sh[3]; // the prefix, picks still due under it, keys equal to it
  const device float* row = scores + (size_t)r * a.ld;
  const int cr = counts[r];
  const uint n = cr < 0 ? 0u : min(uint(cr), a.ld), take = min(n, a.k);
  device int* o = out + (size_t)r * a.k;
  for (uint i = take + t; i < a.k; i += TF_SEL_T) o[i] = -1;
  if (t == 0) picked[r] = int(take);
  if (take == 0) return;
  uint prefix = 0, fixed = 0, need = take, ties = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += TF_SEL_T) {
      const uint u = tf_sel_key(row[i]);
      if ((u & fixed) == prefix) atomic_fetch_add_explicit(&hist[(u >> uint(shift)) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { // the digit whose keys reach `need` counting from the top
      uint above = 0, d = 0, h = 0;
      for (int b = 255; b >= 0; --b) {
        h = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (above + h >= need) {
          d = uint(b);
          break;
        }
        above += h;
      }
      sh[0] = prefix | (d << uint(shift));
      sh[1] = need - above;
      sh[2] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh[0];
    need = sh[1];
    ties = sh[2];
    fixed |= 255u << uint(shift);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // keys above the prefix all, `need` of those equal to it by index: written in index order
  uint run_eq = 0, run_take = 0;
  for (uint c = 0; c < n; c += TF_SEL_T) {
    const uint i = c + t;
    const uint u = i < n ? tf_sel_key(row[i]) : 0u;
    const bool eq = i < n && u == prefix, gt = i < n && u > prefix;
    uint all;
    const uint seen = run_eq + tf_sel_scan(eq ? 1u : 0u, part, t, all);
    run_eq += all;
    const bool tie = TF_CTL == 3 ? ties - 1u - seen < need : seen < need;
    const bool pick = gt || (eq && tie);
    const uint at = run_take + tf_sel_scan(pick ? 1u : 0u, part, t, all);
    run_take += all;
    if (pick) o[at] = int(i);
  }
}

struct TfListArgs {
  uint k, sink, local, cap, keys; // keys: a mask row's width (0: no mask)
};

// A row a group: every key up to sink + k + local, else sinks, picks + sink, local keys; mask[r] 1 on exactly them.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_index_lists(const device uint* pos [[buffer(0)]],
    const device int* top [[buffer(1)]], const device int* picked [[buffer(2)]], constant TfListArgs& a [[buffer(3)]],
    device int* list [[buffer(4)]], device int* counts [[buffer(5)]], device uchar* mask [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  const long p = pos[r];
  const bool dense = p + 1 <= long(a.sink + a.k + a.local);
  const uint got = dense ? 0u : uint(clamp(picked[r], 0, int(a.k)));
  const uint np = TF_CTL == 5 && got > 0u ? got - 1u : got;
  const long n0 = dense ? p + 1 : long(a.sink + np + a.local);
  const uint n = n0 > long(a.cap) ? a.cap : uint(n0);
  device uchar* m = mask + (size_t)r * a.keys;
  for (uint i = t; i < a.keys; i += TF_SEL_T) m[i] = 0;
  threadgroup_barrier(mem_flags::mem_device);
  for (uint i = t; i < n; i += TF_SEL_T) {
    long at;
    if (dense || i < a.sink) at = long(i);
    else if (i < a.sink + np) at = long(a.sink) + long(top[(size_t)r * a.k + i - a.sink]);
    else at = p + 1 - long(a.local) + long(i - a.sink - np);
    list[(size_t)r * a.cap + i] = int(at);
    if (at >= 0 && at < long(a.keys)) m[at] = 1;
  }
  if (t == 0) counts[r] = int(n);
}
