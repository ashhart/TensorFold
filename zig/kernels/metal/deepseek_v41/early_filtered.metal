// DeepSeek-V4.1 behind-the-verify picks (greedy, raced, min_p, top_k <= 256, nucleus) and multi-slot accept.
#include <metal_stdlib>
using namespace metal;

#define TF_TG 1024u
#define TF_NONE 0xffffffffu
#define TF_MAX_ROWS 16u
#define TF_SLOT_PLAN_INTS 68u
#define TF_UCUT16 9007197577625600ul
#define TF_UCUT8  9002221647691776ul

struct TfEarlyPickArgs { uint vocab; };

// The better of two (value, id) pairs: the larger value, ties to the lower id (no NaN reaches here).
inline void tf_early_better(thread float& v, thread uint& i, float ov, uint oi) {
  if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
}

// Order-preserving uint key for IEEE-754 float: NaN -> 0, -inf -> 0x007FFFFF, -0 == +0 -> 0x80000000.
inline uint tf_early_fkey(float v) {
  uint u = as_type<uint>(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline bool tf_early_ord_better(float va, uint ia, float vb, uint ib) {
  if (ia == TF_NONE) return false;
  if (ib == TF_NONE) return true;
  const uint ka = tf_early_fkey(va), kb = tf_early_fkey(vb);
  return (ka > kb) || (ka == kb && ia < ib);
}

// 1024-thread exclusive prefix sum + total across 32 simdgroups.
inline uint tf_early_tg_scan1024(uint val, uint lane, uint sg, threadgroup uint* sg_sum, threadgroup uint* sg_off,
                                 threadgroup uint& sg_tot_all, thread uint& tot_out) {
  const uint sg_ex = simd_prefix_exclusive_sum(val);
  const uint sg_tot = simd_sum(val);
  if (lane == 0u) sg_sum[sg] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint x = sg_sum[lane];
    const uint off = simd_prefix_exclusive_sum(x);
    sg_off[lane] = off;
    if (lane == 31u) sg_tot_all = off + x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tot_out = sg_tot_all;
  return sg_off[sg] + sg_ex;
}

// Evaluate one raced/min_p candidate with exact integer skip-bounds before calling precise::log.
inline void tf_early_race_one(float v, uint i, float t, float vmax, float min_log, bool has_minp,
                              ulong base, thread float& bs, thread float& bv, thread uint& bi) {
  const float xv = has_minp ? ((v - vmax) / t) : (v / t);
  if (has_minp && !(xv >= min_log)) return;
  const float d = bs - xv;
  if (fabs(xv) <= 1e5f && fabs(bs) <= 1e5f) {
    if (d >= 38.0f) return;
    const ulong bits = tf_key_mix(base ^ ulong(i));
    const ulong top53 = bits >> 11;
    if (d >= 16.0f && top53 < TF_UCUT16) return;
    if (d >= 8.0f && top53 < TF_UCUT8) return;
    tf_key_beats(bs, bv, bi, xv + tf_key_gumbel(bits), v, i);
    return;
  }
  tf_key_beats(bs, bv, bi, xv + tf_key_gumbel(tf_key_mix(base ^ ulong(i))), v, i);
}

// Reduce (score, val, id) across a 1024-thread group and return winner in lane 0 of simd 0.
inline void tf_early_reduce_keyed(thread float& bs, thread float& bv, thread uint& bi, uint lane, uint simd,
                                  threadgroup float* part_s, threadgroup float* part_v, threadgroup uint* part_i, uint nsg) {
  for (ushort off = 16; off > 0; off >>= 1)
    tf_key_beats(bs, bv, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  if (lane == 0u) { part_s[simd] = bs; part_v[simd] = bv; part_i[simd] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd != 0u) return;
  bs = lane < nsg ? part_s[lane] : -INFINITY;
  bv = lane < nsg ? part_v[lane] : -INFINITY;
  bi = lane < nsg ? part_i[lane] : TF_NONE;
  for (ushort off = 16; off > 0; off >>= 1)
    tf_key_beats(bs, bv, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
}

// Per-row sampling parameters for mixed-slot / filtered behind-the-verify picks (32 bytes, 8-byte aligned).
struct TfEarlyRow {
  ulong base;
  float t;
  uint sampled;
  uint top_k;
  float top_p;
  float min_log;
  uint pad;
};

// Unified per-row GPU picker: float4-vectorized greedy, skip-bound raced/min_p, fused radix top_k/nucleus.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_dsv41_early_filtered(
    constant TfEarlyPickArgs& args [[buffer(0)]], device const float* logits [[buffer(1)]],
    device uint* picks [[buffer(2)]], device const TfEarlyRow* rows [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part_s[32], part_v[32];
  threadgroup uint part_i[32], part_bad[32];
  threadgroup atomic_uint hist[256], out_cnt;
  threadgroup uint sg_sum[32], sg_off[32], sg_tot_all;
  threadgroup uint sh_bucket, sh_above, sh_bcnt, sh_bad, sh_greedy, sh_keep;
  threadgroup float sh_vmax, sh_zfull, sh_lead;
  threadgroup float sv[256], sprob[256];
  threadgroup uint si[256];

  device const float* x = logits + ulong(row) * args.vocab;
  const uint n4 = args.vocab >> 2, tail0 = n4 << 2;
  device const float4* x4 = (device const float4*)x;
  const TfEarlyRow r = rows[row];

  // Case 1: Greedy row (float4 coalesced).
  if (r.sampled == 0u) {
    float bv = -INFINITY;
    uint bi = TF_NONE;
    for (uint q = tid; q < n4; q += TF_TG) {
      const float4 v = x4[q];
      const uint i0 = q << 2;
      if (!isnan(v.x)) tf_early_better(bv, bi, v.x, i0);
      if (!isnan(v.y)) tf_early_better(bv, bi, v.y, i0 + 1u);
      if (!isnan(v.z)) tf_early_better(bv, bi, v.z, i0 + 2u);
      if (!isnan(v.w)) tf_early_better(bv, bi, v.w, i0 + 3u);
    }
    for (uint i = tail0 + tid; i < args.vocab; i += TF_TG) {
      const float v = x[i];
      if (!isnan(v)) tf_early_better(bv, bi, v, i);
    }
    for (ushort off = 16; off > 0; off >>= 1) tf_early_better(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
    if (lane == 0u) { part_v[simd] = bv; part_i[simd] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;
    bv = part_v[lane]; bi = part_i[lane];
    for (ushort off = 16; off > 0; off >>= 1) tf_early_better(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
    if (lane == 0u) picks[row] = (isnan(x[0]) || bi == TF_NONE) ? 0u : bi;
    return;
  }

  const bool has_topk = (r.top_k > 0u && r.top_k < args.vocab);
  const bool has_topp = (r.top_p > 0.0f && r.top_p < 1.0f);
  const bool has_minp = (r.min_log > -INFINITY);
  const float inv_t = 1.0f / r.t;

  // Case 2: Raced or min_p-only over full vocabulary (float4 vmax + skip-bound Gumbel).
  if (!has_topk && !has_topp) {
    float gv = -INFINITY;
    uint gi = TF_NONE, bad = 0u;
    for (uint q = tid; q < n4; q += TF_TG) {
      const float4 v = x4[q], xv = v / r.t;
      const uint i0 = q << 2;
      if (!tf_key_finite(v.x) || !tf_key_finite(xv.x)) bad = 1u; else tf_early_better(gv, gi, v.x, i0);
      if (!tf_key_finite(v.y) || !tf_key_finite(xv.y)) bad = 1u; else tf_early_better(gv, gi, v.y, i0 + 1u);
      if (!tf_key_finite(v.z) || !tf_key_finite(xv.z)) bad = 1u; else tf_early_better(gv, gi, v.z, i0 + 2u);
      if (!tf_key_finite(v.w) || !tf_key_finite(xv.w)) bad = 1u; else tf_early_better(gv, gi, v.w, i0 + 3u);
    }
    for (uint i = tail0 + tid; i < args.vocab; i += TF_TG) {
      const float v = x[i], xv = v / r.t;
      if (!tf_key_finite(v) || !tf_key_finite(xv)) bad = 1u; else tf_early_better(gv, gi, v, i);
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      tf_early_better(gv, gi, simd_shuffle_down(gv, off), simd_shuffle_down(gi, off));
      bad |= simd_shuffle_down(bad, off);
    }
    if (lane == 0u) { part_v[simd] = gv; part_i[simd] = gi; part_bad[simd] = bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
      gv = part_v[lane]; gi = part_i[lane]; bad = part_bad[lane];
      for (ushort off = 16; off > 0; off >>= 1) {
        tf_early_better(gv, gi, simd_shuffle_down(gv, off), simd_shuffle_down(gi, off));
        bad |= simd_shuffle_down(bad, off);
      }
      if (lane == 0u) {
        sh_vmax = gv; sh_greedy = gi; sh_bad = bad;
        const float seed_x = has_minp ? 0.0f : (gv / r.t);
        sh_lead = (bad == 0u && gi != TF_NONE && (!has_minp || 0.0f >= r.min_log))
            ? (seed_x + tf_key_gumbel(tf_key_mix(r.base ^ ulong(gi)))) : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh_bad != 0u) { if (tid == 0u) picks[row] = TF_NONE; return; }
    if (has_minp && !(0.0f >= r.min_log)) { if (tid == 0u) picks[row] = sh_greedy; return; }

    float bs = sh_lead, bv = sh_vmax;
    uint bi = sh_greedy;
    const float v_floor = has_minp ? (sh_vmax + r.min_log * r.t - 1e-4f * r.t) : -INFINITY;
    for (uint q = tid; q < n4; q += TF_TG) {
      const float4 v = x4[q];
      const float m4 = max(max(v.x, v.y), max(v.z, v.w));
      if (has_minp && m4 < v_floor) continue;
      if (fabs(m4 * inv_t) <= 1e5f && fabs(bs) <= 1e5f && (bs - (has_minp ? (m4 - sh_vmax) * inv_t : m4 * inv_t)) >= 38.0f) continue;
      const uint i0 = q << 2;
      tf_early_race_one(v.x, i0, r.t, sh_vmax, r.min_log, has_minp, r.base, bs, bv, bi);
      tf_early_race_one(v.y, i0 + 1u, r.t, sh_vmax, r.min_log, has_minp, r.base, bs, bv, bi);
      tf_early_race_one(v.z, i0 + 2u, r.t, sh_vmax, r.min_log, has_minp, r.base, bs, bv, bi);
      tf_early_race_one(v.w, i0 + 3u, r.t, sh_vmax, r.min_log, has_minp, r.base, bs, bv, bi);
    }
    for (uint i = tail0 + tid; i < args.vocab; i += TF_TG)
      tf_early_race_one(x[i], i, r.t, sh_vmax, r.min_log, has_minp, r.base, bs, bv, bi);
    tf_early_reduce_keyed(bs, bv, bi, lane, simd, part_s, part_v, part_i, 32u);
    if (simd == 0u && lane == 0u) picks[row] = (bi == TF_NONE) ? (has_minp ? sh_greedy : 0u) : bi;
    return;
  }

  // Case 3: top_k <= 256 and/or pure nucleus top_p (0 < top_p < 1).
  const bool pure_nucleus = !has_topk;
  const uint M = pure_nucleus ? min(256u, args.vocab) : min(r.top_k, args.vocab);
  if (M == 0u || M > 256u) { if (tid == 0u) picks[row] = TF_NONE; return; }

  // Pass 1 (float4): finiteness + vmax + top-8-bit radix histogram fused into one pass.
  if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vmax = -INFINITY;
  uint bad = 0u;
  for (uint q = tid; q < n4; q += TF_TG) {
    const float4 v = x4[q], xv = v / r.t;
    if (!tf_key_finite(v.x) || !tf_key_finite(xv.x) || !tf_key_finite(v.y) || !tf_key_finite(xv.y) ||
        !tf_key_finite(v.z) || !tf_key_finite(xv.z) || !tf_key_finite(v.w) || !tf_key_finite(xv.w)) {
      bad = 1u;
    } else {
      vmax = max(vmax, max(max(v.x, v.y), max(v.z, v.w)));
      if (args.vocab > M) {
        atomic_fetch_add_explicit(&hist[tf_early_fkey(v.x) >> 24], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[tf_early_fkey(v.y) >> 24], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[tf_early_fkey(v.z) >> 24], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[tf_early_fkey(v.w) >> 24], 1u, memory_order_relaxed);
      }
    }
  }
  for (uint i = tail0 + tid; i < args.vocab; i += TF_TG) {
    const float v = x[i], xv = v / r.t;
    if (!tf_key_finite(v) || !tf_key_finite(xv)) bad = 1u;
    else {
      vmax = max(vmax, v);
      if (args.vocab > M) atomic_fetch_add_explicit(&hist[tf_early_fkey(v) >> 24], 1u, memory_order_relaxed);
    }
  }
  vmax = simd_max(vmax);
  bad = simd_any(bad != 0u) ? 1u : 0u;
  if (lane == 0u) { part_v[simd] = vmax; part_bad[simd] = bad; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0u) {
    vmax = simd_max(part_v[lane]);
    bad = simd_any(part_bad[lane] != 0u) ? 1u : 0u;
    if (lane == 0u) { sh_vmax = vmax; sh_bad = bad; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sh_bad != 0u) { if (tid == 0u) picks[row] = TF_NONE; return; }

  uint S = 1u;
  while (S < M) S <<= 1u;
  if (tid < 256u) { sv[tid] = -INFINITY; si[tid] = TF_NONE; }
  if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (args.vocab <= M) {
    if (pure_nucleus) {
      float zp = tid < args.vocab ? precise::exp((x[tid] - sh_vmax) / r.t) : 0.0f;
      zp = simd_sum(zp);
      if (lane == 0u) part_s[simd] = zp;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd == 0u) { zp = simd_sum(part_s[lane]); if (lane == 0u) sh_zfull = zp; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!tf_key_finite(sh_zfull) || sh_zfull <= 0.0f) { if (tid == 0u) picks[row] = TF_NONE; return; }
    }
    if (tid < args.vocab) { sv[tid] = x[tid]; si[tid] = tid; }
  } else {
    uint prefix = 0u, mask = 0u, rem = M;
    uint need_z = pure_nucleus ? 1u : 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint shift = 24u - 8u * pass;
      if (pass > 0u) {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float zp = 0.0f;
        for (uint q = tid; q < n4; q += TF_TG) {
          const float4 v = x4[q];
          if (need_z != 0u) {
            const float4 dx = (v - sh_vmax) / r.t;
            if (dx.x > -40.0f) zp += precise::exp(dx.x);
            if (dx.y > -40.0f) zp += precise::exp(dx.y);
            if (dx.z > -40.0f) zp += precise::exp(dx.z);
            if (dx.w > -40.0f) zp += precise::exp(dx.w);
          }
          const uint fk0 = tf_early_fkey(v.x), fk1 = tf_early_fkey(v.y), fk2 = tf_early_fkey(v.z), fk3 = tf_early_fkey(v.w);
          if ((fk0 & mask) == prefix) atomic_fetch_add_explicit(&hist[(fk0 >> shift) & 0xFFu], 1u, memory_order_relaxed);
          if ((fk1 & mask) == prefix) atomic_fetch_add_explicit(&hist[(fk1 >> shift) & 0xFFu], 1u, memory_order_relaxed);
          if ((fk2 & mask) == prefix) atomic_fetch_add_explicit(&hist[(fk2 >> shift) & 0xFFu], 1u, memory_order_relaxed);
          if ((fk3 & mask) == prefix) atomic_fetch_add_explicit(&hist[(fk3 >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        for (uint i = tail0 + tid; i < args.vocab; i += TF_TG) {
          const float v = x[i];
          if (need_z != 0u) { const float dx = (v - sh_vmax) / r.t; if (dx > -40.0f) zp += precise::exp(dx); }
          const uint fk = tf_early_fkey(v);
          if ((fk & mask) == prefix) atomic_fetch_add_explicit(&hist[(fk >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        if (need_z != 0u) {
          zp = simd_sum(zp);
          if (lane == 0u) part_s[simd] = zp;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd == 0u) { zp = simd_sum(part_s[lane]); if (lane == 0u) sh_zfull = zp; }
          need_z = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint idx = (tid < 256u) ? (255u - tid) : 0u;
      const uint cnt = (tid < 256u) ? atomic_load_explicit(&hist[idx], memory_order_relaxed) : 0u;
      uint tot_unused = 0u;
      const uint above = tf_early_tg_scan1024(cnt, lane, simd, sg_sum, sg_off, sg_tot_all, tot_unused);
      if (tid < 256u && above < rem && above + cnt >= rem) { sh_bucket = idx; sh_above = above; sh_bcnt = cnt; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      prefix |= (sh_bucket << shift);
      mask |= (0xFFu << shift);
      rem -= sh_above;
      if (pass >= 1u && sh_bcnt == rem) break;
    }
    if (pure_nucleus && (!tf_key_finite(sh_zfull) || sh_zfull <= 0.0f)) { if (tid == 0u) picks[row] = TF_NONE; return; }

    const uint thresh = prefix, gt_lim = M - rem;
    if (sh_bcnt <= rem) {
      for (uint q = tid; q < n4; q += TF_TG) {
        const float4 v = x4[q];
        const uint i0 = q << 2;
        if (tf_early_fkey(v.x) >= thresh) { uint d = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (d < M) { sv[d] = v.x; si[d] = i0; } }
        if (tf_early_fkey(v.y) >= thresh) { uint d = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (d < M) { sv[d] = v.y; si[d] = i0 + 1u; } }
        if (tf_early_fkey(v.z) >= thresh) { uint d = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (d < M) { sv[d] = v.z; si[d] = i0 + 2u; } }
        if (tf_early_fkey(v.w) >= thresh) { uint d = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (d < M) { sv[d] = v.w; si[d] = i0 + 3u; } }
      }
      for (uint i = tail0 + tid; i < args.vocab; i += TF_TG) {
        const float val = x[i];
        if (tf_early_fkey(val) >= thresh) { uint d = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (d < M) { sv[d] = val; si[d] = i; } }
      }
    } else {
      uint gt_taken = 0u, eq_taken = 0u;
      for (uint base = 0u; base < args.vocab; base += TF_TG) {
        const uint v = base + tid;
        bool is_gt = false, is_eq = false;
        float val = -INFINITY;
        if (v < args.vocab) {
          val = x[v];
          const uint fk = tf_early_fkey(val);
          is_gt = (fk > thresh); is_eq = (fk == thresh);
        }
        uint tot = 0u;
        const uint ex = tf_early_tg_scan1024((uint(is_gt) << 16) | uint(is_eq), lane, simd, sg_sum, sg_off, sg_tot_all, tot);
        const uint gt_rank = ex >> 16, eq_rank = ex & 0xFFFFu, gt_tot = tot >> 16, eq_tot = tot & 0xFFFFu;
        const uint rem_eq = (rem > eq_taken) ? (rem - eq_taken) : 0u;
        if (is_gt) { const uint dst = gt_taken + gt_rank; sv[dst] = val; si[dst] = v; }
        else if (is_eq && eq_rank < rem_eq) { const uint dst = gt_lim + eq_taken + eq_rank; sv[dst] = val; si[dst] = v; }
        gt_taken += gt_tot; eq_taken += min(eq_tot, rem_eq);
        if (gt_taken == gt_lim && eq_taken == rem) break;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Bitonic sort 0..S-1 by (value desc, id asc).
  for (uint size = 2u; size <= S; size <<= 1u) {
    for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
      if (tid < S) {
        const uint ixj = tid ^ stride;
        if (ixj > tid) {
          const bool asc = ((tid & size) == 0u);
          const float va = sv[tid], vb = sv[ixj];
          const uint ia = si[tid], ib = si[ixj];
          if (asc ? tf_early_ord_better(vb, ib, va, ia) : tf_early_ord_better(va, ia, vb, ib)) {
            sv[tid] = vb; si[tid] = ib; sv[ixj] = va; si[ixj] = ia;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float v0 = sv[0];
  if (has_topp && tid < M) sprob[tid] = precise::exp((sv[tid] - v0) / r.t);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint keep = M;
    if (has_topp) {
      float total = pure_nucleus ? sh_zfull : 0.0f;
      if (!pure_nucleus) for (uint c = 0u; c < M; ++c) total += sprob[c];
      float cum = 0.0f;
      uint below = 0u;
      for (uint c = 0u; c < M; ++c) {
        cum += sprob[c] / total;
        if (cum < r.top_p) below += 1u;
      }
      keep = (pure_nucleus && below == M && M < args.vocab) ? 0u : min(M, below + 1u);
    }
    if (keep > 0u && has_minp) {
      uint n_keep = 0u;
      for (uint c = 0u; c < keep; ++c) if ((sv[c] - v0) / r.t >= r.min_log) n_keep += 1u;
      keep = max(1u, n_keep);
    }
    sh_keep = keep;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint keep = sh_keep;
  if (keep == 0u) {
    // Wide pure-nucleus (> 256 tokens): 4-pass radix mass search; tied threshold defers to host (TF_NONE).
    if (!pure_nucleus || !(r.top_p > 0.0f && r.top_p < 1.0f)) { if (tid == 0u) picks[row] = TF_NONE; return; }
    const float mass_scale = 1073741824.0f / sh_zfull;
    uint rem_mass = uint(ceil(r.top_p * 1073741824.0f)), prefix = 0u, mask = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint shift = 24u - 8u * pass;
      if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < args.vocab; i += TF_TG) {
        const float val = x[i];
        const uint fk = tf_early_fkey(val);
        if ((fk & mask) == prefix) {
          const float dx = (val - sh_vmax) / r.t;
          const uint m = dx > -40.0f ? max(1u, uint(precise::exp(dx) * mass_scale)) : 0u;
          if (m > 0u) atomic_fetch_add_explicit(&hist[(fk >> shift) & 0xFFu], m, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint idx = (tid < 256u) ? (255u - tid) : 0u;
      const uint bm = (tid < 256u) ? atomic_load_explicit(&hist[idx], memory_order_relaxed) : 0u;
      uint tot_m = 0u;
      const uint above = tf_early_tg_scan1024(bm, lane, simd, sg_sum, sg_off, sg_tot_all, tot_m);
      if (tid == 0u) { sh_bucket = 0u; sh_above = 0u; sh_bcnt = 0u; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 256u && above < rem_mass && above + bm >= rem_mass) { sh_bucket = idx; sh_above = above; sh_bcnt = 1u; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sh_bcnt == 0u) { if (tid == 0u) picks[row] = TF_NONE; return; }
      prefix |= (sh_bucket << shift); mask |= (0xFFu << shift); rem_mass -= sh_above;
    }
    uint eq_c = 0u;
    for (uint i = tid; i < args.vocab; i += TF_TG) eq_c += uint(tf_early_fkey(x[i]) == prefix);
    eq_c = simd_sum(eq_c);
    if (lane == 0u) part_i[simd] = eq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) { eq_c = simd_sum(part_i[lane]); if (lane == 0u) sh_bcnt = eq_c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh_bcnt > 1u) { if (tid == 0u) picks[row] = TF_NONE; return; }
    float bs = -INFINITY, bv = -INFINITY;
    uint bi = TF_NONE;
    for (uint i = tid; i < args.vocab; i += TF_TG) {
      const float v = x[i];
      if (tf_early_fkey(v) < prefix) continue;
      const float xv = (v - sh_vmax) / r.t;
      if (has_minp && !(xv >= r.min_log)) continue;
      tf_key_beats(bs, bv, bi, xv + tf_key_gumbel(tf_key_mix(r.base ^ ulong(i))), v, i);
    }
    tf_early_reduce_keyed(bs, bv, bi, lane, simd, part_s, part_v, part_i, 32u);
    if (simd == 0u && lane == 0u) picks[row] = (bi == TF_NONE) ? si[0] : bi;
    return;
  }

  float bs = -INFINITY, bv = -INFINITY;
  uint bi = TF_NONE;
  if (tid < keep && si[tid] != TF_NONE) {
    const float v = sv[tid];
    const uint id = si[tid];
    bs = (v - v0) / r.t + tf_key_gumbel(tf_key_mix(r.base ^ ulong(id)));
    bv = v; bi = id;
  }
  tf_early_reduce_keyed(bs, bv, bi, lane, simd, part_s, part_v, part_i, 8u);
  if (simd == 0u && lane == 0u) picks[row] = bi;
}

// Per-slot accept descriptor for multi-slot behind-the-verify acceptance (24 bytes).
struct TfEarlySlot {
  uint r0, n, block, skew, pos_lo, pos_hi;
};

struct TfEarlyAcceptMultiArgs {
  uint slots, has_mk, ask_stride, pos_off, asks_off;
};

// Grid (G, 1, 1), TG (64, 1, 1): threadgroup j resolves slot j's accepted count and copies its SlotPlan into plan.
[[max_total_threads_per_threadgroup(64)]] kernel void tf_dsv41_early_accept_multi(
    constant TfEarlyAcceptMultiArgs& args [[buffer(0)]], device const TfEarlySlot* slot_desc [[buffer(1)]],
    device const uint* tokens [[buffer(2)]], device const uint* picks [[buffer(3)]],
    device const int* plans [[buffer(4)]], device int* plan [[buffer(5)]], device uint* ids [[buffer(6)]],
    device uint* result [[buffer(7)]], device uchar* mk_asks [[buffer(8)]],
    uint j [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (j >= args.slots) return;
  const TfEarlySlot s = slot_desc[j];
  uint acc = 0u;
  while (acc + 1u < s.n && tokens[s.r0 + acc + 1u] == picks[s.r0 + acc]) acc++;
  if (s.skew != 0u && s.n > 1u && acc < 2u) acc = 1u - acc;
  device const int* from = plans + ulong(j * TF_MAX_ROWS + acc) * TF_SLOT_PLAN_INTS;
  if (tid < s.n) {
    plan[2u * TF_MAX_ROWS + s.r0 + tid] = from[tid];
    plan[3u * TF_MAX_ROWS + s.r0 + tid] = from[TF_MAX_ROWS + tid];
  }
  if (tid < s.block) {
    plan[j * s.block + tid] = from[2u * TF_MAX_ROWS + tid];
    plan[TF_MAX_ROWS + j * s.block + tid] = from[3u * TF_MAX_ROWS + tid];
  }
  if (tid < 4u) plan[args.asks_off + 4u * j + tid] = from[4u * TF_MAX_ROWS + tid];
  if (tid == 0u) {
    const uint bonus = picks[s.r0 + acc];
    ids[j * s.block] = bonus;
    result[2u * j] = acc;
    result[2u * j + 1u] = bonus;
    if (args.has_mk != 0u)
      *(device ulong*)(mk_asks + ulong(j) * args.ask_stride + args.pos_off) = (ulong(s.pos_hi) << 32 | s.pos_lo) + acc;
  }
}
