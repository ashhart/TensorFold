// DeepSeek-V4.1 indexer top-512, a threadgroup a row: stable rank, NaN as -inf, -0 as +0, ascending indices, then -1.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0 // planted faults: 1 NaN highest, 2 ties higher index, 3 last score dropped, 4 input write
#endif
#define TF_TG 1024u
#define TF_K 512u
#define TF_BINS 2048u

struct TfTopk512Args {
  uint width; // scores a row (the row stride)
};

struct TfTopk512PartArgs {
  uint width;
  uint parts;
};

inline uint tf_topk512_key(uint u) {
  if ((u & 0x7fffffffu) > 0x7f800000u) u = TF_CTL == 1 ? 0x7f800000u : 0xff800000u;
  if (u == 0x80000000u) u = 0u;
  return (u >> 31) ? ~u : (u | 0x80000000u);
}

// The bin holding the k-th largest key (bins scanned from the top) and the keys in the bins above it.
inline uint2 tf_topk512_pick(threadgroup atomic_uint* bins, uint k, threadgroup uint* sc, uint tid, uint lane, uint simd) {
  const uint a = atomic_load_explicit(bins + (TF_BINS - 1u - 2u * tid), memory_order_relaxed);
  const uint b = atomic_load_explicit(bins + (TF_BINS - 2u - 2u * tid), memory_order_relaxed);
  const uint local = a + b, ex = simd_prefix_exclusive_sum(local);
  if (lane == 31u) sc[simd] = ex + local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = ex;
  for (uint s = 0; s < simd; ++s) before += sc[s];
  if (before < k && before + local >= k) {
    const bool first = before + a >= k;
    sc[32] = TF_BINS - (first ? 1u : 2u) - 2u * tid;
    sc[33] = first ? before : before + a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 r = uint2(sc[32], sc[33]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_topk512(
    constant TfTopk512Args& args [[buffer(0)]],
    device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]],
    device int* selected [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint bins[TF_BINS];
  threadgroup uint sc[34], part[64];
  const uint n = min(uint(max(visible[row], 0)), args.width);
  device const uint* s = scores + ulong(row) * args.width;
  device int* out = selected + ulong(row) * TF_K;
  const uint keep = min(n, TF_K);
  const uint m = (TF_CTL == 3 && n > 0u) ? n - 1u : n;
#if TF_CTL == 4
  if (tid == 0u && n > 0u) ((device uint*)s)[0] ^= 1u;
#endif
  uint threshold = 0u, above = 0u, ties = 0u;
  if (n > TF_K) {
    uint prefix = 0u, k = TF_K;
    for (uint pass = 0; pass < 3u; ++pass) {
      const uint shift = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
      const uint mask = pass == 2u ? 0x3ffu : 0x7ffu;
      const uint up = pass == 1u ? 21u : 10u;
      for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (pass == 0u) {
        uint b3 = 0u;
        for (uint i = tid; i < m; i += TF_TG) {
          const uint bin = tf_topk512_key(s[i]) >> 21u;
          if (bin == 3u) ++b3;
          else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
        }
        const uint sb3 = simd_sum(b3);
        if (lane == 0u && sb3 != 0u) atomic_fetch_add_explicit(bins + 3u, sb3, memory_order_relaxed);
      } else {
        for (uint i = tid; i < m; i += TF_TG) {
          const uint key = tf_topk512_key(s[i]);
          if ((key >> up) == prefix) atomic_fetch_add_explicit(bins + ((key >> shift) & mask), 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint2 r = tf_topk512_pick(bins, k, sc, tid, lane, simd);
      prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
      k -= r.y;
      above += r.y;
    }
    threshold = prefix;
    ties = atomic_load_explicit(bins + (prefix & 0x3ffu), memory_order_relaxed);
  }
  const uint wanted = keep - above; // keys equal to the threshold that make the set: the lowest indices
  const uint skip = TF_CTL == 2 ? ties - wanted : 0u;
  uint gt_run = 0u, eq_run = 0u;
  for (uint base = 0; base < m && gt_run + min(eq_run, wanted) < keep; base += TF_TG) {
    const uint i = base + tid;
    const uint key = i < m ? tf_topk512_key(s[i]) : 0u;
    const uint gt = (i < m && (n <= TF_K || key > threshold)) ? 1u : 0u;
    const uint eq = (i < m && n > TF_K && key == threshold) ? 1u : 0u;
    const uint packed = gt | (eq << 16);
    const uint ex = simd_prefix_exclusive_sum(packed);
    threadgroup uint* p = part + 32u * ((base / TF_TG) & 1u);
    if (lane == 31u) p[simd] = ex + packed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ex, total = 0u;
    for (uint q = 0; q < 32u; ++q) {
      const uint v = p[q];
      before += q < simd ? v : 0u;
      total += v;
    }
    const uint gt_x = gt_run + (before & 0xffffu), eq_x = eq_run + (before >> 16);
    const uint eq_taken = TF_CTL == 2 ? (eq_x > skip ? eq_x - skip : 0u) : min(eq_x, wanted);
    if (gt != 0u || (eq != 0u && (TF_CTL == 2 ? eq_x >= skip : eq_x < wanted))) out[gt_x + eq_taken] = int(i);
    gt_run += total & 0xffffu;
    eq_run += total >> 16;
  }
  for (uint i = keep + tid; i < TF_K; i += TF_TG) out[i] = -1;
}

// Stage 1: a row's contiguous key slice [lo, hi) selects its local top-512 and writes ascending global indices.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_topk512_part(
    constant TfTopk512PartArgs& args [[buffer(0)]],
    device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]],
    device int* cand_idx [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint bins[TF_BINS];
  threadgroup uint sc[34], part[64];
  const uint part_i = tg.x;
  const uint row = tg.y;
  const uint n = min(uint(max(visible[row], 0)), args.width);
  const uint lo = uint((ulong(n) * ulong(part_i)) / ulong(args.parts));
  const uint hi = uint((ulong(n) * ulong(part_i + 1u)) / ulong(args.parts));
  const uint sub_n = hi - lo;
  device int* out = cand_idx + (ulong(row) * ulong(args.parts) + ulong(part_i)) * TF_K;
  if (sub_n == 0u) {
    for (uint i = tid; i < TF_K; i += TF_TG) out[i] = -1;
    return;
  }
  if (sub_n <= TF_K) {
    for (uint i = tid; i < TF_K; i += TF_TG) out[i] = i < sub_n ? int(lo + i) : -1;
    return;
  }
  device const uint* s = scores + ulong(row) * ulong(args.width) + ulong(lo);
  const uint m = sub_n;
  const bool aligned4 = (ulong(s) & 15ul) == 0ul;
  const uint m4 = aligned4 ? (m & ~3u) : 0u;
  uint prefix = 0u, k = TF_K, above = 0u;
  for (uint pass = 0; pass < 3u; ++pass) {
    const uint shift = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
    const uint mask = pass == 2u ? 0x3ffu : 0x7ffu;
    const uint up = pass == 1u ? 21u : 10u;
    for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pass == 0u) {
      uint b3 = 0u, b1024 = 0u;
      auto hist0 = [&](uint raw) {
        const uint bin = tf_topk512_key(raw) >> 21u;
        if (bin == 3u) ++b3;
        else if (bin == 1024u) ++b1024;
        else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
      };
      for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
        const uint4 v = *(device const uint4*)(s + i);
        hist0(v.x); hist0(v.y); hist0(v.z); hist0(v.w);
      }
      for (uint i = m4 + tid; i < m; i += TF_TG) hist0(s[i]);
      const uint sb3 = simd_sum(b3), sb1024 = simd_sum(b1024);
      if (lane == 0u && sb3 != 0u) atomic_fetch_add_explicit(bins + 3u, sb3, memory_order_relaxed);
      if (lane == 0u && sb1024 != 0u) atomic_fetch_add_explicit(bins + 1024u, sb1024, memory_order_relaxed);
    } else {
      auto hist_p = [&](uint raw) {
        const uint key = tf_topk512_key(raw);
        if ((key >> up) == prefix) atomic_fetch_add_explicit(bins + ((key >> shift) & mask), 1u, memory_order_relaxed);
      };
      for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
        const uint4 v = *(device const uint4*)(s + i);
        hist_p(v.x); hist_p(v.y); hist_p(v.z); hist_p(v.w);
      }
      for (uint i = m4 + tid; i < m; i += TF_TG) hist_p(s[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 r = tf_topk512_pick(bins, k, sc, tid, lane, simd);
    prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
    k -= r.y;
    above += r.y;
  }
  const uint threshold = prefix;
  const uint wanted = TF_K - above;
  uint gt_run = 0u, eq_run = 0u, step = 0u;
  for (uint base = 0; base < m && gt_run + min(eq_run, wanted) < TF_K; base += TF_TG * 4u, ++step) {
    const uint i0 = base + tid * 4u;
    uint4 raw = uint4(0u);
    if (aligned4 && i0 + 3u < m) {
      raw = *(device const uint4*)(s + i0);
    } else {
      if (i0 < m) raw.x = s[i0];
      if (i0 + 1u < m) raw.y = s[i0 + 1u];
      if (i0 + 2u < m) raw.z = s[i0 + 2u];
      if (i0 + 3u < m) raw.w = s[i0 + 3u];
    }
    const uint k0 = i0 < m ? tf_topk512_key(raw.x) : 0u;
    const uint k1 = (i0 + 1u) < m ? tf_topk512_key(raw.y) : 0u;
    const uint k2 = (i0 + 2u) < m ? tf_topk512_key(raw.z) : 0u;
    const uint k3 = (i0 + 3u) < m ? tf_topk512_key(raw.w) : 0u;
    const uint g0 = (i0 < m && k0 > threshold) ? 1u : 0u, e0 = (i0 < m && k0 == threshold) ? 1u : 0u;
    const uint g1 = ((i0 + 1u) < m && k1 > threshold) ? 1u : 0u, e1 = ((i0 + 1u) < m && k1 == threshold) ? 1u : 0u;
    const uint g2 = ((i0 + 2u) < m && k2 > threshold) ? 1u : 0u, e2 = ((i0 + 2u) < m && k2 == threshold) ? 1u : 0u;
    const uint g3 = ((i0 + 3u) < m && k3 > threshold) ? 1u : 0u, e3 = ((i0 + 3u) < m && k3 == threshold) ? 1u : 0u;
    const uint packed = (g0 + g1 + g2 + g3) | ((e0 + e1 + e2 + e3) << 16u);
    const uint ex = simd_prefix_exclusive_sum(packed);
    threadgroup uint* p = part + 32u * (step & 1u);
    if (lane == 31u) p[simd] = ex + packed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ex, total = 0u;
    for (uint q = 0; q < 32u; ++q) {
      const uint v = p[q];
      before += q < simd ? v : 0u;
      total += v;
    }
    if (packed != 0u) {
      uint gx = gt_run + (before & 0xffffu), ex_r = eq_run + (before >> 16u);
      if (g0 || (e0 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(lo + i0);
      gx += g0; ex_r += e0;
      if (g1 || (e1 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(lo + i0 + 1u);
      gx += g1; ex_r += e1;
      if (g2 || (e2 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(lo + i0 + 2u);
      gx += g2; ex_r += e2;
      if (g3 || (e3 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(lo + i0 + 3u);
    }
    gt_run += total & 0xffffu;
    eq_run += total >> 16;
  }
}

// Stage 2: the row's candidate slots (ascending global indices) select the final top-512.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_topk512_merge(
    constant TfTopk512PartArgs& args [[buffer(0)]],
    device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]],
    device int* selected [[buffer(3)]],
    device const int* cand_idx [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint bins[TF_BINS];
  threadgroup uint sc[34], part[64];
  const uint n = min(uint(max(visible[row], 0)), args.width);
  const uint keep = min(n, TF_K);
  device int* out = selected + ulong(row) * TF_K;
  if (keep == 0u) {
    for (uint i = tid; i < TF_K; i += TF_TG) out[i] = -1;
    return;
  }
  const uint total_cand = args.parts * TF_K;
  device const int* cand = cand_idx + ulong(row) * ulong(total_cand);
  device const uint* srow = scores + ulong(row) * ulong(args.width);
  uint local_valid = 0u;
  for (uint j = tid; j < total_cand; j += TF_TG) {
    const int idx = cand[j];
    if (idx >= 0 && uint(idx) < n) ++local_valid;
  }
  const uint sv = simd_sum(local_valid);
  if (lane == 0u) sc[simd] = sv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint m_valid = 0u;
  for (uint q = 0; q < 32u; ++q) m_valid += sc[q];
  uint threshold = 0u, above = 0u;
  if (m_valid > TF_K) {
    uint prefix = 0u, k = TF_K;
    for (uint pass = 0; pass < 3u; ++pass) {
      const uint shift = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
      const uint mask = pass == 2u ? 0x3ffu : 0x7ffu;
      const uint up = pass == 1u ? 21u : 10u;
      for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (pass == 0u) {
        uint b3 = 0u;
        for (uint j = tid; j < total_cand; j += TF_TG) {
          const int idx = cand[j];
          if (idx < 0 || uint(idx) >= n) continue;
          const uint bin = tf_topk512_key(srow[idx]) >> 21u;
          if (bin == 3u) ++b3;
          else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
        }
        const uint sb3 = simd_sum(b3);
        if (lane == 0u && sb3 != 0u) atomic_fetch_add_explicit(bins + 3u, sb3, memory_order_relaxed);
      } else {
        for (uint j = tid; j < total_cand; j += TF_TG) {
          const int idx = cand[j];
          if (idx < 0 || uint(idx) >= n) continue;
          const uint key = tf_topk512_key(srow[idx]);
          if ((key >> up) == prefix) atomic_fetch_add_explicit(bins + ((key >> shift) & mask), 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint2 r = tf_topk512_pick(bins, k, sc, tid, lane, simd);
      prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
      k -= r.y;
      above += r.y;
    }
    threshold = prefix;
  }
  const uint wanted = keep - above;
  uint gt_run = 0u, eq_run = 0u;
  for (uint base = 0; base < total_cand && gt_run + min(eq_run, wanted) < keep; base += TF_TG) {
    const uint j = base + tid;
    int idx = -1;
    if (j < total_cand) idx = cand[j];
    const bool valid = idx >= 0 && uint(idx) < n;
    const uint key = valid ? tf_topk512_key(srow[idx]) : 0u;
    const uint gt = (valid && (m_valid <= TF_K || key > threshold)) ? 1u : 0u;
    const uint eq = (valid && m_valid > TF_K && key == threshold) ? 1u : 0u;
    const uint packed = gt | (eq << 16);
    const uint ex = simd_prefix_exclusive_sum(packed);
    threadgroup uint* p = part + 32u * ((base / TF_TG) & 1u);
    if (lane == 31u) p[simd] = ex + packed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ex, total = 0u;
    for (uint q = 0; q < 32u; ++q) {
      const uint v = p[q];
      before += q < simd ? v : 0u;
      total += v;
    }
    const uint gt_x = gt_run + (before & 0xffffu), eq_x = eq_run + (before >> 16);
    const uint eq_taken = min(eq_x, wanted);
    if (gt != 0u || (eq != 0u && eq_x < wanted)) out[gt_x + eq_taken] = idx;
    gt_run += total & 0xffffu;
    eq_run += total >> 16;
  }
  for (uint i = keep + tid; i < TF_K; i += TF_TG) out[i] = -1;
}

// 0-ULP bit-exact 2-scan topk512: uint4 loads, -inf/0.0/run-length coalesced histogram, 4096-wide compaction.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_topk512_fast(
    constant TfTopk512Args& args [[buffer(0)]],
    device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]],
    device int* selected [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr uint TF_CAND_CAP = 2048u;
  threadgroup atomic_uint bins[TF_BINS];
  threadgroup uint cand_idx[TF_CAND_CAP];
  threadgroup uint cand_key[TF_CAND_CAP];
  threadgroup uint sc[34], part[64];
  const uint n = min(uint(max(visible[row], 0)), args.width);
  device const uint* s = scores + ulong(row) * args.width;
  device int* out = selected + ulong(row) * TF_K;
  if (n <= TF_K) {
    if (tid < TF_K) out[tid] = tid < n ? int(tid) : -1;
    return;
  }
  const uint m = n;
  const bool aligned4 = (ulong(s) & 15ul) == 0ul;
  for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint b3 = 0u, b1024 = 0u;
  auto hist0 = [&](uint raw) {
    const uint bin = tf_topk512_key(raw) >> 21u;
    if (bin == 3u) ++b3;
    else if (bin == 1024u) ++b1024;
    else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
  };
  const uint m4 = aligned4 ? (m & ~3u) : 0u;
  for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
    const uint4 v = *(device const uint4*)(s + i);
    hist0(v.x); hist0(v.y); hist0(v.z); hist0(v.w);
  }
  for (uint i = m4 + tid; i < m; i += TF_TG) hist0(s[i]);
  const uint sb3 = simd_sum(b3), sb1024 = simd_sum(b1024);
  if (lane == 0u && sb3 != 0u) atomic_fetch_add_explicit(bins + 3u, sb3, memory_order_relaxed);
  if (lane == 0u && sb1024 != 0u) atomic_fetch_add_explicit(bins + 1024u, sb1024, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 r0 = tf_topk512_pick(bins, TF_K, sc, tid, lane, simd);
  const uint p0 = r0.x;
  const uint above0 = r0.y;
  const uint bin_cnt0 = atomic_load_explicit(bins + p0, memory_order_relaxed);
  const uint total_cand = above0 + bin_cnt0;

  if (total_cand <= TF_CAND_CAP) {
    uint run = 0u, step = 0u;
    for (uint base = 0u; base < m && run < total_cand; base += TF_TG * 4u, ++step) {
      const uint i0 = base + tid * 4u;
      uint4 raw = uint4(0u);
      if (aligned4 && i0 + 3u < m) {
        raw = *(device const uint4*)(s + i0);
      } else {
        if (i0 < m) raw.x = s[i0];
        if (i0 + 1u < m) raw.y = s[i0 + 1u];
        if (i0 + 2u < m) raw.z = s[i0 + 2u];
        if (i0 + 3u < m) raw.w = s[i0 + 3u];
      }
      const uint k0 = i0 < m ? tf_topk512_key(raw.x) : 0u;
      const uint k1 = (i0 + 1u) < m ? tf_topk512_key(raw.y) : 0u;
      const uint k2 = (i0 + 2u) < m ? tf_topk512_key(raw.z) : 0u;
      const uint k3 = (i0 + 3u) < m ? tf_topk512_key(raw.w) : 0u;
      const uint t0 = (i0 < m && (k0 >> 21u) >= p0) ? 1u : 0u;
      const uint t1 = ((i0 + 1u) < m && (k1 >> 21u) >= p0) ? 1u : 0u;
      const uint t2 = ((i0 + 2u) < m && (k2 >> 21u) >= p0) ? 1u : 0u;
      const uint t3 = ((i0 + 3u) < m && (k3 >> 21u) >= p0) ? 1u : 0u;
      const uint cnt = t0 + t1 + t2 + t3;
      const uint ex = simd_prefix_exclusive_sum(cnt);
      threadgroup uint* p = part + 32u * (step & 1u);
      if (lane == 31u) p[simd] = ex + cnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint before = ex, tot = 0u;
      for (uint q = 0u; q < 32u; ++q) {
        const uint v = p[q];
        before += q < simd ? v : 0u;
        tot += v;
      }
      if (cnt != 0u) {
        uint pos = run + before;
        if (t0) { cand_idx[pos] = i0; cand_key[pos] = k0; ++pos; }
        if (t1) { cand_idx[pos] = i0 + 1u; cand_key[pos] = k1; ++pos; }
        if (t2) { cand_idx[pos] = i0 + 2u; cand_key[pos] = k2; ++pos; }
        if (t3) { cand_idx[pos] = i0 + 3u; cand_key[pos] = k3; }
      }
      run += tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix = p0, k = TF_K - above0, above = above0;
    for (uint pass = 1u; pass < 3u; ++pass) {
      const uint shift = pass == 1u ? 10u : 0u;
      const uint mask = pass == 2u ? 0x3ffu : 0x7ffu;
      const uint up = pass == 1u ? 21u : 10u;
      for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = tid; j < total_cand; j += TF_TG) {
        const uint key = cand_key[j];
        if ((key >> up) == prefix) atomic_fetch_add_explicit(bins + ((key >> shift) & mask), 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint2 r = tf_topk512_pick(bins, k, sc, tid, lane, simd);
      prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
      k -= r.y;
      above += r.y;
    }
    const uint threshold = prefix;
    const uint wanted = TF_K - above;
    uint gt_run = 0u, eq_run = 0u;
    for (uint base = 0u; base < total_cand && gt_run + min(eq_run, wanted) < TF_K; base += TF_TG) {
      const uint j = base + tid;
      const uint key = j < total_cand ? cand_key[j] : 0u;
      const uint gt = (j < total_cand && key > threshold) ? 1u : 0u;
      const uint eq = (j < total_cand && key == threshold) ? 1u : 0u;
      const uint packed = gt | (eq << 16u);
      const uint ex = simd_prefix_exclusive_sum(packed);
      threadgroup uint* p = part + 32u * ((base / TF_TG) & 1u);
      if (lane == 31u) p[simd] = ex + packed;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint before = ex, total = 0u;
      for (uint q = 0u; q < 32u; ++q) {
        const uint v = p[q];
        before += q < simd ? v : 0u;
        total += v;
      }
      const uint gt_x = gt_run + (before & 0xffffu), eq_x = eq_run + (before >> 16u);
      if (gt != 0u || (eq != 0u && eq_x < wanted)) out[gt_x + min(eq_x, wanted)] = int(cand_idx[j]);
      gt_run += total & 0xffffu;
      eq_run += total >> 16u;
    }
    return;
  }

  uint prefix = p0, k = TF_K - above0, above = above0;
  for (uint pass = 1u; pass < 3u; ++pass) {
    const uint shift = pass == 1u ? 10u : 0u;
    const uint mask = pass == 2u ? 0x3ffu : 0x7ffu;
    const uint up = pass == 1u ? 21u : 10u;
    for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto hist_p = [&](uint raw) {
      const uint key = tf_topk512_key(raw);
      if ((key >> up) == prefix) atomic_fetch_add_explicit(bins + ((key >> shift) & mask), 1u, memory_order_relaxed);
    };
    for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
      const uint4 v = *(device const uint4*)(s + i);
      hist_p(v.x); hist_p(v.y); hist_p(v.z); hist_p(v.w);
    }
    for (uint i = m4 + tid; i < m; i += TF_TG) hist_p(s[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 r = tf_topk512_pick(bins, k, sc, tid, lane, simd);
    prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
    k -= r.y;
    above += r.y;
  }
  const uint threshold = prefix;
  const uint wanted = TF_K - above;
  uint gt_run = 0u, eq_run = 0u, step = 0u;
  for (uint base = 0u; base < m && gt_run + min(eq_run, wanted) < TF_K; base += TF_TG * 4u, ++step) {
    const uint i0 = base + tid * 4u;
    uint4 raw = uint4(0u);
    if (aligned4 && i0 + 3u < m) {
      raw = *(device const uint4*)(s + i0);
    } else {
      if (i0 < m) raw.x = s[i0];
      if (i0 + 1u < m) raw.y = s[i0 + 1u];
      if (i0 + 2u < m) raw.z = s[i0 + 2u];
      if (i0 + 3u < m) raw.w = s[i0 + 3u];
    }
    const uint k0 = i0 < m ? tf_topk512_key(raw.x) : 0u;
    const uint k1 = (i0 + 1u) < m ? tf_topk512_key(raw.y) : 0u;
    const uint k2 = (i0 + 2u) < m ? tf_topk512_key(raw.z) : 0u;
    const uint k3 = (i0 + 3u) < m ? tf_topk512_key(raw.w) : 0u;
    const uint g0 = (i0 < m && k0 > threshold) ? 1u : 0u, e0 = (i0 < m && k0 == threshold) ? 1u : 0u;
    const uint g1 = ((i0 + 1u) < m && k1 > threshold) ? 1u : 0u, e1 = ((i0 + 1u) < m && k1 == threshold) ? 1u : 0u;
    const uint g2 = ((i0 + 2u) < m && k2 > threshold) ? 1u : 0u, e2 = ((i0 + 2u) < m && k2 == threshold) ? 1u : 0u;
    const uint g3 = ((i0 + 3u) < m && k3 > threshold) ? 1u : 0u, e3 = ((i0 + 3u) < m && k3 == threshold) ? 1u : 0u;
    const uint packed = (g0 + g1 + g2 + g3) | ((e0 + e1 + e2 + e3) << 16u);
    const uint ex = simd_prefix_exclusive_sum(packed);
    threadgroup uint* p = part + 32u * (step & 1u);
    if (lane == 31u) p[simd] = ex + packed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ex, total = 0u;
    for (uint q = 0u; q < 32u; ++q) {
      const uint v = p[q];
      before += q < simd ? v : 0u;
      total += v;
    }
    if (packed != 0u) {
      uint gx = gt_run + (before & 0xffffu), ex_r = eq_run + (before >> 16u);
      if (g0 || (e0 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(i0);
      gx += g0; ex_r += e0;
      if (g1 || (e1 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(i0 + 1u);
      gx += g1; ex_r += e1;
      if (g2 || (e2 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(i0 + 2u);
      gx += g2; ex_r += e2;
      if (g3 || (e3 && ex_r < wanted)) out[gx + min(ex_r, wanted)] = int(i0 + 3u);
    }
    gt_run += total & 0xffffu;
    eq_run += total >> 16u;
  }
}
