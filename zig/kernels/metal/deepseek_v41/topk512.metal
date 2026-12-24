// DeepSeek-V4.1 indexer top-512: zero-barrier 2-pass vectorized radix + bitonic sort, exact ties and NaN handling.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0 // planted faults: 1 NaN highest, 2 ties higher index, 3 last score dropped, 4 input write
#endif
#define TF_TG 1024u
#define TF_K 512u
#define TF_BINS 2048u
#define TF_BINS4K 4096u
#define TF_COMPACT_CAP 3072u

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

// The bin holding the k-th largest key across 2048 bins (scanned from top) and keys strictly above it.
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

// The bin holding the k-th largest key across 4096 bins (12-bit pass 0) and keys strictly above it.
inline uint2 tf_topk512_pick4k(threadgroup atomic_uint* bins, uint k, threadgroup uint* sc, uint tid, uint lane, uint simd) {
  const uint base = TF_BINS4K - 1u - 4u * tid;
  const uint b0 = atomic_load_explicit(bins + base, memory_order_relaxed);
  const uint b1 = atomic_load_explicit(bins + (base - 1u), memory_order_relaxed);
  const uint b2 = atomic_load_explicit(bins + (base - 2u), memory_order_relaxed);
  const uint b3 = atomic_load_explicit(bins + (base - 3u), memory_order_relaxed);
  const uint local = (b0 + b1) + (b2 + b3);
  const uint ex = simd_prefix_exclusive_sum(local);
  if (lane == 31u) sc[simd] = ex + local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = ex;
  for (uint s = 0; s < simd; ++s) before += sc[s];
  if (before < k && before + local >= k) {
    if (before + b0 >= k) {
      sc[32] = base;
      sc[33] = before;
    } else if (before + b0 + b1 >= k) {
      sc[32] = base - 1u;
      sc[33] = before + b0;
    } else if (before + b0 + b1 + b2 >= k) {
      sc[32] = base - 2u;
      sc[33] = before + b0 + b1;
    } else {
      sc[32] = base - 3u;
      sc[33] = before + b0 + b1 + b2;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 r = uint2(sc[32], sc[33]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// The bin holding the k-th largest key across 1024 bins (10-bit passes 1 and 2) and keys strictly above it.
inline uint2 tf_topk512_pick1k(threadgroup atomic_uint* bins, uint k, threadgroup uint* sc, uint tid, uint lane, uint simd) {
  const uint a = atomic_load_explicit(bins + (1023u - tid), memory_order_relaxed);
  const uint ex = simd_prefix_exclusive_sum(a);
  if (lane == 31u) sc[simd] = ex + a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = ex;
  for (uint s = 0; s < simd; ++s) before += sc[s];
  if (before < k && before + a >= k) {
    sc[32] = 1023u - tid;
    sc[33] = before;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 r = uint2(sc[32], sc[33]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// Parallel 512-element ascending bitonic sort in threadgroup memory (256 active threads, 9 stages).
inline void tf_topk512_bitonic512(threadgroup uint* arr, uint tid) {
  for (uint k = 2u; k <= TF_K; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      if (tid < 256u) {
        const uint lo = tid & (j - 1u);
        const uint i = ((tid - lo) << 1u) | lo;
        const uint ixj = i | j;
        const bool asc = ((i & k) == 0u);
        const uint a = arr[i], b = arr[ixj];
        if ((a > b) == asc) {
          arr[i] = b;
          arr[ixj] = a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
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
  threadgroup atomic_uint bins[TF_BINS4K];
  threadgroup uint sc[34], part[64], cidx[TF_COMPACT_CAP], win[TF_K];
  threadgroup atomic_uint cand_n;
  const uint n = min(uint(max(visible[row], 0)), args.width);
  device const uint* s = scores + ulong(row) * args.width;
  device int* out = selected + ulong(row) * TF_K;
  const uint keep = min(n, TF_K);
  const uint m = (TF_CTL == 3 && n > 0u) ? n - 1u : n;
#if TF_CTL == 4
  if (tid == 0u && n > 0u) ((device uint*)s)[0] ^= 1u;
#endif
  if (n <= TF_K) {
    if (tid < m) out[tid] = int(tid);
    if (tid >= keep && tid < TF_K) out[tid] = -1;
    return;
  }
  const uint m4 = m & ~3u;
  for (uint i = tid; i < TF_BINS4K; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
  if (tid == 0u) atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint b7 = 0u;
  for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
    const packed_uint4 raw = *(const device packed_uint4*)(s + i);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint bin = tf_topk512_key(raw[j]) >> 20u;
      if (bin == 7u) ++b7;
      else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
    }
  }
  if (m4 + tid < m) {
    const uint bin = tf_topk512_key(s[m4 + tid]) >> 20u;
    if (bin == 7u) ++b7;
    else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
  }
  const uint sb7 = simd_sum(b7);
  if (lane == 0u && sb7 != 0u) atomic_fetch_add_explicit(bins + 7u, sb7, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint2 r0 = tf_topk512_pick4k(bins, TF_K, sc, tid, lane, simd);
  const uint p0 = r0.x;
  uint above = r0.y;
  uint k = TF_K - above;
  const uint in_bin0 = atomic_load_explicit(bins + p0, memory_order_relaxed);
  const bool compact = (above + in_bin0 <= TF_COMPACT_CAP) && (TF_CTL != 2);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Zero-barrier Scan 2: build pass-1 histogram for bin p0 and atomically compact >= p0 candidates into TGSM.
  atomic_store_explicit(bins + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
    const packed_uint4 raw = *(const device packed_uint4*)(s + i);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint key = tf_topk512_key(raw[j]);
      const uint top = key >> 20u;
      if (top >= p0) {
        if (top == p0) atomic_fetch_add_explicit(bins + ((key >> 10u) & 0x3ffu), 1u, memory_order_relaxed);
        if (compact) cidx[atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed)] = i + j;
      }
    }
  }
  if (m4 + tid < m) {
    const uint key = tf_topk512_key(s[m4 + tid]);
    const uint top = key >> 20u;
    if (top >= p0) {
      if (top == p0) atomic_fetch_add_explicit(bins + ((key >> 10u) & 0x3ffu), 1u, memory_order_relaxed);
      if (compact) cidx[atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed)] = m4 + tid;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint run = atomic_load_explicit(&cand_n, memory_order_relaxed);

  const uint2 r1 = tf_topk512_pick1k(bins, k, sc, tid, lane, simd);
  const uint prefix1 = (p0 << 10u) | r1.x;
  k -= r1.y;
  above += r1.y;
  atomic_store_explicit(bins + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (compact) {
    for (uint j = tid; j < run; j += TF_TG) {
      const uint key = tf_topk512_key(s[cidx[j]]);
      if ((key >> 10u) == prefix1) atomic_fetch_add_explicit(bins + (key & 0x3ffu), 1u, memory_order_relaxed);
    }
  } else {
    for (uint i = tid * 4u; i < m4; i += TF_TG * 4u) {
      const packed_uint4 raw = *(const device packed_uint4*)(s + i);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint key = tf_topk512_key(raw[j]);
        if ((key >> 10u) == prefix1) atomic_fetch_add_explicit(bins + (key & 0x3ffu), 1u, memory_order_relaxed);
      }
    }
    if (m4 + tid < m) {
      const uint key = tf_topk512_key(s[m4 + tid]);
      if ((key >> 10u) == prefix1) atomic_fetch_add_explicit(bins + (key & 0x3ffu), 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint2 r2 = tf_topk512_pick1k(bins, k, sc, tid, lane, simd);
  const uint threshold = (prefix1 << 10u) | r2.x;
  above += r2.y;
  const uint ties = atomic_load_explicit(bins + r2.x, memory_order_relaxed);
  const uint wanted = keep - above;

  // Fast path: compacted with no tie-break cut (ties == wanted): bitonic-sort the 512 winners in TGSM.
  if (compact && ties == wanted && TF_CTL != 2) {
    if (tid == 0u) atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < run; j += TF_TG) {
      const uint idx = cidx[j];
      if (tf_topk512_key(s[idx]) >= threshold) win[atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed)] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_topk512_bitonic512(win, tid);
    if (tid < TF_K) out[tid] = int(win[tid]);
    return;
  }

  const uint skip = TF_CTL == 2 ? ties - wanted : 0u;
  uint gt_run = 0u, eq_run = 0u;
  for (uint base = 0u; base < m && gt_run + min(eq_run, wanted) < keep; base += TF_TG) {
    const uint i = base + tid;
    const uint key = i < m ? tf_topk512_key(s[i]) : 0u;
    const uint gt = (i < m && key > threshold) ? 1u : 0u;
    const uint eq = (i < m && key == threshold) ? 1u : 0u;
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
    const uint eq_taken = TF_CTL == 2 ? (eq_x > skip ? eq_x - skip : 0u) : min(eq_x, wanted);
    if (gt != 0u || (eq != 0u && (TF_CTL == 2 ? eq_x >= skip : eq_x < wanted))) out[gt_x + eq_taken] = int(i);
    gt_run += total & 0xffffu;
    eq_run += total >> 16u;
  }
  for (uint i = keep + tid; i < TF_K; i += TF_TG) out[i] = -1;
}

// Stage 1: a row contiguous key slice [lo, hi) selects its local top-512 and writes ascending global indices.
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
  uint prefix = 0u, k = TF_K, above = 0u;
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
  const uint threshold = prefix;
  const uint wanted = TF_K - above;
  uint gt_run = 0u, eq_run = 0u;
  for (uint base = 0; base < m && gt_run + min(eq_run, wanted) < TF_K; base += TF_TG) {
    const uint i = base + tid;
    const uint key = i < m ? tf_topk512_key(s[i]) : 0u;
    const uint gt = (i < m && key > threshold) ? 1u : 0u;
    const uint eq = (i < m && key == threshold) ? 1u : 0u;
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
    if (gt != 0u || (eq != 0u && eq_x < wanted)) out[gt_x + eq_taken] = int(lo + i);
    gt_run += total & 0xffffu;
    eq_run += total >> 16;
  }
}

// Stage 2: the row candidate slots (ascending global indices) select the final top-512.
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
