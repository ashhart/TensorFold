// Opt-in Thor (sm_110a) zero-MATCH.ANY single-kernel Top-512 radix selector with ascending lowest-ID tie-break.
#include <stdint.h>

namespace tf_thor_select {

constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr uint32_t POS_ZERO_ORDER = 0x80000000u;

// Total-order IEEE FP32 bit bijection preserving +0.0f > -0.0f and strict monotonicity over finite and infinite values.
__device__ __forceinline__ uint32_t score_order_key(float val) {
  const uint32_t bits = __float_as_uint(val);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ unsigned warp_incl_scan(unsigned val, int lane) {
  unsigned acc = val;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const unsigned peer = __shfl_up_sync(FULL_MASK, acc, d);
    if (lane >= d) acc += peer;
  }
  return acc;
}

__device__ __forceinline__ unsigned warp_reduce_u32(unsigned val) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) val += __shfl_xor_sync(FULL_MASK, val, d);
  return val;
}

// Block-wide exclusive prefix sum across `WARPS` warps (WARPS <= 32) using warp shuffles and one shared summary array.
template <int WARPS>
__device__ __forceinline__ unsigned cta_excl_scan(unsigned val, int lane, int wid, unsigned* wsum) {
  const unsigned inc = warp_incl_scan(val, lane);
  if (lane == 31) wsum[wid] = inc;
  __syncthreads();
  if (wid == 0) {
    const unsigned w = warp_incl_scan((lane < WARPS) ? wsum[lane] : 0u, lane);
    if (lane < WARPS) wsum[lane] = w;
  }
  __syncthreads();
  const unsigned prefix = (wid > 0) ? wsum[wid - 1] : 0u;
  __syncthreads();
  return prefix + (inc - val);
}

// Finalize a row's selected indices, partial tail, key count, and sparse marker.
template <int THREADS>
__device__ __forceinline__ void finish_row(const int32_t* __restrict__ staged, bool stage_smem, int* __restrict__ dst,
                                           int* __restrict__ nkr, int* __restrict__ spr, int row_idx, int end_pos,
                                           int complete, int top, int ratio, bool compact, int tid) {
  if (stage_smem) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u;
    if (compact) {
      if (aligned16 && ((top & 3) == 0)) {
        for (int i = tid; i < (top >> 2); i += THREADS) {
          *reinterpret_cast<int4*>(dst + 4 * i) = *reinterpret_cast<const int4*>(staged + 4 * i);
        }
      } else {
        for (int i = tid; i < top; i += THREADS) dst[i] = staged[i];
      }
    } else if (ratio == 4 && aligned16) {
      for (int p = tid; p < top; p += THREADS) {
        const int base = staged[p] * 4;
        *reinterpret_cast<int4*>(dst + 4 * p) = make_int4(base, base + 1, base + 2, base + 3);
      }
    } else {
      for (int p = tid; p < top; p += THREADS) {
        const int blk = staged[p];
        for (int k = 0; k < ratio; ++k) dst[p * ratio + k] = blk * ratio + k;
      }
    }
  }
  const int tail = end_pos - ratio * complete;
  if (compact) {
    if (tail > 0 && tid == 0) dst[top] = complete;
  } else if (tid < tail) {
    dst[top * ratio + tid] = ratio * complete + tid;
  }
  if (tid == 0) {
    nkr[row_idx] = top * ratio + tail;
    spr[row_idx] = 1;
  }
}

__device__ __forceinline__ void emit_mask_bits(unsigned bits, int base_blk, unsigned pos, int top, int ratio,
                                               bool compact, bool stage_smem, int32_t* s_staged, int* dst) {
  while (bits) {
    const int blk = base_blk + (__ffs(static_cast<int>(bits)) - 1);
    if (static_cast<int>(pos) < top) {
      if (stage_smem) {
        s_staged[pos] = blk;
      } else if (compact) {
        dst[pos] = blk;
      } else {
        for (int k = 0; k < ratio; ++k) dst[static_cast<int>(pos) * ratio + k] = blk * ratio + k;
      }
    }
    ++pos;
    bits &= (bits - 1u);
  }
}

// In-place 512-element ascending bitonic sort in shared memory using 512 active threads.
__device__ __forceinline__ void bitonic_sort_512(int32_t* buf, int tid) {
  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      if (tid < 512) {
        const int partner = tid ^ stride;
        if (partner > tid) {
          const bool asc = ((tid & size) == 0);
          const int32_t a = buf[tid], b = buf[partner];
          if ((a > b) == asc) { buf[tid] = b; buf[partner] = a; }
        }
      }
    }
  }
  __syncthreads();
}

// 256-thread register-cached 8-bit radix selector with overflow tail streaming for dynamic graph replay.
template <int KPT>
__device__ __forceinline__ void select_reg_cached(const float* __restrict__ scores, int end_pos, int* __restrict__ ids,
                                                  int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                                                  int top, int ratio) {
  constexpr int THREADS = 256, WARPS = 8, TILE = THREADS * KPT, MASK_WORDS = WARPS * KPT;
  static_assert(MASK_WORDS <= THREADS, "register-cached tile masks must fit one thread per word");

  const int row_idx = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, wid = tid >> 5;
  const int complete = (ratio > 0 && end_pos > 0) ? (end_pos / ratio) : 0;
  if (top <= 0 || ratio <= 0 || complete <= top) {
    if (tid == 0) { nkr[row_idx] = end_pos > 0 ? end_pos : 0; spr[row_idx] = 0; }
    return;
  }
  if (nb <= 0 || complete > nb) {
    if (tid == 0) { nkr[row_idx] = -complete; spr[row_idx] = -1; }
    return;
  }

  __shared__ unsigned s_hist[256], s_gt[256], s_eq[256], s_warp[WARPS];
  __shared__ __align__(16) int32_t s_staged[512];
  __shared__ unsigned s_pref, s_need, s_cnt, s_zero_total, s_cut, s_written, s_ties_seen;

  const float* const row = scores + static_cast<long long>(row_idx) * nb;
  uint32_t cached[KPT];
#pragma unroll
  for (int j = 0; j < KPT; ++j) {
    const int idx = j * THREADS + tid;
    cached[j] = (idx < complete) ? score_order_key(__ldg(row + idx)) : 0u;
  }
  if (tid == 0) { s_pref = 0u; s_need = static_cast<unsigned>(top); s_cnt = 0u; s_zero_total = 0u; }
  __syncthreads();

  uint32_t cutoff = 0u;
  int tie_quota = top;
  bool resolved = false;
#pragma unroll 1
  for (int pass = 0; pass < 4 && !resolved; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t pref = s_pref, mask = (pass == 0) ? 0u : (0xffffffffu << (32 - 8 * pass));
    const unsigned cur_need = s_need;
    s_hist[tid] = 0u;
    __syncthreads();

    unsigned z_count = 0u;
    auto tally = [&](uint32_t key) {
      if (pass == 0 || (key & mask) == pref) {
        if (key == POS_ZERO_ORDER) ++z_count;
        else atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
      }
    };
#pragma unroll
    for (int j = 0; j < KPT; ++j) if (j * THREADS + tid < complete) tally(cached[j]);
    if (complete > TILE) {
      for (int idx = TILE + tid; idx < complete; idx += THREADS) tally(score_order_key(__ldg(row + idx)));
    }
    if (__any_sync(FULL_MASK, z_count != 0u)) {
      z_count = warp_reduce_u32(z_count);
      if (lane == 0) {
        atomicAdd(&s_hist[(POS_ZERO_ORDER >> shift) & 0xffu], z_count);
        if (pass == 0) atomicAdd(&s_zero_total, z_count);
      }
    }
    __syncthreads();

    const unsigned bin_cnt = s_hist[255 - tid];
    const unsigned prior = cta_excl_scan<WARPS>(bin_cnt, lane, wid, s_warp);
    if (prior < cur_need && prior + bin_cnt >= cur_need) {
      s_pref = pref | (static_cast<uint32_t>(255 - tid) << shift);
      s_need = cur_need - prior;
      s_cnt = bin_cnt;
    }
    __syncthreads();

    const uint32_t next_pref = s_pref, next_mask = (pass == 3) ? 0xffffffffu : (0xffffffffu << shift);
    const unsigned next_need = s_need, next_cnt = s_cnt;
    if (pass == 0 && ((next_pref >> 24) == 0x80u) && (next_cnt == s_zero_total)) {
      cutoff = POS_ZERO_ORDER; tie_quota = static_cast<int>(next_need); resolved = true;
    } else if (pass < 3 && next_cnt == 1u) {
      if (tid == 0) s_cut = 0u;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < KPT; ++j) {
        if (j * THREADS + tid < complete && (cached[j] & next_mask) == next_pref) s_cut = cached[j];
      }
      if (complete > TILE) {
        for (int idx = TILE + tid; idx < complete; idx += THREADS) {
          const uint32_t key = score_order_key(__ldg(row + idx));
          if ((key & next_mask) == next_pref) s_cut = key;
        }
      }
      __syncthreads();
      cutoff = s_cut; tie_quota = 1; resolved = true;
    } else if (pass < 3 && next_cnt == next_need) {
      if (tid == 0) s_cut = 0xffffffffu;
      __syncthreads();
      uint32_t local_min = 0xffffffffu;
      bool found = false;
#pragma unroll
      for (int j = 0; j < KPT; ++j) {
        if (j * THREADS + tid < complete && (cached[j] & next_mask) == next_pref) {
          if (!found || cached[j] < local_min) local_min = cached[j];
          found = true;
        }
      }
      if (complete > TILE) {
        for (int idx = TILE + tid; idx < complete; idx += THREADS) {
          const uint32_t key = score_order_key(__ldg(row + idx));
          if ((key & next_mask) == next_pref) {
            if (!found || key < local_min) local_min = key;
            found = true;
          }
        }
      }
      if (__any_sync(FULL_MASK, found)) {
        const uint32_t wmin = __reduce_min_sync(FULL_MASK, found ? local_min : 0xffffffffu);
        if (lane == 0) atomicMin(&s_cut, wmin);
      }
      __syncthreads();
      cutoff = s_cut; tie_quota = static_cast<int>(next_cnt); resolved = true;
    } else if (pass == 3) {
      cutoff = next_pref; tie_quota = static_cast<int>(next_need); resolved = true;
    }
  }

  const bool compact = idw < 0, stage_smem = (top <= 512);
  int* const dst = ids + static_cast<long long>(row_idx) * (compact ? -idw : idw);
  unsigned ties_seen = 0u, written = 0u;
  for (int start = 0; start < complete && static_cast<int>(written) < top; start += TILE) {
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
      const int idx = start + j * THREADS + tid;
      const bool valid = idx < complete;
      const uint32_t key = (start == 0) ? cached[j] : (valid ? score_order_key(__ldg(row + idx)) : 0u);
      const unsigned gt_m = __ballot_sync(FULL_MASK, valid && key > cutoff);
      const unsigned eq_m = __ballot_sync(FULL_MASK, valid && key == cutoff);
      if (lane == 0) { s_gt[j * WARPS + wid] = gt_m; s_eq[j * WARPS + wid] = eq_m; }
    }
    __syncthreads();
    unsigned eq_word = (tid < MASK_WORDS) ? s_eq[tid] : 0u;
    const unsigned eq_pop = static_cast<unsigned>(__popc(eq_word));
    const unsigned ties_before = ties_seen + cta_excl_scan<WARPS>(eq_pop, lane, wid, s_warp);
    unsigned take_word = (tid < MASK_WORDS) ? s_gt[tid] : 0u;
    const int rem_ties = tie_quota - static_cast<int>(ties_before);
    const int take_eq = (rem_ties > 0) ? min(static_cast<int>(eq_pop), rem_ties) : 0;
    for (int q = 0; q < take_eq; ++q) { take_word |= (eq_word & (~eq_word + 1u)); eq_word &= (eq_word - 1u); }
    const unsigned pick_pop = static_cast<unsigned>(__popc(take_word));
    const unsigned pos0 = written + cta_excl_scan<WARPS>(pick_pop, lane, wid, s_warp);
    if (tid == THREADS - 1) { s_ties_seen = ties_before + eq_pop; s_written = pos0 + pick_pop; }
    emit_mask_bits(take_word, start + tid * 32, pos0, top, ratio, compact, stage_smem, s_staged, dst);
    __syncthreads();
    ties_seen = s_ties_seen; written = s_written;
  }
  finish_row<THREADS>(s_staged, stage_smem, dst, nkr, spr, row_idx, end_pos, complete, top, ratio, compact, tid);
}

// 1024-thread streaming 11-bit top-pass radix selector with SMEM boundary refinement for 32K..1M contexts.
__device__ __forceinline__ void select_streaming_row(const float* __restrict__ scores, int end_pos,
                                                     int* __restrict__ ids, int* __restrict__ nkr,
                                                     int* __restrict__ spr, int nb, int idw, int top, int ratio) {
  constexpr int THREADS = 1024, WARPS = 32;
  const int row_idx = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, wid = tid >> 5;
  const int complete = (ratio > 0 && end_pos > 0) ? (end_pos / ratio) : 0;
  if (top <= 0 || ratio <= 0 || complete <= top) {
    if (tid == 0) { nkr[row_idx] = end_pos > 0 ? end_pos : 0; spr[row_idx] = 0; }
    return;
  }
  if (nb <= 0 || complete > nb) {
    if (tid == 0) { nkr[row_idx] = -complete; spr[row_idx] = -1; }
    return;
  }

  __shared__ unsigned s_hist[2048], s_warp[WARPS];
  __shared__ __align__(16) int32_t s_picked[512];
  __shared__ uint64_t s_boundary[2048];
  __shared__ unsigned s_top_bin, s_rem_need, s_bin_cnt, s_zero_total, s_picked_cnt, s_bound_cnt;
  __shared__ unsigned s_pref, s_need, s_wpos, s_written, s_ties_seen;

  const float* const row = scores + static_cast<long long>(row_idx) * nb;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
  const int n4 = aligned16 ? (complete >> 2) : 0;
  s_hist[tid] = 0u;
  s_hist[tid + 1024] = 0u;
  if (tid == 0) { s_zero_total = 0u; s_picked_cnt = 0u; s_bound_cnt = 0u; s_written = 0u; s_ties_seen = 0u; }
  __syncthreads();

  unsigned z_count = 0u;
  auto tally11 = [&](uint32_t key) {
    if (key == POS_ZERO_ORDER) ++z_count;
    else atomicAdd(&s_hist[key >> 21], 1u);
  };
  const float4* const row4 = reinterpret_cast<const float4*>(row);
  for (int i4 = tid; i4 < n4; i4 += THREADS) {
    const float4 v = __ldg(row4 + i4);
    tally11(score_order_key(v.x)); tally11(score_order_key(v.y));
    tally11(score_order_key(v.z)); tally11(score_order_key(v.w));
  }
  for (int idx = n4 * 4 + tid; idx < complete; idx += THREADS) tally11(score_order_key(__ldg(row + idx)));
  if (__any_sync(FULL_MASK, z_count != 0u)) {
    z_count = warp_reduce_u32(z_count);
    if (lane == 0) { atomicAdd(&s_hist[POS_ZERO_ORDER >> 21], z_count); atomicAdd(&s_zero_total, z_count); }
  }
  __syncthreads();

  const int hi_bin = 2047 - 2 * tid, lo_bin = 2046 - 2 * tid;
  const unsigned c_hi = s_hist[hi_bin], c_lo = s_hist[lo_bin], pair_cnt = c_hi + c_lo;
  const unsigned prior = cta_excl_scan<WARPS>(pair_cnt, lane, wid, s_warp);
  const unsigned utop = static_cast<unsigned>(top);
  if (prior < utop && prior + pair_cnt >= utop) {
    if (prior + c_hi >= utop) { s_top_bin = static_cast<unsigned>(hi_bin); s_rem_need = utop - prior; s_bin_cnt = c_hi; }
    else { s_top_bin = static_cast<unsigned>(lo_bin); s_rem_need = utop - (prior + c_hi); s_bin_cnt = c_lo; }
  }
  __syncthreads();

  const uint32_t top_bin = s_top_bin;
  const unsigned rem_need = s_rem_need, bin_cnt = s_bin_cnt;
  const bool compact = idw < 0, stage_smem = (top <= 512);
  int* const dst = ids + static_cast<long long>(row_idx) * (compact ? -idw : idw);
  const bool pure_zero_cut = (top_bin == (POS_ZERO_ORDER >> 21)) && (bin_cnt == s_zero_total);

  if (!pure_zero_cut && stage_smem && bin_cnt <= 2048u) {
    const bool take_all = (bin_cnt == rem_need);
    auto collect = [&](int idx, uint32_t key, bool valid) {
      const uint32_t hi = key >> 21;
      const bool is_gt = valid && (hi > top_bin || (take_all && hi == top_bin));
      const bool is_eq = valid && (!take_all && hi == top_bin);
      const unsigned gt_m = __ballot_sync(FULL_MASK, is_gt);
      if (gt_m) {
        unsigned base = lane == 0 ? atomicAdd(&s_picked_cnt, static_cast<unsigned>(__popc(gt_m))) : 0u;
        base = __shfl_sync(FULL_MASK, base, 0);
        if (is_gt) {
          const unsigned pos = base + static_cast<unsigned>(__popc(gt_m & ((1u << lane) - 1u)));
          if (pos < 512u) s_picked[pos] = idx;
        }
      }
      const unsigned eq_m = __ballot_sync(FULL_MASK, is_eq);
      if (eq_m) {
        unsigned base = lane == 0 ? atomicAdd(&s_bound_cnt, static_cast<unsigned>(__popc(eq_m))) : 0u;
        base = __shfl_sync(FULL_MASK, base, 0);
        if (is_eq) {
          const unsigned pos = base + static_cast<unsigned>(__popc(eq_m & ((1u << lane) - 1u)));
          if (pos < 2048u) s_boundary[pos] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
        }
      }
    };
    for (int step = 0; step < (n4 + THREADS - 1) / THREADS; ++step) {
      const int i4 = step * THREADS + tid;
      const bool ok4 = i4 < n4;
      const float4 v = ok4 ? __ldg(row4 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
      collect(i4 * 4 + 0, score_order_key(v.x), ok4); collect(i4 * 4 + 1, score_order_key(v.y), ok4);
      collect(i4 * 4 + 2, score_order_key(v.z), ok4); collect(i4 * 4 + 3, score_order_key(v.w), ok4);
    }
    const int tail0 = n4 * 4;
    for (int step = 0; step < (complete - tail0 + THREADS - 1) / THREADS; ++step) {
      const int idx = tail0 + step * THREADS + tid;
      const bool ok = idx < complete;
      collect(idx, ok ? score_order_key(__ldg(row + idx)) : 0u, ok);
    }
    __syncthreads();

    if (!take_all) {
      const unsigned eq_cnt = min(2048u, s_bound_cnt);
      if (tid == 0) { s_pref = top_bin << 21; s_need = rem_need; s_wpos = s_picked_cnt; }
      __syncthreads();
#pragma unroll 1
      for (int p = 0; p < 3; ++p) {
        const int shift = 14 - 7 * p;
        const uint32_t mask = 0xffffffffu << (shift + 7), pref = s_pref;
        const unsigned cneed = s_need;
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();
        for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
          const uint32_t key = static_cast<uint32_t>(s_boundary[i] >> 32);
          if ((key & mask) == pref) atomicAdd(&s_hist[(key >> shift) & 0x7fu], 1u);
        }
        __syncthreads();
        const unsigned cnt = (tid < 128) ? s_hist[127 - tid] : 0u;
        const unsigned pr = cta_excl_scan<WARPS>(cnt, lane, wid, s_warp);
        if (tid < 128 && pr < cneed && pr + cnt >= cneed) {
          s_pref = pref | (static_cast<uint32_t>(127 - tid) << shift);
          s_need = cneed - pr;
        }
        __syncthreads();
      }
      const uint32_t key_cut = s_pref;
      for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
        const uint64_t kv = s_boundary[i];
        if (static_cast<uint32_t>(kv >> 32) > key_cut) {
          const unsigned wp = atomicAdd(&s_wpos, 1u);
          if (wp < 512u) s_picked[wp] = static_cast<int32_t>(kv & 0xffffffffu);
        }
      }
      __syncthreads();

      const unsigned eq_need = (s_wpos < utop) ? (utop - s_wpos) : 0u;
      if (eq_need > 0u) {
        if (tid == 0) { s_pref = 0u; s_need = eq_need; }
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          const int shift = 24 - 8 * p;
          const uint32_t mask = (p == 0) ? 0u : (0xffffffffu << (shift + 8)), pref = s_pref;
          const unsigned cneed = s_need;
          if (tid < 256) s_hist[tid] = 0u;
          __syncthreads();
          for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
            const uint64_t kv = s_boundary[i];
            if (static_cast<uint32_t>(kv >> 32) == key_cut) {
              const uint32_t idx_u = static_cast<uint32_t>(kv & 0xffffffffu);
              if ((idx_u & mask) == pref) atomicAdd(&s_hist[(idx_u >> shift) & 0xffu], 1u);
            }
          }
          __syncthreads();
          const unsigned cnt = (tid < 256) ? s_hist[tid] : 0u;
          const unsigned pr = cta_excl_scan<WARPS>(cnt, lane, wid, s_warp);
          if (tid < 256 && pr < cneed && pr + cnt >= cneed) {
            s_pref = pref | (static_cast<uint32_t>(tid) << shift);
            s_need = cneed - pr;
          }
          __syncthreads();
        }
        const uint32_t idx_cut = s_pref;
        for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
          const uint64_t kv = s_boundary[i];
          if (static_cast<uint32_t>(kv >> 32) == key_cut) {
            const uint32_t idx_u = static_cast<uint32_t>(kv & 0xffffffffu);
            if (idx_u <= idx_cut) {
              const unsigned wp = atomicAdd(&s_wpos, 1u);
              if (wp < 512u) s_picked[wp] = static_cast<int32_t>(idx_u);
            }
          }
        }
        __syncthreads();
      }
    }

    if (tid >= top && tid < 512) s_picked[tid] = 0x7fffffff;
    bitonic_sort_512(s_picked, tid);
    finish_row<THREADS>(s_picked, true, dst, nkr, spr, row_idx, end_pos, complete, top, ratio, compact, tid);
    return;
  }

  uint32_t cutoff = POS_ZERO_ORDER;
  int tie_quota = static_cast<int>(rem_need);
  if (!pure_zero_cut) {
    if (tid == 0) { s_pref = top_bin << 21; s_need = rem_need; }
    __syncthreads();
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
      const int shift = 14 - 7 * p;
      const uint32_t mask = 0xffffffffu << (shift + 7), pref = s_pref;
      const unsigned cneed = s_need;
      if (tid < 128) s_hist[tid] = 0u;
      __syncthreads();
      auto tally7 = [&](uint32_t key) {
        if ((key & mask) == pref) atomicAdd(&s_hist[(key >> shift) & 0x7fu], 1u);
      };
      for (int i4 = tid; i4 < n4; i4 += THREADS) {
        const float4 v = __ldg(row4 + i4);
        tally7(score_order_key(v.x)); tally7(score_order_key(v.y));
        tally7(score_order_key(v.z)); tally7(score_order_key(v.w));
      }
      for (int idx = n4 * 4 + tid; idx < complete; idx += THREADS) tally7(score_order_key(__ldg(row + idx)));
      __syncthreads();
      const unsigned cnt = (tid < 128) ? s_hist[127 - tid] : 0u;
      const unsigned pr = cta_excl_scan<WARPS>(cnt, lane, wid, s_warp);
      if (tid < 128 && pr < cneed && pr + cnt >= cneed) {
        s_pref = pref | (static_cast<uint32_t>(127 - tid) << shift);
        s_need = cneed - pr;
      }
      __syncthreads();
    }
    cutoff = s_pref; tie_quota = static_cast<int>(s_need);
  }

  unsigned ties_seen = 0u, written = 0u;
  for (int start = 0; start < complete && static_cast<int>(written) < top; start += THREADS) {
    const int idx = start + tid;
    const bool valid = idx < complete;
    const uint32_t key = valid ? score_order_key(__ldg(row + idx)) : 0u;
    const unsigned gt_m = __ballot_sync(FULL_MASK, valid && key > cutoff);
    const unsigned eq_m = __ballot_sync(FULL_MASK, valid && key == cutoff);
    if (lane == 0) { s_hist[wid] = gt_m; s_hist[32 + wid] = eq_m; }
    __syncthreads();
    if (wid == 0) {
      unsigned eq_word = s_hist[32 + lane];
      const unsigned eq_pop = static_cast<unsigned>(__popc(eq_word));
      const unsigned ties_before = ties_seen + (warp_incl_scan(eq_pop, lane) - eq_pop);
      unsigned take_word = s_hist[lane];
      const int rem_ties = tie_quota - static_cast<int>(ties_before);
      const int take_eq = (rem_ties > 0) ? min(static_cast<int>(eq_pop), rem_ties) : 0;
      for (int q = 0; q < take_eq; ++q) { take_word |= (eq_word & (~eq_word + 1u)); eq_word &= (eq_word - 1u); }
      const unsigned pick_pop = static_cast<unsigned>(__popc(take_word));
      const unsigned pos0 = written + (warp_incl_scan(pick_pop, lane) - pick_pop);
      if (lane == 31) { s_ties_seen = ties_before + eq_pop; s_written = pos0 + pick_pop; }
      emit_mask_bits(take_word, start + lane * 32, pos0, top, ratio, compact, stage_smem, s_picked, dst);
    }
    __syncthreads();
    ties_seen = s_ties_seen; written = s_written;
  }
  finish_row<THREADS>(s_picked, stage_smem, dst, nkr, spr, row_idx, end_pos, complete, top, ratio, compact, tid);
}

}  // namespace tf_thor_select

// Register-cached 256-thread selector tiers (4K, 16K, 32K context) and 1024-thread streaming tier (up to 1M context).
#define TF_THOR_QSA_SELECT_TIER(K, MIN_CTAS)                                                                           \
  extern "C" __global__ void __launch_bounds__(256, MIN_CTAS)                                                          \
      tf_thor_qsa_select_k##K(const float* __restrict__ scores, const int* __restrict__ pos0_ptr,                      \
                              int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,    \
                              int top, int ratio) {                                                                    \
    const int end_pos = __ldg(pos0_ptr) + static_cast<int>(blockIdx.x) + 1;                                            \
    tf_thor_select::select_reg_cached<K>(scores, end_pos, ids, nkr, spr, nb, idw, top, ratio);                         \
  }

TF_THOR_QSA_SELECT_TIER(4, 6)
TF_THOR_QSA_SELECT_TIER(16, 4)
TF_THOR_QSA_SELECT_TIER(32, 2)

extern "C" __global__ void __launch_bounds__(1024, 1)
    tf_thor_qsa_select_stream(const float* __restrict__ scores, const int* __restrict__ pos0_ptr,
                              int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                              int top, int ratio) {
  const int end_pos = __ldg(pos0_ptr) + static_cast<int>(blockIdx.x) + 1;
  tf_thor_select::select_streaming_row(scores, end_pos, ids, nkr, spr, nb, idw, top, ratio);
}
