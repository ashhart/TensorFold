// One vectorized input scan builds packed local min-heaps, merged by simdgroup reductions.
#include <metal_stdlib>
using namespace metal;
// Each is also a constant in bf16_topk_gpu.zig, which does not compile when its value differs.
#define TF_TOPK_LANES 256
#define TF_TOPK_MAX_K 16
#define TF_TOPK_SPANS 16
#define TF_TOPK_SGS (TF_TOPK_LANES / 32)
struct Params { uint rows, vocab, k, stride; };
struct Entry { uint token, score_bits; };
struct Row { uint nonfinite, count; Entry entries[TF_TOPK_MAX_K]; };
inline uint tf_bf16_key(ushort raw) {
  const uint bits = (raw & 0x7fffu) == 0 ? 0u : uint(raw);
  return (bits & 0x8000u) != 0 ? (~bits & 0xffffu) : (bits | 0x8000u);
}
inline uint tf_bf16_nonfinite_bit(ushort raw) {
  return (raw & 0x7fu) != 0 ? 1u : (raw & 0x8000u) == 0 ? 2u : 4u;
}
inline bool tf_topk_before_kr(uint kr, uint id, uint other_kr, uint other_id) {
  const uint k = kr >> 16, ok = other_kr >> 16;
  return k > ok || (k == ok && id < other_id);
}
inline void tf_topk_swap_kr(thread uint* kr, thread uint* id, uint a, uint b) {
  const uint v = kr[a], i = id[a]; kr[a] = kr[b]; id[a] = id[b];
  kr[b] = v; id[b] = i;
}
inline void tf_topk_sift_kr(thread uint* kr, thread uint* id, uint count) {
  uint at = 0;
  while (2 * at + 1 < count) {
    uint child = 2 * at + 1;
    if (child + 1 < count && tf_topk_before_kr(kr[child], id[child], kr[child + 1], id[child + 1])) child++;
    if (!tf_topk_before_kr(kr[at], id[at], kr[child], id[child])) break;
    tf_topk_swap_kr(kr, id, at, child); at = child;
  }
}
// Threadgroup-wide OR of nonfinite masks across all simdgroups.
inline uint tf_topk_or_mask(uint mask, uint sglane, uint sg, threadgroup uint* sg_buf) {
  const uint sm = simd_or(mask);
  if (sglane == 0) sg_buf[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint all_m = simd_or(sglane < TF_TOPK_SGS ? sg_buf[sglane] : 0u);
    if (sglane == 0) sg_buf[0] = all_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // sg_buf aliases sg_kr at every caller, so this barrier keeps the read ahead of the tournament's writes.
  const uint all = sg_buf[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return all;
}
// Pick the highest key (lowest token id on tie) across all 256 lanes via simdgroup reductions.
inline void tf_topk_pick_winner(uint kr, uint id, uint sglane, uint sg,
                                threadgroup uint* sg_kr, threadgroup uint* sg_id,
                                threadgroup uint& win_id, threadgroup uint& win_bits) {
  const uint k = kr >> 16;
  const uint best_k = simd_max(k);
  const uint best_i = simd_min(k == best_k ? id : 0xffffffffu);
  const uint best_kr = simd_max(id == best_i ? kr : 0u);
  if (sglane == 0) { sg_kr[sg] = best_kr; sg_id[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const bool act = sglane < TF_TOPK_SGS;
    const uint lkr = act ? sg_kr[sglane] : 0u;
    const uint lid = act ? sg_id[sglane] : 0xffffffffu;
    const uint lk = lkr >> 16;
    const uint gk = simd_max(lk);
    const uint gi = simd_min(lk == gk ? lid : 0xffffffffu);
    const uint gkr = simd_max(lid == gi ? lkr : 0u);
    if (sglane == 0) { win_id = gi; win_bits = (gkr & 0xffffu) << 16; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline void tf_topk_push_key(ushort raw, uint key, uint id, uint k_limit,
                             thread uint* local_kr, thread uint* local_id,
                             thread uint& count, thread uint& min_key, thread uint& min_id) {
  if (count < k_limit) {
    uint at = count++;
    local_kr[at] = (key << 16) | uint(raw);
    local_id[at] = id;
    while (at > 0) {
      const uint parent = (at - 1) >> 1;
      if (!tf_topk_before_kr(local_kr[parent], local_id[parent], local_kr[at], local_id[at])) break;
      tf_topk_swap_kr(local_kr, local_id, at, parent); at = parent;
    }
    min_key = local_kr[0] >> 16;
    min_id = local_id[0];
  } else if (key > min_key || (key == min_key && id < min_id)) {
    local_kr[0] = (key << 16) | uint(raw);
    local_id[0] = id;
    tf_topk_sift_kr(local_kr, local_id, count);
    min_key = local_kr[0] >> 16;
    min_id = local_id[0];
  }
}
inline void tf_topk_consider(ushort raw, uint id, uint k_limit,
                             thread uint* local_kr, thread uint* local_id,
                             thread uint& count, thread uint& min_key, thread uint& min_id,
                             thread uint& mask) {
  if ((raw & 0x7f80u) == 0x7f80u) {
    mask |= tf_bf16_nonfinite_bit(raw);
    return;
  }
  tf_topk_push_key(raw, tf_bf16_key(raw), id, k_limit, local_kr, local_id, count, min_key, min_id);
}
// The scan, local heaps and simdgroup tournament over tokens [begin, end) of one row, into one Row.
inline void tf_topk_span(const device ushort* logits, device Row& out, ulong begin, ulong end, constant Params& p,
                         uint lane, uint sglane, uint sg,
                         threadgroup uint* sg_kr, threadgroup uint* sg_id,
                         threadgroup uint& win_id, threadgroup uint& win_bits) {
  uint local_kr[TF_TOPK_MAX_K], local_id[TF_TOPK_MAX_K];
  for (uint i = 0; i < TF_TOPK_MAX_K; i++) { local_kr[i] = 0; local_id[i] = 0xffffffffu; }
  if (lane == 0) {
    out.nonfinite = 0; out.count = 0;
    for (uint i = 0; i < TF_TOPK_MAX_K; i++) out.entries[i] = { 0xffffffffu, 0u };
  }
  uint mask = 0, count = 0, min_key = 0, min_id = 0xffffffffu;
  // logits may bind at any even byte offset, so vector-load alignment comes from the address itself.
  const ulong addr = ulong(logits + begin);
  const ulong align_rem = ((8u - (addr & 7u)) & 7u) >> 1;
  const ulong vbegin = min(begin + align_rem, end);
  const ulong vend = vbegin + ((end - vbegin) & ~ulong(3));
  if (begin + lane < vbegin) {
    tf_topk_consider(logits[begin + lane], uint(begin + lane), p.k, local_kr, local_id, count, min_key, min_id, mask);
  }
  const device ushort4* vptr = (const device ushort4*)(logits + vbegin);
  const ulong vcount = (vend - vbegin) >> 2;
  for (ulong vi = lane; vi < vcount; vi += TF_TOPK_LANES) {
    const ushort4 v = vptr[vi];
    const uint base_id = uint(vbegin + (vi << 2));
    const bool nf = ((v.x & 0x7f80u) == 0x7f80u) || ((v.y & 0x7f80u) == 0x7f80u) ||
                    ((v.z & 0x7f80u) == 0x7f80u) || ((v.w & 0x7f80u) == 0x7f80u);
    if (!nf && count == p.k) {
      const uint k0 = tf_bf16_key(v.x), k1 = tf_bf16_key(v.y);
      const uint k2 = tf_bf16_key(v.z), k3 = tf_bf16_key(v.w);
      if (max(max(k0, k1), max(k2, k3)) < min_key) continue;
    }
    const ushort vals[4] = { v.x, v.y, v.z, v.w };
    for (uint c = 0; c < 4; c++) {
      tf_topk_consider(vals[c], base_id + c, p.k, local_kr, local_id, count, min_key, min_id, mask);
    }
  }
  if (vend + lane < end) {
    tf_topk_consider(logits[vend + lane], uint(vend + lane), p.k, local_kr, local_id, count, min_key, min_id, mask);
  }
  const uint all_nf = tf_topk_or_mask(mask, sglane, sg, sg_kr);
  if (all_nf != 0) { if (lane == 0) out.nonfinite = all_nf; return; }
  for (uint last = count; last > 1; last--) {
    tf_topk_swap_kr(local_kr, local_id, 0, last - 1);
    tf_topk_sift_kr(local_kr, local_id, last - 1);
  }
  uint cursor = 0;
  for (uint rank = 0; rank < p.k; rank++) {
    const uint cur_kr = cursor < count ? local_kr[cursor] : 0u;
    const uint cur_id = cursor < count ? local_id[cursor] : 0xffffffffu;
    tf_topk_pick_winner(cur_kr, cur_id, sglane, sg, sg_kr, sg_id, win_id, win_bits);
    const uint winner = win_id;
    if (lane == 0) { out.entries[rank] = { winner, win_bits }; out.count = rank + 1; }
    if (cursor < count && cur_id == winner) cursor++;
  }
}

kernel void tf_bf16_topk(const device ushort* logits [[buffer(0)]],
                        device Row* output [[buffer(1)]], constant Params& p [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                        uint sglane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_kr[TF_TOPK_SGS], sg_id[TF_TOPK_SGS], win_id, win_bits;
  tf_topk_span(logits + ulong(row) * p.stride, output[row], 0, p.vocab, p, lane, sglane, sg, sg_kr, sg_id, win_id, win_bits);
}

// A wide row's spans each leave their top k and non-finite mask in part (the span's Row); the merge picks the row's.
kernel void tf_bf16_topk_span(const device ushort* logits [[buffer(0)]],
                             device Row* part [[buffer(1)]], constant Params& p [[buffer(2)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                             uint sglane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_kr[TF_TOPK_SGS], sg_id[TF_TOPK_SGS], win_id, win_bits;
  const ulong width = (ulong(p.vocab) + TF_TOPK_SPANS - 1) / TF_TOPK_SPANS;
  const ulong begin = min(ulong(tg.x) * width, ulong(p.vocab)), end = min(begin + width, ulong(p.vocab));
  tf_topk_span(logits + ulong(tg.y) * p.stride, part[tg.y * TF_TOPK_SPANS + tg.x], begin, end, p, lane, sglane, sg, sg_kr, sg_id, win_id, win_bits);
}

kernel void tf_bf16_topk_merge(const device Row* part [[buffer(0)]],
                              device Row* output [[buffer(1)]], constant Params& p [[buffer(2)]],
                              uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                              uint sglane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_kr[TF_TOPK_SGS], sg_id[TF_TOPK_SGS], win_id, win_bits;
  const device Row* spans = part + row * TF_TOPK_SPANS;
  uint kr = 0, id = 0xffffffffu, mask = 0;
  if (lane < TF_TOPK_SPANS) mask = spans[lane].nonfinite;
  const uint span = lane / TF_TOPK_MAX_K, at = lane % TF_TOPK_MAX_K;
  if (span < TF_TOPK_SPANS && at < p.k && spans[span].entries[at].token != 0xffffffffu) {
    const ushort raw = ushort(spans[span].entries[at].score_bits >> 16);
    kr = (tf_bf16_key(raw) << 16) | uint(raw);
    id = spans[span].entries[at].token;
  }
  if (lane == 0) {
    output[row].nonfinite = 0; output[row].count = 0;
    for (uint i = 0; i < TF_TOPK_MAX_K; i++) output[row].entries[i] = { 0xffffffffu, 0u };
  }
  const uint all_nf = tf_topk_or_mask(mask, sglane, sg, sg_kr);
  if (all_nf != 0) { if (lane == 0) output[row].nonfinite = all_nf; return; }
  for (uint rank = 0; rank < p.k; rank++) {
    tf_topk_pick_winner(kr, id, sglane, sg, sg_kr, sg_id, win_id, win_bits);
    const uint winner = win_id;
    if (lane == 0) { output[row].entries[rank] = { winner, win_bits }; output[row].count = rank + 1; }
    if (id == winner) { kr = 0; id = 0xffffffffu; }
  }
}

kernel void tf_bf16_topk_max(const device ushort* logits [[buffer(0)]],
                         device Row* output [[buffer(1)]],
                         constant Params& p [[buffer(2)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint sglane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_kr[TF_TOPK_SGS], sg_id[TF_TOPK_SGS], win_id, win_bits;
  threadgroup uint previous_key, previous_id;
  if (lane == 0) {
    output[row].nonfinite = 0;
    output[row].count = 0;
    for (uint i = 0; i < TF_TOPK_MAX_K; i++) output[row].entries[i] = { 0xffffffffu, 0u };
  }
  const device ushort* row_ptr = logits + ulong(row) * p.stride;
  // The row start may be ushort-aligned only, so vector-load alignment comes from the address itself.
  const ulong addr = ulong(row_ptr);
  const ulong align_rem = ((8u - (addr & 7u)) & 7u) >> 1;
  const ulong vbegin = min(align_rem, ulong(p.vocab));
  const ulong vend = vbegin + ((ulong(p.vocab) - vbegin) & ~ulong(3));
  const device ushort4* vptr = (const device ushort4*)(row_ptr + vbegin);
  const ulong vcount = (vend - vbegin) >> 2;
  for (uint rank = 0; rank < p.k; rank++) {
    uint best_kr = 0, best_id = 0xffffffffu, mask = 0;
    const uint prev_k = rank > 0 ? previous_key : 0u;
    const uint prev_i = rank > 0 ? previous_id : 0xffffffffu;
    if (lane < vbegin) {
      const ushort raw = row_ptr[lane];
      if ((raw & 0x7f80u) == 0x7f80u) {
        mask |= tf_bf16_nonfinite_bit(raw);
      } else {
        const uint key = tf_bf16_key(raw);
        if (rank == 0 || !(key > prev_k || (key == prev_k && lane <= prev_i))) {
          if (key > (best_kr >> 16) || (key == (best_kr >> 16) && lane < best_id)) {
            best_kr = (key << 16) | uint(raw); best_id = lane;
          }
        }
      }
    }
    for (ulong vi = lane; vi < vcount; vi += TF_TOPK_LANES) {
      const ushort4 v = vptr[vi];
      const uint base_id = uint(vbegin + (vi << 2));
      const ushort vals[4] = { v.x, v.y, v.z, v.w };
      for (uint c = 0; c < 4; c++) {
        const ushort raw = vals[c];
        if ((raw & 0x7f80u) == 0x7f80u) {
          mask |= tf_bf16_nonfinite_bit(raw);
          continue;
        }
        const uint key = tf_bf16_key(raw);
        const uint id = base_id + c;
        if (rank > 0 && (key > prev_k || (key == prev_k && id <= prev_i))) continue;
        if (key > (best_kr >> 16) || (key == (best_kr >> 16) && id < best_id)) {
          best_kr = (key << 16) | uint(raw); best_id = id;
        }
      }
    }
    if (vend + lane < p.vocab) {
      const ushort raw = row_ptr[vend + lane];
      if ((raw & 0x7f80u) == 0x7f80u) {
        mask |= tf_bf16_nonfinite_bit(raw);
      } else {
        const uint key = tf_bf16_key(raw);
        const uint id = uint(vend + lane);
        if (rank == 0 || !(key > prev_k || (key == prev_k && id <= prev_i))) {
          if (key > (best_kr >> 16) || (key == (best_kr >> 16) && id < best_id)) {
            best_kr = (key << 16) | uint(raw); best_id = id;
          }
        }
      }
    }
    const uint all_nf = tf_topk_or_mask(mask, sglane, sg, sg_kr);
    if (all_nf != 0) { if (lane == 0) output[row].nonfinite = all_nf; return; }
    tf_topk_pick_winner(best_kr, best_id, sglane, sg, sg_kr, sg_id, win_id, win_bits);
    if (lane == 0) {
      output[row].entries[rank] = { win_id, win_bits };
      output[row].count = rank + 1;
      // An empty winner carries no bits; keying them would give 0x8000, so previous_key stays at the empty sentinel 0.
      previous_key = win_id == 0xffffffffu ? 0u : tf_bf16_key(ushort(win_bits >> 16));
      previous_id = win_id;
    }
    if (rank + 1 < p.k) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
