//! 32-TG parallel expert grouping + natural ascending-expert prefill compact (<= 4.6 KB TG, 0-ULP).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint EXL3_LS_GROUPS = 32u;
constant constexpr uint EXL3_LS_MAX_E = 128u;
constant constexpr uint EXL3_LS_GU_ARG = 0u;
constant constexpr uint EXL3_LS_DOWN_ARG = 4u;
constant constexpr uint EXL3_LS_WORK_WORDS = 8u;
constant constexpr uint EXL3_LS_MAX_WORK = 504u;

struct Exl3LoadSortArgs {
  uint pairs, experts, cap, gu_tiles, down_tiles, pad;
};

inline uint ls_simd_match(uint value, bool valid) {
  uint match = uint(simd_vote::vote_t(simd_ballot(valid)));
  for (uint bit = 0u; bit < 7u; ++bit) {
    const bool one = valid && (((value >> bit) & 1u) != 0u);
    const uint ones = uint(simd_vote::vote_t(simd_ballot(one)));
    match &= one ? ones : ~ones;
  }
  return match;
}

inline uint ls_prefix128(uint v, uint sg, uint lane, threadgroup uint* sg_tot, thread uint& total_out) {
  const uint ex = simd_prefix_exclusive_sum(v);
  const uint ssum = simd_sum(v);
  if (lane == 0u) sg_tot[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = 0u;
  for (uint s = 0u; s < sg; ++s) base += sg_tot[s];
  total_out = sg_tot[0] + sg_tot[1] + sg_tot[2] + sg_tot[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return base + ex;
}

// Pass 1: 32 TGs x 256 threads histogram route_ids into tg_counts[32][128] (4 KB TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_group_hist_multi(
    device const int* ids [[buffer(0)]], device uint* tg_counts [[buffer(1)]],
    constant Exl3LoadSortArgs& a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_cnt[8u * EXL3_LS_MAX_E];
  const uint E = min(a.experts, EXL3_LS_MAX_E);
  for (uint i = t; i < 8u * E; i += 256u) sg_cnt[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint g_span = (a.pairs + EXL3_LS_GROUPS - 1u) / EXL3_LS_GROUPS;
  const uint g_lo = min(tg * g_span, a.pairs);
  const uint g_hi = min(g_lo + g_span, a.pairs);
  const uint g_n = g_hi - g_lo;
  const uint s_span = (g_n + 7u) / 8u;
  const uint lo = g_lo + min(sg * s_span, g_n);
  const uint hi = min(lo + s_span, g_hi);
  const uint below = (1u << lane) - 1u;
  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ls_simd_match(raw, valid);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] += popcount(match);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < E) {
    uint sum = 0u;
    for (uint s = 0u; s < 8u; ++s) sum += sg_cnt[s * E + t];
    tg_counts[tg * EXL3_LS_MAX_E + t] = sum;
  }
}

// Pass 3: 32 TGs x 256 threads scatter members in exact ascending pair order (4.6 KB TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_group_scatter_multi(
    device const int* ids [[buffer(0)]], device const uint* tg_offsets [[buffer(1)]],
    device uint* members [[buffer(2)]], constant Exl3LoadSortArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_cnt[8u * EXL3_LS_MAX_E];
  threadgroup uint tg_base[EXL3_LS_MAX_E];
  const uint E = min(a.experts, EXL3_LS_MAX_E);
  for (uint i = t; i < 8u * E; i += 256u) sg_cnt[i] = 0u;
  if (t < E) tg_base[t] = tg_offsets[tg * EXL3_LS_MAX_E + t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint g_span = (a.pairs + EXL3_LS_GROUPS - 1u) / EXL3_LS_GROUPS;
  const uint g_lo = min(tg * g_span, a.pairs);
  const uint g_hi = min(g_lo + g_span, a.pairs);
  const uint g_n = g_hi - g_lo;
  const uint s_span = (g_n + 7u) / 8u;
  const uint lo = g_lo + min(sg * s_span, g_n);
  const uint hi = min(lo + s_span, g_hi);
  const uint below = (1u << lane) - 1u;
  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ls_simd_match(raw, valid);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] += popcount(match);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < E) {
    uint offset = tg_base[t];
    for (uint s = 0u; s < 8u; ++s) {
      const uint c = sg_cnt[s * E + t];
      sg_cnt[s * E + t] = offset;
      offset += c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ls_simd_match(raw, valid);
    const uint rank = popcount(match & below);
    const uint dst_base = valid ? sg_cnt[sg * E + raw] : 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] = dst_base + popcount(match);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      const uint pos = dst_base + rank;
      if (pos < a.cap) members[ulong(raw) * a.cap + pos] = i;
    }
  }
}

// Pass 2: 32-TG prefix + counts + natural ascending-expert compact (16 B TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_group_prefix_compact_par(
    device uint* tg_counts [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* meta [[buffer(2)]], constant Exl3LoadSortArgs& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_tot[4];
  const uint E = min(a.experts, EXL3_LS_MAX_E);
  const uint shift = (a.pad == 9u) ? 9u : ((a.pad == 8u) ? 8u : 7u);
  const uint mask = (1u << shift) - 1u;
  uint cnt = 0u;
  if (t < E) {
    uint off = 0u;
    for (uint g = 0u; g < EXL3_LS_GROUPS; ++g) {
      const uint c = tg_counts[g * EXL3_LS_MAX_E + t];
      tg_counts[g * EXL3_LS_MAX_E + t] = off;
      off += c;
    }
    cnt = min(off, a.cap);
    counts[t] = cnt;
  }
  const uint tiles = (cnt + mask) >> shift;
  uint total = 0u;
  const uint base = ls_prefix128(tiles, sg, lane, sg_tot, total);
  if (t == 0u) {
    meta[EXL3_LS_GU_ARG] = a.gu_tiles;
    meta[EXL3_LS_GU_ARG + 1u] = total;
    meta[EXL3_LS_GU_ARG + 2u] = 1u;
    meta[EXL3_LS_DOWN_ARG] = a.down_tiles;
    meta[EXL3_LS_DOWN_ARG + 1u] = total;
    meta[EXL3_LS_DOWN_ARG + 2u] = 1u;
  }
  if (t >= E) return;
  for (uint ti = 0u; ti < tiles; ++ti) {
    const uint pos = base + ti;
    if (pos < EXL3_LS_MAX_WORK) meta[EXL3_LS_WORK_WORDS + pos] = t | (ti << 8);
  }
}
