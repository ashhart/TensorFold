//! O(1) simd_match decode fused group + EXL3 compact (256 thr, 4.02 KB TG, 0-ULP for pairs <= 512).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint W7_EXL3_ACTIVE_WORDS = 4u;
constant constexpr uint W7_EXL3_DOWN_ARG = 136u;
constant constexpr uint W7_EXL3_GU2_ARG = 140u;

struct W7GroupCompactArgs {
  uint pairs, cap, experts, gu_tiles, down_tiles, pad;
};

inline uint w7_simd_match7(uint raw, bool valid) {
  const uint vmask = uint(ulong(simd_vote::vote_t(simd_ballot(valid))));
  uint match = valid ? vmask : 0u;
  for (uint b = 0u; b < 7u; ++b) {
    const uint bm = uint(ulong(simd_vote::vote_t(simd_ballot(valid && (((raw >> b) & 1u) != 0u)))));
    match &= ((raw >> b) & 1u) ? bm : ~bm;
  }
  return match;
}

// Single-launch O(1) simd_match group + EXL3 compact (4,112 B TG, 0-ULP bit-identical to group + compact).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exl3_group_compact_w7(
    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    constant W7GroupCompactArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort sg_cnt[16][128];
  threadgroup uint s_sg_cnt[4];
  const uint n_slots = (a.pairs > 256u) ? 16u : 8u;
  threadgroup uint* zptr = reinterpret_cast<threadgroup uint*>(sg_cnt);
  const uint z_words = n_slots * 64u;
  for (uint i = t; i < z_words; i += 256u) zptr[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint below = (1u << lane) - 1u;
  const uint raw0 = (t < a.pairs) ? ids[t] : a.experts;
  const bool v0 = (t < a.pairs) && (raw0 < a.experts);
  const uint m0 = w7_simd_match7(raw0, v0);
  const uint rank0 = popcount(m0 & below);
  if (v0 && (m0 & below) == 0u) sg_cnt[sg][raw0] = ushort(popcount(m0));

  uint raw1 = a.experts;
  uint rank1 = 0u;
  bool v1 = false;
  if (a.pairs > 256u) {
    const uint p1 = t + 256u;
    raw1 = (p1 < a.pairs) ? ids[p1] : a.experts;
    v1 = (p1 < a.pairs) && (raw1 < a.experts);
    const uint m1 = w7_simd_match7(raw1, v1);
    rank1 = popcount(m1 & below);
    if (v1 && (m1 & below) == 0u) sg_cnt[8u + sg][raw1] = ushort(popcount(m1));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint active = 0u;
  uint local_off = 0u;
  if (t < 128u) {
    uint off = 0u;
    if (t < a.experts) {
      for (uint s = 0u; s < n_slots; ++s) {
        const uint c = uint(sg_cnt[s][t]);
        sg_cnt[s][t] = ushort(off);
        off += c;
      }
      const uint clamped = min(off, a.cap);
      counts[t] = clamped;
      active = (clamped != 0u) ? 1u : 0u;
    }
    const uint mask = uint(ulong(simd_vote::vote_t(simd_ballot(active != 0u))));
    local_off = popcount(mask & below);
    if (lane == 0u) s_sg_cnt[sg] = popcount(mask);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < 128u) {
    if (active != 0u) {
      uint sg_base = 0u;
      for (uint s = 0u; s < sg; ++s) sg_base += s_sg_cnt[s];
      meta[W7_EXL3_ACTIVE_WORDS + sg_base + local_off] = t;
    }
    if (t == 0u) {
      const uint nactive = s_sg_cnt[0] + s_sg_cnt[1] + s_sg_cnt[2] + s_sg_cnt[3];
      meta[0] = a.gu_tiles;
      meta[1] = nactive;
      meta[2] = 1u;
      meta[W7_EXL3_DOWN_ARG] = a.down_tiles;
      meta[W7_EXL3_DOWN_ARG + 1u] = nactive;
      meta[W7_EXL3_DOWN_ARG + 2u] = 1u;
      meta[W7_EXL3_GU2_ARG] = a.gu_tiles;
      meta[W7_EXL3_GU2_ARG + 1u] = nactive;
      meta[W7_EXL3_GU2_ARG + 2u] = 2u;
    }
  }
  if (v0) {
    const uint pos0 = uint(sg_cnt[sg][raw0]) + rank0;
    if (pos0 < a.cap) members[size_t(raw0) * a.cap + pos0] = t;
  }
  if (v1) {
    const uint pos1 = uint(sg_cnt[8u + sg][raw1]) + rank1;
    if (pos1 < a.cap) members[size_t(raw1) * a.cap + pos1] = t + 256u;
  }
}
