// A reply window's picks as 16-row tiles for core/exl3_tensorops_moe.metal's kernels: a prompt's tiles, so its bits.
#include <metal_stdlib>
using namespace metal;

struct Hy4TileExpert {
  const device uchar *trellis;
  const device ushort *su;
  const device ushort *sv;
  const device half *bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
struct Hy4Tile { uint expert, first, rows, rotated; };
struct Hy4TilePlan { uint slots, experts, inner_blocks, width_blocks; };

// A thread a slot. Lists go gate, up, down, each its 2.5, 3 and 4-bit experts; `order` holds the slots by expert.
[[kernel, max_total_threads_per_threadgroup(384)]] void tf_hy4_expert_tiles(
    const device uint *picks [[buffer(0)]],
    const device Hy4TileExpert *gate_up [[buffer(1)]],
    const device Hy4TileExpert *down [[buffer(2)]],
    device uint *order [[buffer(3)]],
    device Hy4Tile *tiles [[buffer(4)]],
    device uint *launches [[buffer(5)]],
    constant Hy4TilePlan &a [[buffer(6)]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint ids[384];
  threadgroup uint leads[10][12];
  const uint n = min(a.slots, 384u);
  const uint id = t < n && picks[t] < a.experts ? picks[t] : 0xffffffffu;
  ids[t] = id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint below = 0u, before = 0u, same = 0u;
  for (uint j = 0u; j < n; ++j) {
    below += uint(ids[j] < id);
    before += uint(ids[j] == id && j < t);
    same += uint(ids[j] == id);
  }
  const bool real = id != 0xffffffffu;
  if (real) order[below + before] = t;
  const bool leads_tile = real && (before & 15u) == 0u;
  // nine lists, then every tile: a tile's place among them all is where its rotated rows go
  uint mine[10], at[10], total[10];
  for (uint side = 0u; side < 3u; ++side) {
    const uint halves = !leads_tile ? 0u : side == 2u ? down[id].halves : gate_up[side * a.experts + id].halves;
    mine[3u * side] = uint(halves == 5u);
    mine[3u * side + 1u] = uint(halves == 6u);
    mine[3u * side + 2u] = uint(halves == 8u);
  }
  mine[9] = uint(leads_tile);
  for (uint l = 0u; l < 10u; ++l) {
    const uint sum = simd_sum(mine[l]);
    at[l] = simd_prefix_exclusive_sum(mine[l]);
    if (lane == 0u) leads[l][sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint l = 0u; l < 10u; ++l) {
    total[l] = 0u;
    for (uint j = 0u; j < 12u; ++j) {
      if (j < sg) at[l] += leads[l][j];
      total[l] += leads[l][j];
    }
  }
  for (uint l = 0u; l < 9u; ++l) {
    if (mine[l] != 0u) {
      const Hy4Tile tile = {id, below + before, min(16u, same - before), at[9] + (l / 3u == 1u ? 384u : 0u)};
      tiles[l * 384u + at[l]] = tile;
    }
    if (t == l) {
      const uint in = l < 6u ? a.width_blocks : a.inner_blocks, out = l < 6u ? a.inner_blocks : a.width_blocks;
      const uint both[6] = {in, total[l] * 4u, 1u, out, total[l], 1u};
      for (uint j = 0u; j < 6u; ++j) launches[l * 6u + j] = both[j];
    }
  }
}
