// TF_DSV41_EXL3_EXACT's two kernels on the walk's own arithmetic; compiled after core/exl3_rows_walk.metal.

// ||w_col * 2^13||_2 of every column, rounded up, from the weights the walk itself decodes; +inf off the mcg grid.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_x3x_colnorm(
    const device uchar* trellis [[buffer(0)]],
    device float* colw [[buffer(1)]],
    constant TfExl3Args& a [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup ulong part[64];
  threadgroup uint off_grid[32];
  const uint blocks = a.k >> 4u, p0 = lane * 8u;
  const device uchar* base_n = trellis + ulong(tg.x) * a.tile_n_stride;
  ulong s0 = 0ul, s1 = 0ul;
  uint bad = 0u;
  for (uint bb = 0u; bb < blocks; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * a.tile_k_stride);
    for (uint j = 0u; j < 8u; ++j) {
      const float f = float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + j), a.codebook)) * 8192.0f;
      const int n = int(f);
      // the proof's A3: a multiple of 2^-13 with |w| <= 3.94921875, so both digits fit and lemma 4 holds
      if (!(float(n) == f) || n < -32352 || n > 32352) bad = 1u;
      const ulong sq = ulong(long(n) * long(n));
      if (j < 4u) s0 += sq; else s1 += sq;
    }
  }
  part[lane] = s0;
  part[32u + lane] = s1;
  off_grid[lane] = bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 16u) {
    const uint b = (lane >> 3u) * 32u + (lane & 7u) * 4u;
    const ulong t = part[b] + part[b + 1u] + part[b + 2u] + part[b + 3u];
    uint any = 0u;
    for (uint i = 0u; i < 32u; ++i) any |= off_grid[i];
    colw[tg.x * 16u + lane] = any ? INFINITY : sqrt(float(t)) * 1.002f;
  }
}

// One listed (row, column) sum a threadgroup by the walk's own adds: thread (slice, q) a chain, thread 0 the fold.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_x3x_redo(
    const device half* x [[buffer(0)]],
    const device uchar* trellis_k [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3Args& a [[buffer(3)]],
    const device uint* list [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float2 red[32];
  const uint W = a.expert_id, ent = list[tg.x], row = ent >> 20u, col = ent & 0xFFFFFu;
  const uint slice = sg * 8u + (lane >> 2u), q = lane & 3u, blocks = a.k >> 4u, H = a.halves, S = H >> 1u;
  const uint p0 = ((col & 7u) << 5u) + (q << 3u) + ((col >> 3u) & 1u) * 4u;
  const uint ring = 128u * H, tw = 4u * H, start = (((p0 + 1u) * H) / 2u + ring - 16u) % ring;
  const uint wi = start >> 5u, bit = start & 31u, wj = (wi + 1u) % tw, wk = (wi + 2u) % tw;
  const bool even = (H & 1u) == 0u;
  const uint b0 = slice < W ? (blocks * slice) / W : 0u, b1 = slice < W ? (blocks * (slice + 1u)) / W : 0u;
  // the K-contiguous copy [N/32][K/16][2][tile]: a column's tiles lie 2 tiles apart, not a whole K row apart
  const ulong tb = 16ul * H;
  const device uchar* base_n = trellis_k + (ulong(col >> 5u) * ulong(blocks) * 2ul + ulong((col >> 4u) & 1u)) * tb;
  const device half* xrow = x + ulong(row) * a.k + 2u * q;
  float hi = 0.0f, lo = 0.0f;
  // tf_exl3_walk_loop's chain of lane 4 * (column & 7) + q, then tf_exl3_walk_store_sg's merges
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * 2ul * tb);
    ushort st[4];
    // an even width's four states of a block: one 64-bit window of the tile's stream (tf_exl3_state's bits)
    if (even) {
      const ulong w01 = (ulong(tf_exl3_word(tile, wi)) << 32u) | ulong(tf_exl3_word(tile, wj));
      const ulong win = bit ? ((w01 << bit) | ulong(tf_exl3_word(tile, wk) >> (32u - bit))) : w01;
      for (uint i = 0u; i < 4u; ++i) st[i] = ushort(win >> (48u - S * i));
    } else {
      for (uint i = 0u; i < 4u; ++i) st[i] = tf_exl3_walk_general_state(tile, H, p0 + i);
    }
    const device half* xr = xrow + (bb << 4u);
    const half2 xa = *(const device half2*)xr;
    const half2 xb = *(const device half2*)(xr + 8u);
    const float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
    tf_exl3_walk_tsum(hi, lo, x0 * float(tf_exl3_value(st[0], a.codebook)));
    tf_exl3_walk_tsum(hi, lo, x1 * float(tf_exl3_value(st[1], a.codebook)));
    tf_exl3_walk_tsum(hi, lo, x2 * float(tf_exl3_value(st[2], a.codebook)));
    tf_exl3_walk_tsum(hi, lo, x3 * float(tf_exl3_value(st[3], a.codebook)));
  }
  tf_exl3_walk_merge(hi, lo, simd_shuffle_xor(hi, ushort(1)), simd_shuffle_xor(lo, ushort(1)));
  tf_exl3_walk_merge(hi, lo, simd_shuffle_xor(hi, ushort(2)), simd_shuffle_xor(lo, ushort(2)));
  if (q == 0u && slice < W) {
    const float n0 = hi + lo, v0 = n0 - hi;
    red[slice] = float2(n0, (hi - (n0 - v0)) + (lo - v0));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float high = 0.0f, low = 0.0f;
    for (uint w = 0u; w < W; ++w) {
      const float2 p = red[w];
      const float next = high + p.x, part = next - high;
      low += (high - (next - part)) + (p.x - part) + p.y;
      high = next;
    }
    sums[ulong(row) * a.n + col] = high + low;
  }
}
