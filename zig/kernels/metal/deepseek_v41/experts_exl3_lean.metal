// DeepSeek V4.1 routed EXL3 slots, register-lean (opt-in): tf_x3_slots' chains, each map made when used, 2 rows a pass.

// tf_x3_maps' entry for tile row `r` of column `col`: the same word, bit offset and next word, without a held table.
inline uint tf_x3_map(uint col, uint r, uint halves) {
  const uint ring = 128 * halves;
  const uint p = 8 * (4 * (col % 8) + (r % 8) / 2) + 4 * (col / 8) + 2 * (r / 8) + (r % 2);
  const uint end = ((p + 1) * halves - ((halves & 1u) ? ((p + 1) & 1u) : 0u)) / 2;
  const uint start = (end + ring - 16) % ring;
  const uint wi = start / 32, next = wi + 1 == 4 * halves ? 0 : wi + 1;
  return wi | ((start % 32) << 6) | (next << 11);
}

// tf_x3_pass with no maps[NW][16] live across the K loop: every output keeps tf_x3_pass's exact TwoSum chain.
template <uint NW, uint RP>
inline void tf_x3_lean_pass(const device half* xr, device float* sums, constant TfX3Args& a,
                            const device uchar* const thread (&column)[NW], const thread ulong (&ks)[NW],
                            const thread uint (&book)[NW], const thread uint (&halves)[NW],
                            const thread uint (&rows)[RP], uint col, uint nb) {
  float high[NW][RP], low[NW][RP];
  for (uint v = 0; v < NW; ++v)
    for (uint r = 0; r < RP; ++r) high[v][r] = 0.0f, low[v][r] = 0.0f;
  for (uint kb = 0; kb < a.k; kb += 16) {
    float xs[NW][RP];
    const device ushort* tile[NW];
    for (uint v = 0; v < NW; ++v) {
      tile[v] = reinterpret_cast<const device ushort*>(column[v] + ulong(kb / 16) * ks[v]);
      for (uint r = 0; r < RP; ++r) xs[v][r] = float(xr[(ulong(v) * a.pairs + rows[r]) * a.k + kb + col]);
    }
    for (uint t = 0; t < 16; ++t)
      for (uint v = 0; v < NW; ++v) {
        const uint map = tf_x3_map(col, t, halves[v]);
        const float w = float(tf_exl3_value(tf_exl3_mapped_state(tile[v], map), book[v]));
        for (uint r = 0; r < RP; ++r) {
          const float product = simd_shuffle(xs[v][r], ushort(t)) * w;
          const float next = high[v][r] + product;
          const float part = next - high[v][r];
          low[v][r] += (high[v][r] - (next - part)) + (product - part);
          high[v][r] = next;
        }
      }
  }
  for (uint v = 0; v < NW; ++v)
    for (uint r = 0; r < RP; ++r) sums[(ulong(v) * a.pairs + rows[r]) * a.n + nb + col] = high[v][r] + low[v][r];
}

// tf_x3_slots' launch, buffers and grid, its pairs taken 2 then 1 at a time instead of 4, 2, 1.
template <uint NW>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_x3_lean_slots(
    const device half* xr [[buffer(0)]], const device TfExl3Expert* t0 [[buffer(1)]],
    const device TfExl3Expert* t1 [[buffer(2)]], const device uint* slots [[buffer(3)]],
    const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]], device float* sums [[buffer(6)]],
    constant TfX3Args& a [[buffer(7)]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  if (e >= a.experts) return;
  const uint col = lane % 16, nb = tg.x * 32 + (lane & 16u);
  const device uchar* column[NW];
  ulong ks[NW];
  uint book[NW], halves[NW];
  for (uint v = 0; v < NW; ++v) {
    const device TfExl3Expert& d = v == 0 ? t0[e] : t1[e];
    column[v] = d.trellis + ulong(nb / 16) * d.tile_n_stride;
    ks[v] = d.tile_k_stride;
    book[v] = d.codebook;
    halves[v] = d.halves;
  }
  for (uint r0 = 0; r0 < count;) {
    if (count - r0 >= 2) {
      const uint rows[2] = {pairs[first + r0], pairs[first + r0 + 1]};
      tf_x3_lean_pass<NW, 2>(xr, sums, a, column, ks, book, halves, rows, col, nb);
      r0 += 2;
    } else {
      const uint rows[1] = {pairs[first + r0]};
      tf_x3_lean_pass<NW, 1>(xr, sums, a, column, ks, book, halves, rows, col, nb);
      r0 += 1;
    }
  }
}

template [[host_name("tf_dsv41_x3_up_lean")]] [[kernel]] decltype(tf_x3_lean_slots<2>) tf_x3_lean_slots<2>;
template [[host_name("tf_dsv41_x3_down_lean")]] [[kernel]] decltype(tf_x3_lean_slots<1>) tf_x3_lean_slots<1>;
