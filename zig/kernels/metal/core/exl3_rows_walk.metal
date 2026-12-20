// 2 to 16 pre-rotated unrouted rows through the split-K walk; compiled after exl3_row_walk.metal.

// RP rows' compensated pairs of one lane: columns c and c + 8 of tf_exl3_walk_loop's hi0/lo0 and hi1/lo1.
template <uint RP>
struct TfRowsWalkAcc {
  float hi0[RP], lo0[RP], hi1[RP], lo1[RP];
};

// One K block's eight decoded weights into RP rows: each row's adds are tf_exl3_walk_loop's, in its order.
template <uint RP>
inline void tf_exl3_rows_walk_block(const device half* x, ulong xs, uint r0, uint rows, uint at,
                                    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
                                    thread TfRowsWalkAcc<RP>& s) {
  for (uint i = 0u; i < RP; ++i) {
    // a row past the launch's last repeats it; the kernel never stores that copy
    const device half* xr = x + ulong(min(r0 + i, rows - 1u)) * xs + at;
    const half2 xa = *(const device half2*)xr;
    const half2 xb = *(const device half2*)(xr + 8u);
    const float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
    tf_exl3_walk_tsum(s.hi0[i], s.lo0[i], x0 * w0);
    tf_exl3_walk_tsum(s.hi1[i], s.lo1[i], x0 * w4);
    tf_exl3_walk_tsum(s.hi0[i], s.lo0[i], x1 * w1);
    tf_exl3_walk_tsum(s.hi1[i], s.lo1[i], x1 * w5);
    tf_exl3_walk_tsum(s.hi0[i], s.lo0[i], x2 * w2);
    tf_exl3_walk_tsum(s.hi1[i], s.lo1[i], x2 * w6);
    tf_exl3_walk_tsum(s.hi0[i], s.lo0[i], x3 * w3);
    tf_exl3_walk_tsum(s.hi1[i], s.lo1[i], x3 * w7);
  }
}

// tf_exl3_walk_loop's slice walk and decode, each block's weights made once for the lane's RP rows.
template <uint RP, uint H, bool Mul1, bool Aligned4>
inline void tf_exl3_rows_walk_loop(const device half* x, ulong xs, uint r0, uint rows, const device uchar* base_n,
                                   ulong ks, uint codebook, uint b0, uint b1, TfRowWalk walk, uint lane,
                                   thread TfRowsWalkAcc<RP>& s) {
  constexpr uint S = H >> 1u;
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_exl3_walk_load<Two, Aligned4>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  for (uint bb = b0; bb < b1; ++bb) {
    const uint w0 = p0, w1 = p1, w2 = p2;
    if (bb + 1u < b1) tf_exl3_walk_load<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
    const uint c0 = (H == 8u) ? ((w0 << 20u) | (w1 >> 12u)) : ((w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask));
    const uint c1 = (H == 8u) ? (w1 << 20u) : (Two ? (w1 << walk.bit) : ((w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask)));
    tf_exl3_rows_walk_block<RP>(x, xs, r0, rows, (bb << 4u) + xoff,
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 0>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 1>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 2>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 3>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 4>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 5>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 6>(c0, c1), codebook),
                                tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 7>(c0, c1), codebook), s);
  }
}

// tf_exl3_walk_step's slice bounds and its choice of codebook and word loads.
template <uint RP, uint H>
inline void tf_exl3_rows_walk_step(const device half* x, const device uchar* trellis, constant TfExl3Args& a,
                                   uint nb, uint r0, uint lane, uint sg, uint W, thread TfRowsWalkAcc<RP>& s) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && ((a.tile_n_stride & 3u) == 0u);
  const TfRowWalk walk = tf_exl3_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  const ulong ks = a.tile_k_stride;
  if (a.codebook == 2u) {
    if (aligned4) tf_exl3_rows_walk_loop<RP, H, true, true>(x, a.k, r0, a.rows, base_n, ks, 2u, b0, b1, walk, lane, s);
    else tf_exl3_rows_walk_loop<RP, H, true, false>(x, a.k, r0, a.rows, base_n, ks, 2u, b0, b1, walk, lane, s);
  } else {
    if (aligned4) tf_exl3_rows_walk_loop<RP, H, false, true>(x, a.k, r0, a.rows, base_n, ks, a.codebook, b0, b1, walk, lane, s);
    else tf_exl3_rows_walk_loop<RP, H, false, false>(x, a.k, r0, a.rows, base_n, ks, a.codebook, b0, b1, walk, lane, s);
  }
}

// One stream position's weight as tf_exl3_walk_general makes it.
inline float tf_exl3_rows_walk_weight(const device ushort* tile, uint halves, uint codebook, uint p) {
  const ushort state = tf_exl3_walk_general_state(tile, halves, p);
  return codebook == 2u ? float(tf_exl3_walk_mul1(state)) : float(tf_exl3_value(state, codebook));
}

// tf_exl3_walk_general's slice walk for the remaining widths, each block's weights made once for RP rows.
template <uint RP>
inline void tf_exl3_rows_walk_general(const device half* x, const device uchar* trellis, constant TfExl3Args& a,
                                      uint nb, uint r0, uint lane, uint sg, uint W, thread TfRowsWalkAcc<RP>& s) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const uint xoff = 2u * (lane & 3u), p0 = lane * 8u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * a.tile_k_stride);
    tf_exl3_rows_walk_block<RP>(x, a.k, r0, a.rows, (bb << 4u) + xoff,
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 0u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 1u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 2u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 3u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 4u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 5u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 6u),
                                tf_exl3_rows_walk_weight(tile, a.halves, a.codebook, p0 + 7u), s);
  }
}

// Rows tg.y * RP on, one threadgroup a 16-column tile: per row tf_exl3_matmul_row_walk's partials store and merge.
template <uint RP>
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3_matmul_rows_walk(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3Args& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint W = a.expert_id;
  threadgroup float2 red_buf[32 * 16u];
  const uint nb = tg.x * 16u, r0 = tg.y * RP;
  TfRowsWalkAcc<RP> s;
  for (uint i = 0u; i < RP; ++i) s.hi0[i] = s.lo0[i] = s.hi1[i] = s.lo1[i] = 0.0f;
  if (a.halves == 10u) tf_exl3_rows_walk_step<RP, 10>(x, trellis, a, nb, r0, lane, sg, W, s);
  else if (a.halves == 8u) tf_exl3_rows_walk_step<RP, 8>(x, trellis, a, nb, r0, lane, sg, W, s);
  else if (a.halves == 12u) tf_exl3_rows_walk_step<RP, 12>(x, trellis, a, nb, r0, lane, sg, W, s);
  else if (a.halves == 6u) tf_exl3_rows_walk_step<RP, 6>(x, trellis, a, nb, r0, lane, sg, W, s);
  else if (a.halves == 4u) tf_exl3_rows_walk_step<RP, 4>(x, trellis, a, nb, r0, lane, sg, W, s);
  else tf_exl3_rows_walk_general<RP>(x, trellis, a, nb, r0, lane, sg, W, s);
  for (uint i = 0u; i < RP; ++i) {
    // the rows take the one row's partials tile in turn
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_exl3_walk_store_sg(s.hi0[i], s.lo0[i], s.hi1[i], s.lo1[i], lane, sg, red_buf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 + i < a.rows) tf_exl3_walk_reduce(red_buf, sums + ulong(r0 + i) * a.n, nb, lane, sg, W);
  }
}

#define TF_EXL3_ROWS_WALK(RP)                                                                                    \
  template [[host_name("tf_exl3_matmul_rows_walk" #RP)]] [[kernel]] decltype(tf_exl3_matmul_rows_walk<RP>)       \
      tf_exl3_matmul_rows_walk<RP>;
TF_EXL3_ROWS_WALK(2)
TF_EXL3_ROWS_WALK(4)
TF_EXL3_ROWS_WALK(8)
