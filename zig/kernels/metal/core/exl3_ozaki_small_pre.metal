// Pre-encoded multi-row exact int64 small-row kernels (M=1..8 1x weight read, h8/h10/h12, K<=16384).

// Register-only rotate_in + 30-bit int32 encode for one row (K <= 16384: 16384 * 2^30 * 452608 < INT64_MAX).
inline void tf_oz_rot_enc_row(const device ushort* x, const device ushort* su, device int* xq,
                              device int* ex_out, device atomic_uint* fix_buf, TfOzSmallArgs a,
                              threadgroup float* rf, threadgroup uint* bad_sg,
                              uint tid, uint sg, uint lane, uint row) {
  const uint h_blocks = a.k >> 7u;
  const uint niters = (h_blocks + 15u) >> 4u;
  half hreg[8][4];
  float local = 0.0f;
  const device ushort* xr_in = x + ulong(row) * a.x_stride;
  for (uint it = 0u; it < niters; ++it) {
    const uint hb = sg + it * 16u;
    if (hb < h_blocks) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint kk = (hb << 7u) + lane + 32u * j;
        v[j] = as_type<float>(uint(xr_in[kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
      }
      tf_ozaki_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const half h = half(v[j] * kTfOzRotate);
        hreg[it][j] = h;
        const float av = fabs(float(h));
        local = (av != av || av > local) ? av : local;
      }
    }
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  if (simd_any(lane_bad)) local = NAN;
  if (lane == 0u) rf[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  bool nf = false;
  for (uint w = 0u; w < 16u; ++w) {
    const float rv = rf[w];
    if (!isfinite(rv)) nf = true;
    else if (rv > amax) amax = rv;
  }
  if (nf) {
    if (tid == 0u) {
      ex_out[row] = kTfOzNoEx;
      atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
      atomic_store_explicit(&fix_buf[1u + row], a.epoch, memory_order_relaxed);
    }
    return;
  }
  const int exr = tf_ozaki_ceil_log2_pos(amax);
  const float sv = exp2(float(30 - exr));
  device int* xq_row = xq + ulong(row) * a.k;
  bool lane_lossy = false;
  for (uint it = 0u; it < niters; ++it) {
    const uint hb = sg + it * 16u;
    if (hb < h_blocks) {
      for (uint j = 0u; j < 4u; ++j) {
        const float sc = float(hreg[it][j]) * sv;
        const bool lc_wide = trunc(sc) != sc;
        lane_lossy = lane_lossy || lc_wide;
        xq_row[(hb << 7u) + lane + 32u * j] = int(round(sc));
      }
    }
  }
  const uint any_l = simd_any(lane_lossy) ? 1u : 0u;
  if (lane == 0u) bad_sg[sg] = any_l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rb = 0u;
  for (uint w = 0u; w < 16u; ++w) rb |= bad_sg[w];
  if (tid == 0u) {
    if (rb != 0u) {
      ex_out[row] = kTfOzNoEx;
      atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
      atomic_store_explicit(&fix_buf[1u + row], a.epoch, memory_order_relaxed);
    } else {
      ex_out[row] = exr;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_ozaki_small_rot_enc(
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],
    device int* xq [[buffer(2)]], device int* ex_out [[buffer(3)]],
    device atomic_uint* fix_buf [[buffer(4)]], constant TfOzSmallArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.rows) return;
  threadgroup float rf[16];
  threadgroup uint bad_sg[16];
  tf_oz_rot_enc_row(x, su, xq, ex_out, fix_buf, a, rf, bad_sg, tid, sg, lane, tg.y);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_ozaki_small_batch_rot_enc(
    constant TfOzSmallBatchItem* items [[buffer(0)]], device atomic_uint* fix_buf [[buffer(1)]],
    constant TfOzSmallBatchArgs& b [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.z >= b.count || tg.y >= b.rows) return;
  const TfOzSmallBatchItem it = items[tg.z];
  threadgroup float rf[16];
  threadgroup uint bad_sg[16];
  const TfOzSmallArgs a = tf_oz_sb_args(it, b);
  device atomic_uint* fb = fix_buf + ulong(tg.z) * kTfOzSmallSlotU32;
  tf_oz_rot_enc_row(it.x, it.su, it.xq, it.ex, fb, a, rf, bad_sg, tid, sg, lane, tg.y);
}

#define TF_OZP_UNROLL _Pragma("clang loop unroll(full)")

template <uint H, bool Aligned4>
inline void tf_oz_pre16_r1_loop(const device int* xbase, const device uchar* ptr, ulong ks,
                                uint b0, uint b1, TfOzWalk walk, thread long2& s) {
  constexpr uint S = H >> 1u;
  for (uint bb = b0; bb < b1; ++bb) {
    uint p0, p1, p2;
    tf_oz_load_t<H, Aligned4>(ptr, walk, p0, p1, p2);
    ptr += ks;
    uint c0, c1;
    tf_oz_funnel<H>(p0, p1, p2, walk, c0, c1);
    const device int* xr = xbase + (bb << 4u);
    const int2 xa = *reinterpret_cast<const device int2*>(xr);
    const int2 xb = *reinterpret_cast<const device int2*>(xr + 8u);
    tf_oz_l2mac(s, xa.x, tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(c0, c1), tf_oz_wstate<S, 4u>(c0, c1)));
    tf_oz_l2mac(s, xa.y, tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(c0, c1), tf_oz_wstate<S, 5u>(c0, c1)));
    tf_oz_l2mac(s, xb.x, tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(c0, c1), tf_oz_wstate<S, 6u>(c0, c1)));
    tf_oz_l2mac(s, xb.y, tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(c0, c1), tf_oz_wstate<S, 7u>(c0, c1)));
  }
}

template <uint H>
inline void tf_oz_small_pre16_r1_body(const device int* xq, const device int* ex_in, const device uchar* trellis,
                                      device float* sums, TfOzSmallArgs a, threadgroup long* red_buf,
                                      uint lane, uint sg, uint3 tg) {
  constexpr uint W = 8u;
  const int exr = ex_in[0];
  if (exr == kTfOzNoEx) return;
  const uint nb = tg.x * 16u, blocks = a.k >> 4u;
  if (nb + 16u > a.n) return;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W, xoff = 2u * (lane & 3u);
  const TfOzWalk walk = tf_oz_walk_init<H>(lane);
  const bool aligned4 = ((reinterpret_cast<ulong>(trellis) & 3ul) == 0ul) &&
                        ((a.tile_k_stride & 3ul) == 0ul) && ((a.tile_n_stride & 3ul) == 0ul);
  const device uchar* ptr = trellis + ulong(nb >> 4u) * a.tile_n_stride + ulong(b0) * a.tile_k_stride;
  const device int* xbase = xq + xoff;
  long2 s = 0L;
  if (aligned4) tf_oz_pre16_r1_loop<H, true>(xbase, ptr, a.tile_k_stride, b0, b1, walk, s);
  else tf_oz_pre16_r1_loop<H, false>(xbase, ptr, a.tile_k_stride, b0, b1, walk, s);
  s.x += tf_oz_shuf_long(s.x, ushort(1u)); s.y += tf_oz_shuf_long(s.y, ushort(1u));
  s.x += tf_oz_shuf_long(s.x, ushort(2u)); s.y += tf_oz_shuf_long(s.y, ushort(2u));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 16u + c] = s.x;
    red_buf[sg * 16u + c + 8u] = s.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    long tot = 0L;
    for (uint w = 0u; w < W; ++w) tot += red_buf[w * 16u + lane];
    sums[nb + lane] = ldexp(float(tot), exr - 47);
  }
}

template <uint H, uint R, bool Aligned4>
inline void tf_oz_pre16_loop(const device int* xq, const device int* ex_in, const device uchar* trellis,
                             device float* sums, TfOzSmallArgs a, threadgroup long* red_buf,
                             uint lane, uint sg, uint nb, uint row0, uint valid_mask) {
  constexpr uint S = H >> 1u, W = 8u;
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W, xoff = 2u * (lane & 3u);
  const TfOzWalk walk = tf_oz_walk_init<H>(lane);
  const device uchar* ptr = trellis + ulong(nb >> 4u) * a.tile_n_stride + ulong(b0) * a.tile_k_stride;
  const device int* x0 = xq + ulong(row0) * a.k + xoff;
  const ulong rk = ulong(a.k);
  (void)valid_mask;
  long2 acc[R];
  TF_OZP_UNROLL for (uint r = 0u; r < R; ++r) acc[r] = 0L;
  for (uint bb = b0; bb < b1; ++bb) {
    uint p0, p1, p2;
    tf_oz_load_t<H, Aligned4>(ptr, walk, p0, p1, p2);
    ptr += a.tile_k_stride;
    uint c0, c1;
    tf_oz_funnel<H>(p0, p1, p2, walk, c0, c1);
    const int2 w01 = tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(c0, c1), tf_oz_wstate<S, 4u>(c0, c1));
    const int2 w23 = tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(c0, c1), tf_oz_wstate<S, 5u>(c0, c1));
    const int2 w45 = tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(c0, c1), tf_oz_wstate<S, 6u>(c0, c1));
    const int2 w67 = tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(c0, c1), tf_oz_wstate<S, 7u>(c0, c1));
    const uint kb = bb << 4u;
    TF_OZP_UNROLL for (uint r = 0u; r < R; ++r) {
      const device int* xr = x0 + ulong(r) * rk + kb;
      const int2 xa = *reinterpret_cast<const device int2*>(xr);
      const int2 xb = *reinterpret_cast<const device int2*>(xr + 8u);
      tf_oz_l2mac(acc[r], xa.x, w01);
      tf_oz_l2mac(acc[r], xa.y, w23);
      tf_oz_l2mac(acc[r], xb.x, w45);
      tf_oz_l2mac(acc[r], xb.y, w67);
    }
  }
  TF_OZP_UNROLL for (uint r = 0u; r < R; ++r) {
    long2 s = acc[r];
    s.x += tf_oz_shuf_long(s.x, ushort(1u)); s.y += tf_oz_shuf_long(s.y, ushort(1u));
    s.x += tf_oz_shuf_long(s.x, ushort(2u)); s.y += tf_oz_shuf_long(s.y, ushort(2u));
    if ((lane & 3u) == 0u) {
      red_buf[(r * W + sg) * 16u + (lane >> 2u)] = s.x;
      red_buf[(r * W + sg) * 16u + (lane >> 2u) + 8u] = s.y;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < R && lane < 16u) {
    const uint row = row0 + sg;
    const int exr = ex_in[row];
    if (exr != kTfOzNoEx) {
      long tot = 0L;
      for (uint w = 0u; w < W; ++w) tot += red_buf[(sg * W + w) * 16u + lane];
      sums[ulong(row) * a.n + nb + lane] = ldexp(float(tot), exr - 47);
    }
  }
}

template <uint H, uint MAX_R>
inline void tf_oz_small_pre16_body(const device int* xq, const device int* ex_in, const device uchar* trellis,
                                   device float* sums, TfOzSmallArgs a, threadgroup long* red_buf,
                                   uint lane, uint sg, uint3 tg) {
  const uint row0 = tg.y * MAX_R;
  const uint nb = tg.x * 16u;
  if (row0 >= a.rows || nb + 16u > a.n) return;
  const uint rc = min(a.rows - row0, MAX_R);
  uint valid_mask = 0u;
  for (uint r = 0u; r < rc; ++r) {
    if (ex_in[row0 + r] != kTfOzNoEx) valid_mask |= (1u << r);
  }
  if (valid_mask == 0u) return;
  const bool aligned4 = ((reinterpret_cast<ulong>(trellis) & 3ul) == 0ul) &&
                        ((a.tile_k_stride & 3ul) == 0ul) && ((a.tile_n_stride & 3ul) == 0ul);
  #define TF_OZ_PRE16_CASE(RR)                                                                                      \
    case RR:                                                                                                        \
      if (aligned4) tf_oz_pre16_loop<H, RR, true>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, nb, row0, valid_mask); \
      else tf_oz_pre16_loop<H, RR, false>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, nb, row0, valid_mask);    \
      break
  if constexpr (MAX_R == 4u) {
    switch (rc) {
      TF_OZ_PRE16_CASE(1u);
      TF_OZ_PRE16_CASE(2u);
      TF_OZ_PRE16_CASE(3u);
      default:
        if (aligned4) tf_oz_pre16_loop<H, 4u, true>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, nb, row0, valid_mask);
        else tf_oz_pre16_loop<H, 4u, false>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, nb, row0, valid_mask);
        break;
    }
  } else {
    switch (rc) {
      TF_OZ_PRE16_CASE(1u);
      TF_OZ_PRE16_CASE(2u);
      TF_OZ_PRE16_CASE(3u);
      TF_OZ_PRE16_CASE(4u);
      TF_OZ_PRE16_CASE(5u);
      TF_OZ_PRE16_CASE(6u);
      TF_OZ_PRE16_CASE(7u);
      default:
        if (aligned4) tf_oz_pre16_loop<H, 8u, true>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, nb, row0, valid_mask);
        else tf_oz_pre16_loop<H, 8u, false>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, nb, row0, valid_mask);
        break;
    }
  }
  #undef TF_OZ_PRE16_CASE
}

#define DEFINE_TF_OZ_SMALL_PRE16_R1(NAME, H)                                                                          \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    const device int* xq [[buffer(0)]], const device int* ex_in [[buffer(1)]],                                     \
    const device uchar* trellis [[buffer(2)]], device float* sums [[buffer(3)]],                                   \
    constant TfOzSmallArgs& a [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],                              \
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {                       \
  threadgroup long red_buf[8 * 16];                                                                                \
  tf_oz_small_pre16_r1_body<H>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, tg);                                   \
}

#define DEFINE_TF_OZ_SMALL_PRE16(NAME, H, MAX_R)                                                                   \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    const device int* xq [[buffer(0)]], const device int* ex_in [[buffer(1)]],                                     \
    const device uchar* trellis [[buffer(2)]], device float* sums [[buffer(3)]],                                   \
    constant TfOzSmallArgs& a [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],                              \
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {                       \
  threadgroup long red_buf[MAX_R * 8 * 16];                                                                        \
  tf_oz_small_pre16_body<H, MAX_R>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, tg);                            \
}

#define DEFINE_TF_OZ_SMALL_BATCH_PRE16_R1(NAME, H)                                                                    \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    constant TfOzSmallBatchItem* items [[buffer(0)]], constant TfOzSmallBatchArgs& b [[buffer(1)]],                \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  if (tg.z >= b.count) return;                                                                                     \
  const TfOzSmallBatchItem it = items[tg.z];                                                                       \
  if (tg.x * 16u >= it.n) return;                                                                                  \
  threadgroup long red_buf[8 * 16];                                                                                \
  const TfOzSmallArgs a = tf_oz_sb_args(it, b);                                                                    \
  tf_oz_small_pre16_r1_body<H>(it.xq, it.ex, it.trellis, it.sums, a, red_buf, lane, sg, uint3(tg.x, 0u, 0u));         \
}

#define DEFINE_TF_OZ_SMALL_BATCH_PRE16(NAME, H, MAX_R)                                                             \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    constant TfOzSmallBatchItem* items [[buffer(0)]], constant TfOzSmallBatchArgs& b [[buffer(1)]],                \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  if (tg.z >= b.count) return;                                                                                     \
  const TfOzSmallBatchItem it = items[tg.z];                                                                       \
  if (tg.x * 16u >= it.n) return;                                                                                  \
  threadgroup long red_buf[MAX_R * 8 * 16];                                                                        \
  const TfOzSmallArgs a = tf_oz_sb_args(it, b);                                                                    \
  tf_oz_small_pre16_body<H, MAX_R>(it.xq, it.ex, it.trellis, it.sums, a, red_buf, lane, sg, uint3(tg.x, tg.y, 0u)); \
}

DEFINE_TF_OZ_SMALL_PRE16_R1(tf_ozaki_small_pre16_h8, 8u)
DEFINE_TF_OZ_SMALL_PRE16_R1(tf_ozaki_small_pre16_h10, 10u)
DEFINE_TF_OZ_SMALL_PRE16_R1(tf_ozaki_small_pre16_h12, 12u)
DEFINE_TF_OZ_SMALL_PRE16(tf_ozaki_small_pre_r4_h8, 8u, 4u)
DEFINE_TF_OZ_SMALL_PRE16(tf_ozaki_small_pre_r4_h10, 10u, 4u)
DEFINE_TF_OZ_SMALL_PRE16(tf_ozaki_small_pre_r4_h12, 12u, 4u)
DEFINE_TF_OZ_SMALL_PRE16(tf_ozaki_small_pre_r8_h8, 8u, 8u)
DEFINE_TF_OZ_SMALL_PRE16(tf_ozaki_small_pre_r8_h10, 10u, 8u)
DEFINE_TF_OZ_SMALL_PRE16(tf_ozaki_small_pre_r8_h12, 12u, 8u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16_R1(tf_ozaki_small_batch_pre16_h8, 8u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16_R1(tf_ozaki_small_batch_pre16_h10, 10u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16_R1(tf_ozaki_small_batch_pre16_h12, 12u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16(tf_ozaki_small_batch_pre_r4_h8, 8u, 4u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16(tf_ozaki_small_batch_pre_r4_h10, 10u, 4u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16(tf_ozaki_small_batch_pre_r4_h12, 12u, 4u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16(tf_ozaki_small_batch_pre_r8_h8, 8u, 8u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16(tf_ozaki_small_batch_pre_r8_h10, 10u, 8u)
DEFINE_TF_OZ_SMALL_BATCH_PRE16(tf_ozaki_small_batch_pre_r8_h12, 12u, 8u)
#undef DEFINE_TF_OZ_SMALL_PRE16_R1
#undef DEFINE_TF_OZ_SMALL_PRE16
#undef DEFINE_TF_OZ_SMALL_BATCH_PRE16_R1
#undef DEFINE_TF_OZ_SMALL_BATCH_PRE16
#undef TF_OZP_UNROLL
