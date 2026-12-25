// Batched exact small-row EXL3 mul1 wave kernels (tg.z = item 0..7): single-launch wo_a and wq_a+wkv waves.

constant constexpr ulong kTfOzSmallSlotU32 = 4100ul;

struct TfOzSmallBatchItem {
  const device ushort* x;
  const device ushort* su;
  const device uchar* trellis;
  const device ushort* sv;
  const device half* bias;
  device float* sums;
  device uchar* y;
  ulong tile_k_stride, tile_n_stride;
  uint n, su_signs, sv_signs, has_bias, output_f32, pad;
};
static_assert(sizeof(TfOzSmallBatchItem) == 96, "TfOzSmallBatchItem ABI mismatch");

struct TfOzSmallBatchArgs {
  uint k, max_n, rows, count, halves, epoch;
};
static_assert(sizeof(TfOzSmallBatchArgs) == 24, "TfOzSmallBatchArgs ABI mismatch");

inline TfOzSmallArgs tf_oz_sb_args(TfOzSmallBatchItem it, TfOzSmallBatchArgs b) {
  TfOzSmallArgs a;
  a.k = b.k;
  a.n = it.n;
  a.rows = b.rows;
  a.halves = b.halves;
  a.su_signs = it.su_signs;
  a.epoch = b.epoch;
  a.x_stride = b.k;
  a.tile_k_stride = it.tile_k_stride;
  a.tile_n_stride = it.tile_n_stride;
  return a;
}

union TfOzSmallBatchStageR1 { half xr[5120]; long red[16 * 16]; };

#define DEFINE_TF_OZ_SMALL_BATCH_R1(NAME, H)                                                                       \
[[kernel, max_total_threads_per_threadgroup(512)]] void NAME(                                                      \
    constant TfOzSmallBatchItem* items [[buffer(0)]], device atomic_uint* fix_buf [[buffer(1)]],                   \
    constant TfOzSmallBatchArgs& b [[buffer(2)]], const device half* mul1_f16 [[buffer(3)]],                       \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  (void)mul1_f16;                                                                                                  \
  if (tg.z >= b.count) return;                                                                                     \
  const TfOzSmallBatchItem it = items[tg.z];                                                                       \
  if (tg.x * 16u >= it.n) return;                                                                                  \
  threadgroup TfOzSmallBatchStageR1 u;                                                                             \
  threadgroup int xi_mini[16 * 32];                                                                                \
  threadgroup float rf[16];                                                                                        \
  threadgroup uint bad_sg[16];                                                                                     \
  const TfOzSmallArgs a = tf_oz_sb_args(it, b);                                                                    \
  device atomic_uint* fb = fix_buf + ulong(tg.z) * kTfOzSmallSlotU32;                                              \
  tf_oz_small_r1_body<H>(it.x, it.su, it.trellis, it.sums, fb, a, u.xr, u.red, xi_mini, rf, bad_sg, lane, sg,     \
                         uint3(tg.x, tg.y, 0u));                                                                   \
}

DEFINE_TF_OZ_SMALL_BATCH_R1(tf_ozaki_small_batch_r1_h10, 10u)
DEFINE_TF_OZ_SMALL_BATCH_R1(tf_ozaki_small_batch_r1_h12, 12u)
#undef DEFINE_TF_OZ_SMALL_BATCH_R1

#define DEFINE_TF_OZ_SMALL_BATCH_R(NAME, R, H, STAGE)                                                              \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    constant TfOzSmallBatchItem* items [[buffer(0)]], device atomic_uint* fix_buf [[buffer(1)]],                   \
    constant TfOzSmallBatchArgs& b [[buffer(2)]], const device half* mul1_f16 [[buffer(3)]],                       \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
  if (tg.z >= b.count) return;                                                                                     \
  const TfOzSmallBatchItem it = items[tg.z];                                                                       \
  if (tg.x * 16u >= it.n) return;                                                                                  \
  threadgroup STAGE u;                                                                                             \
  threadgroup float rf[R][8];                                                                                      \
  threadgroup uint bad_sg[R][8];                                                                                   \
  const TfOzSmallArgs a = tf_oz_sb_args(it, b);                                                                    \
  device atomic_uint* fb = fix_buf + ulong(tg.z) * kTfOzSmallSlotU32;                                              \
  tf_oz_small_body<R, H>(it.x, it.su, it.trellis, it.sums, fb, a, mul1_f16, u.xi, u.red, rf, bad_sg, lane, sg,    \
                         uint3(tg.x, tg.y, 0u));                                                                   \
}

DEFINE_TF_OZ_SMALL_BATCH_R(tf_ozaki_small_batch_r2_h10, 2u, 10u, TfOzSmallStage2)
DEFINE_TF_OZ_SMALL_BATCH_R(tf_ozaki_small_batch_r4_h10, 4u, 10u, TfOzSmallStage4)
DEFINE_TF_OZ_SMALL_BATCH_R(tf_ozaki_small_batch_r2_h12, 2u, 12u, TfOzSmallStage2)
DEFINE_TF_OZ_SMALL_BATCH_R(tf_ozaki_small_batch_r4_h12, 4u, 12u, TfOzSmallStage4)
#undef DEFINE_TF_OZ_SMALL_BATCH_R

// Batched rotate_out with inline exact int96/non-finite fixup per wave item (tg.z = 0..count-1).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_small_batch_rot_out(
    constant TfOzSmallBatchItem* items [[buffer(0)]], const device int* w_int [[buffer(1)]],
    const device uint* fix_buf [[buffer(2)]], device atomic_uint* cum_fixup [[buffer(3)]],
    constant TfOzSmallBatchArgs& b [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half xr[128];
  if (tg.z >= b.count || tg.y >= b.rows) return;
  const TfOzSmallBatchItem it = items[tg.z];
  const uint row = tg.y, base = tg.x * 128u;
  if (base >= it.n) return;
  const device uint* fb = fix_buf + ulong(tg.z) * kTfOzSmallSlotU32;
  float v[4];
  const bool skip_batch_rot_fix = (fb[0] != b.epoch);
  if (!skip_batch_rot_fix && fb[1u + row] == b.epoch) {
    tf_oz_fix_cols_32(it.x, it.su, it.trellis, w_int, cum_fixup, b.k, b.halves, it.su_signs, b.k,
                      it.tile_k_stride, it.tile_n_stride, row, base, lane, tg.x, xr, v);
  } else {
    for (uint j = 0u; j < 4u; ++j) v[j] = it.sums[ulong(row) * it.n + base + lane + 32u * j];
  }
  tf_ozaki_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float out = (v[j] * kTfOzRotate) * tf_ozaki_scale(it.sv, col, it.sv_signs);
    if (it.has_bias != 0u) out += float(it.bias[col]);
    const ulong at = ulong(row) * it.n + col;
    if (it.output_f32 != 0u) reinterpret_cast<device float*>(it.y)[at] = out;
    else reinterpret_cast<device bfloat*>(it.y)[at] = bfloat(out);
  }
}

// Single-row register-only rotate_in + 30-bit int32 encode for wide-N matrices (e.g. wq_b 1280->32768).
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_ozaki_small_rot_enc_r1(
    const device ushort* x [[buffer(0)]], const device ushort* su [[buffer(1)]],
    device int* xq [[buffer(2)]], device int* ex_out [[buffer(3)]],
    device atomic_uint* fix_buf [[buffer(4)]], constant TfOzSmallArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float rf[16];
  threadgroup uint bad_sg[16];
  const uint h_blocks = a.k >> 7u;
  const uint niters = (h_blocks + 15u) >> 4u;
  half hreg[4][4];
  float local = 0.0f;
  for (uint it = 0u; it < niters; ++it) {
    const uint hb = sg + it * 16u;
    if (hb < h_blocks) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint kk = (hb << 7u) + lane + 32u * j;
        v[j] = as_type<float>(uint(x[kk]) << 16u) * tf_ozaki_scale(su, kk, a.su_signs);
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
      ex_out[0] = kTfOzNoEx;
      atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
      atomic_store_explicit(&fix_buf[1], a.epoch, memory_order_relaxed);
    }
    return;
  }
  const int exr = tf_ozaki_ceil_log2_pos(amax);
  const float sv = exp2(float(30 - exr));
  bool lane_lossy = false;
  for (uint it = 0u; it < niters; ++it) {
    const uint hb = sg + it * 16u;
    if (hb < h_blocks) {
      for (uint j = 0u; j < 4u; ++j) {
        const float sc = float(hreg[it][j]) * sv;
        const bool lc_wide = trunc(sc) != sc;
        lane_lossy = lane_lossy || lc_wide;
        xq[(hb << 7u) + lane + 32u * j] = int(round(sc));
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
      ex_out[0] = kTfOzNoEx;
      atomic_store_explicit(&fix_buf[0], a.epoch, memory_order_relaxed);
      atomic_store_explicit(&fix_buf[1], a.epoch, memory_order_relaxed);
    } else {
      ex_out[0] = exr;
    }
  }
}

template <uint H>
inline void tf_oz_small_pre32_body(const device int* xq, const device int* ex_in, const device uchar* trellis,
                                   device float* sums, TfOzSmallArgs a, threadgroup long* red_buf,
                                   uint lane, uint sg, uint3 tg) {
  constexpr uint S = H >> 1u, W = 8u;
  const int exr = ex_in[0];
  if (exr == kTfOzNoEx) return;
  const uint nb = tg.x * 32u, blocks = a.k >> 4u;
  if (nb + 32u > a.n) return;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W, xoff = 2u * (lane & 3u);
  const TfOzWalk walk = tf_oz_walk_init<H>(lane);
  const bool aligned4 = ((reinterpret_cast<ulong>(trellis) & 3ul) == 0ul) &&
                        ((a.tile_k_stride & 3ul) == 0ul) && ((a.tile_n_stride & 3ul) == 0ul);
  const device uchar* pA = trellis + ulong(nb >> 4u) * a.tile_n_stride + ulong(b0) * a.tile_k_stride;
  const device uchar* pB = pA + a.tile_n_stride;
  const device int* xbase = xq + xoff;
  long2 s = 0L, t = 0L;
  auto blk = [&](uint bb) {
    uint a0, a1, a2, b0w, b1w, b2w, ac0, ac1, bc0, bc1;
    tf_oz_load(pA, walk, aligned4, a0, a1, a2);
    tf_oz_load(pB, walk, aligned4, b0w, b1w, b2w);
    pA += a.tile_k_stride;
    pB += a.tile_k_stride;
    tf_oz_funnel(a0, a1, a2, walk, ac0, ac1);
    tf_oz_funnel(b0w, b1w, b2w, walk, bc0, bc1);
    const device int* xr = xbase + (bb << 4u);
    const int2 xa = *reinterpret_cast<const device int2*>(xr);
    const int2 xb = *reinterpret_cast<const device int2*>(xr + 8u);
    tf_oz_l2mac(s, xa.x, tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(ac0, ac1), tf_oz_wstate<S, 4u>(ac0, ac1)));
    tf_oz_l2mac(s, xa.y, tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(ac0, ac1), tf_oz_wstate<S, 5u>(ac0, ac1)));
    tf_oz_l2mac(s, xb.x, tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(ac0, ac1), tf_oz_wstate<S, 6u>(ac0, ac1)));
    tf_oz_l2mac(s, xb.y, tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(ac0, ac1), tf_oz_wstate<S, 7u>(ac0, ac1)));
    tf_oz_l2mac(t, xa.x, tf_ozaki_wint_alu(tf_oz_wstate<S, 0u>(bc0, bc1), tf_oz_wstate<S, 4u>(bc0, bc1)));
    tf_oz_l2mac(t, xa.y, tf_ozaki_wint_alu(tf_oz_wstate<S, 1u>(bc0, bc1), tf_oz_wstate<S, 5u>(bc0, bc1)));
    tf_oz_l2mac(t, xb.x, tf_ozaki_wint_alu(tf_oz_wstate<S, 2u>(bc0, bc1), tf_oz_wstate<S, 6u>(bc0, bc1)));
    tf_oz_l2mac(t, xb.y, tf_ozaki_wint_alu(tf_oz_wstate<S, 3u>(bc0, bc1), tf_oz_wstate<S, 7u>(bc0, bc1)));
  };
  uint bb = b0;
  for (; bb + 1u < b1; bb += 2u) { blk(bb); blk(bb + 1u); }
  if (bb < b1) blk(bb);
  s.x += tf_oz_shuf_long(s.x, ushort(1u)); s.y += tf_oz_shuf_long(s.y, ushort(1u));
  s.x += tf_oz_shuf_long(s.x, ushort(2u)); s.y += tf_oz_shuf_long(s.y, ushort(2u));
  t.x += tf_oz_shuf_long(t.x, ushort(1u)); t.y += tf_oz_shuf_long(t.y, ushort(1u));
  t.x += tf_oz_shuf_long(t.x, ushort(2u)); t.y += tf_oz_shuf_long(t.y, ushort(2u));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 32u + c] = s.x;
    red_buf[sg * 32u + c + 8u] = s.y;
    red_buf[sg * 32u + c + 16u] = t.x;
    red_buf[sg * 32u + c + 24u] = t.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    long tot = 0L;
    for (uint w = 0u; w < W; ++w) tot += red_buf[w * 32u + lane];
    sums[nb + lane] = ldexp(float(tot), exr - 47);
  }
}

#define DEFINE_TF_OZ_SMALL_PRE32(NAME, H)                                                                          \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    const device int* xq [[buffer(0)]], const device int* ex_in [[buffer(1)]],                                     \
    const device uchar* trellis [[buffer(2)]], device float* sums [[buffer(3)]],                                   \
    constant TfOzSmallArgs& a [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],                              \
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {                       \
  threadgroup long red_buf[8 * 32];                                                                                \
  tf_oz_small_pre32_body<H>(xq, ex_in, trellis, sums, a, red_buf, lane, sg, tg);                                   \
}

DEFINE_TF_OZ_SMALL_PRE32(tf_ozaki_small_pre32_h10, 10u)
DEFINE_TF_OZ_SMALL_PRE32(tf_ozaki_small_pre32_h12, 12u)
#undef DEFINE_TF_OZ_SMALL_PRE32
