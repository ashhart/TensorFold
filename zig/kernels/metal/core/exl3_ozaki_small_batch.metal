// Batched exact small-row EXL3 mul1 wave kernels (tg.z = item 0..7): wo_a and wq_a+wkv waves.

constant constexpr ulong kTfOzSmallSlotU32 = 4100ul;

struct TfOzSmallBatchItem {
  const device ushort* x;
  const device ushort* su;
  const device uchar* trellis;
  const device ushort* sv;
  const device half* bias;
  device float* sums;
  device uchar* y;
  device int* xq;
  device int* ex;
  ulong tile_k_stride, tile_n_stride;
  uint n, su_signs, sv_signs, has_bias, output_f32, pad;
};
static_assert(sizeof(TfOzSmallBatchItem) == 112, "TfOzSmallBatchItem ABI mismatch");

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
    constant TfOzSmallBatchArgs& b [[buffer(2)]],                                                                  \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                           \
    uint3 tg [[threadgroup_position_in_grid]]) {                                                                   \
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

DEFINE_TF_OZ_SMALL_BATCH_R1(tf_ozaki_small_batch_r1_h8, 8u)
DEFINE_TF_OZ_SMALL_BATCH_R1(tf_ozaki_small_batch_r1_h10, 10u)
DEFINE_TF_OZ_SMALL_BATCH_R1(tf_ozaki_small_batch_r1_h12, 12u)
#undef DEFINE_TF_OZ_SMALL_BATCH_R1

#define DEFINE_TF_OZ_SMALL_BATCH_R(NAME, R, H, STAGE)                                                              \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                      \
    constant TfOzSmallBatchItem* items [[buffer(0)]], device atomic_uint* fix_buf [[buffer(1)]],                   \
    constant TfOzSmallBatchArgs& b [[buffer(2)]],                                                                  \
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
  tf_oz_small_body<R, H>(it.x, it.su, it.trellis, it.sums, fb, a, u.xi, u.red, rf, bad_sg, lane, sg,              \
                         uint3(tg.x, tg.y, 0u));                                                                   \
}

DEFINE_TF_OZ_SMALL_BATCH_R(tf_ozaki_small_batch_r2_h8, 2u, 8u, TfOzSmallStage2)
DEFINE_TF_OZ_SMALL_BATCH_R(tf_ozaki_small_batch_r4_h8, 4u, 8u, TfOzSmallStage4)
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
