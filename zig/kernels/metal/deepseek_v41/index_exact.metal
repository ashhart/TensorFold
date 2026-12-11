// DeepSeek V4.1's indexer scores on Metal: FP4xFP4 dots in one stated order, causal and candidate-block masks.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

// The release's indexer geometry (release-config.json): 32 index heads of 128 dims, candidate blocks of 8 keys.
#define IH 32u
#define ID 128u
#define CBS 8u
#define QROW 2048u // one query row: 32 heads x 128 FP4 values, two a byte
#define QSROW 128u // one query row: 32 heads x 4 per-32-group scales, e8m0
#define IXR 4u // simdgroups a threadgroup carries, each scoring a block of 8 rows
#define IXKT 2u // key fragments (8 keys each) a simdgroup scores together over one block's rows

// Fully unrolled: the matrix arrays below must stay in registers, indexed at compile time.
#define UNR _Pragma("clang loop unroll(full)")

struct TfDsv41IxArgs {
  uint rows, keys, start, ratio, chunk, out_stride, w_stride, ik_stride, mask_stride;
  float w_scale; // softmax_scale * n_heads^-0.5 (model.py:556, 513): scales each bf16 weight once, in fp32
};

// One E2M1 code by its bit fields: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives (the format has no NaN or infinity).
static inline float tf_ix_e2m1(const uint c) {
  const uint e = (c >> 1) & 3u, m = c & 1u;
  const float v = (e == 0u) ? float(m) * 0.5f : ldexp(float(m) + 2.0f, int(e) - 2);
  return (c & 8u) ? -v : v;
}

// One e8m0 scale: 2^(c-127) from its exponent bits; code 255 is that dtype's NaN, code 0 the subnormal 2^-127.
static inline float tf_ix_e8m0(const uint c) {
  return c == 255u ? as_type<float>(0x7FC00000u) : (c == 0u ? as_type<float>(0x00400000u) : as_type<float>(c << 23));
}

// ReLU keeping a NaN: fmax() folds one to 0, which would hide a broken dot (gate 1's planted control).
static inline float tf_ix_relu(const float x) {
#if TF_CTL == 1
  return fmax(x, 0.0f);
#else
  return (x != x || x > 0.0f) ? x : 0.0f;
#endif
}

// One FP4 code's value as an fp16 (exact; the format has no NaN or infinity), by its code.
constant constexpr half tf_ix_lut[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
                                         -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};

#define TF_IX_QPAD 129u // a head's floats in threadgroup memory: one more than ID, so 32 lanes read 32 banks

// A query row's head h, dim d: the nibble's value times its group's power of two (both exact in fp32).
static inline float tf_ix_q(const device uchar* Q, const device uchar* QS, const size_t at, const uint h, const uint d) {
  return tf_ix_e2m1((Q[at + h * (ID / 2u) + (d >> 1)] >> (4u * (d & 1u))) & 0xFu) * tf_ix_e8m0(QS[at / QROW * QSROW + h * 4u + (d >> 5)]);
}

// A decode row's query, decoded once for the whole chunk (16 KiB), and its head weights.
struct TfIxDecShared {
  float qf[IH * TF_IX_QPAD];
  float wf[IH];
};

// Decode and BF16-key rows: eight simdgroups share a row's decoded query and score a key each in turn.
template <bool BF16>
inline void tf_ix_dec_row(const device uchar* Q, const device uchar* QS, const device bfloat* W, const device uchar* IK,
                          device float* S, const device uchar* CM, TfDsv41IxArgs a, uint2 tg, uint t, uint lane,
                          uint sg, uint sgs, threadgroup TfIxDecShared& sh) {
  const uint row = tg.y;
  if (row >= a.rows) return;
  threadgroup auto& qf = sh.qf;
  threadgroup auto& wf = sh.wf;
  const size_t at = size_t(row) * QROW;
  for (uint i = t; i < IH * ID; i += sgs * 32u) qf[(i / ID) * TF_IX_QPAD + i % ID] = tf_ix_q(Q, QS, at, i / ID, i % ID);
  // the row's weights times the softmax scale once, in fp32 (model.py:556), before any head meets a score
  if (t < IH) wf[t] = float(W[size_t(row) * a.w_stride + t]) * a.w_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint first = tg.x * a.chunk;
  const uint last = min(first + a.chunk, a.keys);
  // keys a query reaches: (start + row) / ratio (model.py:565 prefill with start 1, 568 decode with end_pos)
  const uint visible = (a.start + row) / a.ratio;
  const threadgroup float* qh = qf + size_t(lane) * TF_IX_QPAD;
  const float wh = wf[lane];
  for (uint key = first + sg; key < last; key += sgs) {
#if TF_CTL == 4 // gate 2's control: one float past the LAST output, into the guard bytes (lane 0, before any mask)
    if (lane == 0u && row == a.rows - 1u && key == a.keys - 1u) S[size_t(a.rows) * a.out_stride] = 1.0f;
#endif
    const bool live = key < visible && (a.mask_stride == 0u || CM[size_t(row) * a.mask_stride + key / CBS] != 0u);
    if (!live) {
      if (lane == 0u) S[size_t(row) * a.out_stride + key] = -INFINITY; // model.py:566, 576 mask unreachable keys
      continue;
    }
    const device uchar* ik = IK + size_t(key) * a.ik_stride;
    float p[4];
    for (uint q = 0; q < 4u; ++q) {
#if TF_CTL == 3 // gate 4's control: the group sums accumulated in half
      half h = 0.0h;
      if (BF16) {
        const device bfloat* bk = (const device bfloat*)ik;
        for (uint i = 32u * q; i < 32u * q + 32u; ++i) h += half(qh[i]) * half(float(bk[i]));
      } else {
        for (uint i = 32u * q; i < 32u * q + 32u; ++i) h += half(qh[i]) * half(tf_ix_e2m1((ik[i >> 1] >> (4u * (i & 1u))) & 0xFu));
      }
      p[q] = float(h);
#else
      float acc = 0.0f;
      if (BF16) {
        const device bfloat* bk = (const device bfloat*)ik;
        for (uint i = 32u * q; i < 32u * q + 32u; ++i) acc += qh[i] * float(bk[i]);
      } else {
        for (uint i = 32u * q; i < 32u * q + 32u; ++i) acc += qh[i] * tf_ix_e2m1((ik[i >> 1] >> (4u * (i & 1u))) & 0xFu);
      }
      p[q] = acc;
#endif
    }
    float prod;
    if (BF16) {
      prod = (p[0] + p[1]) + (p[2] + p[3]);
    } else {
      const device uchar* ks = ik + ID / 2u; // a key's row: 64 FP4 bytes then its 4 e8m0 scales
      prod = ((p[0] * tf_ix_e8m0(ks[0])) + (p[1] * tf_ix_e8m0(ks[1]))) + ((p[2] * tf_ix_e8m0(ks[2])) + (p[3] * tf_ix_e8m0(ks[3])));
    }
    const float term = tf_ix_relu(prod) * wh;
    float acc = 0.0f;
#if TF_CTL == 2 // gate 3's control: the head fold in reverse, and head 0 (the last one folded) dropped
    for (uint h = IH - 1u; h >= 1u; --h) acc += simd_shuffle(term, ushort(h));
#else
    for (uint h = 0u; h < IH; ++h) acc += simd_shuffle(term, ushort(h));
#endif
    if (lane == 0u) S[size_t(row) * a.out_stride + key] = acc;
  }
}

#define TF_IX_DEC_ARGS                                                                                              \
  const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]], const device bfloat* W [[buffer(2)]],  \
      device float* S [[buffer(4)]], const device uchar* CM [[buffer(5)]], constant TfDsv41IxArgs& a [[buffer(6)]], \
      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],                           \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                         \
      uint sgs [[simdgroups_per_threadgroup]]

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_ix_scores_dec_bf16(
    TF_IX_DEC_ARGS, const device uchar* IK [[buffer(3)]]) {
  threadgroup TfIxDecShared sh;
  tf_ix_dec_row<true>(Q, QS, W, IK, S, CM, a, tg, t, lane, sg, sgs, sh);
}

template <bool BF16>
inline void tf_ix_dec_segs_run(TF_IX_DEC_ARGS, const device TfDsv41Seg* SG, const device int* RS,
                               threadgroup TfIxDecShared& sh) {
  if (tg.y >= a.rows) return;
  const TfDsv41Seg s = SG[RS[tg.y]];
  if (tg.x * a.chunk >= s.nkeys) return; // past this slot's keys: the launch is as wide as its widest slot
  TfDsv41IxArgs b = a;
  b.rows = s.rows;
  b.keys = s.nkeys;
  b.start = s.start;
  const size_t r0 = s.base;
  const device uchar* ik = SG[TF_CTL == 6 ? 0 : RS[tg.y]].ikeys;
  tf_ix_dec_row<BF16>(Q + r0 * QROW, QS + r0 * QSROW, W + r0 * a.w_stride, ik, S + r0 * a.out_stride,
                      CM + r0 * a.mask_stride, b, uint2(tg.x, tg.y - s.base), t, lane, sg, sgs, sh);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_ix_scores_dec_segs_bf16(
    TF_IX_DEC_ARGS, const device TfDsv41Seg* SG [[buffer(7)]], const device int* RS [[buffer(8)]]) {
  threadgroup TfIxDecShared sh;
  tf_ix_dec_segs_run<true>(Q, QS, W, S, CM, a, tg, t, lane, sg, sgs, SG, RS, sh);
}
