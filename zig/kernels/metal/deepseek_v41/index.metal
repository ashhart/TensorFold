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

// One E2M1 code's fp32 value, bit-exact with its bit-field decode over all 16 codes; no ldexp per key.
constant constexpr float tf_ix_flut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Kept for the contract's baseline slot kernel, which appends its renamed body to this source.
static inline float tf_ix_e2m1(const uint c) {
  return tf_ix_flut[c & 0xFu];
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

// Exact scalar group dot when an extreme query e8m0 scale (<3 or >243) can underflow, overflow, or be NaN.
static inline float tf_ix_ext_group(const device uchar* qp, const device uchar* kp, const float qsg) {
  float acc = 0.0f;
  _Pragma("clang loop unroll(disable)") for (uint i = 0u; i < 32u; ++i) {
    const float qv = tf_ix_flut[(qp[i >> 1] >> (4u * (i & 1u))) & 0xFu] * qsg;
    acc += qv * tf_ix_flut[(kp[i >> 1] >> (4u * (i & 1u))) & 0xFu];
  }
  return acc;
}

// Scores KT blocks of 8 keys over 8 query rows on straight-line fp16 MMA with fp32 sums.
template <uint KT>
static inline void tf_ix_tile(
    const device uchar* Q, const device uchar* qrow, const device uchar* QS, const device bfloat* W,
    const device uchar* IK, constant TfDsv41IxArgs& a, uint row, uint fm, uint fn, uint key0, thread float (*sacc)[2]) {
  simdgroup_matrix<half, 8, 8> bq[KT][16];
  float sk[KT][2][4];
  UNR for (uint kf = 0; kf < KT; ++kf) {
    const uint ka = min(key0 + 8u * kf + fn, a.keys - 1u), kb = min(ka + 1u, a.keys - 1u);
    const device uchar* ra = IK + size_t(ka) * a.ik_stride;
    const device uchar* rb = IK + size_t(kb) * a.ik_stride;
    UNR for (uint ks = 0; ks < 16u; ++ks) {
      const uint d = 8u * ks + fm;
      bq[kf][ks].thread_elements()[0] = tf_ix_lut[(ra[d >> 1] >> (4u * (d & 1u))) & 0xFu];
      bq[kf][ks].thread_elements()[1] = tf_ix_lut[(rb[d >> 1] >> (4u * (d & 1u))) & 0xFu];
    }
    UNR for (uint g = 0; g < 4u; ++g) { // a key's row: 64 FP4 bytes then its 4 e8m0 scales
      sk[kf][0][g] = tf_ix_e8m0(ra[ID / 2u + g]);
      sk[kf][1][g] = tf_ix_e8m0(rb[ID / 2u + g]);
    }
  }
#if TF_CTL == 2 // gate 3's control: the head fold in reverse, and head 0 (the last one folded) dropped
  for (uint h = IH - 1u; h >= 1u; --h) {
#else
  for (uint h = 0u; h < IH; ++h) {
#endif
    simdgroup_matrix<half, 8, 8> aq[16];
    UNR for (uint ks = 0; ks < 16u; ++ks) {
      const uchar b = qrow[h * (ID / 2u) + 4u * ks];
      aq[ks].thread_elements()[0] = tf_ix_lut[b & 0xFu];
      aq[ks].thread_elements()[1] = tf_ix_lut[b >> 4];
    }
    float qs[4];
    uint ext = 0u;
    UNR for (uint g = 0; g < 4u; ++g) {
      const uint qsb = QS[size_t(row) * QSROW + h * 4u + g];
      qs[g] = tf_ix_e8m0(qsb);
      if (qsb < 3u || qsb > 243u) ext |= 1u << g;
    }
    // the row's weights times the softmax scale once, in fp32 (model.py:556), before any head meets a score
    const float wv = float(W[size_t(row) * a.w_stride + h]) * a.w_scale;
    simdgroup_matrix<float, 8, 8> acc[KT][4];
    UNR for (uint kf = 0; kf < KT; ++kf)
      UNR for (uint g = 0; g < 4u; ++g) acc[kf][g] = simdgroup_matrix<float, 8, 8>(0.0f);
    UNR for (uint kk = 0; kk < 4u; ++kk)
      UNR for (uint kf = 0; kf < KT; ++kf)
        UNR for (uint g = 0; g < 4u; ++g) {
          simdgroup_multiply_accumulate(acc[kf][g], aq[4u * g + kk], bq[kf][4u * g + kk], acc[kf][g]);
        }
    if (!simd_any(ext != 0u)) {
      UNR for (uint kf = 0; kf < KT; ++kf)
        UNR for (uint e = 0; e < 2u; ++e) {
          float p[4];
          UNR for (uint g = 0; g < 4u; ++g) {
            p[g] = acc[kf][g].thread_elements()[e];
#if TF_CTL == 3 // gate 4's control: the group sums accumulated in half
            p[g] = float(half(p[g]));
#endif
          }
          const float prod = (((p[0] * qs[0]) * sk[kf][e][0]) + ((p[1] * qs[1]) * sk[kf][e][1])) +
                             (((p[2] * qs[2]) * sk[kf][e][2]) + ((p[3] * qs[3]) * sk[kf][e][3]));
          sacc[kf][e] += tf_ix_relu(prod) * wv;
        }
    } else {
      const device uchar* qh = Q + size_t(row) * QROW + h * (ID / 2u);
      UNR for (uint kf = 0; kf < KT; ++kf)
        UNR for (uint e = 0; e < 2u; ++e) {
          const uint ka = min(key0 + 8u * kf + fn, a.keys - 1u);
          const uint k_idx = e == 0u ? ka : min(ka + 1u, a.keys - 1u);
          const device uchar* ik = IK + size_t(k_idx) * a.ik_stride;
          float p[4];
          UNR for (uint g = 0; g < 4u; ++g) {
            if ((ext & (1u << g)) != 0u) {
              p[g] = tf_ix_ext_group(qh + 16u * g, ik + 16u * g, qs[g]);
            } else {
              float pg = acc[kf][g].thread_elements()[e];
#if TF_CTL == 3
              pg = float(half(pg));
#endif
              p[g] = pg * qs[g];
            }
          }
          const float prod = ((p[0] * sk[kf][e][0]) + (p[1] * sk[kf][e][1])) +
                             ((p[2] * sk[kf][e][2]) + (p[3] * sk[kf][e][3]));
          sacc[kf][e] += tf_ix_relu(prod) * wv;
        }
    }
  }
}

// Scores 8 rows on fp16 MMA, fp32 sums; MASKED specializes out candidate-mask checks on unmasked layers.
template <bool MASKED>
static inline void tf_ix_scores_run(
    const device uchar* Q, const device uchar* QS, const device bfloat* W, const device uchar* IK,
    device float* S, const device uchar* CM, constant TfDsv41IxArgs& a, uint2 tg, uint sg, uint lane) {
  const uint r0 = (tg.y * IXR + sg) * 8u;
  if (r0 >= a.rows) return; // uniform across the simdgroup, which has no barrier with the others
  const uint qid = lane / 4;
  const uint fm = (qid & 4u) + ((lane / 2u) % 4u);
  const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
  const bool row_ok = r0 + fm < a.rows;
  const uint row = row_ok ? r0 + fm : a.rows - 1u; // the lane's query row (an MMA row); a tail's lanes repeat the last
  // keys a query reaches: (start + row) / ratio (model.py:565 prefill with start 1, 568 decode with end_pos)
  const uint visible = (a.start + row) / a.ratio;
  const uint vmax = (a.start + min(r0 + 8u, a.rows) - 1u) / a.ratio; // the block's last row reaches the most
  const uint first = tg.x * a.chunk;
  const uint last = min(first + a.chunk, a.keys);
  const uint row_vis = MASKED ? min(visible, last) : 0u;
  const size_t cm_base = MASKED ? size_t(row) * a.mask_stride : 0u;
  const device uchar* qrow = Q + size_t(row) * QROW + fn / 2u;
  for (uint key0 = first; key0 < last; key0 += IXKT * 8u) {
    float sacc[IXKT][2];
    UNR for (uint kf = 0; kf < IXKT; ++kf) sacc[kf][0] = sacc[kf][1] = 0.0f;
    if (!MASKED) {
      if (key0 < vmax) tf_ix_tile<IXKT>(Q, qrow, QS, W, IK, a, row, fm, fn, key0, sacc);
    } else if (key0 < vmax) {
      bool kf_live[IXKT];
      bool any_live = false;
      bool all_live = true;
      UNR for (uint kf = 0; kf < IXKT; ++kf) {
        const uint k_lo = key0 + 8u * kf;
        bool live_blk = k_lo < vmax;
        if (live_blk) {
          bool lane_hit = false;
          if (row_ok && k_lo < row_vis) {
            const uint b0 = k_lo / CBS;
            const uint b1 = min(k_lo + 7u, row_vis - 1u) / CBS;
            for (uint b = b0; b <= b1; ++b) lane_hit = lane_hit || CM[cm_base + b] != 0u;
          }
          live_blk = simd_any(lane_hit);
        }
        kf_live[kf] = live_blk;
        any_live = any_live || live_blk;
        all_live = all_live && live_blk;
      }
      if (all_live) {
        tf_ix_tile<IXKT>(Q, qrow, QS, W, IK, a, row, fm, fn, key0, sacc);
      } else if (any_live) {
        UNR for (uint kf = 0; kf < IXKT; ++kf)
          if (kf_live[kf]) tf_ix_tile<1u>(Q, qrow, QS, W, IK, a, row, fm, fn, key0 + 8u * kf, &sacc[kf]);
      }
    }
    if (!row_ok) continue;
    UNR for (uint kf = 0; kf < IXKT; ++kf)
      UNR for (uint e = 0; e < 2u; ++e) {
        const uint key = key0 + 8u * kf + fn + e;
        if (key >= last) continue;
        // keys a row reaches are still masked by the candidate blocks
        const bool live = key < visible && (!MASKED || CM[cm_base + key / CBS] != 0u);
#if TF_CTL == 4 // gate 2's control: one float past the LAST output, into the guard bytes
        if (row == a.rows - 1u && key == a.keys - 1u) S[size_t(a.rows) * a.out_stride] = 1.0f;
#endif
        S[size_t(row) * a.out_stride + key] = live ? sacc[kf][e] : -INFINITY; // model.py:566, 576 mask unreachable keys
      }
  }
}

[[kernel, max_total_threads_per_threadgroup(32 * IXR)]] void tf_dsv41_ix_scores(
    const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]], const device bfloat* W [[buffer(2)]],
    const device uchar* IK [[buffer(3)]], device float* S [[buffer(4)]], const device uchar* CM [[buffer(5)]],
    constant TfDsv41IxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (a.mask_stride == 0u) tf_ix_scores_run<false>(Q, QS, W, IK, S, CM, a, tg, sg, lane);
  else tf_ix_scores_run<true>(Q, QS, W, IK, S, CM, a, tg, sg, lane);
}

#define TF_IX_QPAD 129u // a head's floats in threadgroup memory: one more than ID, so 32 lanes read 32 banks

// A query row's head h, dim d: the nibble's value times its group's power of two (both exact in fp32).
static inline float tf_ix_q(const device uchar* Q, const device uchar* QS, const size_t at, const uint h, const uint d) {
  return tf_ix_flut[(Q[at + h * (ID / 2u) + (d >> 1)] >> (4u * (d & 1u))) & 0xFu] *
         tf_ix_e8m0(QS[at / QROW * QSROW + h * 4u + (d >> 5)]);
}

// A decode row's query, decoded once for the whole chunk (16 KiB), and its head weights.
struct TfIxDecShared {
  float qf[IH * TF_IX_QPAD];
  float wf[IH];
};

// Decode's few rows: eight simdgroups share a row's decoded query and score a key each in turn, the same bits as above.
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
    const device uchar* ks = ik + ID / 2u; // a key's row: 64 FP4 bytes then its 4 e8m0 scales
    const bool aligned = (ulong(ik) & 3u) == 0u;
    float p[4];
    for (uint q = 0; q < 4u; ++q) {
#if TF_CTL == 3 // gate 4's control: the group sums accumulated in half
      half h = 0.0h;
      if (aligned) {
        const device uint* ikw = (const device uint*)(ik + 16u * q);
        for (uint j = 0; j < 4u; ++j) {
          const uint w = ikw[j];
          UNR for (uint k = 0; k < 8u; ++k)
            h += half(qh[32u * q + 8u * j + k]) * half(tf_ix_flut[(w >> (4u * k)) & 0xFu]);
        }
      } else {
        for (uint i = 32u * q; i < 32u * q + 32u; ++i)
          h += half(qh[i]) * half(tf_ix_flut[(ik[i >> 1] >> (4u * (i & 1u))) & 0xFu]);
      }
      p[q] = float(h);
#else
      float acc = 0.0f;
      if (aligned) {
        const device uint* ikw = (const device uint*)(ik + 16u * q);
        for (uint j = 0; j < 4u; ++j) {
          const uint w = ikw[j];
          UNR for (uint k = 0; k < 8u; ++k)
            acc += qh[32u * q + 8u * j + k] * tf_ix_flut[(w >> (4u * k)) & 0xFu];
        }
      } else {
        for (uint i = 32u * q; i < 32u * q + 32u; ++i)
          acc += qh[i] * tf_ix_flut[(ik[i >> 1] >> (4u * (i & 1u))) & 0xFu];
      }
      p[q] = acc;
#endif
    }
    const float prod = ((p[0] * tf_ix_e8m0(ks[0])) + (p[1] * tf_ix_e8m0(ks[1]))) + ((p[2] * tf_ix_e8m0(ks[2])) + (p[3] * tf_ix_e8m0(ks[3])));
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

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_ix_scores_dec(TF_IX_DEC_ARGS,
                                                                              const device uchar* IK [[buffer(3)]]) {
  threadgroup TfIxDecShared sh;
  tf_ix_dec_row(Q, QS, W, IK, S, CM, a, tg, t, lane, sg, sgs, sh);
}

// Decode rows of several slots: row tg.y scores its slot's keys from its slot's first row on; control 6: slot 0's keys.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_ix_scores_dec_segs(
    TF_IX_DEC_ARGS, const device TfDsv41Seg* SG [[buffer(7)]], const device int* RS [[buffer(8)]]) {
  if (tg.y >= a.rows) return;
  const TfDsv41Seg s = SG[RS[tg.y]];
  if (tg.x * a.chunk >= s.nkeys) return; // past this slot's keys: the launch is as wide as its widest slot
  TfDsv41IxArgs b = a;
  b.rows = s.rows;
  b.keys = s.nkeys;
  b.start = s.start;
  const size_t r0 = s.base;
  threadgroup TfIxDecShared sh;
  const device uchar* ik = SG[TF_CTL == 6 ? 0 : RS[tg.y]].ikeys;
  tf_ix_dec_row(Q + r0 * QROW, QS + r0 * QSROW, W + r0 * a.w_stride, ik, S + r0 * a.out_stride, CM + r0 * a.mask_stride, b,
                uint2(tg.x, tg.y - s.base), t, lane, sg, sgs, sh);
}

#define TF_IX_R1_HPAD 36u // one dimension's 32 heads plus four: adjacent rows read apart banks

// A decode row's query as fp16 nibbles: transposed so a pair of heads is one aligned shared load.
struct TfIxR1Shared {
  half qh[ID * TF_IX_R1_HPAD];
  float qs[IH * 4u];
  float wf[IH];
  uchar ext[IH];
};

// The lane that holds row fm and columns fn/fn+1 of an 8x8 fragment (the score kernel's own lane map).
static inline uint tf_ix_r1_lane(const uint fm, const uint fn) {
  const uint q = (fm & 4u) | ((fn & 4u) >> 1u) | ((fm >> 1u) & 1u);
  const uint r = ((fm & 1u) << 1u) | ((fn >> 1u) & 1u);
  return 4u * q + r;
}

// One extreme query scale group, in decode's exact order: its fp16 nibbles times the group's power of two.
static inline float tf_ix_r1_ext_group(const threadgroup half* qh, const uint head, const device uchar* kp,
                                       const float qsg, const uint g) {
  float acc = 0.0f;
  _Pragma("clang loop unroll(disable)") for (uint i = 0u; i < 32u; ++i) {
    const uint d = 32u * g + i;
    const float qv = float(qh[d * TF_IX_R1_HPAD + head]) * qsg;
    acc += qv * tf_ix_flut[(kp[d >> 1] >> (4u * (d & 1u))) & 0xFu];
  }
  return acc;
}

// Keys M and heads N on MMA: 8 keys a tile, all 32 heads folded in order; a key tile's fp16 is decoded once.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_ix_scores_dec_r1(
    TF_IX_DEC_ARGS, const device uchar* IK [[buffer(3)]]) {
  if (tg.y != 0u) return;
  threadgroup TfIxR1Shared sh;
  const uint at = 0u;
  for (uint i = t; i < IH * ID; i += sgs * 32u) {
    const uint h = i / ID, d = i % ID;
    const uchar b = Q[at + h * (ID / 2u) + (d >> 1u)];
    sh.qh[d * TF_IX_R1_HPAD + h] = tf_ix_lut[(b >> (4u * (d & 1u))) & 0xFu];
  }
  if (t < IH) {
    uint ext = 0u;
    for (uint g = 0u; g < 4u; ++g) {
      const uint sb = QS[at / QROW * QSROW + t * 4u + g];
      sh.qs[t * 4u + g] = tf_ix_e8m0(sb);
      if (sb < 3u || sb > 243u) ext |= 1u << g;
    }
    sh.ext[t] = uchar(ext);
    sh.wf[t] = float(W[at / QROW * a.w_stride + t]) * a.w_scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint first = tg.x * a.chunk;
  const uint last = min(first + a.chunk, a.keys);
  if (first >= last) return;
  const uint visible = a.start / a.ratio; // row 0 reaches start / ratio (model.py:565, 568)
  const uint qid = lane / 4u;
  const uint fm = (qid & 4u) + ((lane / 2u) % 4u); // this lane's key row in the 8-key tile
  const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u; // this lane's head pair (two adjacent columns)
  const uint ntiles = (last - first + 7u) / 8u;
  for (uint tile = sg; tile < ntiles; tile += sgs) {
    const uint key0 = first + 8u * tile;
    const uint key = key0 + fm;
    const bool valid = key < last;
    const bool live = valid && key < visible && (a.mask_stride == 0u || CM[size_t(key) / CBS] != 0u);
    if (!simd_any(live)) {
      if (fn == 0u && valid) S[key] = -INFINITY;
      continue;
    }
    const uint key_idx = min(key, a.keys - 1u);
    const device uchar* ik = IK + size_t(key_idx) * a.ik_stride;
    const device uchar* ks = ik + ID / 2u;
    float sk[4];
    UNR for (uint g = 0u; g < 4u; ++g) sk[g] = tf_ix_e8m0(ks[g]);
    simdgroup_matrix<half, 8, 8> ak[16];
    UNR for (uint k = 0u; k < 16u; ++k) {
      const uchar b = ik[4u * k + (fn >> 1u)];
      ak[k].thread_elements()[0] = tf_ix_lut[b & 0xFu];
      ak[k].thread_elements()[1] = tf_ix_lut[b >> 4u];
    }
    float score = 0.0f;
    UNR for (uint n = 0u; n < 4u; ++n) {
      const uint hbase = 8u * n;
      simdgroup_matrix<float, 8, 8> acc[4];
      UNR for (uint g = 0u; g < 4u; ++g) acc[g] = simdgroup_matrix<float, 8, 8>(0.0f);
      UNR for (uint g = 0u; g < 4u; ++g)
        UNR for (uint kk = 0u; kk < 4u; ++kk) {
          const uint k = 4u * g + kk, dim = 8u * k + fm, h = hbase + fn;
          simdgroup_matrix<half, 8, 8> bq;
          bq.thread_elements()[0] = sh.qh[dim * TF_IX_R1_HPAD + h];
          bq.thread_elements()[1] = sh.qh[dim * TF_IX_R1_HPAD + h + 1u];
          simdgroup_multiply_accumulate(acc[g], ak[k], bq, acc[g]);
        }
      float term[2];
      UNR for (uint e = 0u; e < 2u; ++e) {
        const uint h = hbase + fn + e;
        float p[4];
        UNR for (uint g = 0u; g < 4u; ++g) {
          if ((sh.ext[h] & (1u << g)) != 0u) p[g] = tf_ix_r1_ext_group(sh.qh, h, ik, sh.qs[h * 4u + g], g);
          else p[g] = acc[g].thread_elements()[e] * sh.qs[h * 4u + g];
        }
        const float prod = ((p[0] * sk[0]) + (p[1] * sk[1])) + ((p[2] * sk[2]) + (p[3] * sk[3]));
        term[e] = tf_ix_relu(prod) * sh.wf[h];
      }
      UNR for (uint hp = 0u; hp < 4u; ++hp) {
        const uint src = tf_ix_r1_lane(fm, 2u * hp);
        score += simd_shuffle(term[0], ushort(src));
        score += simd_shuffle(term[1], ushort(src));
      }
    }
    if (fn == 0u && valid) S[key] = live ? score : -INFINITY;
  }
}
