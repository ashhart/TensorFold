// DeepSeek V4.1 CSA2 sparse attention on pure Metal 3.2 simdgroup_matrix (M1-M5, single-pass and Split-K, ~10 KiB TG).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_SGMM_D 512u
#define TF_SGMM_WIN 128u
#define TF_SGMM_SEL 512u
#define TF_SGMM_GRP 8u
#define TF_SGMM_BLK 8u
#define TF_SGMM_SLICE 128u
#define TF_SGMM_STRIDE 136u
#define TF_SGMM_KV_PER_SG (TF_SGMM_BLK * TF_SGMM_STRIDE)
#define TF_SGMM_PART_STRIDE 514u
#define TF_SGMM_SEGS 8u
#define TF_SGMM_NEG (-1e30f)

struct TfAttnSgmmArgs {
  uint rows, heads;
  float scale;
  uint splits;
};

struct TfAttnSgmmMeta {
  int pos, wofs, wbase, cofs, ncomp, rope, wlo, p2;
};

// Non-bfloat threadgroup scratch (kept separate from flat threadgroup bfloat kv[] for M1/M2 metal-tt compatibility).
struct TfAttnSgmmScratch {
  float sc[4][TF_SGMM_GRP * TF_SGMM_BLK];
  float p_f[TF_SGMM_GRP * TF_SGMM_BLK];
  ulong koff[TF_SGMM_BLK];
  int ksrc[TF_SGMM_BLK];
  float m[TF_SGMM_GRP];
  float l[TF_SGMM_GRP];
  float corr[TF_SGMM_GRP];
  uint any_valid;
};

static_assert(sizeof(TfAttnSgmmArgs) == 16u, "TfAttnSgmmArgs ABI mismatch");
static_assert(sizeof(TfAttnSgmmMeta) == 32u, "TfAttnSgmmMeta ABI mismatch");
static_assert(sizeof(TfAttnSgmmScratch) == 1480u, "TfAttnSgmmScratch size mismatch");

inline float tf_sgmm_max(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : max(a, b);
}

// Keys per segment from the row's own key count; control 7 plants the launch's row count in the bounds.
inline uint tf_sgmm_per(uint total, uint rows) {
  if (total <= TF_SGMM_WIN) return total;
  const uint planted = rows <= 4u ? 8u : (rows <= 8u ? 4u : 1u);
  if (TF_CTL == 7) return (total + planted - 1u) / planted;
  return ((total + TF_SGMM_BLK * TF_SGMM_SEGS - 1u) / (TF_SGMM_BLK * TF_SGMM_SEGS)) * TF_SGMM_BLK;
}

struct TfSgmmFold {
  float m, l, f, g;
};

// One segment's max and row sum folded into the running pair, in segment order; the first live one is taken as is.
inline TfSgmmFold tf_sgmm_fold_head(float tm, float tl, float ms, float ls, bool first) {
  TfSgmmFold o;
  o.m = first ? ms : tf_sgmm_max(tm, ms);
  o.g = precise::exp(tm - o.m);
  o.f = precise::exp(ms - o.m);
  o.l = first ? ls : fma(ls, o.f, tl * o.g);
  return o;
}

inline float tf_sgmm_fold(float tot, float g, float part, float f, bool first) {
  return first ? part : fma(part, f, tot * g);
}

inline float tf_sgmm_bfloat_lo(uint pair) { return float(as_type<bfloat2>(pair).x); }
inline float tf_sgmm_bfloat_hi(uint pair) { return float(as_type<bfloat2>(pair).y); }

template <typename T, bool SPLIT>
inline void tf_attn_sgmm_row(const device uint4* Q, const device uint4* W, const device uint4* C,
                             const device int* I, const device TfAttnSgmmMeta* M, const device float* SK,
                             const device float* CS, device T* O, device float* PARTS, constant TfAttnSgmmArgs& a,
                             uint3 tg, uint sg, uint lane, threadgroup bfloat* kv_all,
                             threadgroup TfAttnSgmmScratch& sh) {
  const uint r = tg.x;
  const uint h0 = tg.y * TF_SGMM_GRP;
  if (r >= a.rows || h0 >= a.heads) return;
  const uint nh = min(TF_SGMM_GRP, a.heads - h0);
  const uint d0 = sg * TF_SGMM_SLICE;
  threadgroup bfloat* kv_sg = kv_all + sg * TF_SGMM_KV_PER_SG;

  const TfAttnSgmmMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_SGMM_WIN) + 1, 0), m.wlo);
  const uint win_cnt = m.pos >= win_lo ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = m.ncomp > 0 ? uint(m.ncomp) : 0u;
  const uint total = win_cnt + ncomp;
  // Segment bounds follow this row's own key count alone, so a row's bytes never depend on its launch.
  const uint per = tf_sgmm_per(total, a.rows);
  const bool multi = !SPLIT && total > per;
  const uint splits = SPLIT ? max(a.splits, 1u) : 1u;
  const uint split = SPLIT ? tg.z : 0u;
  const ulong base_head = (ulong(r) * splits + split) * a.heads + h0;
  if (SPLIT && split != 0u && split * per >= total) {
    if (sg == 0u && lane < nh) {
      device float* hp = PARTS + (base_head + lane) * TF_SGMM_PART_STRIDE;
      hp[0] = -INFINITY;
      hp[1] = 0.0f;
    }
    return;
  }

  // Lane coordinates inside an Apple simdgroup_matrix<float, 8, 8> tile: row fm (head), even column fn.
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

  // Load 8x128 BF16 Q slice once into 16 simdgroup_bfloat8x8 registers; tail head groups stage via kv_sg.
  simdgroup_bfloat8x8 qm[16];
  if (nh == TF_SGMM_GRP) {
    const device bfloat* qb = reinterpret_cast<const device bfloat*>(Q) + (ulong(r) * a.heads + h0) * TF_SGMM_D + d0;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_load(qm[c], qb + c * 8u, TF_SGMM_D);
    }
  } else {
    const uint hh_base = lane >> 4u;
    const uint d_u4_local = lane & 15u;
    const uint d_u4 = (d0 >> 3u) + d_u4_local;
    threadgroup uint4* qdst = reinterpret_cast<threadgroup uint4*>(kv_sg);
    for (uint step = 0u; step < 4u; ++step) {
      const uint hh = step * 2u + hh_base;
      const uint4 v = (hh < nh) ? Q[(ulong(r) * a.heads + h0 + hh) * (TF_SGMM_D / 8u) + d_u4] : uint4(0u);
      qdst[hh * (TF_SGMM_STRIDE / 8u) + d_u4_local] = v;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_load(qm[c], kv_sg + c * 8u, TF_SGMM_STRIDE);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_float8x8 acc[16], tot[16];
  _Pragma("clang loop unroll(full)")
  for (uint c = 0u; c < 16u; ++c) {
    tot[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  uint split_valid = 0u, folded = 0u;
  float tm = TF_SGMM_NEG, tl = 0.0f;
  const uint k_lane = lane >> 4u;
  const uint d_u4_local = lane & 15u;
  const uint d_u4 = (d0 >> 3u) + d_u4_local;
  threadgroup uint4* kv_dst = reinterpret_cast<threadgroup uint4*>(kv_sg);

  // A Split-K group runs its one segment; a single pass runs the row's segments in order and folds each.
  for (uint seg = split; seg == split || (multi && seg * per < total); ++seg) {
    const uint j_begin = seg * per;
    const uint j_end = min(total, j_begin + per);
    if (sg == 0u && lane < TF_SGMM_GRP) {
      sh.m[lane] = TF_SGMM_NEG;
      sh.l[lane] = 0.0f;
      sh.corr[lane] = 1.0f;
    }
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    split_valid = 0u;

    for (uint j0 = j_begin; j0 < j_end; j0 += TF_SGMM_BLK) {
      // 1. Warp 0 resolves up to 8 key addresses (window ring/linear or compressed pool).
      if (sg == 0u) {
        int src = -1;
        ulong off = 0ul;
        if (lane < TF_SGMM_BLK) {
          const uint slot = j0 + lane;
          if (slot < j_end) {
            if (slot < win_cnt) {
              if (!(TF_CTL == 2 && ncomp == 0u && slot == win_cnt - 1u)) {
                const int t = win_lo + int(slot);
                const uint wrow = uint(m.wofs + (m.wbase < 0 ? (t & int(TF_SGMM_WIN - 1u)) : (t - m.wbase)));
                src = 0;
                off = ulong(wrow) * (TF_SGMM_D / 8u);
              }
            } else {
              const uint j = slot - win_cnt;
              const int idx = I[ulong(r) * TF_SGMM_SEL + j];
              if (idx >= 0 && !(TF_CTL == 2 && j == ncomp - 1u)) {
                src = 1;
                off = ulong(uint(m.cofs + idx)) * (TF_SGMM_D / 8u);
              }
            }
          }
          sh.ksrc[lane] = src;
          sh.koff[lane] = off;
        }
        const bool any = simd_any(src >= 0);
        if (lane == 0u) sh.any_valid = any ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sh.any_valid == 0u) continue;
      split_valid = 1u;

      // 2. Each warp cooperatively loads 8 keys x 128 bfloat into its own bank-conflict-free kv_sg.
      _Pragma("clang loop unroll(full)")
      for (uint step = 0u; step < 4u; ++step) {
        const uint k = step * 2u + k_lane;
        const int s = sh.ksrc[k];
        const uint4 v = (s == 0) ? W[sh.koff[k] + d_u4] : (s == 1 ? C[sh.koff[k] + d_u4] : uint4(0u));
        kv_dst[k * (TF_SGMM_STRIDE / 8u) + d_u4_local] = v;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Hardware simdgroup_matrix S = Q (8x128) * K^T (128x8) -> 8x8 fp32 partial scores.
      simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint c = 0u; c < 16u; ++c) {
        simdgroup_bfloat8x8 mk0;
        simdgroup_load(mk0, kv_sg + c * 8u, TF_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm[c], mk0, s0);
  #if TF_CTL == 3
        s0.thread_elements()[0] = float(half(s0.thread_elements()[0]));
        s0.thread_elements()[1] = float(half(s0.thread_elements()[1]));
  #endif
      }
      simdgroup_store(s0, sh.sc[sg], TF_SGMM_BLK);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 4. Online fp32 softmax across warps 0..1 (4 heads x 8 keys per warp), NaN-preserving.
      if (sg < 2u) {
        const uint h_local = sg * 4u + (lane >> 3u);
        const uint k_idx = lane & 7u;
        const uint idx = h_local * TF_SGMM_BLK + k_idx;
        const float v = (sh.sc[0][idx] + sh.sc[1][idx]) + (sh.sc[2][idx] + sh.sc[3][idx]);
        bool ok = (sh.ksrc[k_idx] >= 0);
        float sc = ok ? (v * a.scale) : -INFINITY;
  #if TF_CTL == 1
        if (ok && isnan(sc)) {
          ok = false;
          sc = -INFINITY;
        }
  #endif
        float bmax = sc;
        bmax = tf_sgmm_max(bmax, simd_shuffle_xor(bmax, ushort(1)));
        bmax = tf_sgmm_max(bmax, simd_shuffle_xor(bmax, ushort(2)));
        bmax = tf_sgmm_max(bmax, simd_shuffle_xor(bmax, ushort(4)));
        const float old_m = sh.m[h_local];
        const float new_m = tf_sgmm_max(old_m, bmax);
        const float corr = isnan(new_m) ? NAN : (new_m > old_m ? precise::exp(old_m - new_m) : 1.0f);
        const float pp = ok ? precise::exp(sc - new_m) : 0.0f;
        float bsum = pp;
        bsum += simd_shuffle_xor(bsum, ushort(1));
        bsum += simd_shuffle_xor(bsum, ushort(2));
        bsum += simd_shuffle_xor(bsum, ushort(4));
        sh.p_f[idx] = pp;
        if (k_idx == 0u) {
          sh.m[h_local] = new_m;
          sh.l[h_local] = sh.l[h_local] * corr + bsum;
          sh.corr[h_local] = corr;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 5. Per-head in-register rescaling (strictly isolated per head fm: zero cross-head NaN/Inf bleed).
      {
        const float ch = sh.corr[fm];
        if (simd_any(ch != 1.0f)) {
          _Pragma("clang loop unroll(full)")
          for (uint c = 0u; c < 16u; ++c) {
            acc[c].thread_elements()[0] *= ch;
            acc[c].thread_elements()[1] *= ch;
          }
        }
      }

      // 6. Hardware simdgroup_matrix fp32 O += P (8x8) * V (8x128) reusing kv_sg with 0 bank conflicts.
      simdgroup_float8x8 pm0;
      simdgroup_load(pm0, sh.p_f, TF_SGMM_BLK);
      _Pragma("clang loop unroll(full)")
      for (uint c = 0u; c < 16u; ++c) {
        simdgroup_float8x8 mv0;
        const uint p0 = *(const threadgroup uint*)(kv_sg + fm * TF_SGMM_STRIDE + c * 8u + fn);
        mv0.thread_elements()[0] = tf_sgmm_bfloat_lo(p0);
        mv0.thread_elements()[1] = tf_sgmm_bfloat_hi(p0);
        simdgroup_multiply_accumulate(acc[c], pm0, mv0, acc[c]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!multi || split_valid == 0u) continue;
    // Fold the segment as the Split-K merge does: head h's lane keeps the totals, p_f and corr carry f and g.
    if (sg == 0u && lane < TF_SGMM_GRP) {
      const TfSgmmFold o = tf_sgmm_fold_head(tm, tl, sh.m[lane], sh.l[lane], folded == 0u);
      tm = o.m;
      tl = o.l;
      sh.p_f[lane] = o.f;
      sh.corr[lane] = o.g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const float f = sh.p_f[fm], g = sh.corr[fm];
      _Pragma("clang loop unroll(full)")
      for (uint c = 0u; c < 16u; ++c) {
        const float t0 = tot[c].thread_elements()[0], t1 = tot[c].thread_elements()[1];
        tot[c].thread_elements()[0] = tf_sgmm_fold(t0, g, acc[c].thread_elements()[0], f, folded == 0u);
        tot[c].thread_elements()[1] = tf_sgmm_fold(t1, g, acc[c].thread_elements()[1], f, folded == 0u);
      }
    }
    folded = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (multi) {
    if (sg == 0u && lane < TF_SGMM_GRP) {
      sh.m[lane] = tm;
      sh.l[lane] = tl;
    }
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      acc[c].thread_elements()[0] = tot[c].thread_elements()[0];
      acc[c].thread_elements()[1] = tot[c].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (SPLIT) {
    if (sg == 0u && lane < nh) {
      device float* hp = PARTS + (base_head + lane) * TF_SGMM_PART_STRIDE;
      hp[0] = split_valid != 0u ? sh.m[lane] : -INFINITY;
      hp[1] = split_valid != 0u ? sh.l[lane] : 0.0f;
    }
    if (split_valid != 0u && fm < nh) {
      device float* dst = PARTS + (base_head + fm) * TF_SGMM_PART_STRIDE + 2ul + d0;
      _Pragma("clang loop unroll(full)")
      for (uint c = 0u; c < 16u; ++c) {
        dst[c * 8u + fn] = acc[c].thread_elements()[0];
        dst[c * 8u + fn + 1u] = acc[c].thread_elements()[1];
      }
    }
    return;
  }

  // Single-split direct store: sink normalization and inverse RoPE on dims 448..511 (sg == 3, c >= 8).
  if (fm < nh) {
    const uint h = h0 + fm;
    const float mh = sh.m[fm];
    const float sink = SK[h];
    const float top = sink > mh ? sink : mh;
    const float af = precise::exp(mh - top);
    const float e = precise::exp(sink - top);
    const float den = fma(sh.l[fm], af, e);
    const device float* cs_row = CS + ulong(m.pos + m.rope) * 64ul;
    device T* obase = O + (ulong(r) * a.heads + h) * TF_SGMM_D + d0;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      float x0 = (acc[c].thread_elements()[0] * af) / den;
      float x1 = (acc[c].thread_elements()[1] * af) / den;
      if (sg == 3u && c >= 8u) {
        const uint pr = ((d0 + c * 8u + fn) - 448u) >> 1u;
        const float cc = cs_row[pr], sn = cs_row[32u + pr];
        const float ne = fma(x0, cc, x1 * sn);
        const float no = fma(x1, cc, -(x0 * sn));
        x0 = ne;
        x1 = no;
      }
      obase[c * 8u + fn] = T(x0);
      obase[c * 8u + fn + 1u] = T(x1);
    }
  }
  if (TF_CTL == 4 && r == 0u && h0 == 0u && sg == 0u && lane == 0u)
    O[ulong(a.rows) * a.heads * TF_SGMM_D] = T(1.0f);
}

#define TF_SGMM_ARGS                                                                                              \
  const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],  \
      const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],                            \
      const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],      \
      constant TfAttnSgmmArgs& a [[buffer(8)]]

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm(
    TF_SGMM_ARGS, uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  tf_attn_sgmm_row<T, false>(Q, W, C, I, M, SK, CS, O, nullptr, a, tg, sg, lane, kv, sh);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnSgmmMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device T* O [[buffer(7)]], constant TfAttnSgmmArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_sgmm_row<T, false>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O,
                             nullptr, a, tg, sg, lane, kv, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm_part(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]],
    constant TfAttnSgmmArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  tf_attn_sgmm_row<float, true>(Q, W, C, I, M, SK, CS, nullptr, PARTS, a, tg, sg, lane, kv, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm_part_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnSgmmMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]], constant TfAttnSgmmArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_sgmm_row<float, true>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS,
                                nullptr, PARTS, a, tg, sg, lane, kv, sh);
}

// Coalesced Split-K merge: Grid (rows, heads, 4), 32 threads; chunk 3 pair 1 maps dims 448..511 to RoPE pair lane.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_sgmm_merge(
    const device float* PARTS [[buffer(0)]], const device TfAttnSgmmMeta* M [[buffer(1)]],
    const device float* SK [[buffer(2)]], const device float* CS [[buffer(3)]], device T* O [[buffer(4)]],
    constant TfAttnSgmmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint h = tg.y;
  const uint chunk = tg.z;
  if (r >= a.rows || h >= a.heads || chunk >= 4u) return;
  const uint splits = max(a.splits, 1u);
  const uint d0 = chunk * 128u;
  const ulong row_base = ulong(r) * splits * a.heads;

  // The same in-order fold the single pass runs, so both launch forms give one row the same bytes.
  float m_max = TF_SGMM_NEG, l_tot = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  bool first = true;
  const uint off0 = 2u + d0 + 2u * lane;
  const uint off1 = off0 + 64u;
  for (uint sp = 0u; sp < splits; ++sp) {
    const device float* hp = PARTS + (row_base + ulong(sp) * a.heads + h) * TF_SGMM_PART_STRIDE;
    const float ms = hp[0];
    const float ls = hp[1];
    if (ms == -INFINITY && ls == 0.0f) continue;
    const TfSgmmFold o = tf_sgmm_fold_head(m_max, l_tot, ms, ls, first);
    a0 = tf_sgmm_fold(a0, o.g, hp[off0], o.f, first);
    a1 = tf_sgmm_fold(a1, o.g, hp[off0 + 1u], o.f, first);
    b0 = tf_sgmm_fold(b0, o.g, hp[off1], o.f, first);
    b1 = tf_sgmm_fold(b1, o.g, hp[off1 + 1u], o.f, first);
    m_max = o.m;
    l_tot = o.l;
    first = false;
  }

  const float sink = SK[h];
  const float top = sink > m_max ? sink : m_max;
  const float af = precise::exp(m_max - top);
  const float e = precise::exp(sink - top);
  const float den = fma(l_tot, af, e);

  const float x0 = (a0 * af) / den;
  const float x1 = (a1 * af) / den;
  float y0 = (b0 * af) / den;
  float y1 = (b1 * af) / den;
  if (chunk == 3u) {
    const TfAttnSgmmMeta m = M[r];
    const device float* cs_row = CS + ulong(m.pos + m.rope) * 64ul;
    const float cc = cs_row[lane], sn = cs_row[32u + lane];
    const float ne = fma(y0, cc, y1 * sn);
    const float no = fma(y1, cc, -(y0 * sn));
    y0 = ne;
    y1 = no;
  }
  device T* obase = O + (ulong(r) * a.heads + h) * TF_SGMM_D + d0;
  obase[2u * lane] = T(x0);
  obase[2u * lane + 1u] = T(x1);
  obase[64u + 2u * lane] = T(y0);
  obase[64u + 2u * lane + 1u] = T(y1);
  if (TF_CTL == 4 && r == 0u && h == 0u && chunk == 0u && lane == 0u)
    O[ulong(a.rows) * a.heads * TF_SGMM_D] = T(1.0f);
}

template [[host_name("tf_dsv41_attn_sgmm_f32")]] [[kernel]] decltype(tf_dsv41_attn_sgmm<float>) tf_dsv41_attn_sgmm<float>;
template [[host_name("tf_dsv41_attn_sgmm_bf16")]] [[kernel]] decltype(tf_dsv41_attn_sgmm<bfloat>) tf_dsv41_attn_sgmm<bfloat>;
template [[host_name("tf_dsv41_attn_sgmm_segs_bf16")]] [[kernel]] decltype(tf_dsv41_attn_sgmm_segs<bfloat>) tf_dsv41_attn_sgmm_segs<bfloat>;
template [[host_name("tf_dsv41_attn_sgmm_merge_f32")]] [[kernel]] decltype(tf_dsv41_attn_sgmm_merge<float>) tf_dsv41_attn_sgmm_merge<float>;
template [[host_name("tf_dsv41_attn_sgmm_merge_bf16")]] [[kernel]] decltype(tf_dsv41_attn_sgmm_merge<bfloat>) tf_dsv41_attn_sgmm_merge<bfloat>;
