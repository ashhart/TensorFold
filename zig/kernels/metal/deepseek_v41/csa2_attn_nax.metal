// DeepSeek V4.1 Metal 4 NAX CSA2 prompt and decode attention (16/32-head prompt, 16-head decode and Split-K).
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0
#endif
#define TF_ATTN_NAX_D 512u
#define TF_ATTN_NAX_WIN 128u
#define TF_ATTN_NAX_SEL 512u
#define TF_ATTN_NAX_PSTRIDE 514u

struct TfAttnNaxArgs {
  uint rows, heads;
  float scale;
  uint splits;
  uint oq_hpg;
};

struct TfAttnNaxMeta {
  int pos, wofs, wbase, cofs, ncomp, rope, wlo, p2;
};

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace tf_csa2_nax {
using namespace metal;
using namespace mpp::tensor_ops;

#define TF_NAX_UNROLL _Pragma("clang loop unroll(full)")
constant constexpr float NO_SCORE = -3.4028234663852886e38f;

template <typename T>
using frag = vec<T, 8>;

inline short2 frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T>
inline void frag_get(thread frag<T>& f, const device T* p, int ld, int r, int c, short2 home) {
  const device T* q = p + (r + home.y) * ld + (c + home.x);
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) f[e] = q[(e >> 2) * 8 * ld + (e & 3)];
}

template <typename O>
inline void frag_put(thread const frag<float>& f, device O* p, int ld, int r, int c, short2 home) {
  device O* q = p + (r + home.y) * ld + (c + home.x);
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) q[(e >> 2) * 8 * ld + (e & 3)] = O(f[e]);
}

template <bool TA, bool TB>
inline void mma_16x32(thread frag<float>& lo, thread frag<float>& hi,
                      thread const frag<bfloat>& a, thread const frag<bfloat>& b0,
                      thread const frag<bfloat>& b1) {
  constexpr auto shape = matmul2d_descriptor(
      16, 32, 16, TA, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>, float>();
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

inline float nax_max(float a, float b) { return (b != b || b > a) ? b : a; }

inline float row_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(1)));
  return max(v, simd_shuffle_xor(v, ushort(8)));
}

inline float row_sum(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  return v + simd_shuffle_xor(v, ushort(8));
}

inline const device bfloat* key_at(const device bfloat* W, const device bfloat* C, int k) {
  return (k >= 0) ? (C + ulong(k) * 512ul) : (W + ulong(max(-k - 2, 0)) * 512ul);
}

// Base arithmetic (BF16 p1 + BF16 p2 PV passes); bank-free partial[s][e][lane] and double-buffered keyrow.
inline void nax_accum(const device bfloat* Q_bf, const device bfloat* W_bf, const device bfloat* C_bf,
                      const device int* picks, TfAttnNaxMeta meta, uint row, uint h0, uint heads,
                      float scale, int j_start, int j_step, uint s, uint lane, bool load_keys,
                      threadgroup float (*partial)[16][32], threadgroup int (&keyrow)[2][32],
                      thread frag<float> (&acc)[4][2], thread float (&m)[2], thread float (&l)[2]) {
  const int lo = max(max(meta.pos - int(TF_ATTN_NAX_WIN) + 1, 0), meta.wlo);
  const int nwin = max(meta.pos - lo + 1, 0);
  const int nkeys = nwin + max(meta.ncomp, 0);
  const int d0 = int(s) * 128;
  const short2 home = frag_home(ushort(lane));

  frag<bfloat> q[8];
  TF_NAX_UNROLL for (short t = 0; t < 8; ++t) {
    frag_get(q[t], Q_bf + (ulong(row) * heads + h0) * 512ul + d0, 512, 0, 16 * t, home);
  }
  TF_NAX_UNROLL for (short c = 0; c < 4; ++c) acc[c][0] = acc[c][1] = frag<float>(0.0f);
  m[0] = m[1] = NO_SCORE;
  l[0] = l[1] = 0.0f;

  uint kbuf = 0u;
  for (int j0 = j_start; j0 < nkeys; j0 += j_step, kbuf ^= 1u) {
    if (load_keys) {
      const int j = j0 + int(lane);
      int k = -1;
      if (j < nwin) {
        const int t = lo + j;
        const int wrow = meta.wofs + (meta.wbase < 0 ? (t & int(TF_ATTN_NAX_WIN - 1u)) : (t - meta.wbase));
        k = -wrow - 2;
      } else if (j < nkeys) {
        const int iv = picks[j - nwin];
        k = (iv >= 0) ? (meta.cofs + iv) : -1;
      }
      keyrow[kbuf][lane] = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    frag<float> lo_s = frag<float>(0.0f), hi_s = frag<float>(0.0f);
    const device bfloat* kr[4];
    TF_NAX_UNROLL for (short i = 0; i < 4; ++i) {
      kr[i] = key_at(W_bf, C_bf, keyrow[kbuf][8 * i + home.y]) + d0 + home.x;
    }
    TF_NAX_UNROLL for (short t = 0; t < 8; ++t) {
      const frag<bfloat> b0 = frag<bfloat>(
          *reinterpret_cast<const device bfloat4*>(kr[0] + 16 * t),
          *reinterpret_cast<const device bfloat4*>(kr[1] + 16 * t));
      const frag<bfloat> b1 = frag<bfloat>(
          *reinterpret_cast<const device bfloat4*>(kr[2] + 16 * t),
          *reinterpret_cast<const device bfloat4*>(kr[3] + 16 * t));
      mma_16x32<false, true>(lo_s, hi_s, q[t], b0, b1);
    }
    TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
      const float v0 = (TF_CTL == 3 && fabs(lo_s[e]) > 65504.0f) ? copysign(INFINITY, lo_s[e]) : lo_s[e];
      const float v1 = (TF_CTL == 3 && fabs(hi_s[e]) > 65504.0f) ? copysign(INFINITY, hi_s[e]) : hi_s[e];
      partial[s][e][lane] = v0;
      partial[s][8 + e][lane] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[16];
    TF_NAX_UNROLL for (short i = 0; i < 16; ++i) {
      const float v = ((partial[0][i][lane] + partial[1][i][lane]) +
                       partial[2][i][lane]) + partial[3][i][lane];
      const int col = (i < 8 ? 0 : 16) + home.x + (i & 3);
      sc[i] = (keyrow[kbuf][col] != -1) ? (v * scale) : NO_SCORE;
    }

    float factor[2];
    TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
      float bmax = NO_SCORE;
      TF_NAX_UNROLL for (short i = 0; i < 4; ++i) bmax = max(bmax, max(sc[4 * h + i], sc[8 + 4 * h + i]));
      const float new_max = max(m[h], row_max(bmax));
      factor[h] = (m[h] > NO_SCORE) ? precise::exp(m[h] - new_max) : 0.0f;
      m[h] = new_max;
    }

    frag<bfloat> p1[2], p2[2];
    float bsum[2] = {0.0f, 0.0f};
    TF_NAX_UNROLL for (short i = 0; i < 16; ++i) {
      const short e = i & 7, h = e >> 2, kb = (i < 8) ? 0 : 1;
      const float p = !(sc[i] <= NO_SCORE) ? precise::exp(sc[i] - m[h]) : 0.0f;
      bsum[h] += p;
      const bfloat b1 = bfloat(p);
      p1[kb][e] = b1;
      p2[kb][e] = bfloat(p - float(b1));
    }
    TF_NAX_UNROLL for (short h = 0; h < 2; ++h) l[h] = l[h] * factor[h] + row_sum(bsum[h]);
    if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
      TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
        TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
          acc[c][0][e] *= factor[e >> 2];
          acc[c][1][e] *= factor[e >> 2];
        }
      }
    }

    TF_NAX_UNROLL for (short kb = 0; kb < 2; ++kb) {
      const device bfloat* va = key_at(W_bf, C_bf, keyrow[kbuf][16 * kb + home.y]) + d0 + home.x;
      const device bfloat* vb = key_at(W_bf, C_bf, keyrow[kbuf][16 * kb + home.y + 8]) + d0 + home.x;
      TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
        const frag<bfloat> v0 = frag<bfloat>(
            *reinterpret_cast<const device bfloat4*>(va + 32 * c),
            *reinterpret_cast<const device bfloat4*>(vb + 32 * c));
        const frag<bfloat> v1 = frag<bfloat>(
            *reinterpret_cast<const device bfloat4*>(va + 32 * c + 16),
            *reinterpret_cast<const device bfloat4*>(vb + 32 * c + 16));
        mma_16x32<false, false>(acc[c][0], acc[c][1], p1[kb], v0, v1);
        mma_16x32<false, false>(acc[c][0], acc[c][1], p2[kb], v0, v1);
      }
    }
  }
  TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
    if (!(l[h] == l[h])) m[h] = NAN;
  }
}

template <typename T>
inline void nax_store(thread const frag<float> (&acc)[4][2], thread const float (&m)[2],
                      thread const float (&l)[2], const device float* SK, const device float* CS,
                      device T* O, TfAttnNaxMeta meta, uint row, uint h0, uint heads, uint s, uint lane) {
  const short2 home = frag_home(ushort(lane));
  const int d0 = int(s) * 128;
  float scale_out[2];
  TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
    const float sk = SK[h0 + home.y + 8 * h];
    const float top = nax_max(sk, m[h]);
    const float af = (m[h] != m[h] || m[h] > NO_SCORE) ? precise::exp(m[h] - top) : 0.0f;
    const float es = precise::exp(sk - top);
    scale_out[h] = af / fma(l[h], af, es);
  }
  const device float* cs = CS + ulong(meta.pos + meta.rope) * 64ul;
  device T* obase = O + (ulong(row) * heads + h0) * 512ul + d0;
  TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
    TF_NAX_UNROLL for (short j = 0; j < 2; ++j) {
      frag<float> o = acc[c][j];
      TF_NAX_UNROLL for (short e = 0; e < 8; ++e) o[e] *= scale_out[e >> 2];
      if (s == 3u && c >= 2) {
        const int pr0 = (32 * c + 16 * j - 64 + home.x) >> 1;
        const float c0 = cs[pr0], s0 = cs[32 + pr0];
        const float c1 = cs[pr0 + 1], s1 = cs[33 + pr0];
        TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
          const short b = 4 * h;
          const float x0 = o[b], x1 = o[b + 1], x2 = o[b + 2], x3 = o[b + 3];
          o[b]     = fma(x0, c0,  x1 * s0);
          o[b + 1] = fma(x1, c0, -(x0 * s0));
          o[b + 2] = fma(x2, c1,  x3 * s1);
          o[b + 3] = fma(x3, c1, -(x2 * s1));
        }
      }
      frag_put(o, obase, 512, 0, 32 * c + 16 * j, home);
    }
  }
}
}  // namespace tf_csa2_nax

// 32-head prompt kernel (256 threads = 2 x 16-head 4-SG groups sharing one keyrow): per-head math as above.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_attn_pre_nax32(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uint4* C [[buffer(2)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace tf_csa2_nax;
  const uint row = tg.y, hg = sg >> 2u, s = sg & 3u, h0 = tg.x * 32u + hg * 16u;
  if (row >= a.rows || tg.x * 32u + 32u > a.heads) return;
  threadgroup float partial[2][4][16][32];
  threadgroup int keyrow[2][32];
  frag<float> acc[4][2];
  float m[2], l[2];
  const TfAttnNaxMeta meta = M[row];
  nax_accum(reinterpret_cast<const device bfloat*>(Q), reinterpret_cast<const device bfloat*>(W),
            reinterpret_cast<const device bfloat*>(C), I + ulong(row) * TF_ATTN_NAX_SEL, meta,
            row, h0, a.heads, a.scale, 0, 32, s, lane, sg == 0u, partial[hg], keyrow,
            acc, m, l);
  nax_store(acc, m, l, SK, CS, O, meta, row, h0, a.heads, s, lane);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_pre_nax(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uint4* C [[buffer(2)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace tf_csa2_nax;
  const uint row = tg.y, h0 = tg.x * 16u;
  if (row >= a.rows || h0 >= a.heads) return;
  threadgroup float partial[4][16][32];
  threadgroup int keyrow[2][32];
  frag<float> acc[4][2];
  float m[2], l[2];
  const TfAttnNaxMeta meta = M[row];
  nax_accum(reinterpret_cast<const device bfloat*>(Q), reinterpret_cast<const device bfloat*>(W),
            reinterpret_cast<const device bfloat*>(C), I + ulong(row) * TF_ATTN_NAX_SEL, meta,
            row, h0, a.heads, a.scale, 0, 32, s, lane, s == 0u, partial, keyrow,
            acc, m, l);
  nax_store(acc, m, l, SK, CS, O, meta, row, h0, a.heads, s, lane);
}

// Multi-slot decode over TfDsv41Seg table (16 heads x 512 dims per threadgroup).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_dec_nax_segs_bf16(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device bfloat* O [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace tf_csa2_nax;
  const uint row = tg.y, h0 = tg.x * 16u;
  if (row >= a.rows || h0 >= a.heads) return;
  const TfDsv41Seg seg = SG[RS[row]];
  threadgroup float partial[4][16][32];
  threadgroup int keyrow[2][32];
  frag<float> acc[4][2];
  float m[2], l[2];
  const TfAttnNaxMeta meta = M[row];
  nax_accum(reinterpret_cast<const device bfloat*>(Q), reinterpret_cast<const device bfloat*>(seg.window),
            reinterpret_cast<const device bfloat*>(seg.comp), I + ulong(row) * TF_ATTN_NAX_SEL, meta,
            row, h0, a.heads, a.scale, 0, 32, s, lane, s == 0u, partial, keyrow,
            acc, m, l);
  nax_store(acc, m, l, SK, CS, O, meta, row, h0, a.heads, s, lane);
}

// Split-K NAX decode partial pass (1..16 rows): grid = (heads/16, rows, splits).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_dec_nax_part(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uint4* C [[buffer(2)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], device float* PARTS [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace tf_csa2_nax;
  const uint row = tg.y, h0 = tg.x * 16u, sp = tg.z;
  if (row >= a.rows || h0 >= a.heads || sp >= a.splits) return;
  threadgroup float partial[4][16][32];
  threadgroup int keyrow[2][32];
  frag<float> acc[4][2];
  float m[2], l[2];
  const TfAttnNaxMeta meta = M[row];
  nax_accum(reinterpret_cast<const device bfloat*>(Q), reinterpret_cast<const device bfloat*>(W),
            reinterpret_cast<const device bfloat*>(C), I + ulong(row) * TF_ATTN_NAX_SEL, meta,
            row, h0, a.heads, a.scale, int(sp) * 32, int(a.splits) * 32, s, lane, s == 0u,
            partial, keyrow, acc, m, l);
  const short2 home = frag_home(ushort(lane));
  const int d0 = int(s) * 128;
  device float* pbase = PARTS + ((ulong(row) * a.splits + sp) * a.heads + h0) * TF_ATTN_NAX_PSTRIDE;
  TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
    TF_NAX_UNROLL for (short j = 0; j < 2; ++j) {
      frag_put(acc[c][j], pbase + d0, int(TF_ATTN_NAX_PSTRIDE), 0, 32 * c + 16 * j, home);
    }
  }
  if (s == 0u && home.x == 0) {
    pbase[ulong(home.y) * TF_ATTN_NAX_PSTRIDE + 512u] = m[0];
    pbase[ulong(home.y) * TF_ATTN_NAX_PSTRIDE + 513u] = l[0];
    pbase[ulong(home.y + 8) * TF_ATTN_NAX_PSTRIDE + 512u] = m[1];
    pbase[ulong(home.y + 8) * TF_ATTN_NAX_PSTRIDE + 513u] = l[1];
  }
}

// Split-K NAX multi-slot decode partial pass over TfDsv41Seg table: grid = (heads/16, rows, splits).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_dec_nax_part_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], device float* PARTS [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
    uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace tf_csa2_nax;
  const uint row = tg.y, h0 = tg.x * 16u, sp = tg.z;
  if (row >= a.rows || h0 >= a.heads || sp >= a.splits) return;
  const TfDsv41Seg seg = SG[RS[row]];
  threadgroup float partial[4][16][32];
  threadgroup int keyrow[2][32];
  frag<float> acc[4][2];
  float m[2], l[2];
  const TfAttnNaxMeta meta = M[row];
  nax_accum(reinterpret_cast<const device bfloat*>(Q), reinterpret_cast<const device bfloat*>(seg.window),
            reinterpret_cast<const device bfloat*>(seg.comp), I + ulong(row) * TF_ATTN_NAX_SEL, meta,
            row, h0, a.heads, a.scale, int(sp) * 32, int(a.splits) * 32, s, lane, s == 0u,
            partial, keyrow, acc, m, l);
  const short2 home = frag_home(ushort(lane));
  const int d0 = int(s) * 128;
  device float* pbase = PARTS + ((ulong(row) * a.splits + sp) * a.heads + h0) * TF_ATTN_NAX_PSTRIDE;
  TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
    TF_NAX_UNROLL for (short j = 0; j < 2; ++j) {
      frag_put(acc[c][j], pbase + d0, int(TF_ATTN_NAX_PSTRIDE), 0, 32 * c + 16 * j, home);
    }
  }
  if (s == 0u && home.x == 0) {
    pbase[ulong(home.y) * TF_ATTN_NAX_PSTRIDE + 512u] = m[0];
    pbase[ulong(home.y) * TF_ATTN_NAX_PSTRIDE + 513u] = l[0];
    pbase[ulong(home.y + 8) * TF_ATTN_NAX_PSTRIDE + 512u] = m[1];
    pbase[ulong(home.y + 8) * TF_ATTN_NAX_PSTRIDE + 513u] = l[1];
  }
}

// Split-K NAX decode merge + inverse RoPE + optional 0-ULP E4M3 act_quant: grid = (heads, rows, 1), 256T (2 dims/T).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_attn_dec_nax_merge_bf16(
    const device float* PARTS [[buffer(0)]], const device TfAttnNaxMeta* M [[buffer(1)]],
    const device float* SK [[buffer(2)]], const device float* CS [[buffer(3)]],
    device bfloat* O [[buffer(4)]], constant TfAttnNaxArgs& a [[buffer(5)]],
    device bfloat* OQ [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace tf_csa2_nax;
  const uint h = tg.x, row = tg.y;
  if (row >= a.rows || h >= a.heads || a.splits == 0u || a.splits > 16u) return;
  const ulong rbase = ulong(row) * a.splits * a.heads * TF_ATTN_NAX_PSTRIDE + ulong(h) * TF_ATTN_NAX_PSTRIDE;
  const ulong sstride = ulong(a.heads) * TF_ATTN_NAX_PSTRIDE;
  const uint sp_lim = (TF_CTL == 2 && a.splits > 1u) ? (a.splits - 1u) : a.splits;
  const float sk = SK[h];
  float gmax = sk;
  for (uint sp = 0u; sp < sp_lim; ++sp) {
    const float ms = PARTS[rbase + sp * sstride + 512u];
    if (TF_CTL == 1 && !isfinite(ms)) continue;
    gmax = (ms != ms || ms > gmax) ? ms : gmax;
  }
  float gl = precise::exp(sk - gmax);
  float wsp[16];
  for (uint sp = 0u; sp < sp_lim; ++sp) {
    const float ms = PARTS[rbase + sp * sstride + 512u];
    const float ls = PARTS[rbase + sp * sstride + 513u];
    const bool ok = (TF_CTL == 1) ? (isfinite(ms) && ms > NO_SCORE) : (ms != ms || ms > NO_SCORE);
    const float w = ok ? precise::exp(ms - gmax) : 0.0f;
    wsp[sp] = w;
    gl = fma(ls, w, gl);
  }
  const float inv_l = 1.0f / gl;
  const uint d0 = tid * 2u;
  float out0 = 0.0f, out1 = 0.0f;
  for (uint sp = 0u; sp < sp_lim; ++sp) {
    const float w = wsp[sp];
    if (w == 0.0f) continue;
    const float2 sv2 = *(const device float2*)(PARTS + rbase + sp * sstride + d0);
    const float sv0 = (TF_CTL == 1 && !isfinite(sv2.x)) ? 0.0f : sv2.x;
    const float sv1 = (TF_CTL == 1 && !isfinite(sv2.y)) ? 0.0f : sv2.y;
    const float r0 = fma(sv0, w, out0);
    const float r1 = fma(sv1, w, out1);
    if (TF_CTL == 3) {
      out0 = (fabs(r0) > 65504.0f) ? copysign(INFINITY, r0) : as_type<float>(as_type<uint>(r0) & 0xFFFFE000u);
      out1 = (fabs(r1) > 65504.0f) ? copysign(INFINITY, r1) : as_type<float>(as_type<uint>(r1) & 0xFFFFE000u);
    } else {
      out0 = r0;
      out1 = r1;
    }
  }
  out0 *= inv_l;
  out1 *= inv_l;
  if (d0 >= 448u) {
    const TfAttnNaxMeta meta = M[row];
    const device float* cs = CS + ulong(meta.pos + meta.rope) * 64ul;
    const uint pr = (d0 - 448u) >> 1u;
    const float c0 = cs[pr], s0 = cs[32u + pr];
    const float x0 = out0, x1 = out1;
    out0 = fma(x0, c0, x1 * s0);
    out1 = fma(x1, c0, -(x0 * s0));
  }
  if (a.oq_hpg == 0u) {
    *(device bfloat2*)(O + (ulong(row) * a.heads + h) * 512ul + d0) = bfloat2(float2(out0, out1));
    if (TF_CTL == 4 && row + 1u == a.rows && h + 1u == a.heads && tid == 255u) O[ulong(a.rows) * a.heads * 512ul] = bfloat(1.0f);
    return;
  }
  out0 = float(bfloat(out0));
  out1 = float(bfloat(out1));
  uint bad = (!isfinite(out0) || !isfinite(out1)) ? 1u : 0u;
  float mx = fmax(fabs(out0), fabs(out1));
  TF_NAX_UNROLL for (ushort mask = 1u; mask <= 8u; mask <<= 1u) {
    bad |= simd_shuffle_xor(bad, mask);
    mx = fmax(mx, simd_shuffle_xor(mx, mask));
  }
  if (bad != 0u) {
    out0 = NAN;
    out1 = NAN;
  } else {
    const float scaled = max(mx, 1e-4f) * (1.0f / 448.0f);
    const uint sb = as_type<uint>(scaled);
    const int e = int((sb >> 23) & 0xFFu) - 127 + ((sb & 0x7FFFFFu) != 0u ? 1 : 0);
    const float inv_s = as_type<float>(uint(127 - e) << 23);
    const float s_val = as_type<float>(uint(127 + e) << 23);
    float pair[2] = {out0, out1};
    TF_NAX_UNROLL for (uint k = 0u; k < 2u; ++k) {
      const float v = pair[k];
      const float av = min(fabs(v) * inv_s, 448.0f);
      uint bb = as_type<uint>(av);
      bb += 0x7FFFFu + ((bb >> 20) & 1u);
      const uint code = av < 0.015625f ? uint(rint(av * 512.0f)) : (((bb >> 23) - 120u) << 3) | ((bb >> 20) & 7u);
      const float q0 = select(float(code) * 0x1p-9f, as_type<float>((code + 960u) << 20), code >= 8u);
      const float q = q0 * s_val;
      pair[k] = signbit(v) ? -q : q;
    }
    out0 = pair[0];
    out1 = pair[1];
  }
  const uint hpg = a.oq_hpg;
  const bool pow2 = (hpg & (hpg - 1u)) == 0u;
  const uint gi = pow2 ? (h >> ctz(hpg)) : (h / hpg);
  const uint hi = pow2 ? (h & (hpg - 1u)) : (h % hpg);
  device bfloat* qdst = OQ + (ulong(gi) * a.rows + row) * (ulong(hpg) << 9u) + (ulong(hi) << 9u) + d0;
  *(device bfloat2*)(qdst) = bfloat2(float2(out0, out1));
  if (TF_CTL == 4 && row + 1u == a.rows && h + 1u == a.heads && tid == 255u) OQ[ulong(a.rows) * a.heads * 512ul] = bfloat(1.0f);
}

template [[host_name("tf_dsv41_attn_pre_nax_bf16")]] [[kernel]] decltype(tf_dsv41_attn_pre_nax<bfloat>) tf_dsv41_attn_pre_nax<bfloat>;
template [[host_name("tf_dsv41_attn_pre_nax_f32")]] [[kernel]] decltype(tf_dsv41_attn_pre_nax<float>) tf_dsv41_attn_pre_nax<float>;
template [[host_name("tf_dsv41_attn_pre_nax32_bf16")]] [[kernel]] decltype(tf_dsv41_attn_pre_nax32<bfloat>) tf_dsv41_attn_pre_nax32<bfloat>;
template [[host_name("tf_dsv41_attn_pre_nax32_f32")]] [[kernel]] decltype(tf_dsv41_attn_pre_nax32<float>) tf_dsv41_attn_pre_nax32<float>;
#endif
