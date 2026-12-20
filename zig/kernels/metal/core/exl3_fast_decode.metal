// Compensated-TwoSum mul1 SWAR decode: one 16-column tile a threadgroup, eight K-slices a simdgroup. Standalone.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_FAST_DECODE_CTL
#define TF_FAST_DECODE_CTL 0
#endif

#ifndef TF_FAST_DECODE_PLAIN_FP32
#define TF_FAST_DECODE_PLAIN_FP32 0
#endif

constant constexpr float kTfDecRotate = 0.08838834764831845f;

struct TfExl3FastDecodeArgs {
  uint k, n, rows, halves, su_signs;
  ulong x_stride, tile_k_stride, tile_n_stride;
};

struct TfDecWalk {
  uint w0, w1, w2, bit, shift, mask;
};

template <uint H>
inline TfDecWalk tf_dec_walk_init(uint lane) {
  constexpr uint TW = 4u * H, ring = 128u * H;
  const uint end = ((lane * 8u + 1u) * H - (H & 1u)) >> 1u;
  uint start = end + ring - 16u;
  if (start >= ring) start -= ring;
  TfDecWalk w;
  w.w0 = start >> 5u;
  w.bit = start & 31u;
  w.shift = (32u - w.bit) & 31u;
  w.mask = 0u - uint(w.bit != 0u);
  w.w1 = w.w0 + 1u; if (w.w1 >= TW) w.w1 -= TW;
  w.w2 = w.w0 + 2u; if (w.w2 >= TW) w.w2 -= TW;
  return w;
}

// A tile's walk words: aligned uint loads, or pairs of ushorts when the trellis is not 4-byte aligned.
template <uint H, bool Aligned4>
inline void tf_dec_load(const device uchar* ptr, TfDecWalk w,
                        thread uint& p0, thread uint& p1, thread uint& p2) {
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(ptr);
    p0 = q[w.w0]; p1 = q[w.w1]; p2 = (H <= 8u) ? 0u : q[w.w2];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
    p0 = uint(q[2u * w.w0]) | (uint(q[2u * w.w0 + 1u]) << 16u);
    p1 = uint(q[2u * w.w1]) | (uint(q[2u * w.w1 + 1u]) << 16u);
    p2 = (H <= 8u) ? 0u : (uint(q[2u * w.w2]) | (uint(q[2u * w.w2 + 1u]) << 16u));
  }
}

template <uint H>
inline void tf_dec_funnel(uint w0, uint w1, uint w2, TfDecWalk walk,
                          thread uint& c0, thread uint& c1) {
  if (H == 8u) {
    c0 = (w0 << 20u) | (w1 >> 12u);
    c1 = w1 << 20u;
  } else {
    c0 = (w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask);
    c1 = (H <= 8u) ? (w1 << walk.bit) : ((w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask));
  }
}

template <uint S, uint J>
inline ushort tf_dec_state(uint c0, uint c1) {
  constexpr uint bit = S * J;
  if (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  if (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}

inline float tf_dec_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_dec_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1; d < 32; d *= 2) {
    for (uint j = 0; j < 4; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline half2 tf_dec_mul1_pair(ushort sa, ushort sb) {
  const uint mul = TF_FAST_DECODE_CTL == 1 ? 0x83DCD12Eu : 0x83DCD12Du;
  const uint xa = uint(sa) * mul;
  const uint xb = uint(sb) * mul;
  const uint sa2 = (xa & 0x00FF00FFu) + ((xa >> 8u) & 0x00FF00FFu);
  const uint sb2 = (xb & 0x00FF00FFu) + ((xb >> 8u) & 0x00FF00FFu);
  const ushort2 ha = as_type<ushort2>(sa2);
  const ushort2 hb = as_type<ushort2>(sb2);
  const ushort2 t2 = ushort2(ha.x + ha.y, hb.x + hb.y);
  const half2 h2 = as_type<half2>(t2 | ushort2(0x6400u));
  return fma(h2, half2(as_type<half>(ushort(0x1EEEu))), half2(as_type<half>(ushort(0xC931u))));
}

// The row walk's compensated idiom (exl3_row_walk.metal): TwoSum on the rounded product, (hi, lo) kept.
inline void tf_dec_tsum(thread float2& hi, thread float2& lo, float2 p) {
  const float2 s = hi + p;
  const float2 v = s - hi;
  lo += (hi - (s - v)) + (p - v);
  hi = s;
}

inline void tf_dec_merge(thread float2& hi, thread float2& lo, float2 b_hi, float2 b_lo) {
  const float2 s = hi + b_hi;
  const float2 v = s - hi;
  lo += (hi - (s - v)) + (b_hi - v) + b_lo;
  hi = s;
}

// One slice pair normalised like tf_exl3_walk_store_sg: the sum and its own rounding.
inline float2 tf_dec_pair(float hi, float lo) {
  const float n = hi + lo, v = n - hi;
  return float2(n, (hi - (n - v)) + (lo - v));
}

// Plain FP32 mode: one FMA an accumulation, no TwoSum error terms anywhere; otherwise the exact idiom.
#if TF_FAST_DECODE_PLAIN_FP32
#define TF_DEC_LO_DECL(R)
#define TF_DEC_LO_INIT(r)
#define TF_DEC_LO_BIND(r)
#define TF_DEC_ACC(HI, LO, X, W) ((HI) = fma(float2(float(X)), (W), (HI)))
#define TF_DEC_MERGE(HI, LO, BHI, BLO) ((HI) += (BHI))
#define TF_DEC_PAIR(HI, LO) float2((HI), 0.0f)
#define TF_DEC_WARP_DECL
#define TF_DEC_WARP_ACC(HIGH, LOW, P) ((HIGH) += (P).x)
#define TF_DEC_WARP_TOTAL(HIGH, LOW) (HIGH)
inline float tf_dec_out_sum(float2 p0, float2 p1) { return p0.x + p1.x; }
#else
#define TF_DEC_LO_DECL(R) float2 l0[R], l1[R], l2[R], l3[R]
#define TF_DEC_LO_INIT(r) l0[r] = float2(0.0f); l1[r] = float2(0.0f); l2[r] = float2(0.0f); l3[r] = float2(0.0f)
#define TF_DEC_LO_BIND(r) float2 lo = l0[r]
#define TF_DEC_ACC(HI, LO, X, W) tf_dec_tsum((HI), (LO), float2(float(X)) * (W))
#define TF_DEC_MERGE(HI, LO, BHI, BLO) tf_dec_merge((HI), (LO), (BHI), (BLO))
#define TF_DEC_PAIR(HI, LO) tf_dec_pair((HI), (LO))
#define TF_DEC_WARP_DECL float low = 0.0f
#define TF_DEC_WARP_ACC(HIGH, LOW, P) \
  do { \
    const float next = (HIGH) + (P).x; \
    const float part = next - (HIGH); \
    (LOW) += ((HIGH) - (next - part)) + ((P).x - part) + (P).y; \
    (HIGH) = next; \
  } while (false)
#define TF_DEC_WARP_TOTAL(HIGH, LOW) ((HIGH) + (LOW))
inline float tf_dec_out_sum(float2 p0, float2 p1) {
  const float s0 = p0.x + p1.x, v0 = s0 - p0.x;
  return s0 + ((p0.x - (s0 - v0)) + (p1.x - v0) + p0.y + p1.y);
}
#endif

template <uint R, uint H, bool Aligned4>
inline void tf_dec_body(const device ushort* x, const device ushort* su, const device uchar* trellis,
                        device float* sums, constant TfExl3FastDecodeArgs& a,
                        threadgroup half* x_rot, threadgroup float2* red_buf,
                        uint lane, uint sg, uint3 tg) {
  constexpr uint S = H >> 1u;
  const uint nb = tg.x * 16u;
  const uint row0 = tg.y * R;
  const uint xoff = 2u * (lane & 3u);
  const uint h_blocks = a.k >> 7u;
  const uint hb0 = (h_blocks * sg) >> 3u, hb1 = (h_blocks * (sg + 1u)) >> 3u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  float2 a0[R], a1[R], a2[R], a3[R];
  TF_DEC_LO_DECL(R);
  for (uint r = 0; r < R; ++r) {
    a0[r] = float2(0.0f); a1[r] = float2(0.0f); a2[r] = float2(0.0f); a3[r] = float2(0.0f);
    TF_DEC_LO_INIT(r);
  }
  const TfDecWalk walk = tf_dec_walk_init<H>(lane);
  for (uint hb = hb0; hb < hb1; ++hb) {
    for (uint r = 0; r < R; ++r) {
      if (row0 + r < a.rows) {
        float v[4];
        for (uint j = 0; j < 4; ++j) {
          const uint k = (hb << 7u) + lane + 32u * j;
          v[j] = as_type<float>(uint(x[ulong(row0 + r) * a.x_stride + k]) << 16u) * tf_dec_scale(su, k, a.su_signs);
        }
        tf_dec_hadamard(v, lane);
        for (uint j = 0; j < 4; ++j) x_rot[(sg * R + r) * 128u + lane + 32u * j] = half(v[j] * kTfDecRotate);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint bb0 = hb << 3u, bb1 = bb0 + 8u;
    uint p0 = 0u, p1 = 0u, p2 = 0u;
    tf_dec_load<H, Aligned4>(base_n + ulong(bb0) * a.tile_k_stride, walk, p0, p1, p2);
    for (uint bb = bb0; bb < bb1; bb += 2u) {
      const uint a_w0 = p0, a_w1 = p1, a_w2 = p2;
      uint b_w0 = 0u, b_w1 = 0u, b_w2 = 0u;
      tf_dec_load<H, Aligned4>(base_n + ulong(bb + 1u) * a.tile_k_stride, walk, b_w0, b_w1, b_w2);
      if (bb + 2u < bb1) tf_dec_load<H, Aligned4>(base_n + ulong(bb + 2u) * a.tile_k_stride, walk, p0, p1, p2);
      uint a_c0, a_c1, b_c0, b_c1;
      tf_dec_funnel<H>(a_w0, a_w1, a_w2, walk, a_c0, a_c1);
      tf_dec_funnel<H>(b_w0, b_w1, b_w2, walk, b_c0, b_c1);
      const float2 a_w01 = float2(tf_dec_mul1_pair(tf_dec_state<S, 0>(a_c0, a_c1), tf_dec_state<S, 4>(a_c0, a_c1)));
      const float2 a_w23 = float2(tf_dec_mul1_pair(tf_dec_state<S, 1>(a_c0, a_c1), tf_dec_state<S, 5>(a_c0, a_c1)));
      const float2 a_w45 = float2(tf_dec_mul1_pair(tf_dec_state<S, 2>(a_c0, a_c1), tf_dec_state<S, 6>(a_c0, a_c1)));
      const float2 a_w67 = float2(tf_dec_mul1_pair(tf_dec_state<S, 3>(a_c0, a_c1), tf_dec_state<S, 7>(a_c0, a_c1)));
      const float2 b_w01 = float2(tf_dec_mul1_pair(tf_dec_state<S, 0>(b_c0, b_c1), tf_dec_state<S, 4>(b_c0, b_c1)));
      const float2 b_w23 = float2(tf_dec_mul1_pair(tf_dec_state<S, 1>(b_c0, b_c1), tf_dec_state<S, 5>(b_c0, b_c1)));
      const float2 b_w45 = float2(tf_dec_mul1_pair(tf_dec_state<S, 2>(b_c0, b_c1), tf_dec_state<S, 6>(b_c0, b_c1)));
      const float2 b_w67 = float2(tf_dec_mul1_pair(tf_dec_state<S, 3>(b_c0, b_c1), tf_dec_state<S, 7>(b_c0, b_c1)));
      const uint a_xb = (bb & 7u) << 4u, b_xb = ((bb + 1u) & 7u) << 4u;
      for (uint r = 0; r < R; ++r) {
        if (row0 + r < a.rows) {
          const threadgroup half* xr = x_rot + (sg * R + r) * 128u + a_xb + xoff;
          const half2 xa = *(const threadgroup half2*)xr;
          const half2 xh = *(const threadgroup half2*)(xr + 8u);
          TF_DEC_ACC(a0[r], l0[r], xa.x, a_w01);
          TF_DEC_ACC(a1[r], l1[r], xa.y, a_w23);
          TF_DEC_ACC(a2[r], l2[r], xh.x, a_w45);
          TF_DEC_ACC(a3[r], l3[r], xh.y, a_w67);
        }
      }
      for (uint r = 0; r < R; ++r) {
        if (row0 + r < a.rows) {
          const threadgroup half* xr = x_rot + (sg * R + r) * 128u + b_xb + xoff;
          const half2 xa = *(const threadgroup half2*)xr;
          const half2 xh = *(const threadgroup half2*)(xr + 8u);
          TF_DEC_ACC(a0[r], l0[r], xa.x, b_w01);
          TF_DEC_ACC(a1[r], l1[r], xa.y, b_w23);
          TF_DEC_ACC(a2[r], l2[r], xh.x, b_w45);
          TF_DEC_ACC(a3[r], l3[r], xh.y, b_w67);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < R; ++r) {
    if (row0 + r < a.rows) {
      float2 hi = a0[r]; TF_DEC_LO_BIND(r);
      TF_DEC_MERGE(hi, lo, a1[r], l1[r]);
      TF_DEC_MERGE(hi, lo, a2[r], l2[r]);
      TF_DEC_MERGE(hi, lo, a3[r], l3[r]);
      TF_DEC_MERGE(hi, lo, simd_shuffle_xor(hi, ushort(1)), simd_shuffle_xor(lo, ushort(1)));
      TF_DEC_MERGE(hi, lo, simd_shuffle_xor(hi, ushort(2)), simd_shuffle_xor(lo, ushort(2)));
      if ((lane & 3u) == 0u) {
        const uint c = lane >> 2u;
        red_buf[(sg * R + r) * 16u + c] = TF_DEC_PAIR(hi.x, lo.x);
        red_buf[(sg * R + r) * 16u + c + 8u] = TF_DEC_PAIR(hi.y, lo.y);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    for (uint r = 0; r < R; ++r) {
      if (row0 + r >= a.rows) break;
      float high = 0.0f; TF_DEC_WARP_DECL;
      for (uint w = 0; w < 8u; ++w) {
        const float2 p = red_buf[(w * R + r) * 16u + lane];
        TF_DEC_WARP_ACC(high, low, p);
      }
      sums[ulong(row0 + r) * a.n + nb + lane] = TF_DEC_WARP_TOTAL(high, low);
    }
  }
}

union TfDecStage1 { half x_rot[8 * 1 * 128]; float2 red_buf[8 * 1 * 16]; };
union TfDecStage2 { half x_rot[8 * 2 * 128]; float2 red_buf[8 * 2 * 16]; };
union TfDecStage4 { half x_rot[8 * 4 * 128]; float2 red_buf[8 * 4 * 16]; };
#if TF_FAST_DECODE_PLAIN_FP32
union TfDecStage8 { half x_rot[8 * 8 * 128]; float2 red_buf[8 * 8 * 16]; };
#endif

// One halves value: the aligned body when the trellis words are 4-byte aligned, else the ushort loads.
#define TF_DEC_DISPATCH(R, H)                                                              \
  if (a.halves == H##u) {                                                                   \
    if (aligned4) tf_dec_body<R, H##u, true>(x, su, trellis, sums, a, u.x_rot, u.red_buf, lane, sg, tg); \
    else tf_dec_body<R, H##u, false>(x, su, trellis, sums, a, u.x_rot, u.red_buf, lane, sg, tg); \
  }

#define DEFINE_TF_FAST_DECODE(NAME, R, STAGE)                                              \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
    const device ushort* x [[buffer(0)]],                                                  \
    const device ushort* su [[buffer(1)]],                                                 \
    const device uchar* trellis [[buffer(2)]],                                             \
    device float* sums [[buffer(3)]],                                                      \
    constant TfExl3FastDecodeArgs& a [[buffer(4)]],                                        \
    uint lane [[thread_index_in_simdgroup]],                                               \
    uint sg [[simdgroup_index_in_threadgroup]],                                            \
    uint3 tg [[threadgroup_position_in_grid]]) {                                           \
  threadgroup STAGE u;                                                                    \
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && \
                        ((a.tile_n_stride & 3u) == 0u);                                      \
  TF_DEC_DISPATCH(R, 4)                                                                  \
  else TF_DEC_DISPATCH(R, 6)                                                             \
  else TF_DEC_DISPATCH(R, 8)                                                             \
  else TF_DEC_DISPATCH(R, 10)                                                            \
  else TF_DEC_DISPATCH(R, 12)                                                            \
}

DEFINE_TF_FAST_DECODE(tf_exl3_fast_decode_r1, 1u, TfDecStage1)
DEFINE_TF_FAST_DECODE(tf_exl3_fast_decode_r2, 2u, TfDecStage2)
DEFINE_TF_FAST_DECODE(tf_exl3_fast_decode_r4, 4u, TfDecStage4)
#if TF_FAST_DECODE_PLAIN_FP32
DEFINE_TF_FAST_DECODE(tf_exl3_fast_decode_r8, 8u, TfDecStage8)
#endif

#undef TF_DEC_DISPATCH

// Fused 128-column decode: rotate_in, the mul1 SWAR walk and rotate_out in one launch, no device scratch.
struct TfExl3FastDecodeOutArgs {
  uint k, n, rows, halves, su_signs;
  uint sv_signs, has_bias, output_f32;
  ulong x_stride, y_stride, tile_k_stride, tile_n_stride;
};

union TfDecOutStage1 { half x_rot[2 * 8 * 1 * 128]; float2 red_buf[2 * 1 * 128]; };
union TfDecOutStage2 { half x_rot[2 * 8 * 2 * 128]; float2 red_buf[2 * 2 * 128]; };
union TfDecOutStage4 { half x_rot[2 * 8 * 4 * 128]; float2 red_buf[2 * 4 * 128]; };
#if TF_FAST_DECODE_PLAIN_FP32
union TfDecOutStage8 { half x_rot[2 * 4 * 8 * 128]; float2 red_buf[2 * 8 * 128]; };
#endif

inline ushort tf_dec_round_bf16(float x) {
  const uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

// One 128-column tile: K slices stage and walk their blocks, merge, then a simdgroup a row applies rotate_out.
template <uint R, uint H, bool Aligned4>
inline void tf_dec_out_body(const device ushort* x, const device ushort* su, const device uchar* trellis,
                            const device ushort* sv, const device half* bias, device uchar* y,
                            constant TfExl3FastDecodeOutArgs& a, threadgroup half* x_rot, threadgroup float2* red_buf,
                            uint lane, uint sg, uint3 tg) {
  constexpr uint batch = (R == 8u) ? 4u : 8u;
  const uint nb = tg.x * 128u;
  const uint row0 = tg.y * R;
  const uint k_sg = sg >> 3u, n_sg = sg & 7u;
  constexpr uint S = H >> 1u;
  const uint h_blocks = a.k >> 7u;
  const uint hb0 = (h_blocks * k_sg) >> 1u, hb1 = (h_blocks * (k_sg + 1u)) >> 1u;
  const uint max_slice = (h_blocks + 1u) >> 1u;
  // its K slice's batch: staged blocks of R rows, one block rotated by each of the n_sg simdgroups
  threadgroup half* stage = x_rot + (k_sg * batch) * R * 128u;
  const uint slot_r = k_sg * R;
  const device uchar* base_n = trellis + ulong((nb + n_sg * 16u) >> 4u) * a.tile_n_stride;
  const TfDecWalk walk = tf_dec_walk_init<H>(lane);
  const uint xoff = 2u * (lane & 3u);
  float2 a0[R], a1[R], a2[R], a3[R];
  TF_DEC_LO_DECL(R);
  for (uint r = 0; r < R; ++r) {
    a0[r] = float2(0.0f); a1[r] = float2(0.0f); a2[r] = float2(0.0f); a3[r] = float2(0.0f);
    TF_DEC_LO_INIT(r);
  }
  for (uint base = 0u; base < max_slice; base += batch) {
    const uint first = hb0 + base;
    const uint count = (first < hb1) ? min(batch, hb1 - first) : 0u;
    if (n_sg < count)
      for (uint r = 0u; r < R; ++r) {
        if (row0 + r < a.rows) {
          float v[4];
          for (uint j = 0; j < 4; ++j) {
            const uint k = ((first + n_sg) << 7u) + lane + 32u * j;
            v[j] = as_type<float>(uint(x[ulong(row0 + r) * a.x_stride + k]) << 16u) * tf_dec_scale(su, k, a.su_signs);
          }
          tf_dec_hadamard(v, lane);
          threadgroup half* dst = stage + (n_sg * R + r) * 128u;
          for (uint j = 0; j < 4; ++j) dst[lane + 32u * j] = half(v[j] * kTfDecRotate);
        }
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bb0 = first << 3u, bb1 = (first + count) << 3u;
    uint p0 = 0u, p1 = 0u, p2 = 0u;
    if (count != 0u) tf_dec_load<H, Aligned4>(base_n + ulong(bb0) * a.tile_k_stride, walk, p0, p1, p2);
    for (uint bb = bb0; bb < bb1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < bb1) tf_dec_load<H, Aligned4>(base_n + ulong(bb + 1u) * a.tile_k_stride, walk, p0, p1, p2);
      uint c0, c1; tf_dec_funnel<H>(w0, w1, w2, walk, c0, c1);
      const uint blk = (bb - bb0) >> 3u, xb = ((bb - bb0) & 7u) << 4u;
      for (uint r = 0; r < R; ++r) {
        if (row0 + r < a.rows) {
          const threadgroup half* xr = stage + (blk * R + r) * 128u + xb + xoff;
          const half2 xa = *(const threadgroup half2*)xr;
          const half2 xh = *(const threadgroup half2*)(xr + 8u);
          const float2 w01 = float2(tf_dec_mul1_pair(tf_dec_state<S, 0>(c0, c1), tf_dec_state<S, 4>(c0, c1)));
          const float2 w23 = float2(tf_dec_mul1_pair(tf_dec_state<S, 1>(c0, c1), tf_dec_state<S, 5>(c0, c1)));
          const float2 w45 = float2(tf_dec_mul1_pair(tf_dec_state<S, 2>(c0, c1), tf_dec_state<S, 6>(c0, c1)));
          const float2 w67 = float2(tf_dec_mul1_pair(tf_dec_state<S, 3>(c0, c1), tf_dec_state<S, 7>(c0, c1)));
          TF_DEC_ACC(a0[r], l0[r], xa.x, w01);
          TF_DEC_ACC(a1[r], l1[r], xa.y, w23);
          TF_DEC_ACC(a2[r], l2[r], xh.x, w45);
          TF_DEC_ACC(a3[r], l3[r], xh.y, w67);
        }
      }
    }
    if (base + batch < max_slice) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < R; ++r) {
    float2 hi = a0[r]; TF_DEC_LO_BIND(r);
    TF_DEC_MERGE(hi, lo, a1[r], l1[r]);
    TF_DEC_MERGE(hi, lo, a2[r], l2[r]);
    TF_DEC_MERGE(hi, lo, a3[r], l3[r]);
    TF_DEC_MERGE(hi, lo, simd_shuffle_xor(hi, ushort(1)), simd_shuffle_xor(lo, ushort(1)));
    TF_DEC_MERGE(hi, lo, simd_shuffle_xor(hi, ushort(2)), simd_shuffle_xor(lo, ushort(2)));
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u;
      red_buf[(slot_r + r) * 128u + n_sg * 16u + c] = TF_DEC_PAIR(hi.x, lo.x);
      red_buf[(slot_r + r) * 128u + n_sg * 16u + c + 8u] = TF_DEC_PAIR(hi.y, lo.y);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < R and row0 + sg < a.rows) {
    float v[4];
    for (uint j = 0; j < 4; ++j) {
      const uint col = lane + 32u * j;
      const float2 p0 = red_buf[sg * 128u + col], p1 = red_buf[(R + sg) * 128u + col];
      v[j] = tf_dec_out_sum(p0, p1);
    }
    tf_dec_hadamard(v, lane);
    for (uint j = 0; j < 4; ++j) {
      const uint col = nb + lane + 32u * j;
      float out = (v[j] * kTfDecRotate) * tf_dec_scale(sv, col, a.sv_signs);
      if (a.has_bias != 0u) out += float(bias[col]);
      const ulong at = ulong(row0 + sg) * a.y_stride + col;
      if (a.output_f32 != 0u) reinterpret_cast<device float*>(y)[at] = out;
      else reinterpret_cast<device ushort*>(y)[at] = tf_dec_round_bf16(out);
    }
  }
}

// One halves value: the aligned body when the trellis words are 4-byte aligned, else the ushort loads.
#define TF_DEC_OUT_DISPATCH(R, H)                                                              \
  if (a.halves == H##u) {                                                                      \
    if (aligned4) tf_dec_out_body<R, H##u, true>(x, su, trellis, sv, bias, y, a, u.x_rot, u.red_buf, lane, sg, tg); \
    else tf_dec_out_body<R, H##u, false>(x, su, trellis, sv, bias, y, a, u.x_rot, u.red_buf, lane, sg, tg); \
  }

#define DEFINE_TF_FAST_DECODE_OUT(NAME, R, STAGE)                                           \
[[kernel, max_total_threads_per_threadgroup(512)]] void NAME(                              \
    const device ushort* x [[buffer(0)]],                                                   \
    const device ushort* su [[buffer(1)]],                                                  \
    const device uchar* trellis [[buffer(2)]],                                              \
    const device ushort* sv [[buffer(3)]],                                                  \
    const device half* bias [[buffer(4)]],                                                  \
    device uchar* y [[buffer(5)]],                                                          \
    constant TfExl3FastDecodeOutArgs& a [[buffer(6)]],                                      \
    uint lane [[thread_index_in_simdgroup]],                                                \
    uint sg [[simdgroup_index_in_threadgroup]],                                             \
    uint3 tg [[threadgroup_position_in_grid]]) {                                            \
  threadgroup STAGE u;                                                                      \
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && \
                        ((a.tile_n_stride & 3u) == 0u);                                    \
  TF_DEC_OUT_DISPATCH(R, 4)                                                                 \
  else TF_DEC_OUT_DISPATCH(R, 6)                                                            \
  else TF_DEC_OUT_DISPATCH(R, 8)                                                            \
  else TF_DEC_OUT_DISPATCH(R, 10)                                                           \
  else TF_DEC_OUT_DISPATCH(R, 12)                                                           \
}

DEFINE_TF_FAST_DECODE_OUT(tf_exl3_fast_decode_out_r1, 1u, TfDecOutStage1)
DEFINE_TF_FAST_DECODE_OUT(tf_exl3_fast_decode_out_r2, 2u, TfDecOutStage2)
DEFINE_TF_FAST_DECODE_OUT(tf_exl3_fast_decode_out_r4, 4u, TfDecOutStage4)
#if TF_FAST_DECODE_PLAIN_FP32
DEFINE_TF_FAST_DECODE_OUT(tf_exl3_fast_decode_out_r8, 8u, TfDecOutStage8)
#endif

#undef TF_DEC_OUT_DISPATCH
