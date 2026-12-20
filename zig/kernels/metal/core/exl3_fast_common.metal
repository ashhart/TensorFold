// Pure Metal 3.2 bandwidth-saturating EXL3 common types, bit-exact register mul1 decode, and funnel helpers.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define TF_FAST_UNROLL _Pragma("clang loop unroll(full)")

#ifndef TF_FAST_CTL
#define TF_FAST_CTL 0
#endif

struct TfExl3FastArgs {
  uint k, n, rows, halves;
  uint codebook, su_signs, sv_signs, has_bias;
  uint output_f32, input_ids, output_ids, routed;
  uint expert_id, repeat, indexed, experts, splits;
  ulong x_stride, y_stride, tile_k_stride, tile_n_stride;
};

struct TfExl3FastExpert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

static_assert(sizeof(TfExl3FastArgs) == 104, "TfExl3FastArgs ABI mismatch");
static_assert(sizeof(TfExl3FastExpert) == 72, "TfExl3FastExpert ABI mismatch");

inline float tf_fast_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_fast_hadamard(thread float (&v)[4], uint lane) {
  TF_FAST_UNROLL
  for (uint d = 1; d < 32; d *= 2) {
    TF_FAST_UNROLL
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

// Bit-exact register-only mul1 decode (verified 0/65536 mismatches vs FP32 oracle).
inline half tf_fast_mul1(ushort state) {
  const uint x = uint(state) * (TF_FAST_CTL == 1 ? 0x83DCD12Eu : 0x83DCD12Du);
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const half hs = as_type<half>(ushort((bs * 0x00010001u + 0x64000000u) >> 16u));
  return fma(hs, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

// Bit-exact register-only mcg decode: both FP16 terms and their FP32 sum are exact before the one FP16 rounding.
inline half tf_fast_mcg(ushort state) {
  const uint x = ((uint(state) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16u))));
}

template <bool Mul1>
inline half tf_fast_decode(ushort state, const device half* tab) {
  if (Mul1) return tf_fast_mul1(state);
  return tab[state];
}

// Routed decode by codebook: mul1 (2) and mcg (1) in registers, 3inst (0) from the table.
template <uint Book>
inline half tf_fast_decode_book(ushort state, const device half* tab) {
  if (Book == 2u) return tf_fast_mul1(state);
  if (Book == 1u) return tf_fast_mcg(state);
  return tab[state];
}

template <uint S, uint J>
inline ushort tf_fast_state(uint c0, uint c1) {
  constexpr uint bit = S * J;
  if (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  if (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}

template <uint H, uint J>
inline ushort tf_fast_state_h(uint c0, uint c1) {
  constexpr uint bit = (H == 5u) ? ((J * 5u + (J & 1u)) >> 1u) : ((H >> 1u) * J);
  if (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  if (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}

struct TfFastWalk {
  uint w0, w1, w2;
  uint bit, shift, mask;
};

template <uint H>
inline TfFastWalk tf_fast_walk_init(uint lane) {
  constexpr uint TW = 4u * H;
  constexpr uint ring = 128u * H;
  const uint p = lane * 8u;
  const uint end = ((p + 1u) * H - (H & 1u)) >> 1u;
  uint start = end + ring - 16u;
  if (start >= ring) start -= ring;
  TfFastWalk w;
  w.w0 = start >> 5u;
  w.bit = start & 31u;
  w.shift = (32u - w.bit) & 31u;
  w.mask = 0u - uint(w.bit != 0u);
  w.w1 = w.w0 + 1u; if (w.w1 >= TW) w.w1 -= TW;
  w.w2 = w.w0 + 2u; if (w.w2 >= TW) w.w2 -= TW;
  return w;
}

template <bool Two, bool Aligned4>
inline void tf_fast_load_words(const device uchar* ptr, TfFastWalk walk,
                               thread uint& p0, thread uint& p1, thread uint& p2) {
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(ptr);
    p0 = q[walk.w0];
    p1 = q[walk.w1];
    p2 = Two ? 0u : q[walk.w2];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
    p0 = uint(q[2u * walk.w0]) | (uint(q[2u * walk.w0 + 1u]) << 16u);
    p1 = uint(q[2u * walk.w1]) | (uint(q[2u * walk.w1 + 1u]) << 16u);
    p2 = Two ? 0u : (uint(q[2u * walk.w2]) | (uint(q[2u * walk.w2 + 1u]) << 16u));
  }
}

template <uint H>
inline void tf_fast_funnel(uint w0, uint w1, uint w2, TfFastWalk walk, thread uint& c0, thread uint& c1) {
  constexpr bool Two = (H <= 8u);
  if (H == 8u) {
    c0 = (w0 << 20u) | (w1 >> 12u);
    c1 = w1 << 20u;
  } else {
    c0 = (w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask);
    c1 = Two ? (w1 << walk.bit) : ((w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask));
  }
}

inline ushort tf_fast_general_state(const device ushort* tile, uint halves, uint p) {
  const uint ring = 128u * halves;
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  uint start = end + ring - 16u;
  if (start >= ring) start -= ring;
  const uint wi = start >> 5u, off = start & 31u;
  const uint lo = uint(tile[2u * wi]) | (uint(tile[2u * wi + 1u]) << 16u);
  if (off <= 16u) return ushort(lo >> (16u - off));
  const uint next = wi + 1u == 4u * halves ? 0u : wi + 1u;
  const uint hi = uint(tile[2u * next]) | (uint(tile[2u * next + 1u]) << 16u);
  return ushort((lo << (off - 16u)) | (hi >> (48u - off)));
}

inline float tf_fast_fma_step(float x, float w, float acc) {
  const float r = fma(x, w, acc);
  return TF_FAST_CTL == 3 ? float(half(r)) : r;
}

template <uint S, uint R, bool Mul1>
inline void tf_fast_accum_multi(uint c0, uint c1, const device half* tab,
                                const thread half2 (&xa)[R], const thread half2 (&xb)[R],
                                thread float (&acc0)[R], thread float (&acc1)[R]) {
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 0>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xa[r].x), v, acc0[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 1>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xa[r].y), v, acc0[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 2>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xb[r].x), v, acc0[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 3>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xb[r].y), v, acc0[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 4>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xa[r].x), v, acc1[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 5>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xa[r].y), v, acc1[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 6>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xb[r].x), v, acc1[r]); }
  { const float v = float(tf_fast_decode<Mul1>(tf_fast_state<S, 7>(c0, c1), tab)); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xb[r].y), v, acc1[r]); }
}

template <uint H, uint R>
inline void tf_fast_accum_multi_h_mul1(uint c0, uint c1,
                                       const thread half2 (&xa)[R], const thread half2 (&xb)[R],
                                       thread float (&acc0)[R], thread float (&acc1)[R]) {
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 0>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xa[r].x), v, acc0[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 1>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xa[r].y), v, acc0[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 2>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xb[r].x), v, acc0[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 3>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc0[r] = tf_fast_fma_step(float(xb[r].y), v, acc0[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 4>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xa[r].x), v, acc1[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 5>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xa[r].y), v, acc1[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 6>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xb[r].x), v, acc1[r]); }
  { const float v = float(tf_fast_mul1(tf_fast_state_h<H, 7>(c0, c1))); TF_FAST_UNROLL for (uint r = 0; r < R; ++r) acc1[r] = tf_fast_fma_step(float(xb[r].y), v, acc1[r]); }
}

template <uint H, uint Book>
inline void tf_fast_accum_scalar8(uint c0, uint c1, half2 xa, half2 xb,
                                  const device half* tab, thread float (&a)[8]) {
  a[0] = tf_fast_fma_step(float(xa.x), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 0>(c0, c1), tab)), a[0]);
  a[1] = tf_fast_fma_step(float(xa.y), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 1>(c0, c1), tab)), a[1]);
  a[2] = tf_fast_fma_step(float(xb.x), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 2>(c0, c1), tab)), a[2]);
  a[3] = tf_fast_fma_step(float(xb.y), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 3>(c0, c1), tab)), a[3]);
  a[4] = tf_fast_fma_step(float(xa.x), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 4>(c0, c1), tab)), a[4]);
  a[5] = tf_fast_fma_step(float(xa.y), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 5>(c0, c1), tab)), a[5]);
  a[6] = tf_fast_fma_step(float(xb.x), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 6>(c0, c1), tab)), a[6]);
  a[7] = tf_fast_fma_step(float(xb.y), float(tf_fast_decode_book<Book>(tf_fast_state_h<H, 7>(c0, c1), tab)), a[7]);
}

template <uint H, uint R>
inline void tf_fast_accum_scalar8_multi(uint c0, uint c1,
                                        const thread half2 (&xa)[R], const thread half2 (&xb)[R],
                                        thread float (&a)[R][8]) {
  const float wv0 = float(tf_fast_mul1(tf_fast_state_h<H, 0>(c0, c1)));
  const float wv1 = float(tf_fast_mul1(tf_fast_state_h<H, 1>(c0, c1)));
  const float wv2 = float(tf_fast_mul1(tf_fast_state_h<H, 2>(c0, c1)));
  const float wv3 = float(tf_fast_mul1(tf_fast_state_h<H, 3>(c0, c1)));
  const float wv4 = float(tf_fast_mul1(tf_fast_state_h<H, 4>(c0, c1)));
  const float wv5 = float(tf_fast_mul1(tf_fast_state_h<H, 5>(c0, c1)));
  const float wv6 = float(tf_fast_mul1(tf_fast_state_h<H, 6>(c0, c1)));
  const float wv7 = float(tf_fast_mul1(tf_fast_state_h<H, 7>(c0, c1)));
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    a[r][0] = tf_fast_fma_step(float(xa[r].x), wv0, a[r][0]);
    a[r][1] = tf_fast_fma_step(float(xa[r].y), wv1, a[r][1]);
    a[r][2] = tf_fast_fma_step(float(xb[r].x), wv2, a[r][2]);
    a[r][3] = tf_fast_fma_step(float(xb[r].y), wv3, a[r][3]);
    a[r][4] = tf_fast_fma_step(float(xa[r].x), wv4, a[r][4]);
    a[r][5] = tf_fast_fma_step(float(xa[r].y), wv5, a[r][5]);
    a[r][6] = tf_fast_fma_step(float(xb[r].x), wv6, a[r][6]);
    a[r][7] = tf_fast_fma_step(float(xb[r].y), wv7, a[r][7]);
  }
}
