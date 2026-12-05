// TensorFold TFQ3 (v3: 3-, 4-, and 5-bit 2D-AffineCoset/half4 + 2D FWHT-128)
// Universal Apple Silicon (M1-M5, Metal 3.1+) Inference Kernels.
//
// Compatible byte-for-byte with cross-platform TFQ3 checkpoints (`pw_v3_tables.bin` + `.tffpw` TFPN/TFPW).
//   - tfq3_fwht_x                  : X_rot = H_128 @ (X * D_R)  (bfloat -> half)
//   - tfq3_fwht_y                  : OUT = D_L @ H_128 @ sum_kp(YR[kp]) (+ optional residual add)
//   - tfq3_dec_fused{1,2,4}_{3,4,5}b : Single-dispatch fused decode + in-TG inverse FWHT-128 (+ add_res)
//   - tfq3_dec_2dsk8_{1,2,4}_{3,4,5}b: Zero-SRAM 2D split-K=8 decode (reduced by tfq3_fwht_y)
//   - tfq3_prefill_{3,4,5}b        : Multi-row simdgroup_matrix prefill + in-TG inverse FWHT-128 (+ add_res)
#include <metal_stdlib>
using namespace metal;

#define TFQ3_UNROLL _Pragma("clang loop unroll(full)")

inline short2 tfq3_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

struct Tfq3Dims {
  uint rows;
  uint n;
  uint k;
  uint ldx;
  uint ldo;
  uint sr_split;
  uint ksplit;
  uint add_res;
};

struct Tfq3Tables {
  uint magic;
  uint version;
  float a3, b3, a4, b4, a5, b5;
  uint pad0[8];
  uint lut3[256];
  uint lut4[1024];
  uint lut5[1024];
  half4 c64_3[64];
  half4 c64_4[64];
  half4 c64_5[64];
};

inline float tfq3_sgn(uint seed, uint i) {
  uint h = (seed ^ i) * 2654435761u;
  return ((h >> 31) & 1u) ? -1.0f : 1.0f;
}

inline uint tfq3_sr0(uint r0, uint sr_split) {
  return (sr_split != 0u && r0 >= sr_split) ? (r0 - sr_split) : r0;
}

inline void tfq3_fwht128_simd4(thread float4& v, ushort lane) {
  TFQ3_UNROLL
  for (ushort d = 1; d <= 16; d <<= 1) {
    float4 o = simd_shuffle_xor(v, d);
    v = ((lane & d) == 0u) ? (v + o) : (o - v);
  }
  float a0 = v.x + v.y, b0 = v.x - v.y;
  float a1 = v.z + v.w, b1 = v.z - v.w;
  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

inline void tfq3_store_out4(device bfloat* dst, ushort lane, float4 v, uint sr0, uint add_res) {
  const float y0 = v.x * tfq3_sgn(0x9E3779B9u, sr0 + lane +  0u);
  const float y1 = v.y * tfq3_sgn(0x9E3779B9u, sr0 + lane + 32u);
  const float y2 = v.z * tfq3_sgn(0x9E3779B9u, sr0 + lane + 64u);
  const float y3 = v.w * tfq3_sgn(0x9E3779B9u, sr0 + lane + 96u);
  if (add_res != 0u) {
    dst[lane +  0u] = bfloat(float(dst[lane +  0u]) + y0);
    dst[lane + 32u] = bfloat(float(dst[lane + 32u]) + y1);
    dst[lane + 64u] = bfloat(float(dst[lane + 64u]) + y2);
    dst[lane + 96u] = bfloat(float(dst[lane + 96u]) + y3);
  } else {
    dst[lane +  0u] = bfloat(y0);
    dst[lane + 32u] = bfloat(y1);
    dst[lane + 64u] = bfloat(y2);
    dst[lane + 96u] = bfloat(y3);
  }
}

kernel void tfq3_fwht_x(
    const device bfloat* X   [[buffer(0)]],
    device half* X_rot       [[buffer(1)]],
    constant Tfq3Dims& d     [[buffer(2)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint row = gid.y, c0 = gid.x * 128u;
  const device bfloat* src = X + ulong(row) * ulong(d.ldx) + c0;
  float4 v;
  v.x = float(src[lane +  0u]) * tfq3_sgn(0x12345678u, c0 + lane +  0u);
  v.y = float(src[lane + 32u]) * tfq3_sgn(0x12345678u, c0 + lane + 32u);
  v.z = float(src[lane + 64u]) * tfq3_sgn(0x12345678u, c0 + lane + 64u);
  v.w = float(src[lane + 96u]) * tfq3_sgn(0x12345678u, c0 + lane + 96u);
  tfq3_fwht128_simd4(v, lane);
  device half* dst = X_rot + ulong(row) * ulong(d.k) + c0;
  dst[lane +  0u] = half(v.x); dst[lane + 32u] = half(v.y);
  dst[lane + 64u] = half(v.z); dst[lane + 96u] = half(v.w);
}

kernel void tfq3_fwht_y(
    const device float* YR   [[buffer(0)]],
    device bfloat* OUT       [[buffer(1)]],
    constant Tfq3Dims& d     [[buffer(2)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint row = gid.y, r0 = gid.x * 128u;
  float4 v = float4(0.0f);
  uint ks = metal::max(1u, d.ksplit);
  for (uint kp = 0u; kp < ks; ++kp) {
    const device float* src = YR + (ulong(kp) * ulong(d.rows) + ulong(row)) * ulong(d.n) + r0;
    v += float4(src[lane], src[lane + 32u], src[lane + 64u], src[lane + 96u]);
  }
  tfq3_fwht128_simd4(v, lane);
  uint sr0 = tfq3_sr0(r0, d.sr_split);
  device bfloat* dst = OUT + ulong(row) * ulong(d.ldo) + r0;
  tfq3_store_out4(dst, lane, v, sr0, d.add_res);
}

inline void tfq3_q8_4b(thread uint& st, uint wc, constant Tfq3Tables* T, thread half4& q0, thread half4& q1) {
  uint s0 = st;
  uint h0 = s0 * 0x9E3779B1u;
  uint h1 = ((s0 <<  8) | (wc >> 24)) * 0x9E3779B1u;
  uint h2 = ((s0 << 16) | (wc >> 16)) * 0x9E3779B1u;
  uint h3 = ((s0 << 24) | (wc >>  8)) * 0x9E3779B1u;
  st = wc;
  half4 c0 = T->c64_4[(h0 >> 16) & 63u], c2 = T->c64_4[(h2 >> 16) & 63u];
  q0 = fma(half4(as_type<half2>(T->lut4[(((wc >> 24)        << 2) ^ (h0 >> 22)) & 1023u]),
                 as_type<half2>(T->lut4[((((wc >> 16) & 255u) << 2) ^ (h1 >> 22)) & 1023u])), c0.xyxy, c0.zwzw);
  q1 = fma(half4(as_type<half2>(T->lut4[((((wc >>  8) & 255u) << 2) ^ (h2 >> 22)) & 1023u]),
                 as_type<half2>(T->lut4[((( wc        & 255u) << 2) ^ (h3 >> 22)) & 1023u])), c2.xyxy, c2.zwzw);
}

inline void tfq3_q8_3b(thread uint& st, uint m24, constant Tfq3Tables* T, thread half4& q0, thread half4& q1) {
  uint s0 = st;
  uint h0 = s0 * 0x9E3779B1u;
  uint h1 = ((s0 <<  6) | (m24 >> 18)) * 0x9E3779B1u;
  uint h2 = ((s0 << 12) | (m24 >> 12)) * 0x9E3779B1u;
  uint h3 = ((s0 << 18) | (m24 >>  6)) * 0x9E3779B1u;
  st = (s0 << 24) | m24;
  half4 c0 = T->c64_3[(h0 >> 16) & 63u], c2 = T->c64_3[(h2 >> 16) & 63u];
  q0 = fma(half4(as_type<half2>(T->lut3[(((m24 >> 16) & 0xFCu) ^ (h0 >> 24)) & 255u]),
                 as_type<half2>(T->lut3[(((m24 >> 10) & 0xFCu) ^ (h1 >> 24)) & 255u])), c0.xyxy, c0.zwzw);
  q1 = fma(half4(as_type<half2>(T->lut3[(((m24 >>  4) & 0xFCu) ^ (h2 >> 24)) & 255u]),
                 as_type<half2>(T->lut3[(((m24 <<  2) & 0xFCu) ^ (h3 >> 24)) & 255u])), c2.xyxy, c2.zwzw);
}

inline void tfq3_q8_5b(thread uint& st, uint hi8, uint lo32, constant Tfq3Tables* T, thread half4& q0, thread half4& q1) {
  uint s0 = st;
  uint b0 = ((hi8 << 2) | (lo32 >> 30)) & 1023u;
  uint b1 = (lo32 >> 20) & 1023u;
  uint b2 = (lo32 >> 10) & 1023u;
  uint b3 =  lo32        & 1023u;
  uint h0 = s0 * 0x9E3779B1u;
  uint h1 = ((s0 << 10) | b0) * 0x9E3779B1u;
  uint h2 = ((s0 << 20) | (hi8 << 12) | (lo32 >> 20)) * 0x9E3779B1u;
  uint h3 = ((s0 << 30) | (hi8 << 22) | (lo32 >> 10)) * 0x9E3779B1u;
  st = lo32;
  half4 c0 = T->c64_5[(h0 >> 16) & 63u], c2 = T->c64_5[(h2 >> 16) & 63u];
  q0 = fma(half4(as_type<half2>(T->lut5[(b0 ^ (h0 >> 22)) & 1023u]),
                 as_type<half2>(T->lut5[(b1 ^ (h1 >> 22)) & 1023u])), c0.xyxy, c0.zwzw);
  q1 = fma(half4(as_type<half2>(T->lut5[(b2 ^ (h2 >> 22)) & 1023u]),
                 as_type<half2>(T->lut5[(b3 ^ (h3 >> 22)) & 1023u])), c2.xyxy, c2.zwzw);
}

template <uint BITS>
inline uint tfq3_init_st(const device uint* w_base, uint bc0, ushort lane) {
  if (bc0 == 0u) return 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  if constexpr (BITS == 4u) return ((const device uint4*)w_base)[(ulong(bc0) * 2ul - 1ul) * 32ul + lane].w;
  return w_base[(ulong(bc0) * (BITS * 2u) - 1ul) * 32ul + lane];
}

inline float tfq3_h4sum(half4 p) { return (float(p.x) + float(p.y)) + (float(p.z) + float(p.w)); }
struct Tfq3H2 { half4 x, y; };
struct Tfq3H4 { half4 x, y, z, w; };
#define TFQ3_DOT1(Q0, Q1, X, CB, BA0, BA1) { \
  half4 xv = *(const device half4*)((X) + (CB)); \
  (BA0) = fma((Q0), xv, (BA0)); (BA1) = fma((Q1), xv, (BA1)); }
#define TFQ3_DOT2(Q0, Q1, X0, X1, CB, BA0, BA1) { \
  { half4 xv = *(const device half4*)((X0) + (CB)); (BA0).x = fma((Q0), xv, (BA0).x); (BA1).x = fma((Q1), xv, (BA1).x); } \
  { half4 xv = *(const device half4*)((X1) + (CB)); (BA0).y = fma((Q0), xv, (BA0).y); (BA1).y = fma((Q1), xv, (BA1).y); } }
#define TFQ3_DOT4(Q0, Q1, X0, X1, X2, X3, CB, BA0, BA1) { \
  { half4 xv = *(const device half4*)((X0) + (CB)); (BA0).x = fma((Q0), xv, (BA0).x); (BA1).x = fma((Q1), xv, (BA1).x); } \
  { half4 xv = *(const device half4*)((X1) + (CB)); (BA0).y = fma((Q0), xv, (BA0).y); (BA1).y = fma((Q1), xv, (BA1).y); } \
  { half4 xv = *(const device half4*)((X2) + (CB)); (BA0).z = fma((Q0), xv, (BA0).z); (BA1).z = fma((Q1), xv, (BA1).z); } \
  { half4 xv = *(const device half4*)((X3) + (CB)); (BA0).w = fma((Q0), xv, (BA0).w); (BA1).w = fma((Q1), xv, (BA1).w); } }
inline float  tfq3_fin(half4  a) { return tfq3_h4sum(a); }
inline float2 tfq3_fin(Tfq3H2 a) { return float2(tfq3_h4sum(a.x), tfq3_h4sum(a.y)); }
inline float4 tfq3_fin(Tfq3H4 a) { return float4(tfq3_h4sum(a.x), tfq3_h4sum(a.y), tfq3_h4sum(a.z), tfq3_h4sum(a.w)); }

template <uint BITS>
inline void tfq3_mv_range1(
    const device uint* w_base, const device half* sc_base, uint bc0, uint bc1,
    constant Tfq3Tables* T, const device half* X_r, ushort lane, short2 home,
    thread float& acc0, thread float& acc1
) {
  uint st = tfq3_init_st<BITS>(w_base, bc0, lane);
  acc0 = 0.0f; acc1 = 0.0f;
  if constexpr (BITS == 4u) {
    const device uint4* w4 = (const device uint4*)w_base;
    for (uint bc = bc0; bc < bc1; ++bc) {
      half4 ba0 = half4(0.0h), ba1 = half4(0.0h);
      uint4 v = w4[(bc * 2u + 0u) * 32u + lane];
      uint cb = (bc << 7) + uint(home.x);
      half4 q0, q1;
      tfq3_q8_4b(st, v.x, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +   0u, ba0, ba1);
      tfq3_q8_4b(st, v.y, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  16u, ba0, ba1);
      tfq3_q8_4b(st, v.z, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  32u, ba0, ba1);
      tfq3_q8_4b(st, v.w, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  48u, ba0, ba1);
      v = w4[(bc * 2u + 1u) * 32u + lane];
      tfq3_q8_4b(st, v.x, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  64u, ba0, ba1);
      tfq3_q8_4b(st, v.y, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  80u, ba0, ba1);
      tfq3_q8_4b(st, v.z, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  96u, ba0, ba1);
      tfq3_q8_4b(st, v.w, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 112u, ba0, ba1);
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  } else if constexpr (BITS == 3u) {
    for (uint bc = bc0; bc < bc1; ++bc) {
      half4 ba0 = half4(0.0h), ba1 = half4(0.0h);
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* blk = w_base + (ulong(bc) * 6u + h * 3u) * 32u + lane;
        uint a0 = blk[0], a1 = blk[32], a2 = blk[64];
        uint cb = (bc << 7) + (h << 6) + uint(home.x);
        half4 q0, q1;
        tfq3_q8_3b(st, a0 >> 8,                               T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  0u, ba0, ba1);
        tfq3_q8_3b(st, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 16u, ba0, ba1);
        tfq3_q8_3b(st, ((a1 <<  8) | (a2 >> 24)) & 0xFFFFFFu, T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 32u, ba0, ba1);
        tfq3_q8_3b(st, a2 & 0xFFFFFFu,                        T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 48u, ba0, ba1);
      }
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  } else {
    for (uint bc = bc0; bc < bc1; ++bc) {
      half4 ba0 = half4(0.0h), ba1 = half4(0.0h);
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* blk = w_base + (ulong(bc) * 10u + h * 5u) * 32u + lane;
        uint w0 = blk[0], w1 = blk[32], w2 = blk[64], w3 = blk[96], w4 = blk[128];
        uint cb = (bc << 7) + (h << 6) + uint(home.x);
        half4 q0, q1;
        tfq3_q8_5b(st, w0 >> 24,          (w0 <<  8) | (w1 >> 24), T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb +  0u, ba0, ba1);
        tfq3_q8_5b(st, (w1 >> 16) & 255u, (w1 << 16) | (w2 >> 16), T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 16u, ba0, ba1);
        tfq3_q8_5b(st, (w2 >>  8) & 255u, (w2 << 24) | (w3 >>  8), T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 32u, ba0, ba1);
        tfq3_q8_5b(st, w3 & 255u,          w4,                     T, q0, q1); TFQ3_DOT1(q0, q1, X_r, cb + 48u, ba0, ba1);
      }
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
}

template <uint BITS>
inline void tfq3_mv_range2(
    const device uint* w_base, const device half* sc_base, uint bc0, uint bc1,
    constant Tfq3Tables* T, const device half* x0, const device half* x1,
    ushort lane, short2 home, thread float2& acc0, thread float2& acc1
) {
  uint st = tfq3_init_st<BITS>(w_base, bc0, lane);
  acc0 = float2(0.0f); acc1 = float2(0.0f);
  if constexpr (BITS == 4u) {
    const device uint4* w4 = (const device uint4*)w_base;
    for (uint bc = bc0; bc < bc1; ++bc) {
      Tfq3H2 ba0 = {half4(0.0h), half4(0.0h)}, ba1 = {half4(0.0h), half4(0.0h)};
      uint4 v = w4[(bc * 2u + 0u) * 32u + lane];
      uint cb = (bc << 7) + uint(home.x);
      half4 q0, q1;
      tfq3_q8_4b(st, v.x, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +   0u, ba0, ba1);
      tfq3_q8_4b(st, v.y, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  16u, ba0, ba1);
      tfq3_q8_4b(st, v.z, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  32u, ba0, ba1);
      tfq3_q8_4b(st, v.w, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  48u, ba0, ba1);
      v = w4[(bc * 2u + 1u) * 32u + lane];
      tfq3_q8_4b(st, v.x, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  64u, ba0, ba1);
      tfq3_q8_4b(st, v.y, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  80u, ba0, ba1);
      tfq3_q8_4b(st, v.z, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  96u, ba0, ba1);
      tfq3_q8_4b(st, v.w, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 112u, ba0, ba1);
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  } else if constexpr (BITS == 3u) {
    for (uint bc = bc0; bc < bc1; ++bc) {
      Tfq3H2 ba0 = {half4(0.0h), half4(0.0h)}, ba1 = {half4(0.0h), half4(0.0h)};
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* blk = w_base + (ulong(bc) * 6u + h * 3u) * 32u + lane;
        uint a0 = blk[0], a1 = blk[32], a2 = blk[64];
        uint cb = (bc << 7) + (h << 6) + uint(home.x);
        half4 q0, q1;
        tfq3_q8_3b(st, a0 >> 8,                               T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  0u, ba0, ba1);
        tfq3_q8_3b(st, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 16u, ba0, ba1);
        tfq3_q8_3b(st, ((a1 <<  8) | (a2 >> 24)) & 0xFFFFFFu, T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 32u, ba0, ba1);
        tfq3_q8_3b(st, a2 & 0xFFFFFFu,                        T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 48u, ba0, ba1);
      }
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  } else {
    for (uint bc = bc0; bc < bc1; ++bc) {
      Tfq3H2 ba0 = {half4(0.0h), half4(0.0h)}, ba1 = {half4(0.0h), half4(0.0h)};
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* blk = w_base + (ulong(bc) * 10u + h * 5u) * 32u + lane;
        uint w0 = blk[0], w1 = blk[32], w2 = blk[64], w3 = blk[96], w4 = blk[128];
        uint cb = (bc << 7) + (h << 6) + uint(home.x);
        half4 q0, q1;
        tfq3_q8_5b(st, w0 >> 24,          (w0 <<  8) | (w1 >> 24), T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb +  0u, ba0, ba1);
        tfq3_q8_5b(st, (w1 >> 16) & 255u, (w1 << 16) | (w2 >> 16), T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 16u, ba0, ba1);
        tfq3_q8_5b(st, (w2 >>  8) & 255u, (w2 << 24) | (w3 >>  8), T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 32u, ba0, ba1);
        tfq3_q8_5b(st, w3 & 255u,          w4,                     T, q0, q1); TFQ3_DOT2(q0, q1, x0, x1, cb + 48u, ba0, ba1);
      }
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
}

template <uint BITS>
inline void tfq3_mv_range4(
    const device uint* w_base, const device half* sc_base, uint bc0, uint bc1,
    constant Tfq3Tables* T,
    const device half* x0, const device half* x1, const device half* x2, const device half* x3,
    ushort lane, short2 home, thread float4& acc0, thread float4& acc1
) {
  uint st = tfq3_init_st<BITS>(w_base, bc0, lane);
  acc0 = float4(0.0f); acc1 = float4(0.0f);
  if constexpr (BITS == 4u) {
    const device uint4* w4 = (const device uint4*)w_base;
    for (uint bc = bc0; bc < bc1; ++bc) {
      Tfq3H4 ba0 = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
      Tfq3H4 ba1 = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
      uint4 v = w4[(bc * 2u + 0u) * 32u + lane];
      uint cb = (bc << 7) + uint(home.x);
      half4 q0, q1;
      tfq3_q8_4b(st, v.x, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +   0u, ba0, ba1);
      tfq3_q8_4b(st, v.y, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  16u, ba0, ba1);
      tfq3_q8_4b(st, v.z, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  32u, ba0, ba1);
      tfq3_q8_4b(st, v.w, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  48u, ba0, ba1);
      v = w4[(bc * 2u + 1u) * 32u + lane];
      tfq3_q8_4b(st, v.x, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  64u, ba0, ba1);
      tfq3_q8_4b(st, v.y, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  80u, ba0, ba1);
      tfq3_q8_4b(st, v.z, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  96u, ba0, ba1);
      tfq3_q8_4b(st, v.w, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 112u, ba0, ba1);
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  } else if constexpr (BITS == 3u) {
    for (uint bc = bc0; bc < bc1; ++bc) {
      Tfq3H4 ba0 = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
      Tfq3H4 ba1 = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* blk = w_base + (ulong(bc) * 6u + h * 3u) * 32u + lane;
        uint a0 = blk[0], a1 = blk[32], a2 = blk[64];
        uint cb = (bc << 7) + (h << 6) + uint(home.x);
        half4 q0, q1;
        tfq3_q8_3b(st, a0 >> 8,                               T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  0u, ba0, ba1);
        tfq3_q8_3b(st, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 16u, ba0, ba1);
        tfq3_q8_3b(st, ((a1 <<  8) | (a2 >> 24)) & 0xFFFFFFu, T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 32u, ba0, ba1);
        tfq3_q8_3b(st, a2 & 0xFFFFFFu,                        T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 48u, ba0, ba1);
      }
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  } else {
    for (uint bc = bc0; bc < bc1; ++bc) {
      Tfq3H4 ba0 = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
      Tfq3H4 ba1 = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* blk = w_base + (ulong(bc) * 10u + h * 5u) * 32u + lane;
        uint w0 = blk[0], w1 = blk[32], w2 = blk[64], w3 = blk[96], w4 = blk[128];
        uint cb = (bc << 7) + (h << 6) + uint(home.x);
        half4 q0, q1;
        tfq3_q8_5b(st, w0 >> 24,          (w0 <<  8) | (w1 >> 24), T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb +  0u, ba0, ba1);
        tfq3_q8_5b(st, (w1 >> 16) & 255u, (w1 << 16) | (w2 >> 16), T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 16u, ba0, ba1);
        tfq3_q8_5b(st, (w2 >>  8) & 255u, (w2 << 24) | (w3 >>  8), T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 32u, ba0, ba1);
        tfq3_q8_5b(st, w3 & 255u,          w4,                     T, q0, q1); TFQ3_DOT4(q0, q1, x0, x1, x2, x3, cb + 48u, ba0, ba1);
      }
      float sc = float(sc_base[bc]);
      acc0 = fma(tfq3_fin(ba0), sc, acc0); acc1 = fma(tfq3_fin(ba1), sc, acc1);
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
}

// Single-dispatch fused decode (8 simdgroups = 256 threads per 128-row output block).
template <uint BITS>
kernel void tfq3_dec_fused1_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device bfloat* OUT       [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint gid                 [[threadgroup_position_in_grid]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint br = gid, r0 = br * 128u, strip = br * 8u + uint(sg), n_bc = d.k >> 7;
  constexpr uint wpb = BITS * 2u;
  const device uint* w_base = W + ulong(strip) * ulong(n_bc) * wpb * 32ul;
  const device half* s_base = scales + ulong(br) * ulong(n_bc);
  short2 home = tfq3_frag_home(lane);
  threadgroup float tg_y[128];
  float a0, a1;
  tfq3_mv_range1<BITS>(w_base, s_base, 0u, n_bc, T, X_rot, lane, home, a0, a1);
  if ((lane & 9u) == 0u) {
    uint idx = uint(sg) * 16u + uint(home.y);
    tg_y[idx] = a0; tg_y[idx + 8u] = a1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 v = float4(tg_y[lane], tg_y[lane + 32u], tg_y[lane + 64u], tg_y[lane + 96u]);
    tfq3_fwht128_simd4(v, lane);
    uint sr0 = tfq3_sr0(r0, d.sr_split);
    tfq3_store_out4(OUT + r0, lane, v, sr0, d.add_res);
  }
}

template <uint BITS>
kernel void tfq3_dec_fused2_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device bfloat* OUT       [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint gid                 [[threadgroup_position_in_grid]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint br = gid, r0 = br * 128u, strip = br * 8u + uint(sg), n_bc = d.k >> 7;
  constexpr uint wpb = BITS * 2u;
  const device uint* w_base = W + ulong(strip) * ulong(n_bc) * wpb * 32ul;
  const device half* s_base = scales + ulong(br) * ulong(n_bc);
  short2 home = tfq3_frag_home(lane);
  threadgroup float tg_y[2][128];
  float2 a0, a1;
  tfq3_mv_range2<BITS>(w_base, s_base, 0u, n_bc, T, X_rot, X_rot + ulong(d.k), lane, home, a0, a1);
  if ((lane & 9u) == 0u) {
    uint idx = uint(sg) * 16u + uint(home.y);
    tg_y[0][idx] = a0.x; tg_y[0][idx + 8u] = a1.x;
    tg_y[1][idx] = a0.y; tg_y[1][idx + 8u] = a1.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {
    float4 v = float4(tg_y[sg][lane], tg_y[sg][lane + 32u], tg_y[sg][lane + 64u], tg_y[sg][lane + 96u]);
    tfq3_fwht128_simd4(v, lane);
    uint sr0 = tfq3_sr0(r0, d.sr_split);
    tfq3_store_out4(OUT + ulong(sg) * ulong(d.ldo) + r0, lane, v, sr0, d.add_res);
  }
}

template <uint BITS>
kernel void tfq3_dec_fused4_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device bfloat* OUT       [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint gid                 [[threadgroup_position_in_grid]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint br = gid, r0 = br * 128u, strip = br * 8u + uint(sg), n_bc = d.k >> 7;
  constexpr uint wpb = BITS * 2u;
  const device uint* w_base = W + ulong(strip) * ulong(n_bc) * wpb * 32ul;
  const device half* s_base = scales + ulong(br) * ulong(n_bc);
  short2 home = tfq3_frag_home(lane);
  threadgroup float tg_y[4][128];
  for (uint rb = 0u; rb < d.rows; rb += 4u) {
    uint nc = metal::min(4u, d.rows - rb);
    const device half* x0 = X_rot + ulong(rb + 0u) * ulong(d.k);
    const device half* x1 = X_rot + ulong(rb + ((nc > 1u) ? 1u : 0u)) * ulong(d.k);
    const device half* x2 = X_rot + ulong(rb + ((nc > 2u) ? 2u : 0u)) * ulong(d.k);
    const device half* x3 = X_rot + ulong(rb + ((nc > 3u) ? 3u : 0u)) * ulong(d.k);
    float4 a0, a1;
    tfq3_mv_range4<BITS>(w_base, s_base, 0u, n_bc, T, x0, x1, x2, x3, lane, home, a0, a1);
    if ((lane & 9u) == 0u) {
      uint idx = uint(sg) * 16u + uint(home.y);
      tg_y[0][idx] = a0.x; tg_y[0][idx + 8u] = a1.x;
      tg_y[1][idx] = a0.y; tg_y[1][idx + 8u] = a1.y;
      tg_y[2][idx] = a0.z; tg_y[2][idx + 8u] = a1.z;
      tg_y[3][idx] = a0.w; tg_y[3][idx + 8u] = a1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nc) {
      float4 v = float4(tg_y[sg][lane], tg_y[sg][lane + 32u], tg_y[sg][lane + 64u], tg_y[sg][lane + 96u]);
      tfq3_fwht128_simd4(v, lane);
      uint sr0 = tfq3_sr0(r0, d.sr_split);
      tfq3_store_out4(OUT + ulong(rb + uint(sg)) * ulong(d.ldo) + r0, lane, v, sr0, d.add_res);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
