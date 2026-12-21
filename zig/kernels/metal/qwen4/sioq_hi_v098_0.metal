#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#define HINT_UNROLL _Pragma("clang loop unroll(full)")

struct SioqV09GemmArgs {
  uint M;
  uint N;
  uint K;
  uint pad;
};

struct SioqRmsFwhtQuantArgs {
  uint  M;
  uint  K;
  float eps;
  uint  flags; // bit 0: use norm_w, bit 1: use rot_signs
};

struct Q4SioqQuantArgs {
  uint M;
  uint K;
  uint rot_width;
  uint flags; // bit 0: use rot_signs, bit 1: blk128 scales (else per-row)
};

struct Q4SioqCastArgs {
  uint M;
  uint N;
  uint ldy;
  uint col_off;
  uint row_off;
  uint pad0;
};

struct SioqSlabDesc {
  uint16_t rate_q4;
  uint16_t codebook;
  uint32_t data_bytes;
  uint64_t data_rel_off;
};

struct SioqSlabDecodeArgs {
  uint32_t M;           // 1..8
  uint32_t N;           // rows, multiple of 128
  uint32_t K;           // cols, multiple of 128
  uint32_t state_bits;  // 12 or 16
  uint32_t scale_mode;  // 1=TILE128_FP16, 16=TRELLIS_G128_F16, 17=TRELLIS_ROW_U4_G128
  uint32_t act_mode;    // 0=per-row act_scale[M], 1=blk128 act_scale[M * (K/128)]
  uint32_t flags;       // bit 0: 0=stripe32, 1=row_contig_ring
  uint32_t pad;
};

constant int8_t SIOQ_V093_CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

constant uint8_t SIOQ_V098_CPT_LUT_FP8[64] = {
  0xDDu, 0xDCu, 0xDAu, 0xDAu, 0xD9u, 0xD8u, 0xD8u, 0xD7u,
  0xD6u, 0xD5u, 0xD5u, 0xD4u, 0xD3u, 0xD2u, 0xD2u, 0xD1u,
  0xD1u, 0xD0u, 0xCFu, 0xCEu, 0xCDu, 0xCBu, 0xCAu, 0xC9u,
  0xC8u, 0xC6u, 0xC4u, 0xC2u, 0xBEu, 0xBAu, 0xB2u, 0x00u,
  0x32u, 0x3Au, 0x3Eu, 0x42u, 0x44u, 0x46u, 0x48u, 0x49u,
  0x4Au, 0x4Bu, 0x4Du, 0x4Eu, 0x4Fu, 0x50u, 0x51u, 0x51u,
  0x52u, 0x52u, 0x53u, 0x54u, 0x55u, 0x55u, 0x56u, 0x57u,
  0x58u, 0x58u, 0x59u, 0x5Au, 0x5Au, 0x5Cu, 0x5Du, 0x00u
};

constant int8_t SIOQ_V096_HSQ4_G16_TAB[256] = {
    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
   -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
   -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
   -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
   -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
   -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
   -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
   -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
   -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
   -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
   -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
   -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

inline int8_t sioq_v09_pop25_i8(uint16_t state16) {
  const uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
  return int8_t(int(popcount(m)) - 12);
}

inline uint32_t sioq_v093_cpt_idx(uint16_t state16) {
  const uint32_t u1 = (uint32_t(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint32_t u2 = (uint32_t(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return u1 + u2;
}

inline float sioq_v098_e4m3_to_f32(uint8_t bits) {
  const float sgn = (bits & 0x80u) ? -1.0f : 1.0f;
  const uint32_t e = (uint32_t(bits) >> 3u) & 0x0Fu;
  const uint32_t m = uint32_t(bits) & 0x07u;
  if (e == 15u && m == 7u) return 0.0f;
  if (e == 0u) return sgn * (float(m) * 0.125f) * 0.015625f;
  return sgn * (1.0f + float(m) * 0.125f) * as_type<float>((e + 120u) << 23u);
}

inline int sioq_hi6_half_simd_sum(int v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float sioq_hi6_half_simd_sum_f(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float2 sioq_hi6_half_simd_sum2_f(float2 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float4 sioq_hi6_half_simd_sum4_f(float4 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

// Hoisted HI6_LUT64 decode (d987ec2): exact FP32 dot/fma (<= 2^21 << 2^24 => 0-ULP).
inline void sioq_hi6_lut64_unpack_f4(
    const device int8_t* lut,
    uint32_t l32,
    uint32_t h16,
    thread float4& w0,
    thread float4& w1) {
  w0 = float4(
      float(lut[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)]),
      float(lut[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)]),
      float(lut[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)]),
      float(lut[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]));
  w1 = float4(
      float(lut[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)]),
      float(lut[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)]),
      float(lut[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)]),
      float(lut[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]));
}

template <uint TM, bool UNROLL2>
inline void sioq_hi6_lut64_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    const device int8_t*   lut,
    device float*          out_C,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;

  uint kb = 0u;
  if constexpr (UNROLL2) {
    for (; kb + 1u < nb; kb += 2u) {
      const uint ko0 = kb * 128u + l16 * 8u;
      const uint ko1 = ko0 + 128u;
      const uint32_t l0 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
      const uint32_t h0 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
      const uint32_t l1 = valid_n ? lo4_32[(kb + 1u) * 16u + l16] : 0u;
      const uint32_t h1 = valid_n ? uint(hi2_16[(kb + 1u) * 16u + l16]) : 0u;
      float4 w00, w01, w10, w11;
      sioq_hi6_lut64_unpack_f4(lut, l0, h0, w00, w01);
      sioq_hi6_lut64_unpack_f4(lut, l1, h1, w10, w11);
      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

      float d0[TM], d1[TM];
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      #pragma unroll
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = sioq_hi6_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = sioq_hi6_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      #pragma unroll
      for (; mi + 2u <= TM; mi += 2u) {
        const float2 s0 = sioq_hi6_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
        const float2 s1 = sioq_hi6_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
      }
      if (mi < TM) {
        d0[mi] = sioq_hi6_half_simd_sum_f(d0[mi]);
        d1[mi] = sioq_hi6_half_simd_sum_f(d1[mi]);
      }

      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        facc[m] += (d0[m] * act_scales_b[size_t(m) * nb + kb]) * ws0;
        facc[m] += (d1[m] * act_scales_b[size_t(m) * nb + kb + 1u]) * ws1;
      }
    }
  }

  for (; kb < nb; ++kb) {
    const uint ko = kb * 128u + l16 * 8u;
    const uint32_t l32 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
    const uint32_t h16 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
    float4 w0, w1;
    sioq_hi6_lut64_unpack_f4(lut, l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;

    float ds[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = sioq_hi6_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = sioq_hi6_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) {
      ds[mi] = sioq_hi6_half_simd_sum_f(ds[mi]);
    }

    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) out_C[size_t(m) * N + n] = facc[m];
  }
}

[[kernel]] void k_sioq_hi6_lut64_decode(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const device int8_t* lut = (const device int8_t*)scales_packed;

  const uint half_sg   = lane >> 4u;
  const uint l16       = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n         = n_sg_base + half_sg;
  const bool valid_n   = (n < a.N);
  const uint n_safe    = valid_n ? n : 0u;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint lo_bytes = K >> 1u;
  const uint row_bytes = lo_bytes + (K >> 2u);
  const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n_safe) * row_bytes);
  const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n_safe) * row_bytes + lo_bytes);
  const device half*     s_row  = (const device half*)(scales_packed + 64u) + size_t(n_safe) * nb;

  switch (a.M) {
    case 1u: sioq_hi6_lut64_decode_impl<1u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 2u: sioq_hi6_lut64_decode_impl<2u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 3u: sioq_hi6_lut64_decode_impl<3u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 4u: sioq_hi6_lut64_decode_impl<4u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 5u: sioq_hi6_lut64_decode_impl<5u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 6u: sioq_hi6_lut64_decode_impl<6u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 7u: sioq_hi6_lut64_decode_impl<7u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    default: sioq_hi6_lut64_decode_impl<8u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
  }
}

inline void sioq_fwht128_exact_simd4(thread float4& v, uint lane) {
  { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
  { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
  { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
  { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
  #pragma unroll
  for (uint m = 1u; m <= 16u; m <<= 1u) {
    const bool hi = (lane & m) != 0u;
    const float4 p = simd_shuffle_xor(v, ushort(m));
    v = hi ? (p - v) : (v + p);
  }
  constexpr float inv_sqrt128 = 0.088388347648318443f;
  v *= inv_sqrt128;
}

[[kernel]] void k_sioq_rmsnorm_fwht128_quant_i8_blk128(
    const device float*           x_in          [[buffer(0)]],
    const device float*           norm_w        [[buffer(1)]],
    const device float*           rot_signs     [[buffer(2)]],
    device int8_t*                act_i8        [[buffer(3)]],
    device float*                 act_scales_b  [[buffer(4)]],
    constant SioqRmsFwhtQuantArgs& a            [[buffer(5)]],
    uint3 tgid                                  [[threadgroup_position_in_grid]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_nw = (a.flags & 1u) != 0u;
  const bool use_rs = (a.flags & 2u) != 0u;
  const device float* x_row = x_in + size_t(row) * K;
  device int8_t*      q_row = act_i8 + size_t(row) * K;
  device float*       s_row = act_scales_b + size_t(row) * nb;

  float ss = 0.0f;
  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const float4 xv = *(const device float4*)(x_row + off);
    ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  }
  ss += simd_shuffle_xor(ss, 16u);
  ss += simd_shuffle_xor(ss, 8u);
  ss += simd_shuffle_xor(ss, 4u);
  ss += simd_shuffle_xor(ss, 2u);
  ss += simd_shuffle_xor(ss, 1u);

  threadgroup float tg_ss[4];
  if (lane == 0u) tg_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total_ss = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]);
  const float inv_rms = 1.0f / metal::sqrt(total_ss / float(K) + a.eps);

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    float4 v = *(const device float4*)(x_row + off);
    if (use_nw) v *= *(const device float4*)(norm_w + off);
    v *= inv_rms;
    if (use_rs) v *= *(const device float4*)(rot_signs + off);

    sioq_fwht128_exact_simd4(v, lane);

    float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                            metal::max(metal::abs(v.z), metal::abs(v.w)));
    amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 1u));

    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (lane == 0u) s_row[kb] = sc;

    const char4 q4 = char4(
        int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    *(device char4*)(q_row + off) = q4;
  }
}

// HSQ4-Gauss-G16-U4 Decode (bcb8855): 8 rows/TG, 2 rows/SG, int32_t exact accumulation (0-ULP).
inline void sioq_hsq4_g16_unpack16_f4(
    const constant int8_t* rl,
    uint32_t c0,
    uint32_t c1,
    thread float4& w0,
    thread float4& w1,
    thread float4& w2,
    thread float4& w3) {
  w0 = float4(float(rl[(c0 >>  0u) & 0x0Fu]), float(rl[(c0 >>  4u) & 0x0Fu]),
              float(rl[(c0 >>  8u) & 0x0Fu]), float(rl[(c0 >> 12u) & 0x0Fu]));
  w1 = float4(float(rl[(c0 >> 16u) & 0x0Fu]), float(rl[(c0 >> 20u) & 0x0Fu]),
              float(rl[(c0 >> 24u) & 0x0Fu]), float(rl[(c0 >> 28u) & 0x0Fu]));
  w2 = float4(float(rl[(c1 >>  0u) & 0x0Fu]), float(rl[(c1 >>  4u) & 0x0Fu]),
              float(rl[(c1 >>  8u) & 0x0Fu]), float(rl[(c1 >> 12u) & 0x0Fu]));
  w3 = float4(float(rl[(c1 >> 16u) & 0x0Fu]), float(rl[(c1 >> 20u) & 0x0Fu]),
              float(rl[(c1 >> 24u) & 0x0Fu]), float(rl[(c1 >> 28u) & 0x0Fu]));
}

template <uint TM>
inline void sioq_hsq4_g16_decode_impl(
    const device int8_t*  act_i8,
    const device float*   act_scale,
    const device uint4*   wc_row4,
    const device uint8_t* ws_row,
    float                 sup,
    device float*         out_C,
    uint N, uint K, uint n_b32, uint n, bool valid_n, uint l16) {
  int32_t acc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) acc[m] = 0;

  for (uint b32 = l16; b32 < n_b32; b32 += 16u) {
    const uint4 cp = valid_n ? wc_row4[b32] : uint4(0u);
    const uint8_t sp = valid_n ? ws_row[b32] : 0u;
    const uint ko = b32 * 32u;
    {
      const constant int8_t* rl0 = SIOQ_V096_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
      float4 w0, w1, w2, w3;
      sioq_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint4 a0 = *(const device uint4*)(act_i8 + size_t(m) * K + ko);
        const float d0 =
            (metal::dot(float4(as_type<char4>(a0.x)), w0) +
             metal::dot(float4(as_type<char4>(a0.y)), w1)) +
            (metal::dot(float4(as_type<char4>(a0.z)), w2) +
             metal::dot(float4(as_type<char4>(a0.w)), w3));
        acc[m] += int32_t(d0);
      }
    }
    {
      const constant int8_t* rl1 = SIOQ_V096_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
      float4 w0, w1, w2, w3;
      sioq_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint4 a1 = *(const device uint4*)(act_i8 + size_t(m) * K + ko + 16u);
        const float d1 =
            (metal::dot(float4(as_type<char4>(a1.x)), w0) +
             metal::dot(float4(as_type<char4>(a1.y)), w1)) +
            (metal::dot(float4(as_type<char4>(a1.z)), w2) +
             metal::dot(float4(as_type<char4>(a1.w)), w3));
        acc[m] += int32_t(d1);
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    const int32_t sum = sioq_hi6_half_simd_sum(acc[m]);
    if (valid_n && l16 == 0u) {
      out_C[size_t(m) * N + n] = (float(sum) * act_scale[m]) * sup;
    }
  }
}

[[kernel]] void k_sioq_hsq4_g16_decode(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device uint8_t* hsq_scales  [[buffer(3)]],
    device float*         out_C       [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint half_sg   = lane >> 4u;
  const uint l16       = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n         = n_sg_base + half_sg;
  const bool valid_n   = (n < a.N);
  const uint n_safe    = valid_n ? n : 0u;

  const uint K = a.K;
  const uint n_b32 = K >> 5u;
  const device half*    super_f16 = (const device half*)hsq_scales;
  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;
  const device uint4*   wc_row4   = (const device uint4*)(hsq_codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t* ws_row    = sub_u4 + size_t(n_safe) * n_b32;
  const float sup = valid_n ? float(super_f16[n_safe]) : 0.0f;
