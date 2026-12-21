// SiOQ v0.9.8 HI6 + 64B int8 LUT and fused RMSNorm+FWHT-128+INT8 Metal kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
using namespace mpp::tensor_ops;
#endif

#ifndef HINT_UNROLL
#define HINT_UNROLL _Pragma("clang loop unroll(full)")
#endif

struct SioqV09GemmArgs {
  uint M;
  uint N;
  uint K;
  uint rate_q4;
};

struct SioqRmsFwhtQuantArgs {
  uint  M;
  uint  K;
  float eps;
  uint  flags; // bit 0: use norm_w, bit 1: use rot_signs
};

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

// Strict 0-ULP note: each kb=128 block has int8xint8 partial sums bounded by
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

// HI6 + 64B int8 LUT Decode (M=1..8, 8 rows/TG, 2 rows/SG, odd-N active-lane safe)
[[kernel, max_total_threads_per_threadgroup(128)]] void k_sioq_hi6_lut64_decode(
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// HI6 + 64B int8 LUT Prefill (Metal 4.1 NAX 64x64, vectorized uint4/uint2 loads, L1-cached LUT)
[[kernel, max_total_threads_per_threadgroup(128)]] void k_sioq_hi6_lut64_prefill(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint nb = a.K >> 7u;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const uint t = sg * 32u + lane;
  const device int8_t* lut_dev = (const device int8_t*)scales_packed;

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));

  auto a_sl = a_ten.slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint r_src_a = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src  = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint lo_bytes = a.K >> 1u;
  const uint row_bytes = lo_bytes + (a.K >> 2u);
  const device uint8_t* lo4_row = codes + size_t(wr_src) * row_bytes;
  const device uint8_t* hi2_row = lo4_row + lo_bytes;
  const device half*    scales_f16 = (const device half*)(scales_packed + 64u);

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = (const device uint4*)(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? float(scales_f16[size_t(col0 + t) * nb + kb]) : 0.0f;
    }

    threadgroup char4* dst4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
    const device uint4* lo4_v = (const device uint4*)(lo4_row + size_t(kb) * 64u + half_k * 32u);
    const device uint2* hi2_v = (const device uint2*)(hi2_row + size_t(kb) * 32u + half_k * 16u);
    HINT_UNROLL
    for (uint b = 0u; b < 2u; ++b) {
      const uint4 lq = lo4_v[b];
      const uint2 hq = hi2_v[b];
      const uint32_t lv[4] = { lq.x, lq.y, lq.z, lq.w };
      const uint32_t hv[4] = { hq.x & 0xFFFFu, hq.x >> 16u, hq.y & 0xFFFFu, hq.y >> 16u };
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint32_t l32 = lv[j];
        const uint32_t h16 = hv[j];
        const uint base = (b * 4u + j) * 2u;
        dst4[base + 0u] = char4(
            lut_dev[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)],
            lut_dev[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)],
            lut_dev[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)],
            lut_dev[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]);
        dst4[base + 1u] = char4(
            lut_dev[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)],
            lut_dev[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)],
            lut_dev[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)],
            lut_dev[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_mul.run(a_sl, b_sl, blk_acc);

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[tm + uint(idx[1])]) * tg_ws[tn + uint(idx[0])];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e];
    }
  }
}
#endif // __METAL_VERSION__ >= 400

// Fused RMSNorm + Signed FWHT-128 + Per-blk128 Symmetric INT8 Quant
inline void sioq_fwht128_exact_simd4(thread float4& v, uint lane) {
  // h = 1
  { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
  { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
  // h = 2
  { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
  { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
  // h = 4, 8, 16, 32, 64 via warp XOR butterfly
  #pragma unroll
  for (uint m = 1u; m <= 16u; m <<= 1u) {
    const bool hi = (lane & m) != 0u;
    const float4 p = simd_shuffle_xor(v, ushort(m));
    v = hi ? (p - v) : (v + p);
  }
  constexpr float inv_sqrt128 = 0.088388347648318443f;
  v *= inv_sqrt128;
}

[[kernel, max_total_threads_per_threadgroup(128)]] void k_sioq_rmsnorm_fwht128_quant_i8_blk128(
    const device float*            x_in         [[buffer(0)]],
    const device float*            norm_w       [[buffer(1)]],
    const device float*            rot_signs    [[buffer(2)]],
    device int8_t*                 act_i8       [[buffer(3)]],
    device float*                  act_scales_b [[buffer(4)]],
    constant SioqRmsFwhtQuantArgs& a            [[buffer(5)]],
    uint3 tgid                                  [[threadgroup_position_in_grid]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]) {
  #pragma clang fp contract(off)
  const uint row = tgid.x;
  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_nw = (a.flags & 1u) != 0u;
  const bool use_rs = (a.flags & 2u) != 0u;
  const device float* x_row = x_in + size_t(row) * K;
  device int8_t*      q_row = act_i8 + size_t(row) * K;
  device float*       s_row = act_scales_b + size_t(row) * nb;

  // Phase 1: RMSNorm sum-of-squares reduction across 128 threads (4 SGs)
  float ss = 0.0f;
  bool row_nf = false;
  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const float4 xv = *(const device float4*)(x_row + off);
    if (!metal::isfinite(xv.x) || !metal::isfinite(xv.y) || !metal::isfinite(xv.z) || !metal::isfinite(xv.w)) {
      row_nf = true;
    }
    ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  }
  ss += simd_shuffle_xor(ss, 16u);
  ss += simd_shuffle_xor(ss, 8u);
  ss += simd_shuffle_xor(ss, 4u);
  ss += simd_shuffle_xor(ss, 2u);
  ss += simd_shuffle_xor(ss, 1u);
  if (simd_any(row_nf)) ss = NAN;

  threadgroup float tg_ss[4];
  if (lane == 0u) tg_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total_ss = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]);
  const float inv_rms = 1.0f / metal::precise::sqrt(total_ss / float(K) + a.eps);
  const bool rms_nf = !metal::isfinite(total_ss) || !metal::isfinite(inv_rms);

  // Phase 2: Per-blk128 RMSNorm + Signed FWHT-128 + Symmetric INT8 quant (0 barriers!)
  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    float4 v = *(const device float4*)(x_row + off);
    if (use_nw) v *= *(const device float4*)(norm_w + off);
    v *= inv_rms;
    if (use_rs) v *= *(const device float4*)(rot_signs + off);

    sioq_fwht128_exact_simd4(v, lane);

    const bool v_nf = rms_nf || !metal::isfinite(v.x) || !metal::isfinite(v.y) ||
                      !metal::isfinite(v.z) || !metal::isfinite(v.w);
    const bool blk_nf = simd_any(v_nf);
    float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                            metal::max(metal::abs(v.z), metal::abs(v.w)));
    amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 1u));

    const float sc = (blk_nf || !metal::isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0u) s_row[kb] = sc;

    const float qx = v.x * inv_sc;
    const float qy = v.y * inv_sc;
    const float qz = v.z * inv_sc;
    const float qw = v.w * inv_sc;
    const char4 q4 = char4(
        metal::isfinite(qx) ? int8_t(metal::clamp(int(metal::rint(qx)), -127, 127)) : int8_t(0),
        metal::isfinite(qy) ? int8_t(metal::clamp(int(metal::rint(qy)), -127, 127)) : int8_t(0),
        metal::isfinite(qz) ? int8_t(metal::clamp(int(metal::rint(qz)), -127, 127)) : int8_t(0),
        metal::isfinite(qw) ? int8_t(metal::clamp(int(metal::rint(qw)), -127, 127)) : int8_t(0));
    *(device char4*)(q_row + off) = q4;
  }
}
