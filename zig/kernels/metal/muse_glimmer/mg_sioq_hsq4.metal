// Muse Glimmer 1.5 SiOQ v0.9.8 HSQ4_GAUSS_G16 decode, NAX prefill, and BF16 dequant kernels.
#include "mg_common.h"
#include "mg_sioq_common.h"

// Exact HSQ4_GAUSS_G16 Decode (M=1..8, 8 rows/TG, 2 rows/SG, odd-N active-lane safe). Supports I8_BLK128 (exact FP32 p
template <uint TM, bool BLK128>
inline void mg_sioq_hsq4_g16_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales,
    const device uint32_t* codes32_row,
    const device uint8_t*  sub_u4_row,
    float                  super_w,
    device float*          out_C,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float   facc[TM];
  int32_t iacc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    facc[m] = 0.0f;
    iacc[m] = 0;
  }

  for (uint kb = 0u; kb < nb; ++kb) {
    // Lane l16 handles 8 consecutive weights inside the 128-element block: offset = l16 * 8. Sub-scale group of 16 wei
    const uint g16 = l16 >> 1u;
    const uint sub_byte = valid_n ? uint(sub_u4_row[kb * 4u + (g16 >> 1u)]) : 0u;
    const uint mg4 = (g16 & 1u) ? (sub_byte >> 4u) : (sub_byte & 0x0Fu);
    const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + (mg4 << 4u);
    const uint32_t w32 = valid_n ? codes32_row[kb * 16u + l16] : 0u;
    float4 w0, w1;
    mg_sioq_hsq4_g16_unpack8_f4(w32, rl, w0, w1);

    const uint ko = kb * 128u + l16 * 8u;
    float ds[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *reinterpret_cast<const device uint2*>(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = mg_sioq_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = mg_sioq_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) ds[mi] = mg_sioq_half_simd_sum_f(ds[mi]);

    if constexpr (BLK128) {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) facc[m] += ds[m] * act_scales[size_t(m) * nb + kb];
    } else {
      // Exact integer since |ds[m]| <= 2^21 << 2^24; avoids FP32 rounding over large K.
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) iacc[m] += int32_t(ds[m]);
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      if constexpr (BLK128) {
        out_C[size_t(m) * N + n] = facc[m] * super_w;
      } else {
        out_C[size_t(m) * N + n] = (float(iacc[m]) * act_scales[m]) * super_w;
      }
    }
  }
}

// Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_decode(
    const device int8_t*    act_i8     [[buffer(0)]],
    const device float*     act_scales [[buffer(1)]],
    const device uint8_t*   codes      [[buffer(2)]],
    const device uint8_t*   scales     [[buffer(3)]],
    device float*           out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const uint half_sg = lane >> 4u;
  const uint l16 = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n = n_sg_base + half_sg;
  const bool valid_n = (n < a.N);
  const uint n_safe = valid_n ? n : 0u;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const device half*     super_f16 = reinterpret_cast<const device half*>(scales);
  const device uint8_t*  sub_u4    = scales + size_t(a.N) * 2u;
  const device uint32_t* codes32   = reinterpret_cast<const device uint32_t*>(codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t*  sub_row   = sub_u4 + size_t(n_safe) * (K >> 5u);
  const float super_w = valid_n ? float(super_f16[n_safe]) : 0.0f;

  if (a.blk128 != 0u) {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_decode_impl<1u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_decode_impl<2u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_decode_impl<3u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_decode_impl<4u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_decode_impl<5u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_decode_impl<6u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_decode_impl<7u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_decode_impl<8u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
    }
  } else {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_decode_impl<1u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_decode_impl<2u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_decode_impl<3u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_decode_impl<4u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_decode_impl<5u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_decode_impl<6u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_decode_impl<7u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_decode_impl<8u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Direct-NAX HSQ4_GAUSS_G16 64x64 Prefill (4 SGs = 128 threads, 0-ULP exact). Grid: (ceil(N/64), ceil(M/64), 1), TG: (
template <bool BLK128>
inline void mg_sioq_hsq4_g16_prefill_impl(
    const device int8_t*    act_i8,
    const device float*     act_scales,
    const device uint8_t*   hsq_codes,
    const device uint8_t*   hsq_scales,
    device float*           out_C,
    constant MgSioqHsq4Args& a,
    threadgroup int8_t*     tg_a,
    threadgroup int8_t*     tg_w,
    threadgroup float*      tg_as,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto mode = BLK128 ? matmul2d_descriptor::mode::multiply
                               : matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto shape = matmul2d_descriptor(32, 32, 128, false, true, false, mode);
  matmul2d<shape, execution_simdgroup> op;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = acc.get_capacity();

  float f_acc[32];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) {
    acc[e] = 0;
    f_acc[e] = 0.0f;
  }

  const device half*    super_f16 = reinterpret_cast<const device half*>(hsq_scales);
  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;
  const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hsq_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_u4    + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8 + size_t(ar_src) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if constexpr (BLK128) {
      if (t < 64u) tg_as[t] = (t < live_rows) ? act_scales[size_t(row0 + t) * nb + kb] : 0.0f;
    }

    threadgroup char4* tgw4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
    const device uint32_t* cp32 = reinterpret_cast<const device uint32_t*>(wc_base + size_t(kb) * 64u);
    const device uint8_t*  sp   = ws_base + size_t(kb) * 4u;
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    const uint32_t m_off[4] = {
      uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
      uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
    };
    HINT_UNROLL
    for (int g = 0; g < 4; ++g) {
      const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + m_off[g];
      const uint32_t w0 = cp32[g * 2 + 0];
      const uint32_t w1 = cp32[g * 2 + 1];
      tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
      tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
      tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
      tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(a_sl, b_sl, acc);

    if constexpr (BLK128) {
      HINT_UNROLL
      for (uint e = 0u; e < cap; ++e) {
        const auto idx = acc.get_multidimensional_index(e);
        f_acc[e] += float(acc[e]) * tg_as[tm + uint(idx[1])];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const float ws = float(super_f16[col0 + cc]);
      if constexpr (BLK128) {
        out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e] * ws;
      } else {
        out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = (float(acc[e]) * act_scales[row0 + rr]) * ws;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_rot(
    const device int8_t*    act_i8     [[buffer(0)]],
    const device float*     act_scales [[buffer(1)]],
    const device uint8_t*   hsq_codes  [[buffer(2)]],
    const device uint8_t*   hsq_scales [[buffer(3)]],
    device float*           out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[1];
  mg_sioq_hsq4_g16_prefill_impl<false>(act_i8, act_scales, hsq_codes, hsq_scales, out_C, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_blk128(
    const device int8_t*    act_i8     [[buffer(0)]],
    const device float*     act_scales [[buffer(1)]],
    const device uint8_t*   hsq_codes  [[buffer(2)]],
    const device uint8_t*   hsq_scales [[buffer(3)]],
    device float*           out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  mg_sioq_hsq4_g16_prefill_impl<true>(act_i8, act_scales, hsq_codes, hsq_scales, out_C, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}
#endif // __METAL_VERSION__ >= 400

// Chunk-dequantize rows [row0 .. row0 + want_rows, K] of HI6_LUT64 into BF16 [want_rows, K]. Grid: (want_rows, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_dequant_bf16(
    const device uint8_t*      codes         [[buffer(0)]],
    const device uint8_t*      scales_packed [[buffer(1)]],
    const device float*        rot_signs     [[buffer(2)]],
    device bfloat*             dst_bf16      [[buffer(3)]],
    constant MgSioqDequantArgs& a            [[buffer(4)]],
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]]) {
  const uint local_r = tgid.x;
  if (local_r >= a.want_rows || a.K == 0u || (a.K & 127u) != 0u) return;
  const uint r = a.row0 + local_r;
  if (r >= a.total_N) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint lo_bytes = K >> 1u;
  const uint row_bytes = lo_bytes + (K >> 2u);
  const device int8_t*  lut        = reinterpret_cast<const device int8_t*>(scales_packed);
  const device half*    scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u) + size_t(r) * nb;
  const device uint8_t* lo4_row    = codes + size_t(r) * row_bytes;
  const device uint8_t* hi2_row    = lo4_row + lo_bytes;
  device bfloat*        dst_row    = dst_bf16 + size_t(local_r) * K;
  const bool use_rot = (a.use_rot != 0u);

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const uint16_t lo16 = *reinterpret_cast<const device uint16_t*>(lo4_row + size_t(kb) * 64u + (lane << 1u));
    const uint8_t  hi8  = hi2_row[size_t(kb) * 32u + lane];
    const float ws = float(scales_f16[kb]);
    float4 v = float4(
        float(lut[((lo16 >>  0u) & 15u) | (((uint(hi8) >> 0u) & 3u) << 4u)]),
        float(lut[((lo16 >>  4u) & 15u) | (((uint(hi8) >> 2u) & 3u) << 4u)]),
        float(lut[((lo16 >>  8u) & 15u) | (((uint(hi8) >> 4u) & 3u) << 4u)]),
        float(lut[((lo16 >> 12u) & 15u) | (((uint(hi8) >> 6u) & 3u) << 4u)])) * ws;
    if (use_rot) {
      mg_sioq_fwht128_exact_simd4(v, lane);
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
    }
    dst_row[off + 0u] = bfloat(v.x);
    dst_row[off + 1u] = bfloat(v.y);
    dst_row[off + 2u] = bfloat(v.z);
    dst_row[off + 3u] = bfloat(v.w);
  }
}

// Chunk-dequantize rows [row0 .. row0 + want_rows, K] of HSQ4_GAUSS_G16 into BF16 [want_rows, K]. Grid: (want_rows, 1
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_dequant_bf16(
    const device uint8_t*      codes     [[buffer(0)]],
    const device uint8_t*      scales    [[buffer(1)]],
    const device float*        rot_signs [[buffer(2)]],
    device bfloat*             dst_bf16  [[buffer(3)]],
    constant MgSioqDequantArgs& a        [[buffer(4)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  const uint local_r = tgid.x;
  if (local_r >= a.want_rows || a.K == 0u || (a.K & 127u) != 0u) return;
  const uint r = a.row0 + local_r;
  if (r >= a.total_N) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const device half*    super_f16 = reinterpret_cast<const device half*>(scales);
  const device uint8_t* sub_u4    = scales + size_t(a.total_N) * 2u;
  const float           super_w   = float(super_f16[r]);
  const device uint8_t* crow      = codes + size_t(r) * (K >> 1u);
  const device uint8_t* srow      = sub_u4 + size_t(r) * (K >> 5u);
  device bfloat*        dst_row   = dst_bf16 + size_t(local_r) * K;
  const bool use_rot = (a.use_rot != 0u);
  const uint g16 = lane >> 2u; // 0..7 group of 16 elements inside 128-element block

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const uint sub_byte = uint(srow[kb * 4u + (g16 >> 1u)]);
    const uint mg4 = (g16 & 1u) ? (sub_byte >> 4u) : (sub_byte & 0x0Fu);
    const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + (mg4 << 4u);
    const uint16_t pk16 = *reinterpret_cast<const device uint16_t*>(crow + size_t(kb) * 64u + (lane << 1u));
    float4 v = float4(
        float(rl[(pk16 >>  0u) & 0x0Fu]),
        float(rl[(pk16 >>  4u) & 0x0Fu]),
        float(rl[(pk16 >>  8u) & 0x0Fu]),
        float(rl[(pk16 >> 12u) & 0x0Fu])) * super_w;
    if (use_rot) {
      mg_sioq_fwht128_exact_simd4(v, lane);
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
    }
    dst_row[off + 0u] = bfloat(v.x);
    dst_row[off + 1u] = bfloat(v.y);
    dst_row[off + 2u] = bfloat(v.z);
    dst_row[off + 3u] = bfloat(v.w);
  }
}
// Metal 3.2 simdgroup_matrix Tiled Prefill Kernels (BM=32, BN=64, BK=32, 4 SGs) Compiles cleanly under both -std=metal
