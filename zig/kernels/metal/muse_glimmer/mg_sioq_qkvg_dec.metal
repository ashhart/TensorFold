// Muse Glimmer 1.5 SiOQ v0.9.8 fused decode QKVG and gate_up SwiGLU kernels.
#include "mg_common.h"
#include "mg_sioq_common.h"

template <uint TM, bool UNROLL2>
inline void mg_sioq_hi6_lut64_decode_bf16_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    const device int8_t*   lut,
    device bfloat*         out_y,
    uint y_stride, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;

  uint kb = 0u;
  if (UNROLL2) {
    for (; kb + 1u < nb; kb += 2u) {
      const uint ko0 = kb * 128u + l16 * 8u;
      const uint ko1 = ko0 + 128u;
      const uint32_t l0 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
      const uint32_t h0 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
      const uint32_t l1 = valid_n ? lo4_32[(kb + 1u) * 16u + l16] : 0u;
      const uint32_t h1 = valid_n ? uint(hi2_16[(kb + 1u) * 16u + l16]) : 0u;
      float4 w00, w01, w10, w11;
      mg_sioq_hi6_lut64_unpack_f4(lut, l0, h0, w00, w01);
      mg_sioq_hi6_lut64_unpack_f4(lut, l1, h1, w10, w11);
      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

      float d0[TM], d1[TM];
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *reinterpret_cast<const device uint2*>(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *reinterpret_cast<const device uint2*>(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      #pragma unroll
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = mg_sioq_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = mg_sioq_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      #pragma unroll
      for (; mi + 2u <= TM; mi += 2u) {
        const float2 s0 = mg_sioq_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
        const float2 s1 = mg_sioq_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
      }
      if (mi < TM) {
        d0[mi] = mg_sioq_half_simd_sum_f(d0[mi]);
        d1[mi] = mg_sioq_half_simd_sum_f(d1[mi]);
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
    mg_sioq_hi6_lut64_unpack_f4(lut, l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;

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

    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) out_y[size_t(m) * y_stride + n] = bfloat(facc[m]);
  }
}

template <uint TM, bool BLK128>
inline void mg_sioq_hsq4_g16_decode_bf16_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales,
    const device uint32_t* codes32_row,
    const device uint8_t*  sub_u4_row,
    float                  super_w,
    device bfloat*         out_y,
    uint y_stride, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float   facc[TM];
  int32_t iacc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    facc[m] = 0.0f;
    iacc[m] = 0;
  }

  for (uint kb = 0u; kb < nb; ++kb) {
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

    if (BLK128) {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) facc[m] += ds[m] * act_scales[size_t(m) * nb + kb];
    } else {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) iacc[m] += int32_t(ds[m]);
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      if (BLK128) {
        out_y[size_t(m) * y_stride + n] = bfloat(facc[m] * super_w);
      } else {
        out_y[size_t(m) * y_stride + n] = bfloat((float(iacc[m]) * act_scales[m]) * super_w);
      }
    }
  }
}

// Grid: (sum(ceilDiv(N_i, 8)), 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_qkvg_decode_bf16(
    const device int8_t*      act_i8     [[buffer(0)]],
    const device float*       act_scales [[buffer(1)]],
    const device uint8_t*     q_codes    [[buffer(2)]],
    const device uint8_t*     q_scales   [[buffer(3)]],
    const device uint8_t*     k_codes    [[buffer(4)]],
    const device uint8_t*     k_scales   [[buffer(5)]],
    const device uint8_t*     v_codes    [[buffer(6)]],
    const device uint8_t*     v_scales   [[buffer(7)]],
    const device uint8_t*     g_codes    [[buffer(8)]],
    const device uint8_t*     g_scales   [[buffer(9)]],
    device bfloat*            y_q        [[buffer(10)]],
    device bfloat*            y_k        [[buffer(11)]],
    device bfloat*            y_v        [[buffer(12)]],
    device bfloat*            y_g        [[buffer(13)]],
    constant MgSioqQkvgArgs&  a          [[buffer(14)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const uint tg = tgid.x;
  uint slot = 0u;
  uint tg_loc = tg;
  if (tg < a.tg_end[0]) {
    slot = 0u;
    tg_loc = tg;
  } else if (tg < a.tg_end[1]) {
    slot = 1u;
    tg_loc = tg - a.tg_end[0];
  } else if (tg < a.tg_end[2]) {
    slot = 2u;
    tg_loc = tg - a.tg_end[1];
  } else if (tg < a.tg_end[3]) {
    slot = 3u;
    tg_loc = tg - a.tg_end[2];
  } else {
    return;
  }

  const uint N = a.N[slot];
  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint y_stride = a.y_stride[slot];
  const uint half_sg = lane >> 4u;
  const uint l16 = lane & 15u;
  const uint n_sg_base = tg_loc * 8u + sg * 2u;
  if (n_sg_base >= N) return;
  const uint n = n_sg_base + half_sg;
  const bool valid_n = (n < N);
  const uint n_safe = valid_n ? n : 0u;

  const device uint8_t* codes  = (slot == 0u) ? q_codes  : (slot == 1u) ? k_codes  : (slot == 2u) ? v_codes  : g_codes;
  const device uint8_t* scales = (slot == 0u) ? q_scales : (slot == 1u) ? k_scales : (slot == 2u) ? v_scales : g_scales;
  device bfloat*        out_y  = (slot == 0u) ? y_q      : (slot == 1u) ? y_k      : (slot == 2u) ? y_v      : y_g;
  const device int8_t*  s_act  = act_i8 + a.act_i8_off[slot];
  const device float*   s_asc  = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.act_sc_off[slot]);

  if (a.kind[slot] == 1u) {
    const device int8_t* lut = reinterpret_cast<const device int8_t*>(scales);
    const uint lo_bytes = K >> 1u;
    const uint row_bytes = lo_bytes + (K >> 2u);
    const device uint32_t* lo4_32 = reinterpret_cast<const device uint32_t*>(codes + size_t(n_safe) * row_bytes);
    const device uint16_t* hi2_16 = reinterpret_cast<const device uint16_t*>(codes + size_t(n_safe) * row_bytes + lo_bytes);
    const device half*     s_row  = reinterpret_cast<const device half*>(scales + 64u) + size_t(n_safe) * nb;
    switch (a.M) {
      case 1u: mg_sioq_hi6_lut64_decode_bf16_impl<1u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hi6_lut64_decode_bf16_impl<2u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hi6_lut64_decode_bf16_impl<3u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hi6_lut64_decode_bf16_impl<4u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hi6_lut64_decode_bf16_impl<5u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hi6_lut64_decode_bf16_impl<6u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hi6_lut64_decode_bf16_impl<7u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hi6_lut64_decode_bf16_impl<8u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
    }
  } else {
    const device half*     super_f16 = reinterpret_cast<const device half*>(scales);
    const device uint8_t*  sub_u4    = scales + size_t(N) * 2u;
    const device uint32_t* codes32   = reinterpret_cast<const device uint32_t*>(codes + size_t(n_safe) * (K >> 1u));
    const device uint8_t*  sub_row   = sub_u4 + size_t(n_safe) * (K >> 5u);
    const float super_w = valid_n ? float(super_f16[n_safe]) : 0.0f;
    if (a.blk128[slot] != 0u) {
      switch (a.M) {
        case 1u: mg_sioq_hsq4_g16_decode_bf16_impl<1u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 2u: mg_sioq_hsq4_g16_decode_bf16_impl<2u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 3u: mg_sioq_hsq4_g16_decode_bf16_impl<3u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 4u: mg_sioq_hsq4_g16_decode_bf16_impl<4u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 5u: mg_sioq_hsq4_g16_decode_bf16_impl<5u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 6u: mg_sioq_hsq4_g16_decode_bf16_impl<6u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 7u: mg_sioq_hsq4_g16_decode_bf16_impl<7u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        default: mg_sioq_hsq4_g16_decode_bf16_impl<8u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
      }
    } else {
      switch (a.M) {
        case 1u: mg_sioq_hsq4_g16_decode_bf16_impl<1u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 2u: mg_sioq_hsq4_g16_decode_bf16_impl<2u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 3u: mg_sioq_hsq4_g16_decode_bf16_impl<3u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 4u: mg_sioq_hsq4_g16_decode_bf16_impl<4u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 5u: mg_sioq_hsq4_g16_decode_bf16_impl<5u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 6u: mg_sioq_hsq4_g16_decode_bf16_impl<6u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 7u: mg_sioq_hsq4_g16_decode_bf16_impl<7u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        default: mg_sioq_hsq4_g16_decode_bf16_impl<8u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
      }
    }
  }
}

// Fused HSQ4_GAUSS_G16 Gate+Up+SwiGLU Decode (M = 1..8, 1 launch, 0 barriers)

template <uint TM, bool BLK128>
inline void mg_sioq_hsq4_g16_gu_swiglu_decode_impl(
    const device int8_t*   act_i8_g,
    const device float*    act_sc_g,
    const device int8_t*   act_i8_u,
    const device float*    act_sc_u,
    const device uint32_t* wg_codes32,
    const device uint8_t*  wg_sub_u4,
    float                  wg_super,
    const device uint32_t* wu_codes32,
    const device uint8_t*  wu_sub_u4,
    float                  wu_super,
    device bfloat*         out_act,
    uint y_stride, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float   facc_g[TM], facc_u[TM];
  int32_t iacc_g[TM], iacc_u[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    facc_g[m] = 0.0f; facc_u[m] = 0.0f;
    iacc_g[m] = 0;    iacc_u[m] = 0;
  }

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint g16 = l16 >> 1u;
    const uint g_sb = valid_n ? uint(wg_sub_u4[kb * 4u + (g16 >> 1u)]) : 0u;
    const uint u_sb = valid_n ? uint(wu_sub_u4[kb * 4u + (g16 >> 1u)]) : 0u;
    const uint g_mg4 = (g16 & 1u) ? (g_sb >> 4u) : (g_sb & 0x0Fu);
    const uint u_mg4 = (g16 & 1u) ? (u_sb >> 4u) : (u_sb & 0x0Fu);
    const uint32_t gw32 = valid_n ? wg_codes32[kb * 16u + l16] : 0u;
    const uint32_t uw32 = valid_n ? wu_codes32[kb * 16u + l16] : 0u;
    float4 gw0, gw1, uw0, uw1;
    mg_sioq_hsq4_g16_unpack8_f4(gw32, MG_SIOQ_HSQ4_G16_TAB + (g_mg4 << 4u), gw0, gw1);
    mg_sioq_hsq4_g16_unpack8_f4(uw32, MG_SIOQ_HSQ4_G16_TAB + (u_mg4 << 4u), uw0, uw1);

    const uint ko = kb * 128u + l16 * 8u;
    float dg[TM], du[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 aug = *reinterpret_cast<const device uint2*>(act_i8_g + size_t(m) * K + ko);
      const uint2 auu = *reinterpret_cast<const device uint2*>(act_i8_u + size_t(m) * K + ko);
      dg[m] = metal::dot(float4(as_type<char4>(aug.x)), gw0) + metal::dot(float4(as_type<char4>(aug.y)), gw1);
      du[m] = metal::dot(float4(as_type<char4>(auu.x)), uw0) + metal::dot(float4(as_type<char4>(auu.y)), uw1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 sg4 = mg_sioq_half_simd_sum4_f(float4(dg[mi], dg[mi + 1u], dg[mi + 2u], dg[mi + 3u]));
      const float4 su4 = mg_sioq_half_simd_sum4_f(float4(du[mi], du[mi + 1u], du[mi + 2u], du[mi + 3u]));
      dg[mi + 0u] = sg4.x; dg[mi + 1u] = sg4.y; dg[mi + 2u] = sg4.z; dg[mi + 3u] = sg4.w;
      du[mi + 0u] = su4.x; du[mi + 1u] = su4.y; du[mi + 2u] = su4.z; du[mi + 3u] = su4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 sg2 = mg_sioq_half_simd_sum2_f(float2(dg[mi], dg[mi + 1u]));
      const float2 su2 = mg_sioq_half_simd_sum2_f(float2(du[mi], du[mi + 1u]));
      dg[mi + 0u] = sg2.x; dg[mi + 1u] = sg2.y;
      du[mi + 0u] = su2.x; du[mi + 1u] = su2.y;
    }
    if (mi < TM) {
      dg[mi] = mg_sioq_half_simd_sum_f(dg[mi]);
      du[mi] = mg_sioq_half_simd_sum_f(du[mi]);
    }

    if (BLK128) {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        facc_g[m] += dg[m] * act_sc_g[size_t(m) * nb + kb];
        facc_u[m] += du[m] * act_sc_u[size_t(m) * nb + kb];
      }
    } else {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        iacc_g[m] += int32_t(dg[m]);
        iacc_u[m] += int32_t(du[m]);
      }
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const float g_f32 = BLK128 ? (facc_g[m] * wg_super) : ((float(iacc_g[m]) * act_sc_g[m]) * wg_super);
      const float u_f32 = BLK128 ? (facc_u[m] * wu_super) : ((float(iacc_u[m]) * act_sc_u[m]) * wu_super);
      const float gv = float(bfloat(g_f32));
      const float uv = float(bfloat(u_f32));
      out_act[size_t(m) * y_stride + n] = bfloat((gv * (1.0f / (1.0f + precise::exp(-gv)))) * uv);
    }
  }
}

// Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_decode(
    const device int8_t*        act_i8     [[buffer(0)]],
    const device float*         act_scales [[buffer(1)]],
    const device uint8_t*       wg_codes   [[buffer(2)]],
    const device uint8_t*       wg_scales  [[buffer(3)]],
    const device uint8_t*       wu_codes   [[buffer(4)]],
    const device uint8_t*       wu_scales  [[buffer(5)]],
    device bfloat*              out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a         [[buffer(7)]],
    constant uint&              blk128     [[buffer(8)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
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
  const device int8_t*  act_i8_g = act_i8 + a.g_act_i8_off;
  const device int8_t*  act_i8_u = act_i8 + a.u_act_i8_off;
  const device float*   act_sc_g = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.g_act_sc_off);
  const device float*   act_sc_u = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.u_act_sc_off);

  const device half*     wg_super_p = reinterpret_cast<const device half*>(wg_scales);
  const device uint8_t*  wg_sub_p   = wg_scales + size_t(a.N) * 2u;
  const device uint32_t* wg_c32     = reinterpret_cast<const device uint32_t*>(wg_codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t*  wg_sub_row = wg_sub_p + size_t(n_safe) * (K >> 5u);
  const float wg_super = valid_n ? float(wg_super_p[n_safe]) : 0.0f;

  const device half*     wu_super_p = reinterpret_cast<const device half*>(wu_scales);
  const device uint8_t*  wu_sub_p   = wu_scales + size_t(a.N) * 2u;
  const device uint32_t* wu_c32     = reinterpret_cast<const device uint32_t*>(wu_codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t*  wu_sub_row = wu_sub_p + size_t(n_safe) * (K >> 5u);
  const float wu_super = valid_n ? float(wu_super_p[n_safe]) : 0.0f;

  if (blk128 != 0u) {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<1u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<2u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<3u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<4u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<5u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<6u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<7u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<8u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
    }
  } else {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<1u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<2u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<3u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<4u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<5u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<6u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<7u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<8u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
    }
  }
}
