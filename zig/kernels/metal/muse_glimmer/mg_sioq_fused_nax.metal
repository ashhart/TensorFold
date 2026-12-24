// Muse Glimmer 1.5 SiOQ v0.9.8 fused Metal 4.1 NAX prefill QKVG and gate_up SwiGLU kernels.
#include "mg_common.h"
#include "mg_sioq_common.h"

// Metal 4.1 NAX Direct-BF16 Prefill (HI6, HSQ4, KVG Batched, and Gate+Up+SwiGLU)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_prefill_bf16(
    const device int8_t*          act_i8        [[buffer(0)]],
    const device float*           act_scales_b  [[buffer(1)]],
    const device uint8_t*         codes         [[buffer(2)]],
    const device uint8_t*         scales_packed [[buffer(3)]],
    device bfloat*                out_y         [[buffer(4)]],
    constant MgSioqGemmBf16Args&  a             [[buffer(5)]],
    uint3 tgid                                  [[threadgroup_position_in_grid]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]) {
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
  const device int8_t* lut_dev = reinterpret_cast<const device int8_t*>(scales_packed);

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));

  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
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
  const device half*    scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u);

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? float(scales_f16[size_t(col0 + t) * nb + kb]) : 0.0f;
    }

    threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
    const device uint4* lo4_v = reinterpret_cast<const device uint4*>(lo4_row + size_t(kb) * 64u + half_k * 32u);
    const device uint2* hi2_v = reinterpret_cast<const device uint2*>(hi2_row + size_t(kb) * 32u + half_k * 16u);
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
      out_y[size_t(row0 + rr) * a.y_stride + (col0 + cc)] = bfloat(f_acc[e]);
    }
  }
}

template <bool BLK128>
inline void mg_sioq_hsq4_g16_prefill_bf16_impl(
    const device int8_t*  act_i8,
    const device float*   act_scales,
    const device uint8_t* hsq_codes,
    const device uint8_t* hsq_scales,
    device bfloat*        out_y,
    uint M, uint N, uint K, uint y_stride,
    uint col0, uint row0,
    threadgroup int8_t*   tg_a,
    threadgroup int8_t*   tg_w,
    threadgroup float*    tg_as,
    uint sg, uint lane) {
  if (row0 >= M || col0 >= N) return;
  const uint live_rows = metal::min(64u, M - row0);
  const uint live_cols = metal::min(64u, N - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = K >> 7u;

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
  const device uint8_t* sub_u4    = hsq_scales + size_t(N) * 2u;
  const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hsq_codes + size_t(wr_src) * (K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_u4    + size_t(wr_src) * (K >> 5u) + half_k * 2u;

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8 + size_t(ar_src) * K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (BLK128) {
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

    if (BLK128) {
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
      if (BLK128) {
        out_y[size_t(row0 + rr) * y_stride + (col0 + cc)] = bfloat(f_acc[e] * ws);
      } else {
        out_y[size_t(row0 + rr) * y_stride + (col0 + cc)] = bfloat((float(acc[e]) * act_scales[row0 + rr]) * ws);
      }
    }
  }
}

template <bool BLK128>
inline void mg_sioq_hsq4_g16_kvg_prefill_nax_impl(
    const device int8_t*           act_i8,
    const device float*            act_scales,
    const device uint8_t*          k_codes,
    const device uint8_t*          k_scales,
    const device uint8_t*          v_codes,
    const device uint8_t*          v_scales,
    const device uint8_t*          g_codes,
    const device uint8_t*          g_scales,
    device bfloat*                 y_k,
    device bfloat*                 y_v,
    device bfloat*                 y_g,
    constant MgSioqKvgPrefillArgs& a,
    threadgroup int8_t*            tg_a,
    threadgroup int8_t*            tg_w,
    threadgroup float*             tg_as,
    uint3 tgid, uint sg, uint lane) {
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
  } else {
    return;
  }
  const device uint8_t* codes  = (slot == 0u) ? k_codes  : (slot == 1u) ? v_codes  : g_codes;
  const device uint8_t* scales = (slot == 0u) ? k_scales : (slot == 1u) ? v_scales : g_scales;
  device bfloat*        out_y  = (slot == 0u) ? y_k      : (slot == 1u) ? y_v      : y_g;
  const device int8_t*  s_act  = act_i8 + a.act_i8_off[slot];
  const device float*   s_asc  = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.act_sc_off[slot]);
  mg_sioq_hsq4_g16_prefill_bf16_impl<BLK128>(
      s_act, s_asc, codes, scales, out_y,
      a.M, a.N[slot], a.K, a.y_stride[slot],
      tg_loc * 64u, tgid.y * 64u, tg_a, tg_w, tg_as, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_rot_nax(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[1];
  mg_sioq_hsq4_g16_kvg_prefill_nax_impl<false>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_blk128_nax(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  mg_sioq_hsq4_g16_kvg_prefill_nax_impl<true>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}

// Direct-NAX HSQ4_GAUSS_G16 64x64 Fused Gate+Up+SwiGLU Prefill (reuses 16 KiB tg_a+tg_w). Grid: (ceil(N/64), ceil(M/64
template <bool BLK128>
inline void mg_sioq_hsq4_g16_gu_swiglu_prefill_nax_impl(
    const device int8_t*         act_i8,
    const device float*          act_scales,
    const device uint8_t*        wg_codes,
    const device uint8_t*        wg_scales,
    const device uint8_t*        wu_codes,
    const device uint8_t*        wu_scales,
    device bfloat*               out_act,
    constant MgSioqGuSwigluArgs& a,
    threadgroup int8_t*          tg_a,
    threadgroup int8_t*          tg_w,
    threadgroup float*           tg_as,
    uint3 tgid, uint sg, uint lane) {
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
  auto acc_g = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  auto acc_u = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = acc_g.get_capacity();

  float f_g[32], f_u[32];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) {
    acc_g[e] = 0; acc_u[e] = 0;
    f_g[e] = 0.0f; f_u[e] = 0.0f;
  }

  const device int8_t*  act_i8_g = act_i8 + a.g_act_i8_off;
  const device int8_t*  act_i8_u = act_i8 + a.u_act_i8_off;
  const device float*   act_sc_g = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.g_act_sc_off);
  const device float*   act_sc_u = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.u_act_sc_off);
  const device half*    wg_super = reinterpret_cast<const device half*>(wg_scales);
  const device uint8_t* wg_sub   = wg_scales + size_t(a.N) * 2u;
  const device half*    wu_super = reinterpret_cast<const device half*>(wu_scales);
  const device uint8_t* wu_sub   = wu_scales + size_t(a.N) * 2u;

  const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);

  // Pass 1: gate_proj
  {
    const device uint8_t* wc_base = wg_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = wg_sub   + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;
    for (uint kb = 0u; kb < nb; ++kb) {
      const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8_g + size_t(ar_src) * a.K + size_t(kb) * 128u + half_k * 64u);
      threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
      dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
      if (BLK128) {
        if (t < 64u) tg_as[t] = (t < live_rows) ? act_sc_g[size_t(row0 + t) * nb + kb] : 0.0f;
      }
      threadgroup char4* tgw4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
      const device uint32_t* cp32 = reinterpret_cast<const device uint32_t*>(wc_base + size_t(kb) * 64u);
      const device uint8_t*  sp   = ws_base + size_t(kb) * 4u;
      const uint8_t sp0 = sp[0], sp1 = sp[1];
      const uint32_t m_off[4] = {
        uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
        uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
      };
      HINT_UNROLL
      for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0], w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(a_sl, b_sl, acc_g);
      if (BLK128) {
        HINT_UNROLL
        for (uint e = 0u; e < cap; ++e) {
          const auto idx = acc_g.get_multidimensional_index(e);
          f_g[e] += float(acc_g[e]) * tg_as[tm + uint(idx[1])];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Pass 2: up_proj (reuses tg_a & tg_w cleanly after barrier at end of Pass 1)
  {
    const device uint8_t* wc_base = wu_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = wu_sub   + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;
    for (uint kb = 0u; kb < nb; ++kb) {
      const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8_u + size_t(ar_src) * a.K + size_t(kb) * 128u + half_k * 64u);
      threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
      dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
      if (BLK128) {
        if (t < 64u) tg_as[t] = (t < live_rows) ? act_sc_u[size_t(row0 + t) * nb + kb] : 0.0f;
      }
      threadgroup char4* tgw4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
      const device uint32_t* cp32 = reinterpret_cast<const device uint32_t*>(wc_base + size_t(kb) * 64u);
      const device uint8_t*  sp   = ws_base + size_t(kb) * 4u;
      const uint8_t sp0 = sp[0], sp1 = sp[1];
      const uint32_t m_off[4] = {
        uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
        uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
      };
      HINT_UNROLL
      for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0], w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(a_sl, b_sl, acc_u);
      if (BLK128) {
        HINT_UNROLL
        for (uint e = 0u; e < cap; ++e) {
          const auto idx = acc_u.get_multidimensional_index(e);
          f_u[e] += float(acc_u[e]) * tg_as[tm + uint(idx[1])];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc_g.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const uint gcol = col0 + cc;
      const uint grow = row0 + rr;
      const float g_f32 = BLK128 ? (f_g[e] * float(wg_super[gcol])) : ((float(acc_g[e]) * act_sc_g[grow]) * float(wg_super[gcol]));
      const float u_f32 = BLK128 ? (f_u[e] * float(wu_super[gcol])) : ((float(acc_u[e]) * act_sc_u[grow]) * float(wu_super[gcol]));
      const float gv = float(bfloat(g_f32));
      const float uv = float(bfloat(u_f32));
      out_act[size_t(grow) * a.y_stride + gcol] = bfloat((gv * (1.0f / (1.0f + precise::exp(-gv)))) * uv);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_rot_nax(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[1];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_nax_impl<false>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a, tg_w, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_blk128_nax(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_nax_impl<true>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a, tg_w, tg_as, tgid, sg, lane);
}
#endif // __METAL_VERSION__ >= 400

// Metal 3.2 simdgroup_matrix Direct-BF16 Prefill (HI6, KVG Batched, Gate+Up+SwiGLU)
