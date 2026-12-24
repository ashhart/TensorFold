// NemoChonk SiOQ v0.9.8 Metal kernels: uniform HI6_G128 decode/NAX prefill, FWHT-128 quant, cast, and top-6.
#include "sioq_hi6_lut64.metal"
#include "nc_common.h"
#include "experts_common.h"

struct NcSioqQuantArgs {
  uint M;
  uint K;
  uint x_stride;
  uint flags; // bit 0: apply rot_signs + FWHT-128
};

struct NcSioqCastArgs {
  uint M;
  uint N;
  uint y_stride;
  float clamp_scale;
};

// BF16 activation optional SplitMix64 sign + FWHT-128 + I8_BLK128 quant; grid (M, 1, 1), TG (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_bf16_fwht_quant_i8_blk128(
    const device bfloat*      x_bf16       [[buffer(0)]],
    const device float*       rot_signs    [[buffer(1)]],
    device int8_t*            act_i8       [[buffer(2)]],
    device float*             act_scales_b [[buffer(3)]],
    constant NcSioqQuantArgs& a            [[buffer(4)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_rot = (a.flags & 1u) != 0u;
  const device bfloat* x_row = x_bf16 + size_t(row) * a.x_stride;
  device int8_t*       q_row = act_i8 + size_t(row) * K;
  device float*        s_row = act_scales_b + size_t(row) * nb;

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      sioq_fwht128_exact_simd4(v, lane);
    }
    float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                            metal::max(metal::abs(v.z), metal::abs(v.w)));
    amax = simd_max(amax);
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (lane == 0u) s_row[kb] = sc;
    *reinterpret_cast<device char4*>(q_row + off) = char4(
        int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
  }
}

// Strided FP32 -> BF16 output cast; grid (ceil(N/256), M, 1), TG (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_sioq_f32_to_bf16(
    const device float*      in_f32  [[buffer(0)]],
    device bfloat*           out_bf  [[buffer(1)]],
    constant NcSioqCastArgs& a       [[buffer(2)]],
    uint2 tid                        [[thread_position_in_grid]]) {
  if (tid.x >= a.N || tid.y >= a.M) return;
  float v = in_f32[size_t(tid.y) * a.N + tid.x];
  if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
  out_bf[size_t(tid.y) * a.y_stride + tid.x] = bfloat(v);
}

// Deterministic top-6 insert matching nc_lbf11_top6_ins (higher value wins; lower token id breaks ties).
inline void nc_sioq_top6_ins(float v, uint tok, thread float (&bv)[6], thread uint (&bi)[6]) {
  if (v < bv[5] || (v == bv[5] && tok >= bi[5])) return;
  int p = 5;
  while (p > 0 && (v > bv[p - 1] || (v == bv[p - 1] && tok < bi[p - 1]))) {
    bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; --p;
  }
  bv[p] = v; bi[p] = tok;
}

// Stage 1 top-6 and online LSE over FP32 logits [rows, V]; grid (ntg, rows, 1), TG (128, 1, 1), ntg <= 1024.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_f32_top6_part(
    const device float* logits [[buffer(0)]],
    device float* p_vals [[buffer(1)]],   // [rows, ntg, 6]
    device uint* p_ids [[buffer(2)]],     // [rows, ntg, 6]
    device float2* p_lse [[buffer(3)]],   // [rows, ntg] (max_v, sum_exp)
    constant uint& V [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg2 [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sv[128][6];
  threadgroup uint si[128][6];
  threadgroup float sm[128], sl[128];

  const uint tg = tgid.x;
  const uint ntg = ntg2.x;
  const uint r = tgid.y;
  const uint chunk = (V + ntg - 1u) / ntg;
  const uint lo = tg * chunk;
  const uint hi = metal::min(V, lo + chunk);
  const device float* row = logits + ulong(r) * V;

  float bv[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[6] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  float mv = -INFINITY, lv = 0.0f;

  for (uint i = lo + tid; i < hi; i += 128u) {
    const float v = row[i];
    nc_sioq_top6_ins(v, i, bv, bi);
    const float nm = metal::max(mv, v);
    lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), precise::exp(v - nm));
    mv = nm;
  }

  for (uint k = 0u; k < 6u; ++k) { sv[tid][k] = bv[k]; si[tid][k] = bi[k]; }
  sm[tid] = mv;
  sl[tid] = lv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint st = 64u; st > 0u; st >>= 1) {
    if (tid < st) {
      for (uint k = 0u; k < 6u; ++k) nc_sioq_top6_ins(sv[tid + st][k], si[tid + st][k], bv, bi);
      for (uint k = 0u; k < 6u; ++k) { sv[tid][k] = bv[k]; si[tid][k] = bi[k]; }
      const float om = sm[tid + st], ol = sl[tid + st];
      if (ol > 0.0f) {
        const float nm = metal::max(mv, om);
        lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), ol * precise::exp(om - nm));
        mv = nm;
        sm[tid] = mv;
        sl[tid] = lv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    const ulong ob = (ulong(r) * ntg + tg) * 6ul;
    for (uint k = 0u; k < 6u; ++k) { p_vals[ob + k] = bv[k]; p_ids[ob + k] = bi[k]; }
    p_lse[ulong(r) * ntg + tg] = float2(mv, lv);
  }
}

// Uniform HI6 (SIOQ_TIER_HI6=23, SIOQ_SCALE_HI_G128_F16=12, I8_BLK128) unpack and decode helpers.
inline void nc_sioq_hi6_unpack8_f4(
    uint32_t l32,
    uint32_t h16,
    thread float4& w0,
    thread float4& w1) {
  const uint32_t b0 = l32 & 0xFFu, b1 = (l32 >> 8u) & 0xFFu;
  const uint32_t b2 = (l32 >> 16u) & 0xFFu, b3 = l32 >> 24u;
  const uint32_t h0 = h16 & 0xFFu, h1 = (h16 >> 8u) & 0xFFu;
  const uint32_t p0 = (b0 & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                    | (((b0 >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                    | (((b1 & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                    | (((b1 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
  const uint32_t p1 = (b2 & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                    | (((b2 >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                    | (((b3 & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                    | (((b3 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
  const char4 c0 = as_type<char4>(((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u);
  const char4 c1 = as_type<char4>(((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u);
  w0 = float4(c0);
  w1 = float4(c1);
}

template <uint TM, bool UNROLL2>
inline void nc_sioq_hi6_g128_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    device float*          out_C,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  HINT_UNROLL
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
      nc_sioq_hi6_unpack8_f4(l0, h0, w00, w01);
      nc_sioq_hi6_unpack8_f4(l1, h1, w10, w11);
      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

      float d0[TM], d1[TM];
      HINT_UNROLL
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      HINT_UNROLL
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      HINT_UNROLL
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = sioq_hi6_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = sioq_hi6_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      HINT_UNROLL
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

      HINT_UNROLL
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
    nc_sioq_hi6_unpack8_f4(l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;

    float ds[TM];
    HINT_UNROLL
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    HINT_UNROLL
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = sioq_hi6_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    HINT_UNROLL
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = sioq_hi6_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) {
      ds[mi] = sioq_hi6_half_simd_sum_f(ds[mi]);
    }

    HINT_UNROLL
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    HINT_UNROLL
    for (uint m = 0u; m < TM; ++m) out_C[size_t(m) * N + n] = facc[m];
  }
}

// Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1) — 8 rows/TG, 2 rows/SG, odd-N safe, 0-ULP!
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_g128_decode(
    const device int8_t*      act_i8       [[buffer(0)]],
    const device float*       act_scales_b [[buffer(1)]],
    const device uint8_t*     codes        [[buffer(2)]],
    const device half*        w_scales     [[buffer(3)]],
    device float*             out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a            [[buffer(5)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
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
  const device half*     s_row  = w_scales + size_t(n_safe) * nb;

  switch (a.M) {
    case 1u: nc_sioq_hi6_g128_decode_impl<1u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 2u: nc_sioq_hi6_g128_decode_impl<2u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 3u: nc_sioq_hi6_g128_decode_impl<3u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 4u: nc_sioq_hi6_g128_decode_impl<4u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 5u: nc_sioq_hi6_g128_decode_impl<5u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 6u: nc_sioq_hi6_g128_decode_impl<6u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 7u: nc_sioq_hi6_g128_decode_impl<7u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
    default: nc_sioq_hi6_g128_decode_impl<8u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, out_C, a.N, K, nb, n, valid_n, l16); break;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Uniform HI6 (HI_G128_F16, I8_BLK128) Metal 4.1 NAX prefill (64x64); grid (ceil(N/64), ceil(M/64)), TG (128).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_g128_prefill(
    const device int8_t*      act_i8       [[buffer(0)]],
    const device float*       act_scales_b [[buffer(1)]],
    const device uint8_t*     codes        [[buffer(2)]],
    const device half*        w_scales     [[buffer(3)]],
    device float*             out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a            [[buffer(5)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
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

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = (const device uint4*)(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? float(w_scales[size_t(col0 + t) * nb + kb]) : 0.0f;
    }

    threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + half_k * 64u);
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
        const uint32_t b0 = l32 & 0xFFu, b1 = (l32 >> 8u) & 0xFFu;
        const uint32_t b2 = (l32 >> 16u) & 0xFFu, b3 = l32 >> 24u;
        const uint32_t h0 = h16 & 0xFFu, h1 = (h16 >> 8u) & 0xFFu;
        const uint32_t p0 = (b0 & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                          | (((b0 >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                          | (((b1 & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                          | (((b1 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
        const uint32_t p1 = (b2 & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                          | (((b2 >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                          | (((b3 & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                          | (((b3 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
        const uint base = (b * 4u + j) * 2u;
        dst32[base + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
        dst32[base + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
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
