// Metal 4.0 fast exact-rounded FITQ 2.0 dense (unpack + full-K NAX) and MoE (DB smW) kernels.
#include "fitq2_exact_bridge_common.h"

#if __METAL_VERSION__ >= 400
template <uint CODE>
inline void nc_fq2e_unpack_w_impl(
    const device uint* W, device uint4* W_i8, constant NcFq2eArgs& a,
    uint2 tid, uint2 tg) {
  const uint nr = tg.y * 16u + tid.y;
  const uint kt = tg.x * 16u + tid.x;
  const uint k_tiles = a.k >> 4u;
  if (nr >= a.n || kt >= k_tiles) return;
  const uint n_tiles = a.n >> 4u, nt = nr >> 4u, r = nr & 15u;
  const uint prev_r = (r - 1u) & 15u, gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool odd5 = (r & 1u) != 0u;
  const uint ksub = nc_fq2e_ksub(CODE);
  uint hi, lo, pp, fa, fbv, fc, u0, u1, u2, u3;
  nc_fq2e_ns_load<CODE>(W + (ulong(kt) * n_tiles + nt) * TF_FQ2_SPECS[CODE].W,
                        r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
  nc_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
  W_i8[ulong(nr) * k_tiles + kt] = uint4(
      nc_fq2e_swar_sub(u0, ksub), nc_fq2e_swar_sub(u1, ksub),
      nc_fq2e_swar_sub(u2, ksub), nc_fq2e_swar_sub(u3, ksub));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2e_unpack_w_fq5(
    const device uint* W [[buffer(0)]], device uint4* W_i8 [[buffer(1)]],
    constant NcFq2eArgs& a [[buffer(2)]],
    uint2 tid [[thread_position_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  nc_fq2e_unpack_w_impl<12u>(W, W_i8, a, tid, tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2e_unpack_w_fq6(
    const device uint* W [[buffer(0)]], device uint4* W_i8 [[buffer(1)]],
    constant NcFq2eArgs& a [[buffer(2)]],
    uint2 tid [[thread_position_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  nc_fq2e_unpack_w_impl<14u>(W, W_i8, a, tid, tg);
}

template <uint CODE, uint BM, uint BN, uint NSG, uint SLICES>
inline void nc_fq2e_dense_nax_i8_impl(
    const device int8_t* Xs, const device int8_t* W_i8,
    const device float* S, const device uint* so,
    const device NcFq2eMeta* meta, device uchar* Y, device long* Yi64,
    constant NcFq2eArgs& a, uint tid, uint2 tg_in, uint2 tgs, threadgroup atomic_uint* tg_s4_p) {
  constexpr uint NTHR = NSG * 32u;
  constexpr uint BK = 128u;
  const uint2 tg = nc_fq2e_swizzle_2d(tg_in, tgs, (a.k > 16384u) ? 16u : 8u);
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  if (m0 >= a.m || n0 >= a.n) return;
  const ulong ss = ulong(a.m) * a.k;
  const uint m_lim = min(BM, a.m - m0), n_lim = min(BN, a.n - n0);
  const int32_t m_rem = int32_t(m_lim), n_rem = int32_t(n_lim);
  if (SLICES >= 4u) {
    if (tid == 0u) atomic_store_explicit(tg_s4_p, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ls4 = 0u;
    for (uint r = tid; r < m_lim; r += NTHR) {
      const NcFq2eMeta rm = meta[m0 + r];
      if (rm.fb == 0u && rm.s4_flag != 0u) ls4 |= (1u << (rm.s4_flag - 1u));
    }
    if (ls4 != 0u) atomic_fetch_or_explicit(tg_s4_p, ls4, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint s_mask = (SLICES >= 4u) ? atomic_load_explicit(tg_s4_p, memory_order_relaxed) : 0u;
  const bool run_s4 = (SLICES >= 4u) && (s_mask != 0u);
  const bool run_s5 = (SLICES >= 5u) && ((s_mask & 2u) != 0u);
  const uint n_s = run_s5 ? 5u : (run_s4 ? 4u : 3u);
  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)(W_i8 + ulong(n0) * a.k), dextents<int32_t, 2>(int32_t(a.k), n_rem));
  auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)(Xs + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
  auto c_tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
  constexpr ushort CAP = ushort((BM * BN) / NTHR);
  long acc64[CAP];
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c_tmp.get_capacity(); ++e) acc64[e] = 0l;
  for (uint s = 0u; s < n_s; ++s) {
    auto tAs = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t*)(Xs + ulong(s) * ss + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) c_tmp[e] = 0;
    const uint n_blk = a.k / BK;
    for (uint kb = 0u; kb < n_blk; ++kb) {
      auto as = tAs.slice(int(kb * BK), 0), bs = tB.slice(int(kb * BK), 0);
      op.run(as, bs, c_tmp);
    }
    const uint sh = s * 8u;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
      acc64[e] += long(ulong(long(c_tmp[e])) << sh);
    }
  }
  constexpr uint hc = uint((TF_FQ2_SPECS[CODE].centre256 >> 7) & 1);
  const float unit = as_type<float>(TF_FQ2_SPECS[CODE].unit_bits);
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
    if (!c_tmp.is_valid_element(e)) continue;
    const auto mc = c_tmp.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), row = m0 + uint(mc[1]);
    if (row >= a.m || col >= a.n) continue;
    const NcFq2eMeta rm = meta[row];
    if (rm.fb != 0u) continue;
    const long tx2 = 2l * acc64[e] - (hc != 0u ? rm.sum_x : 0l);
    if (rm.pad != 0u) Yi64[ulong(row) * a.n + col] = tx2;
    else nc_fq2e_store_out(Y, ulong(row) * a.dst_stride + a.col_off + col,
                           fq2_exact_round_i64_to_f32(tx2, rm.e_cut - 1, unit, S[col]),
                           so, col, a.has_so, a.out_f32, a.flags);
  }
}

#define NC_FQ2E_DNAX_I8(NAME, CODE, BM, BN, NSG, SL) \
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] \
void NAME(const device int8_t* Xs [[buffer(0)]], const device int8_t* W_i8 [[buffer(1)]], \
          const device float* S [[buffer(2)]], const device uint* so [[buffer(3)]], \
          const device NcFq2eMeta* meta [[buffer(4)]], device uchar* Y [[buffer(5)]], \
          device long* Yi64 [[buffer(7)]], constant NcFq2eArgs& a [[buffer(6)]], \
          uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]], \
          uint2 tgs [[threadgroups_per_grid]]) { \
  threadgroup atomic_uint tg_s4; \
  nc_fq2e_dense_nax_i8_impl<CODE, BM, BN, NSG, SL>(Xs, W_i8, S, so, meta, Y, Yi64, a, tid, tg, tgs, &tg_s4); \
}
NC_FQ2E_DNAX_I8(nc_fq2e_dense_nax_i8_fq5_128x64_s4, 12u, 128u, 64u, 8u, 4u)
NC_FQ2E_DNAX_I8(nc_fq2e_dense_nax_i8_fq5_128x64_s5, 12u, 128u, 64u, 8u, 5u)
NC_FQ2E_DNAX_I8(nc_fq2e_dense_nax_i8_fq6_128x64_s4, 14u, 128u, 64u, 8u, 4u)
NC_FQ2E_DNAX_I8(nc_fq2e_dense_nax_i8_fq6_128x64_s5, 14u, 128u, 64u, 8u, 5u)

// Two-dispatch 128x128 dense NAX: pass 1 sums slices 0-1; pass 2 adds 2.. and the partial, then finalizes.
inline uint nc_fq2e_dense_nax_pair_sw(const uint n) {
  return (n >= 8192u) ? 1u : 16u;
}

template <uint BM, uint BN, uint NSG>
inline void nc_fq2e_dense_nax_i8_pair1_impl(
    const device int8_t* Xs, const device int8_t* W_i8,
    const device NcFq2eMeta* meta, device long* Yi64,
    constant NcFq2eArgs& a, uint2 tg_in, uint2 tgs) {
  constexpr uint NTHR = NSG * 32u, BK = 128u;
  const uint2 tg = nc_fq2e_swizzle_2d(tg_in, tgs, nc_fq2e_dense_nax_pair_sw(a.n));
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  if (m0 >= a.m || n0 >= a.n) return;
  const ulong ss = ulong(a.m) * a.k;
  const uint m_lim = min(BM, a.m - m0), n_lim = min(BN, a.n - n0);
  const int32_t m_rem = int32_t(m_lim), n_rem = int32_t(n_lim);
  const uint n_blk = a.k / BK;
  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)(W_i8 + ulong(n0) * a.k), dextents<int32_t, 2>(int32_t(a.k), n_rem));
  auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)(Xs + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
  auto c_tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
  constexpr ushort CAP = ushort((BM * BN) / NTHR);
  long acc64[CAP];
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c_tmp.get_capacity(); ++e) acc64[e] = 0l;
  #pragma clang loop unroll(full)
  for (uint l = 0u; l < 2u; ++l) {
    auto tAs = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t*)(Xs + ulong(l) * ss + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) c_tmp[e] = 0;
    for (uint kb = 0u; kb < n_blk; ++kb) {
      auto as = tAs.slice(int(kb * BK), 0), bs = tB.slice(int(kb * BK), 0);
      op.run(as, bs, c_tmp);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
      acc64[e] += long(ulong(long(c_tmp[e])) << (l * 8u));
    }
  }
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
    if (!c_tmp.is_valid_element(e)) continue;
    const auto mc = c_tmp.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), row = m0 + uint(mc[1]);
    if (row >= a.m || col >= a.n) continue;
    const NcFq2eMeta rm = meta[row];
    if (rm.fb != 0u) continue;
    Yi64[ulong(row) * a.n + col] = acc64[e];
  }
}

template <uint BM, uint BN, uint NSG, uint CODE>
inline void nc_fq2e_dense_nax_i8_pair2_impl(
    const device int8_t* Xs, const device int8_t* W_i8,
    const device float* S, const device uint* so,
    const device NcFq2eMeta* meta, device uchar* Y, device long* Yi64,
    constant NcFq2eArgs& a, uint tid, uint2 tg_in, uint2 tgs,
    threadgroup atomic_uint* tg_s4_p) {
  constexpr uint NTHR = NSG * 32u, BK = 128u;
  const uint2 tg = nc_fq2e_swizzle_2d(tg_in, tgs, nc_fq2e_dense_nax_pair_sw(a.n));
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  if (m0 >= a.m || n0 >= a.n) return;
  const ulong ss = ulong(a.m) * a.k;
  const uint m_lim = min(BM, a.m - m0), n_lim = min(BN, a.n - n0);
  const int32_t m_rem = int32_t(m_lim), n_rem = int32_t(n_lim);
  if (a.slices >= 4u) {
    if (tid == 0u) atomic_store_explicit(tg_s4_p, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ls4 = 0u;
    for (uint r = tid; r < m_lim; r += NTHR) {
      const NcFq2eMeta rm = meta[m0 + r];
      if (rm.fb == 0u && rm.s4_flag != 0u) ls4 |= (1u << (rm.s4_flag - 1u));
    }
    if (ls4 != 0u) atomic_fetch_or_explicit(tg_s4_p, ls4, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint s_mask = (a.slices >= 4u) ? atomic_load_explicit(tg_s4_p, memory_order_relaxed) : 0u;
  const bool run_s4 = (a.slices >= 4u) && (s_mask != 0u);
  const bool run_s5 = (a.slices >= 5u) && ((s_mask & 2u) != 0u);
  const uint n_blk = a.k / BK;
  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)(W_i8 + ulong(n0) * a.k), dextents<int32_t, 2>(int32_t(a.k), n_rem));
  auto tA2 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)(Xs + ulong(2) * ss + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
  auto c_tmp = op.template get_destination_cooperative_tensor<decltype(tA2), decltype(tB), int32_t>();
  constexpr ushort CAP = ushort((BM * BN) / NTHR);
  long acc64[CAP];
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c_tmp.get_capacity(); ++e) acc64[e] = 0l;
  {
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) c_tmp[e] = 0;
    for (uint kb = 0u; kb < n_blk; ++kb) {
      auto as = tA2.slice(int(kb * BK), 0), bs = tB.slice(int(kb * BK), 0);
      op.run(as, bs, c_tmp);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
      acc64[e] += long(ulong(long(c_tmp[e])) << 16u);
    }
  }
  if (run_s4) {
    auto tA3 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t*)(Xs + ulong(3) * ss + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) c_tmp[e] = 0;
    for (uint kb = 0u; kb < n_blk; ++kb) {
      auto as = tA3.slice(int(kb * BK), 0), bs = tB.slice(int(kb * BK), 0);
      op.run(as, bs, c_tmp);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
      acc64[e] += long(ulong(long(c_tmp[e])) << 24u);
    }
  }
  if (run_s5) {
    auto tA4 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t*)(Xs + ulong(4) * ss + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) c_tmp[e] = 0;
    for (uint kb = 0u; kb < n_blk; ++kb) {
      auto as = tA4.slice(int(kb * BK), 0), bs = tB.slice(int(kb * BK), 0);
      op.run(as, bs, c_tmp);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
      acc64[e] += long(ulong(long(c_tmp[e])) << 32u);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c_tmp.get_capacity(); ++e) {
    if (!c_tmp.is_valid_element(e)) continue;
    const auto mc = c_tmp.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), row = m0 + uint(mc[1]);
    if (row >= a.m || col >= a.n) continue;
    Yi64[ulong(row) * a.n + col] += acc64[e];
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2e_dense_nax_i8_pair1(
    const device int8_t* Xs [[buffer(0)]], const device int8_t* W_i8 [[buffer(1)]],
    const device NcFq2eMeta* meta [[buffer(2)]], device long* Yi64 [[buffer(3)]],
    constant NcFq2eArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
  nc_fq2e_dense_nax_i8_pair1_impl<128u, 128u, 8u>(Xs, W_i8, meta, Yi64, a, tg, tgs);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2e_dense_nax_i8_pair2_fq5(
    const device int8_t* Xs [[buffer(0)]], const device int8_t* W_i8 [[buffer(1)]],
    const device float* S [[buffer(2)]], const device uint* so [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device uchar* Y [[buffer(5)]],
    constant NcFq2eArgs& a [[buffer(6)]], device long* Yi64 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
  threadgroup atomic_uint tg_s4;
  nc_fq2e_dense_nax_i8_pair2_impl<128u, 128u, 8u, 12u>(Xs, W_i8, S, so, meta, Y, Yi64, a, tid, tg, tgs, &tg_s4);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2e_dense_nax_i8_pair2_fq6(
    const device int8_t* Xs [[buffer(0)]], const device int8_t* W_i8 [[buffer(1)]],
    const device float* S [[buffer(2)]], const device uint* so [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device uchar* Y [[buffer(5)]],
    constant NcFq2eArgs& a [[buffer(6)]], device long* Yi64 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
  threadgroup atomic_uint tg_s4;
  nc_fq2e_dense_nax_i8_pair2_impl<128u, 128u, 8u, 14u>(Xs, W_i8, S, so, meta, Y, Yi64, a, tid, tg, tgs, &tg_s4);
}

// Exact finalize kept out of the NAX pair2 kernel so its MMA loop stays lean.
[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_dense_nax_pair2_fin(
    const device float* S [[buffer(0)]], const device uint* so [[buffer(1)]],
    const device NcFq2eMeta* meta [[buffer(2)]], device uchar* Y [[buffer(3)]],
    device long* Yi64 [[buffer(4)]], constant NcFq2eArgs& a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong total = ulong(a.m) * a.n;
  if (ulong(idx) >= total) return;
  const uint row = idx / a.n;
  const uint col = idx - row * a.n;
  const NcFq2eMeta rm = meta[row];
  if (rm.fb != 0u) return;
  const TfFitq2Spec spec = TF_FQ2_SPECS[a.code];
  const uint hc = uint((spec.centre256 >> 7) & 1);
  const float unit = as_type<float>(spec.unit_bits);
  const long acc2 = 2l * Yi64[ulong(row) * a.n + col] - (hc != 0u ? rm.sum_x : 0l);
  if (rm.pad != 0u) Yi64[ulong(row) * a.n + col] = acc2;
  else nc_fq2e_store_out(Y, ulong(row) * a.dst_stride + a.col_off + col,
                         fq2_exact_round_i64_to_f32(acc2, rm.e_cut - 1, unit, S[col]),
                         so, col, a.has_so, a.out_f32, a.flags);
}

// Fused dense NAX finalize + FWHT128/128 + out_signs; clean rows store, dirty rows keep raw state for peel/fb.
[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_dense_nax_pair2_fin_rot128(
    const device float* S [[buffer(0)]], const device uint* so [[buffer(1)]],
    const device NcFq2eMeta* meta [[buffer(2)]], device uchar* dst [[buffer(3)]],
    device long* Yi64 [[buffer(4)]], constant NcFq2eArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, r = tg.y, n = a.n;
  if (kb >= (n >> 7u) || r >= a.m) return;
  const NcFq2eMeta rm = meta[r];
  if (rm.fb != 0u) return;
  const TfFitq2Spec spec = TF_FQ2_SPECS[a.code];
  const uint hc = uint((spec.centre256 >> 7) & 1);
  const float unit = as_type<float>(spec.unit_bits);
  const uint base = kb << 7u;
  if (rm.pad != 0u) {
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      const long acc2 = 2l * Yi64[ulong(r) * n + c] - (hc != 0u ? rm.sum_x : 0l);
      Yi64[ulong(r) * n + c] = acc2;
    }
    return;
  }
  float v[4];
  #pragma clang loop unroll(full)
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    const long acc2 = 2l * Yi64[ulong(r) * n + c] - (hc != 0u ? rm.sum_x : 0l);
    v[q] = fq2_exact_round_i64_to_f32(acc2, rm.e_cut - 1, unit, S[c]);
  }
  for (uint d = 1u; d < 32u; d <<= 1u) {
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float out[4] = {(a0 + a2) * 0.0078125f, (a1 + a3) * 0.0078125f,
                        (a0 - a2) * 0.0078125f, (a1 - a3) * 0.0078125f};
  const ulong drow = ulong(r) * a.dst_stride + a.col_off;
  #pragma clang loop unroll(full)
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = out[q];
    if (a.has_so != 0u && ((so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    if (a.out_f32 != 0u) reinterpret_cast<device float*>(dst)[drow + c] = val;
    else reinterpret_cast<device bfloat*>(dst)[drow + c] = bfloat(val);
  }
}

// Double-buffered W_LD=128 compact-tile MoE fq3p5 NAX kernel.
template <uint BM, uint NSG, uint SLICES>
inline void nc_fq2e_moe_nax_fast_impl(
    const device int8_t* Xs, const device uchar* w0, const device uchar* w1,
    const device uchar* s_slab, const device NcFq2eDesc* descs,
    const device uint* boff, const device uint* bcnt, const device uint* rids,
    const device uint2* tiles, const device NcFq2eMeta* meta,
    device bfloat* Y, device long* Yi64, constant NcFq2eArgs& a,
    uint tid, uint2 tg_in, uint2 tgs, threadgroup int8_t* smW, threadgroup atomic_uint* tg_s4_p) {
  constexpr uint BN = 64u, BK = 128u, NTHR = NSG * 32u;
  const uint2 tg = nc_fq2e_swizzle_2d(tg_in, tgs, 8u);
  constexpr uint W_LD = 128u, W_LD_U = W_LD >> 2u, BUF_ELEMS = BN * W_LD;
  constexpr uint TPT = 512u / NTHR;
  const uint2 tl = tiles[tg.y];
  const uint eid = tl.x, m_loc = tl.y, n0 = tg.x * BN;
  const uint cnt = bcnt[eid];
  if (m_loc >= cnt || n0 >= a.n) return;
  const NcFq2eDesc d = descs[eid];
  const uint n_tiles = a.n >> 4u, nt0 = n0 >> 4u;
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  const ulong ss = ulong(a.m) * a.k;
  const uint base_row = boff[eid] + m_loc;
  const uint m_lim = min(BM, cnt - m_loc);
  const int32_t m_rem = int32_t(m_lim);
  const float unit = as_type<float>(TF_FQ2_SPECS[9u].unit_bits);

  if (SLICES >= 4u) {
    if (tid == 0u) atomic_store_explicit(tg_s4_p, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ls4 = 0u;
    for (uint r = tid; r < m_lim; r += NTHR) {
      const NcFq2eMeta rm = meta[base_row + r];
      if (rm.fb == 0u && rm.s4_flag != 0u) ls4 |= (1u << (rm.s4_flag - 1u));
    }
    if (ls4 != 0u) atomic_fetch_or_explicit(tg_s4_p, ls4, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint s_mask = (SLICES >= 4u) ? atomic_load_explicit(tg_s4_p, memory_order_relaxed) : 0u;
  const bool run_s4 = (SLICES >= 4u) && (s_mask != 0u);
  const bool run_s5 = (SLICES >= 5u) && ((s_mask & 2u) != 0u);

  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tw0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(smW, dextents<int32_t, 2>(W_LD, BN));
  auto tw1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(smW + BUF_ELEMS, dextents<int32_t, 2>(W_LD, BN));
  auto tB0 = tw0.slice(0, 0);
  auto tB1 = tw1.slice(0, 0);
  auto a_dmy = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), m_rem));
  auto c0 = op.template get_destination_cooperative_tensor<decltype(a_dmy), decltype(tB0), int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(a_dmy), decltype(tB0), int32_t>();
  auto c2 = op.template get_destination_cooperative_tensor<decltype(a_dmy), decltype(tB0), int32_t>();
  auto c3 = op.template get_destination_cooperative_tensor<decltype(a_dmy), decltype(tB0), int32_t>();
  auto c4 = op.template get_destination_cooperative_tensor<decltype(a_dmy), decltype(tB0), int32_t>();
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) {
    c0[e] = 0; c1[e] = 0; c2[e] = 0;
    if constexpr (SLICES >= 4u) c3[e] = 0;
    if constexpr (SLICES >= 5u) c4[e] = 0;
  }

  auto fetch_w = [&](uint kb, thread uint (&hi)[TPT], thread uint (&lo)[TPT],
                     thread uint (&pp)[TPT], thread uint (&fa)[TPT]) {
    const uint kt0 = kb * 8u;
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < TPT; ++q) {
      const uint idx = tid + q * NTHR;
      const uint nr = idx & 63u, kt_l = idx >> 6u, nt = nt0 + (nr >> 4u), r = nr & 15u;
      const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
      const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
      uint fbv, fc;
      nc_fq2e_ns_load<9u>(W + (ulong(kt0 + kt_l) * n_tiles + nt) * 28u,
                          r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, hi[q], lo[q], pp[q], fa[q], fbv, fc);
    }
  };
  auto store_w = [&](uint buf_idx, thread uint (&hi)[TPT], thread uint (&lo)[TPT],
                     thread uint (&pp)[TPT], thread uint (&fa)[TPT]) {
    threadgroup uint* base = reinterpret_cast<threadgroup uint*>(smW + buf_idx * BUF_ELEMS);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < TPT; ++q) {
      const uint idx = tid + q * NTHR;
      const uint nr = idx & 63u, kt_l = idx >> 6u, r = nr & 15u;
      const uint w3 = (3u * r + 2u) >> 2u;
      const uint sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
      uint u0, u1, u2, u3;
      nc_fq2e_ns_dec_u<9u>(hi[q], lo[q], pp[q], fa[q], 0u, 0u, sh3, false, u0, u1, u2, u3);
      threadgroup uint* dst = base + nr * W_LD_U + kt_l * 4u;
      dst[0] = nc_fq2e_swar_sub(u0, 0x6B6B6B6Bu); dst[1] = nc_fq2e_swar_sub(u1, 0x6B6B6B6Bu);
      dst[2] = nc_fq2e_swar_sub(u2, 0x6B6B6B6Bu); dst[3] = nc_fq2e_swar_sub(u3, 0x6B6B6B6Bu);
    }
  };

  const uint n_blk = a.k / BK;
  uint hi0[TPT], lo0[TPT], pp0[TPT], fa0[TPT];
  uint hi1[TPT], lo1[TPT], pp1[TPT], fa1[TPT];
  fetch_w(0u, hi0, lo0, pp0, fa0);
  store_w(0u, hi0, lo0, pp0, fa0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint kb = 0u; kb < n_blk; ++kb) {
    const uint cur = kb & 1u, nxt = cur ^ 1u;
    const bool has_nxt = (kb + 1u) < n_blk;
    if (has_nxt) fetch_w(kb + 1u, hi1, lo1, pp1, fa1);
    const ulong x_off = ulong(base_row) * a.k + kb * BK;
    auto a0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 0ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    auto a1 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 1ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    auto a2 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 2ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    if (cur == 0u) { op.run(a0, tB0, c0); op.run(a1, tB0, c1); op.run(a2, tB0, c2); }
    else { op.run(a0, tB1, c0); op.run(a1, tB1, c1); op.run(a2, tB1, c2); }
    if constexpr (SLICES >= 4u) {
      if (run_s4) {
        auto a3 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 3ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
        if (cur == 0u) op.run(a3, tB0, c3); else op.run(a3, tB1, c3);
      }
    }
    if constexpr (SLICES >= 5u) {
      if (run_s5) {
        auto a4 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 4ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
        if (cur == 0u) op.run(a4, tB0, c4); else op.run(a4, tB1, c4);
      }
    }
    if (has_nxt) {
      store_w(nxt, hi1, lo1, pp1, fa1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) {
    if (!c0.is_valid_element(e)) continue;
    const auto mc = c0.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), mr = m_loc + uint(mc[1]);
    if (mr >= cnt || col >= a.n) continue;
    const uint b_row = boff[eid] + mr, pair = rids[b_row];
    const NcFq2eMeta rm = meta[b_row];
    if (rm.fb != 0u) continue;
    long acc = long(c0[e]) + (long(c1[e]) << 8) + (long(c2[e]) << 16);
    if constexpr (SLICES >= 4u) { if (run_s4) acc += (long(c3[e]) << 24); }
    if constexpr (SLICES >= 5u) { if (run_s5) acc += (long(c4[e]) << 32); }
    if (rm.pad != 0u) Yi64[ulong(pair) * a.n + col] = 2l * acc;
    else nc_fq2e_store_out(reinterpret_cast<device uchar*>(Y), ulong(pair) * a.n + col,
                           fq2_exact_round_i64_to_f32(2l * acc, rm.e_cut - 1, unit, S[col]),
                           so, col, a.has_so, a.out_f32, a.flags);
  }
}

#define NC_FQ2E_MNAX_FAST(NAME, BM, NSG, SL) \
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] \
void NAME(const device int8_t* Xs [[buffer(0)]], const device uchar* w0 [[buffer(1)]], \
          const device uchar* w1 [[buffer(2)]], const device uchar* s_slab [[buffer(3)]], \
          const device NcFq2eDesc* descs [[buffer(4)]], const device uint* boff [[buffer(5)]], \
          const device uint* bcnt [[buffer(6)]], const device uint* rids [[buffer(7)]], \
          const device uint2* tiles [[buffer(12)]], const device NcFq2eMeta* meta [[buffer(8)]], \
          device bfloat* Y [[buffer(9)]], device long* Yi64 [[buffer(11)]], \
          constant NcFq2eArgs& a [[buffer(10)]], uint tid [[thread_index_in_threadgroup]], \
          uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) { \
  threadgroup int8_t smW[2 * 64 * 128]; threadgroup atomic_uint tg_s4; \
  nc_fq2e_moe_nax_fast_impl<BM, NSG, SL>(Xs, w0, w1, s_slab, descs, boff, bcnt, rids, tiles, meta, Y, Yi64, a, tid, tg, tgs, smW, &tg_s4); \
}
NC_FQ2E_MNAX_FAST(nc_fq2e_moe_nax_fast_32_s4, 32u, 4u, 4u)
NC_FQ2E_MNAX_FAST(nc_fq2e_moe_nax_fast_32_s5, 32u, 4u, 5u)
NC_FQ2E_MNAX_FAST(nc_fq2e_moe_nax_fast_64_s4, 64u, 8u, 4u)
NC_FQ2E_MNAX_FAST(nc_fq2e_moe_nax_fast_64_s5, 64u, 8u, 5u)
#endif
