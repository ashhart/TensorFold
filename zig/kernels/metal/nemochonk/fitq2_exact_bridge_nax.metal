// Metal 4.0 INT8 NAX prefill and exact sparse-peel bridge kernels for NemoChonk.
#include "fitq2_exact_bridge_common.h"

#if __METAL_VERSION__ >= 400
// Metal 4 single-buffered smW 8-SG 128x64x128 dense NAX prefill + dynamic S=3|4.
template <uint CODE, uint SLICES>
inline void nc_fq2e_dense_nax_impl(
    const device int8_t* Xs, const device uint* W, const device float* S, const device uint* so,
    const device NcFq2eMeta* meta, device uchar* Y, device long* Yi64, constant NcFq2eArgs& a,
    uint tid, uint2 tg, threadgroup int8_t* smW, threadgroup atomic_uint* tg_s4_p) {
  constexpr uint BM = 128u, BN = 64u, BK = 128u, NSG = 8u;
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  if (m0 >= a.m || n0 >= a.n) return;
  const uint n_tiles = a.n >> 4u, nt0 = n0 >> 4u, ksub = nc_fq2e_ksub(CODE);
  const ulong ss = ulong(a.m) * a.k;
  const uint m_lim = min(BM, a.m - m0);
  const int32_t m_rem = int32_t(m_lim);
  if (SLICES >= 4u) {
    if (tid == 0u) atomic_store_explicit(tg_s4_p, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ls4 = 0u;
    for (uint r = tid; r < m_lim; r += 256u) {
      const NcFq2eMeta rm = meta[m0 + r];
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
  auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(smW, dextents<int32_t, 2>(BK, BN));
  auto c0 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c2 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c3 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c4 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) { c0[e] = 0; c1[e] = 0; c2[e] = 0; if (SLICES >= 4u) c3[e] = 0; if (SLICES >= 5u) c4[e] = 0; }
  const uint n_blk = a.k / BK;
  for (uint kb = 0u; kb < n_blk; ++kb) {
    const uint kt0 = kb * 8u;
    for (uint idx = tid; idx < 512u; idx += 256u) {
      const uint nr = idx >> 3u, kt_l = idx & 7u, nt = nt0 + (nr >> 4u), r = nr & 15u;
      const uint prev_r = (r - 1u) & 15u, gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
      const bool odd5 = (r & 1u) != 0u;
      uint hi, lo, pp, fa, fbv, fc, u0, u1, u2, u3;
      nc_fq2e_ns_load<CODE>(W + (ulong(kt0 + kt_l) * n_tiles + nt) * TF_FQ2_SPECS[CODE].W, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
      nc_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
      threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(smW) + nr * 32u + kt_l * 4u;
      dst[0] = nc_fq2e_swar_sub(u0, ksub); dst[1] = nc_fq2e_swar_sub(u1, ksub);
      dst[2] = nc_fq2e_swar_sub(u2, ksub); dst[3] = nc_fq2e_swar_sub(u3, ksub);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong x_off = ulong(m0) * a.k + kb * BK;
    auto a0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 0ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    op.run(a0, tB, c0);
    auto a1 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 1ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    op.run(a1, tB, c1);
    auto a2 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 2ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    op.run(a2, tB, c2);
    if (run_s4) {
      auto a3 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 3ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
      op.run(a3, tB, c3);
    }
    if (run_s5) {
      auto a4 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 4ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
      op.run(a4, tB, c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float unit = as_type<float>(TF_FQ2_SPECS[CODE].unit_bits);
  const long hc = long((TF_FQ2_SPECS[CODE].centre256 >> 7) & 1);
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) {
    if (!c0.is_valid_element(e)) continue;
    const auto mc = c0.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), row = m0 + uint(mc[1]);
    if (row >= a.m || col >= a.n) continue;
    const NcFq2eMeta rm = meta[row];
    if (rm.fb != 0u) continue;
    long acc = long(c0[e]) + (long(c1[e]) << 8) + (long(c2[e]) << 16);
    if (run_s4) acc += (long(c3[e]) << 24);
    if (run_s5) acc += (long(c4[e]) << 32);
    const long tx2 = 2l * acc - (hc != 0l ? rm.sum_x : 0l);
    if (rm.pad != 0u) Yi64[ulong(row) * a.n + col] = tx2;
    else nc_fq2e_store_out(Y, ulong(row)*a.dst_stride+a.col_off+col, fq2_exact_round_i64_to_f32(tx2, rm.e_cut - 1, unit, S[col]), so, col, a.has_so, a.out_f32, a.flags);
  }
}

#define NC_FQ2E_DNAX(NAME, CODE, SL) \
[[kernel, max_total_threads_per_threadgroup(256)]] \
void NAME(const device int8_t* Xs [[buffer(0)]], const device uint* W [[buffer(1)]], \
          const device float* S [[buffer(2)]], const device uint* so [[buffer(3)]], \
          const device NcFq2eMeta* meta [[buffer(4)]], device uchar* Y [[buffer(5)]], \
          device long* Yi64 [[buffer(7)]], constant NcFq2eArgs& a [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], \
          uint2 tg [[threadgroup_position_in_grid]]) { \
  threadgroup int8_t smW[128 * 64]; threadgroup atomic_uint tg_s4; \
  nc_fq2e_dense_nax_impl<CODE, SL>(Xs, W, S, so, meta, Y, Yi64, a, tid, tg, smW, &tg_s4); \
}
NC_FQ2E_DNAX(nc_fq2e_dense_nax_fq5_s3, 12u, 3u)
NC_FQ2E_DNAX(nc_fq2e_dense_nax_fq5_s4, 12u, 4u)
NC_FQ2E_DNAX(nc_fq2e_dense_nax_fq6_s3, 14u, 3u)
NC_FQ2E_DNAX(nc_fq2e_dense_nax_fq6_s4, 14u, 4u)
NC_FQ2E_DNAX(nc_fq2e_dense_nax_fq5_s5, 12u, 5u)
NC_FQ2E_DNAX(nc_fq2e_dense_nax_fq6_s5, 14u, 5u)

// Metal 4 single-buffered smW persistent grouped MoE fq3p5 NAX + dynamic S=3|4.
template <uint BM, uint SLICES>
inline void nc_fq2e_moe_nax_impl(
    const device int8_t* Xs, const device uchar* w0, const device uchar* w1,
    const device uchar* s_slab, const device NcFq2eDesc* descs,
    const device uint* boff, const device uint* bcnt, const device uint* rids,
    const device NcFq2eMeta* meta, device bfloat* Y, device long* Yi64, constant NcFq2eArgs& a,
    uint tid, uint3 tg, threadgroup int8_t* smW, threadgroup atomic_uint* tg_s4_p) {
  constexpr uint BN = 64u, BK = 128u;
  const uint eid = tg.z, cnt = bcnt[eid], n0 = tg.x * BN;
  if (cnt == 0u || n0 >= a.n) return;
  const NcFq2eDesc d = descs[eid];
  const uint n_tiles = a.n >> 4u, nt0 = n0 >> 4u;
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  const ulong ss = ulong(a.m) * a.k;
  const float unit = as_type<float>(TF_FQ2_SPECS[9u].unit_bits);
  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(smW, dextents<int32_t, 2>(BK, BN));
  const uint n_blk = a.k / BK;
  for (uint m_loc = tg.y * BM; m_loc < cnt; m_loc += a.grid_y * BM) {
    const uint base_row = boff[eid] + m_loc;
    const uint m_lim = min(BM, cnt - m_loc);
    const int32_t m_rem = int32_t(m_lim);
    if (SLICES >= 4u) {
      if (tid == 0u) atomic_store_explicit(tg_s4_p, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint ls4 = 0u;
      for (uint r = tid; r < m_lim; r += 128u) {
        const NcFq2eMeta rm = meta[base_row + r];
        if (rm.fb == 0u && rm.s4_flag != 0u) ls4 |= (1u << (rm.s4_flag - 1u));
      }
      if (ls4 != 0u) atomic_fetch_or_explicit(tg_s4_p, ls4, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint s_mask = (SLICES >= 4u) ? atomic_load_explicit(tg_s4_p, memory_order_relaxed) : 0u;
    const bool run_s4 = (SLICES >= 4u) && (s_mask != 0u);
    const bool run_s5 = (SLICES >= 5u) && ((s_mask & 2u) != 0u);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), m_rem))), decltype(tB), int32_t>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), m_rem))), decltype(tB), int32_t>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), m_rem))), decltype(tB), int32_t>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), m_rem))), decltype(tB), int32_t>();
    auto c4 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), m_rem))), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < c0.get_capacity(); ++e) { c0[e] = 0; c1[e] = 0; c2[e] = 0; if (SLICES >= 4u) c3[e] = 0; if (SLICES >= 5u) c4[e] = 0; }
    for (uint kb = 0u; kb < n_blk; ++kb) {
      const uint kt0 = kb * 8u;
      for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint nr = idx & 63u, kt_l = idx >> 6u, nt = nt0 + (nr >> 4u), r = nr & 15u;
        const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
        const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
        uint hi, lo, pp, fa, fbv, fc, u0, u1, u2, u3;
        nc_fq2e_ns_load<9u>(W + (ulong(kt0 + kt_l) * n_tiles + nt) * 28u, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, hi, lo, pp, fa, fbv, fc);
        nc_fq2e_ns_dec_u<9u>(hi, lo, pp, fa, 0u, 0u, sh3, false, u0, u1, u2, u3);
        threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(smW) + nr * 32u + kt_l * 4u;
        dst[0] = nc_fq2e_swar_sub(u0, 0x6B6B6B6Bu); dst[1] = nc_fq2e_swar_sub(u1, 0x6B6B6B6Bu);
        dst[2] = nc_fq2e_swar_sub(u2, 0x6B6B6B6Bu); dst[3] = nc_fq2e_swar_sub(u3, 0x6B6B6B6Bu);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const ulong x_off = ulong(base_row) * a.k + kb * BK;
      auto a0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 0ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
      op.run(a0, tB, c0);
      auto a1 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 1ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
      op.run(a1, tB, c1);
      auto a2 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 2ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
      op.run(a2, tB, c2);
      if (run_s4) {
        auto a3 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 3ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
        op.run(a3, tB, c3);
      }
      if (run_s5) {
        auto a4 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 4ul*ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
        op.run(a4, tB, c4);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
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
      if (run_s4) acc += (long(c3[e]) << 24);
      if (run_s5) acc += (long(c4[e]) << 32);
      if (rm.pad != 0u) Yi64[ulong(pair) * a.n + col] = 2l * acc;
      else nc_fq2e_store_out(reinterpret_cast<device uchar*>(Y), ulong(pair)*a.n+col, fq2_exact_round_i64_to_f32(2l*acc, rm.e_cut-1, unit, S[col]), so, col, a.has_so, a.out_f32, a.flags);
    }
  }
}

#define NC_FQ2E_MNAX(NAME, BM, SL) \
[[kernel, max_total_threads_per_threadgroup(128)]] \
void NAME(const device int8_t* Xs [[buffer(0)]], const device uchar* w0 [[buffer(1)]], \
          const device uchar* w1 [[buffer(2)]], const device uchar* s_slab [[buffer(3)]], \
          const device NcFq2eDesc* descs [[buffer(4)]], const device uint* boff [[buffer(5)]], \
          const device uint* bcnt [[buffer(6)]], const device uint* rids [[buffer(7)]], \
          const device NcFq2eMeta* meta [[buffer(8)]], device bfloat* Y [[buffer(9)]], \
          device long* Yi64 [[buffer(11)]], constant NcFq2eArgs& a [[buffer(10)]], uint tid [[thread_index_in_threadgroup]], \
          uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup int8_t smW[128 * 64]; threadgroup atomic_uint tg_s4; \
  nc_fq2e_moe_nax_impl<BM, SL>(Xs, w0, w1, s_slab, descs, boff, bcnt, rids, meta, Y, Yi64, a, tid, tg, smW, &tg_s4); \
}
NC_FQ2E_MNAX(nc_fq2e_moe_nax_32x64_s3, 32u, 3u)
NC_FQ2E_MNAX(nc_fq2e_moe_nax_32x64_s4, 32u, 4u)
NC_FQ2E_MNAX(nc_fq2e_moe_nax_64x64_s3, 64u, 3u)
NC_FQ2E_MNAX(nc_fq2e_moe_nax_64x64_s4, 64u, 4u)
NC_FQ2E_MNAX(nc_fq2e_moe_nax_32x64_s5, 32u, 5u)
NC_FQ2E_MNAX(nc_fq2e_moe_nax_64x64_s5, 64u, 5u)
#endif


[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_apply_peel_dense(
    const device uint* W [[buffer(0)]], const device float* S [[buffer(1)]],
    const device uint* so [[buffer(2)]], const device NcFq2eMeta* meta [[buffer(3)]],
    const device long* Yi64 [[buffer(4)]], const device NcFq2ePeel* plist [[buffer(5)]],
    const device uint* prows [[buffer(6)]], const device uint2* pmeta [[buffer(7)]],
    device uchar* Y [[buffer(8)]], constant NcFq2eArgs& a [[buffer(9)]],
    uint2 tid [[thread_position_in_grid]], uint2 gsz [[threads_per_grid]],
    uint ltid [[thread_index_in_threadgroup]]) {
  const uint row = prows[tid.y];
  const NcFq2eMeta rm = meta[row];
  if (rm.fb != 0u || rm.pad == 0u) return;
  const uint2 pm = pmeta[row];
  threadgroup uint tg_col[64];
  threadgroup float tg_val[64];
  threadgroup uint tg_m24s[64];
  threadgroup int tg_sh[64];
  threadgroup atomic_uint tg_i128_ok;
  if (ltid == 0u) atomic_store_explicit(&tg_i128_ok, (pm.y <= 64u) ? 1u : 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_cache = min(pm.y, 64u);
  const int e_anch = rm.e_cut - 64;
  for (uint j = ltid; j < n_cache; j += 128u) {
    const NcFq2ePeel pe = plist[pm.x + j];
    tg_col[j] = pe.col; tg_val[j] = pe.val;
    const uint ub = as_type<uint>(pe.val);
    const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
    const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
    const int sh = e_b - e_anch;
    if (eb == 0xFFu || sh < 0 || sh > 63 || (eb == 0u && mt == 0u)) {
      if (eb != 0u || mt != 0u) atomic_store_explicit(&tg_i128_ok, 0u, memory_order_relaxed);
      tg_m24s[j] = 0u; tg_sh[j] = 0;
    } else {
      const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
      tg_m24s[j] = m24 | ((ub >> 31u) << 31u); tg_sh[j] = sh;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool fast_i128 = (atomic_load_explicit(&tg_i128_ok, memory_order_relaxed) != 0u);
  const uint n_tiles = a.n >> 4u;
  const int cfloor = TF_FQ2_SPECS[a.code].centre256 >> 8;
  const int hc = int((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
  const float uh = ldexp(as_type<float>(TF_FQ2_SPECS[a.code].unit_bits), -1);
  for (uint col = tid.x; col < a.n; col += gsz.x) {
    const uint nt = col >> 4u, r = col & 15u;
    const long tx2 = Yi64[ulong(row) * a.n + col];
    float res = 0.0f;
    if (fast_i128) {
      ulong hi = ulong(tx2), lo = 0ul;
      for (uint j = 0u; j < n_cache; ++j) {
        const uint ms = tg_m24s[j];
        if (ms == 0u) continue;
        const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, tg_col[j], a.code);
        const long m = ((ms >> 31u) != 0u) ? -long(ms & 0x7FFFFFFFu) : long(ms & 0x7FFFFFFFu);
        nc_fq2e_i128_add_i64_sh(hi, lo, m * long(2 * (int(bv) - cfloor) - hc), uint(tg_sh[j]));
      }
      res = fq2_exact_round_i128_to_f32(long(hi), lo, e_anch, uh, S[col]);
    } else {
      Fq2Kulisch kul; fq2_kulisch_zero(kul);
      fq2_kulisch_add_i64_at(kul, tx2, rm.e_cut + 150);
      uint nf = 0u;
      for (uint j = 0u; j < n_cache; ++j) {
        const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, tg_col[j], a.code);
        nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(tg_val[j]), 2 * (int(bv) - cfloor) - hc);
      }
      for (uint j = 64u; j < pm.y; ++j) {
        const NcFq2ePeel pe = plist[pm.x + j];
        const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, pe.col, a.code);
        nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(pe.val), 2 * (int(bv) - cfloor) - hc);
      }
      res = fq2_kulisch_round_to_f32(kul, nf, uh, S[col]);
    }
    nc_fq2e_store_out(Y, ulong(row) * a.dst_stride + a.col_off + col, res, so, col, a.has_so, a.out_f32, a.flags);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_apply_peel_moe(
    const device uchar* w0 [[buffer(0)]], const device uchar* w1 [[buffer(1)]],
    const device uchar* s_slab [[buffer(2)]], const device NcFq2eDesc* descs [[buffer(3)]],
    const device uint* tids [[buffer(4)]], const device uint* rids [[buffer(5)]],
    const device NcFq2eMeta* meta [[buffer(6)]], const device long* Yi64 [[buffer(7)]],
    const device NcFq2ePeel* plist [[buffer(8)]], const device uint* prows [[buffer(9)]],
    const device uint2* pmeta [[buffer(10)]], device uchar* Y [[buffer(11)]],
    constant NcFq2eArgs& a [[buffer(12)]], uint2 tid [[thread_position_in_grid]],
    uint2 gsz [[threads_per_grid]], uint ltid [[thread_index_in_threadgroup]]) {
  const uint b_row = prows[tid.y];
  const NcFq2eMeta rm = meta[b_row];
  if (rm.fb != 0u || rm.pad == 0u) return;
  const uint2 pm = pmeta[b_row];
  threadgroup uint tg_col[64];
  threadgroup float tg_val[64];
  threadgroup uint tg_m24s[64];
  threadgroup int tg_sh[64];
  threadgroup atomic_uint tg_i128_ok;
  if (ltid == 0u) atomic_store_explicit(&tg_i128_ok, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int e_anch = rm.e_cut - 64;
  for (uint j = ltid; j < pm.y; j += 128u) {
    const NcFq2ePeel pe = plist[pm.x + j];
    const uint ub = as_type<uint>(pe.val);
    const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
    const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
    const int sh = e_b - e_anch;
    if (eb == 0xFFu || sh < 0 || sh > 63) {
      if (eb != 0u || mt != 0u) atomic_store_explicit(&tg_i128_ok, 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool fast_i128 = (atomic_load_explicit(&tg_i128_ok, memory_order_relaxed) != 0u);
  const uint n_cache = min(pm.y, 64u);
  for (uint j = ltid; j < n_cache; j += 128u) {
    const NcFq2ePeel pe = plist[pm.x + j];
    tg_col[j] = pe.col; tg_val[j] = pe.val;
    const uint ub = as_type<uint>(pe.val);
    const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
    const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
    const int sh = e_b - e_anch;
    if (eb == 0xFFu || sh < 0 || sh > 63 || (eb == 0u && mt == 0u)) {
      tg_m24s[j] = 0u; tg_sh[j] = 0;
    } else {
      const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
      tg_m24s[j] = m24 | ((ub >> 31u) << 31u); tg_sh[j] = sh;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_tiles = a.n >> 4u;
  const float uh = ldexp(as_type<float>(TF_FQ2_SPECS[9u].unit_bits), -1);
  const bool gu_rep = (a.flags & 8u) != 0u;
  const uint p_cnt = gu_rep ? a.top_k : 1u;
  const uint n_col_iters = (a.n + gsz.x - 1u) / gsz.x;
  for (uint sl = 0u; sl < p_cnt; ++sl) {
    const uint pair = gu_rep ? (b_row * a.top_k + sl) : ((a.flags & 4u) != 0u ? rids[b_row] : b_row);
    const NcFq2eDesc d = descs[tids[pair]];
    const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
    const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
    const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
    for (uint it = 0u; it < n_col_iters; ++it) {
      const uint col = tid.x + it * gsz.x;
      const bool active = (col < a.n);
      const uint nt = col >> 4u, r = col & 15u;
      float res = 0.0f;
      if (fast_i128) {
        ulong hi = active ? ulong(Yi64[ulong(pair) * a.n + col]) : 0ul, lo = 0ul;
        for (uint base = 0u; base < pm.y; base += 64u) {
          const uint n_ch = min(64u, pm.y - base);
          if (ltid < n_ch) {
            const NcFq2ePeel pe = plist[pm.x + base + ltid];
            tg_col[ltid] = pe.col;
            const uint ub = as_type<uint>(pe.val);
            const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
            const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
            const int sh = e_b - e_anch;
            if (eb == 0xFFu || sh < 0 || sh > 63 || (eb == 0u && mt == 0u)) {
              tg_m24s[ltid] = 0u; tg_sh[ltid] = 0;
            } else {
              const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
              tg_m24s[ltid] = m24 | ((ub >> 31u) << 31u); tg_sh[ltid] = sh;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (active) {
            for (uint j = 0u; j < n_ch; ++j) {
              const uint ms = tg_m24s[j];
              if (ms == 0u) continue;
              const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, tg_col[j], 9u);
              const long m = ((ms >> 31u) != 0u) ? -long(ms & 0x7FFFFFFFu) : long(ms & 0x7FFFFFFFu);
              nc_fq2e_i128_add_i64_sh(hi, lo, m * long(2 * (int(bv) - 21)), uint(tg_sh[j]));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active) {
          res = fq2_exact_round_i128_to_f32(long(hi), lo, e_anch, uh, S[col]);
          nc_fq2e_store_out(Y, ulong(pair) * a.n + col, res, so, col, a.has_so, a.out_f32, a.flags);
        }
      } else {
        if (active) {
          const long tx2 = Yi64[ulong(pair) * a.n + col];
          Fq2Kulisch kul; fq2_kulisch_zero(kul);
          fq2_kulisch_add_i64_at(kul, tx2, rm.e_cut + 150);
          uint nf = 0u;
          for (uint j = 0u; j < n_cache; ++j) {
            const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, tg_col[j], 9u);
            nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(tg_val[j]), 2 * (int(bv) - 21));
          }
          for (uint j = 64u; j < pm.y; ++j) {
            const NcFq2ePeel pe = plist[pm.x + j];
            const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, pe.col, 9u);
            nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(pe.val), 2 * (int(bv) - 21));
          }
          res = fq2_kulisch_round_to_f32(kul, nf, uh, S[col]);
          nc_fq2e_store_out(Y, ulong(pair) * a.n + col, res, so, col, a.has_so, a.out_f32, a.flags);
        }
      }
    }
  }
}

