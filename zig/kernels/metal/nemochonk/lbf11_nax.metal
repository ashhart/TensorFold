// NemoChonk LBF11 Metal 4 NAX Tree Projections & Full 262K LMHead (rows <= 16, direct on 352B LBF11 waves!).
#include "lbf11_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// LBF11 Tree NAX (16x64x64 s8, 8KB sm_w): Grid (ceil(N/64), ceil(rows/16), 1), TG (256, 1, 1).
template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_lbf11_nax_tree_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint* row_esc [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat sm_w[64u * 64u];
  const uint n0 = tg.x * 64u, row0 = tg.y * 16u;
  if (n0 >= a.N || row0 >= a.rows) return;
  const uint rows_rem = min(16u, a.rows - row0), cols_rem = min(64u, a.N - n0);

  constexpr auto desc = matmul2d_descriptor(
      16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride),
      dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw(
      sm_w, extents<int32_t, 64, 64>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // 8 SGs x 4 sub8 = 32 rows/pass -> 2 passes = 64 rows!
  const uint sub = lane >> 3, c = lane & 7u, sub_base = sub * 8u;
  const uint n_waves = ((a.K >> 3) + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  uint esc_cur[2], row_loc[2];
  #pragma clang loop unroll(full)
  for (uint p = 0; p < 2u; ++p) {
    const uint rloc = (p * 8u + sg) * 4u + sub;
    row_loc[p] = rloc;
    esc_cur[p] = (n0 + rloc < a.N) ? row_esc[n0 + rloc] : 0u;
  }

  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    const uint wv = k0 >> 8;
    const uint sub_off = ((k0 >> 6) & 3u) * 8u + c;
    #pragma clang loop unroll(full)
    for (uint p = 0; p < 2u; ++p) {
      const uint rloc = row_loc[p], ng = n0 + rloc;
      if (ng < a.N) {
        device const uchar* wp = data + ulong(ng) * row_stride + ulong(wv) * LBF11_WAVE_BYTES;
        const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[sub_off];
        const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[sub_off])
                          | (uint(wp[320u + sub_off]) << 16);
        *reinterpret_cast<threadgroup uint4*>(sm_w + rloc * 64u + (c << 3)) =
            nc_lbf11_unpack8_sub8(sm2, bits24, esc, esc_cur[p], a.base_pair, sub_base, c);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ak = tx.slice(int(k0), 0);
    op.run(ak, b0, tot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), col = uint(idx[0]);
      if (r < rows_rem && col < cols_rem) {
        float v = tot[i];
        if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
        Y[ulong(row0 + r) * a.y_stride + n0 + col] = OutT(v);
      }
    }
  }
}

template [[host_name("nc_lbf11_nax_tree_bf16")]] kernel void nc_lbf11_nax_tree_impl<bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*,
    constant Lbf11Args&, uint2, uint, uint);
template [[host_name("nc_lbf11_nax_tree_f32")]] kernel void nc_lbf11_nax_tree_impl<float>(
    device const bfloat*, device const uchar*, device const uchar*, device const uint*, device float*,
    constant Lbf11Args&, uint2, uint, uint);

// LBF11 Full 262K Tree LMHead + Argmax (16x64x64 s4): Grid (4096, 1, 1), TG (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_lmh_nax16_argmax(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint* row_esc [[buffer(3)]],
    device uint2* parts [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    constant Lbf11SampleArgs& sa [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat sm_w[64u * 64u];
  threadgroup float tile_out[16u * 64u];
  const uint n_tiles = (a.N + 63u) / 64u;
  const uint tpt = (n_tiles + ntg - 1u) / ntg;
  const uint t0 = tg * tpt, t1 = min(n_tiles, t0 + tpt);
  const uint sub = lane >> 3, c = lane & 7u, sub_base = sub * 8u;
  const uint n_waves = ((a.K >> 3) + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;

  constexpr auto desc = matmul2d_descriptor(
      16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.x_stride), int(a.rows)));
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw(
      sm_w, extents<int32_t, 64, 64>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);

  float bv[16]; uint bi[16];
  for (uint r = 0; r < 16u; ++r) { bv[r] = -INFINITY; bi[r] = 0xFFFFFFFFu; }

  for (uint ti = t0; ti < t1; ++ti) {
    const uint n0 = ti * 64u, cr = min(64u, a.N - n0);
    auto tot = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
    uint esc_cur[4], row_loc[4];
    #pragma clang loop unroll(full)
    for (uint p = 0; p < 4u; ++p) {
      const uint rloc = (p * 4u + sg) * 4u + sub;
      row_loc[p] = rloc;
      esc_cur[p] = (n0 + rloc < a.N) ? row_esc[n0 + rloc] : 0u;
    }
    for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
      const uint wv = k0 >> 8;
      const uint sub_off = ((k0 >> 6) & 3u) * 8u + c;
      #pragma clang loop unroll(full)
      for (uint p = 0; p < 4u; ++p) {
        const uint rloc = row_loc[p], ng = n0 + rloc;
        if (ng < a.N) {
          device const uchar* wp = data + ulong(ng) * row_stride + ulong(wv) * LBF11_WAVE_BYTES;
          const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[sub_off];
          const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[sub_off])
                            | (uint(wp[320u + sub_off]) << 16);
          *reinterpret_cast<threadgroup uint4*>(sm_w + rloc * 64u + (c << 3)) =
              nc_lbf11_unpack8_sub8(sm2, bits24, esc, esc_cur[p], a.base_pair, sub_base, c);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto ak = tx.slice(int(k0), 0);
      op.run(ak, b0, tot);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), col = uint(idx[0]);
        if (r < a.rows && col < cr) tile_out[r * 64u + col] = tot[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < a.rows; r += 4u) {
      const uint c0 = lane, c1 = lane + 32u;
      const float rv0 = (c0 < cr) ? tile_out[r * 64u + c0] : -INFINITY;
      const float rv1 = (c1 < cr) ? tile_out[r * 64u + c1] : -INFINITY;
      const float v0 = (c0 < cr && sa.inv_t > 0.0f) ? nc_gumbel_score(rv0, sa.inv_t, sa.key_base[r], n0 + c0) : rv0;
      const float v1 = (c1 < cr && sa.inv_t > 0.0f) ? nc_gumbel_score(rv1, sa.inv_t, sa.key_base[r], n0 + c1) : rv1;
      float lv = (v1 > v0) ? v1 : v0;
      uint lid = (v1 > v0) ? (n0 + c1) : (n0 + c0);
      #pragma clang loop unroll(full)
      for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(lv, off);
        const uint oid = simd_shuffle_xor(lid, off);
        if (ov > lv || (ov == lv && oid < lid)) { lv = ov; lid = oid; }
      }
      if (lane == 0u && (lv > bv[r] || (lv == bv[r] && lid < bi[r]))) { bv[r] = lv; bi[r] = lid; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0u) {
    for (uint r = sg; r < a.rows; r += 4u) parts[ulong(r) * ntg + tg] = uint2(as_type<uint>(bv[r]), bi[r]);
  }
}
#endif
