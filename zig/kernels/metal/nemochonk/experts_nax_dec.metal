// Decode/verify BN=32 NAX MXFP4 slab kernels (m=5..16) with inline TGSM sm_x gather.
#include "nc_common.h"
#include "experts_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Decode/verify BN=32 NAX for W1 (m=5..16) with inline TGSM sm_x gather via pairs (ZERO gather_x dispatch!).
template <int TM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_nax_b32(
    device const bfloat* X [[buffer(0)]],
    device const uchar* wp_slab [[buffer(1)]],
    device const uchar* ws_slab [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device const uint* pairs [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant XpSlabArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  device const uchar* wp_e = wp_slab + ulong(e) * a.w1p_stride;
  device const uchar* ws_e = ws_slab + ulong(e) * a.w1s_stride;

  threadgroup bfloat sm_x[TM * 64];
  threadgroup bfloat sm_w[32 * 64];
  threadgroup uint tg_tok[TM];
  if (tid < rn && tid < uint(TM)) tg_tok[tid] = pairs[first + tid] / a.topk;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline> tx(sm_x, extents<int32_t, 64, TM>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline> tw(sm_w, extents<int32_t, 64, 32>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint k_groups = a.K >> 5, rowb = a.K >> 1;
  const uint rw = tid >> 2;
  const uint col16 = (tid & 3u) << 4;
  const bool live = (n0 + rw) < a.N;
  device const uchar* wp_row = wp_e + ulong(live ? (n0 + rw) : 0u) * rowb;
  device const uchar* ws_row = ws_e + ulong(live ? (n0 + rw) : 0u) * k_groups;

  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    // Load TM x 64 X tile into sm_x (8 uint4s/row): 128 th -> TM*8/128 = 0.5..1 iter!
    const uint x_row = tid >> 3;
    const uint x_c8 = (tid & 7u) << 3;
    if (x_row < uint(TM)) {
      if (x_row < rn) {
        *reinterpret_cast<threadgroup uint4*>(sm_x + x_row * 64u + x_c8) =
            *reinterpret_cast<device const uint4*>(X + ulong(tg_tok[x_row]) * a.K + k0 + x_c8);
      } else {
        *reinterpret_cast<threadgroup uint4*>(sm_x + x_row * 64u + x_c8) = uint4(0u);
      }
    }
    if (live) {
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_w + rw * 64u + col16);
      const float sc = nc_e8m0_fp4(ws_row[(k0 + col16) >> 5]);
      const uint2 q = *reinterpret_cast<device const uint2*>(wp_row + ((k0 + col16) >> 1));
      nc_xp_fp4_dequant8_bf(q.x, sc, dst[0], dst[1]);
      nc_xp_fp4_dequant8_bf(q.y, sc, dst[2], dst[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a0, b0, tot);
    if (k0 + 64u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint cols_rem = min(32u, a.N - n0);
  device bfloat* Yo = Y + ulong(first) * a.N + n0;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rn && c < cols_rem) Yo[ulong(r) * a.N + c] = bfloat(nc_clamped_relu2(tot[i], a.clamp_scale));
    }
  }
}

// Decode/verify BN=32 NAX for W2 (m=5..16, 24 TGs/expert saturating 80 cores, zero sm_x!).
template <int TM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_nax_b32(
    device const bfloat* X [[buffer(0)]],
    device const uchar* wp_slab [[buffer(1)]],
    device const uchar* ws_slab [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant XpSlabArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  device const uchar* wp_e = wp_slab + ulong(e) * a.w2p_stride;
  device const uchar* ws_e = ws_slab + ulong(e) * a.w2s_stride;
  threadgroup bfloat sm_w[32 * 64];
  constexpr auto desc = matmul2d_descriptor(
      TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(first) * a.K), dextents<int32_t, 2>(int(a.K), int(rn)));
  tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline> tw(sm_w, extents<int32_t, 64, 32>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  const uint k_groups = a.K >> 5, rowb = a.K >> 1;
  const uint rw = tid >> 2;
  const uint col16 = (tid & 3u) << 4;
  const bool live = (n0 + rw) < a.N;
  device const uchar* wp_row = wp_e + ulong(live ? (n0 + rw) : 0u) * rowb;
  device const uchar* ws_row = ws_e + ulong(live ? (n0 + rw) : 0u) * k_groups;
  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    if (live) {
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_w + rw * 64u + col16);
      const float sc = nc_e8m0_fp4(ws_row[(k0 + col16) >> 5]);
      const uint2 q = *reinterpret_cast<device const uint2*>(wp_row + ((k0 + col16) >> 1));
      nc_xp_fp4_dequant8_bf(q.x, sc, dst[0], dst[1]);
      nc_xp_fp4_dequant8_bf(q.y, sc, dst[2], dst[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ak = tx.slice(int(k0), 0);
    op.run(ak, b0, tot);
    if (k0 + 64u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint cols_rem = min(32u, a.N - n0);
  device bfloat* Yo = Y + ulong(first) * a.N + n0;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rn && c < cols_rem) Yo[ulong(r) * a.N + c] = bfloat(tot[i]);
    }
  }
}

template [[host_name("nc_xp_w1_nax8_b32")]]  kernel void nc_xp_w1_nax_b32<8>(device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint);
template [[host_name("nc_xp_w1_nax16_b32")]] kernel void nc_xp_w1_nax_b32<16>(device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint);
template [[host_name("nc_xp_w2_nax8_b32")]]  kernel void nc_xp_w2_nax_b32<8>(device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device bfloat*, constant XpSlabArgs&, uint2, uint);
template [[host_name("nc_xp_w2_nax16_b32")]] kernel void nc_xp_w2_nax_b32<16>(device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device bfloat*, constant XpSlabArgs&, uint2, uint);

#endif
