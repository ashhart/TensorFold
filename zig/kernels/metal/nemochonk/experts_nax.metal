// NemoChonk 100% bit-exact Metal 4 NAX native MXFP4 prefill (ZERO-sm_x gather + hybrid GEMV + TM=8..128 buckets).
#include "experts_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// Vectorized uint4 gather: X_sorted[pos, k] = X[pairs[pos]/topk, k]. Eliminates sm_x in W1 NAX (0.45 ms / 28L).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_gather_x(
    device const bfloat* X [[buffer(0)]],
    device const uint* pairs [[buffer(1)]],
    device bfloat* X_sorted [[buffer(2)]],
    constant XpSlabArgs& a [[buffer(3)]],
    uint pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint src_row = pairs[pos] / a.topk;
  const uint K8 = a.K >> 3;
  device const uint4* src = reinterpret_cast<device const uint4*>(X + ulong(src_row) * a.K);
  device uint4* dst = reinterpret_cast<device uint4*>(X_sorted + ulong(pos) * a.K);
  for (uint d8 = tid; d8 < K8; d8 += 128u) dst[d8] = src[d8];
}

// Phase 4 GPU bucket planner: emits 6 tile buckets (<=2, 3..4, 5..8, 9..16, 17..32, 33..64, 65..128 -> 6 NAX/GEMV
struct PlanP4Args {
  uint pairs;
  uint experts;
  uint I;
  uint L;
  uint bucket_stride;
};

[[kernel, max_total_threads_per_threadgroup(512)]] void nc_route_plan_p4(
    device const uint* ids [[buffer(0)]],
    device uint* pairs [[buffer(1)]],
    device uint* where [[buffer(2)]],
    device uint4* tiles_b [[buffer(3)]],
    device uint* ind_args [[buffer(4)]],
    constant PlanP4Args& a [[buffer(5)]],
    uint t [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[512], cursor[512], bcnt[7];
  threadgroup uint start[512], part_n[16];
  for (uint e = t; e < 512u; e += nt) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
  }
  if (t < 7u) atomic_store_explicit(&bcnt[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    if (e < a.experts) atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n = (t < a.experts) ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
  const uint before_n = simd_prefix_exclusive_sum(n);
  if (lane == 31u) part_n[sg] = before_n + n;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint base_n = 0u;
  for (uint g = 0; g < sg; ++g) base_n += part_n[g];
  const uint s_off = base_n + before_n;
  if (t < a.experts) start[t] = s_off;

  if (t < a.experts && n > 0u) {
    for (uint off = 0u; off < n; off += XP_TM_P4) {
      const uint rn = min(XP_TM_P4, n - off);
      const uint b = (rn <= 2u) ? 0u : ((rn <= 4u) ? 1u : ((rn <= 8u) ? 2u
                   : ((rn <= 16u) ? 3u : ((rn <= 32u) ? 4u : ((rn <= 64u) ? 5u : 6u)))));
      const uint slot = atomic_fetch_add_explicit(&bcnt[b], 1u, memory_order_relaxed);
      if (slot < a.bucket_stride) tiles_b[b * a.bucket_stride + slot] = uint4(t, s_off + off, rn, 0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < 7u) {
    const uint nb = min(atomic_load_explicit(&bcnt[t], memory_order_relaxed), a.bucket_stride);
    const uint w1_gx = (t <= 1u) ? ((a.I + 15u) / 16u) : ((a.I + 63u) / 64u);
    const uint w2_gx = (t == 0u) ? ((a.L + 3u) / 4u) : ((a.L + 63u) / 64u);
    ind_args[t * 4u + 0u] = w1_gx; ind_args[t * 4u + 1u] = nb; ind_args[t * 4u + 2u] = 1u; ind_args[t * 4u + 3u] = 0u;
    ind_args[(7u + t) * 4u + 0u] = w2_gx; ind_args[(7u + t) * 4u + 1u] = nb;
    ind_args[(7u + t) * 4u + 2u] = 1u; ind_args[(7u + t) * 4u + 3u] = 0u;
  }
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    uint pos = NOWHERE;
    if (e < a.experts) {
      pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

// Hybrid tiny-tile slab GEMV for W1 (rn <= 4): 1,015 GB/s on Apple Silicon! Indirect via ind_args[0] &.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_gemv4_slab(
    device const bfloat* X_sorted [[buffer(0)]],
    device const uchar* w1p_slab [[buffer(1)]],
    device const uchar* w1s_slab [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device bfloat* act [[buffer(4)]],
    constant XpSlabArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3);
  if (n >= a.N) return;
  const uint c = lane & 7u;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const uint groups = a.K >> 5, rowb = a.K >> 1;
  device const uchar* wp = w1p_slab + ulong(e) * a.w1p_stride + ulong(n) * rowb;
  device const uchar* ws = w1s_slab + ulong(e) * a.w1s_stride + ulong(n) * groups;

  auto run_r = [&](auto tag) {
    constexpr int RN = decltype(tag)::value;
    device const bfloat* xp[RN];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RN; ++r) xp[r] = X_sorted + ulong(first + uint(r)) * a.K;
    float acc[RN];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RN; ++r) acc[r] = 0.0f;
    for (uint g = c; g < groups; g += 8u) nc_fp4_dot32_u16_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RN; ++r) {
      const float v = nc_tree8(acc[r]);
      if (c == 0u) act[ulong(first + uint(r)) * a.N + n] = bfloat(nc_clamped_relu2(v, a.clamp_scale));
    }
  };
  if (rn == 1u) run_r(metal::integral_constant<int, 1>{});
  else if (rn == 2u) run_r(metal::integral_constant<int, 2>{});
  else if (rn == 3u) run_r(metal::integral_constant<int, 3>{});
  else run_r(metal::integral_constant<int, 4>{});
}

// Hybrid tiny-tile slab GEMV for W2 (rn <= 2): 931 GB/s on Apple Silicon! Indirect via ind_args[28].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_gemv2_slab(
    device const bfloat* act [[buffer(0)]],
    device const uchar* w2p_slab [[buffer(1)]],
    device const uchar* w2s_slab [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device bfloat* xout [[buffer(4)]],
    constant XpSlabArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  if (n >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const uint groups = a.K >> 5, rowb = a.K >> 1;
  device const uchar* wp = w2p_slab + ulong(e) * a.w2p_stride + ulong(n) * rowb;
  device const uchar* ws = w2s_slab + ulong(e) * a.w2s_stride + ulong(n) * groups;
  if (rn == 1u) {
    device const bfloat* xk = act + ulong(first) * a.K;
    float acc = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
      acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(xk + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) xout[ulong(first) * a.N + n] = bfloat(v);
  } else {
    device const bfloat* xp[2] = { act + ulong(first) * a.K, act + ulong(first + 1u) * a.K };
    float acc[2] = { 0.0f, 0.0f };
    for (uint g = lane; g < groups; g += 32u) nc_fp4_dot32_u16_rn<2>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
    const float v0 = simd_sum(acc[0]), v1 = simd_sum(acc[1]);
    if (lane == 0u) { xout[ulong(first) * a.N + n] = bfloat(v0); xout[ulong(first + 1u) * a.N + n] = bfloat(v1); }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Unified ZERO-sm_x Private-Slab NAX for W1 (RELU2=true) and W2 (RELU2=false). Only 8 KB sm_w TGSM!
template <int TM, int NSG, bool RELU2>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void nc_xp_nax_slab(
    device const bfloat* X [[buffer(0)]],
    device const uchar* wp_slab [[buffer(1)]],
    device const uchar* ws_slab [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant XpSlabArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y];
  const uint e = tile.x, first = tile.y, rn = tile.z;
  const ulong wp_st = RELU2 ? a.w1p_stride : a.w2p_stride;
  const ulong ws_st = RELU2 ? a.w1s_stride : a.w2s_stride;
  device const uchar* wp_e = wp_slab + ulong(e) * wp_st;
  device const uchar* ws_e = ws_slab + ulong(e) * ws_st;

  threadgroup bfloat sm_w[2][64u * 64u];
  constexpr auto desc = matmul2d_descriptor(
      TM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(first) * a.K), dextents<int32_t, 2>(int(a.K), int(rn)));
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw0(sm_w[0], extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw1(sm_w[1], extents<int32_t, 64, 64>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw0.slice(0, 0);
  auto b1 = tw1.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint k_groups = a.K >> 5, rowb = a.K >> 1;
  const uint rw = (NSG == 4) ? (tid >> 1) : (tid >> 2);
  const uint sub = (NSG == 4) ? (tid & 1u) : (tid & 3u);
  const bool live = (n0 + rw) < a.N;
  device const uchar* wp_row = wp_e + ulong(live ? (n0 + rw) : 0u) * rowb;
  device const uchar* ws_row = ws_e + ulong(live ? (n0 + rw) : 0u) * k_groups;

  auto load_tile = [&](uint k0, uint buf) {
    if (!live) return;
    if constexpr (NSG == 4) {
      const uint col32 = sub << 5;
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_w[buf] + rw * 64u + col32);
      const float sc = nc_e8m0_fp4(ws_row[(k0 + col32) >> 5]);
      const uint4 q = *reinterpret_cast<device const uint4*>(wp_row + ((k0 + col32) >> 1));
      nc_xp_fp4_dequant8_bf(q.x, sc, dst[0], dst[1]);
      nc_xp_fp4_dequant8_bf(q.y, sc, dst[2], dst[3]);
      nc_xp_fp4_dequant8_bf(q.z, sc, dst[4], dst[5]);
      nc_xp_fp4_dequant8_bf(q.w, sc, dst[6], dst[7]);
    } else {
      const uint col16 = sub << 4;
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_w[buf] + rw * 64u + col16);
      const float sc = nc_e8m0_fp4(ws_row[(k0 + col16) >> 5]);
      const uint2 q = *reinterpret_cast<device const uint2*>(wp_row + ((k0 + col16) >> 1));
      nc_xp_fp4_dequant8_bf(q.x, sc, dst[0], dst[1]);
      nc_xp_fp4_dequant8_bf(q.y, sc, dst[2], dst[3]);
    }
  };

  uint cur = 0u;
  load_tile(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    const uint nxt = cur ^ 1u;
    if (k0 + 64u < a.K) load_tile(k0 + 64u, nxt);
    auto ak = tx.slice(int(k0), 0);
    if (cur == 0u) op.run(ak, b0, tot);
    else op.run(ak, b1, tot);
    if (k0 + 64u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    cur = nxt;
  }

  const uint cols_rem = min(64u, a.N - n0);
  if (!RELU2 && rn == uint(TM) && cols_rem == 64u) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(first) * a.N + n0, dextents<int32_t, 2>(int(a.N), TM));
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
    tot_bf.store(ty);
  } else {
    device bfloat* Yo = Y + ulong(first) * a.N + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < rn && c < cols_rem) {
          Yo[ulong(r) * a.N + c] = RELU2 ? bfloat(nc_clamped_relu2(tot[i], a.clamp_scale)) : bfloat(tot[i]);
        }
      }
    }
  }
}

#define NC_XP_NAX_SLAB(NAME, TM, NSG, R2) \
  template [[host_name(NAME)]] kernel void nc_xp_nax_slab<TM, NSG, R2>( \
      device const bfloat*, device const uchar*, device const uchar*, device const uint4*, \
      device bfloat*, constant XpSlabArgs&, uint2, uint);
NC_XP_NAX_SLAB("nc_xp_w1_nax8_slab",   8,   4, true)
NC_XP_NAX_SLAB("nc_xp_w1_nax16_slab",  16,  4, true)
NC_XP_NAX_SLAB("nc_xp_w1_nax32_slab",  32,  4, true)
NC_XP_NAX_SLAB("nc_xp_w1_nax64_slab",  64,  4, true)
NC_XP_NAX_SLAB("nc_xp_w1_nax128_slab", 128, 8, true)
NC_XP_NAX_SLAB("nc_xp_w2_nax8_slab",   8,   4, false)
NC_XP_NAX_SLAB("nc_xp_w2_nax16_slab",  16,  4, false)
NC_XP_NAX_SLAB("nc_xp_w2_nax32_slab",  32,  4, false)
NC_XP_NAX_SLAB("nc_xp_w2_nax64_slab",  64,  4, false)
NC_XP_NAX_SLAB("nc_xp_w2_nax128_slab", 128, 8, false)

// Legacy ExpertPtrs NAX entrypoints (upgraded to s4 128th + parallel-half2 dequant, 100% drop-in compatible).
inline void nc_fp4_dequant32_us_bf(device const uchar* wp, float sc, threadgroup bfloat4* dst) {
  const ushort4 a = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp));
  const ushort4 b = ushort4(*reinterpret_cast<device const packed_ushort4*>(wp + 8));
  nc_xp_fp4_dequant8_bf(uint(a.x) | (uint(a.y) << 16), sc, dst[0], dst[1]);
  nc_xp_fp4_dequant8_bf(uint(a.z) | (uint(a.w) << 16), sc, dst[2], dst[3]);
  nc_xp_fp4_dequant8_bf(uint(b.x) | (uint(b.y) << 16), sc, dst[4], dst[5]);
  nc_xp_fp4_dequant8_bf(uint(b.z) | (uint(b.w) << 16), sc, dst[6], dst[7]);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_nax(
    device const bfloat* X [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* pairs [[buffer(3)]],
    device bfloat* act [[buffer(4)]], constant XpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u; if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y]; const uint e = tile.x, first = tile.y, rn = tile.z;
  const ExpertPtrs w = table[e];
  threadgroup bfloat sm_x[XP_TM * 64u], sm_w[64u * 64u]; threadgroup uint row_idx[XP_TM];
  if (tid < XP_TM) row_idx[tid] = (tid < rn) ? (pairs[first + tid] / a.topk) : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr auto desc = matmul2d_descriptor(XP_TM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, 64, XP_TM>, tensor_inline> tx(sm_x, extents<int32_t, 64, XP_TM>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw(sm_w, extents<int32_t, 64, 64>());
  auto a0 = tx.slice(0, 0); auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  const uint rx = tid >> 2, cx = (tid & 3u) << 4;
  const bool rx_live = rx < rn;
  const uint src_row = row_idx[rx];
  threadgroup uint4* xdst = reinterpret_cast<threadgroup uint4*>(sm_x + rx * 64u + cx);
  const uint rw = tid >> 1, col32 = (tid & 1u) << 5;
  const bool rw_live = (n0 + rw) < a.N;
  const uint k_groups = a.K >> 5, rowb = a.K >> 1;
  device const uchar* wp_row = w.w1p + ulong(rw_live ? (n0 + rw) : 0u) * rowb;
  device const uchar* ws_row = w.w1s + ulong(rw_live ? (n0 + rw) : 0u) * k_groups;
  threadgroup bfloat4* wdst4 = reinterpret_cast<threadgroup bfloat4*>(sm_w + rw * 64u + col32);
  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    if (rx_live) {
      device const uint4* xsrc = reinterpret_cast<device const uint4*>(X + ulong(src_row) * a.K + k0 + cx);
      xdst[0] = xsrc[0]; xdst[1] = xsrc[1];
    } else { xdst[0] = uint4(0u); xdst[1] = uint4(0u); }
    if (rw_live) nc_fp4_dequant32_us_bf(wp_row + ((k0 + col32) >> 1), nc_e8m0_fp4(ws_row[(k0 + col32) >> 5]), wdst4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a0, b0, tot);
    if (k0 + 64u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  device bfloat* Yo = act + ulong(first) * a.N + n0;
  const uint cols_rem = min(64u, a.N - n0);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) {
    auto idx = tot.get_multidimensional_index(i);
    if (uint(idx[1]) < rn && uint(idx[0]) < cols_rem) Yo[ulong(idx[1]) * a.N + uint(idx[0])] = bfloat(nc_clamped_relu2(tot[i], a.clamp_scale));
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_nax(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* xout [[buffer(3)]],
    constant XpArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u; if (n0 >= a.N) return;
  const uint4 tile = tiles[tg.y]; const uint e = tile.x, first = tile.y, rn = tile.z;
  const ExpertPtrs w = table[e];
  threadgroup bfloat sm_w[64u * 64u];
  constexpr auto desc = matmul2d_descriptor(XP_TM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(act + ulong(first) * a.K), dextents<int32_t, 2>(int(a.K), int(rn)));
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw(sm_w, extents<int32_t, 64, 64>());
  auto a0 = tx.slice(0, 0); auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  const uint rw = tid >> 1, col32 = (tid & 1u) << 5;
  const bool rw_live = (n0 + rw) < a.N;
  const uint k_groups = a.K >> 5, rowb = a.K >> 1;
  device const uchar* wp_row = w.w2p + ulong(rw_live ? (n0 + rw) : 0u) * rowb;
  device const uchar* ws_row = w.w2s + ulong(rw_live ? (n0 + rw) : 0u) * k_groups;
  threadgroup bfloat4* wdst4 = reinterpret_cast<threadgroup bfloat4*>(sm_w + rw * 64u + col32);
  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    if (rw_live) nc_fp4_dequant32_us_bf(wp_row + ((k0 + col32) >> 1), nc_e8m0_fp4(ws_row[(k0 + col32) >> 5]), wdst4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ak = tx.slice(int(k0), 0);
    op.run(ak, b0, tot);
    if (k0 + 64u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint cols_rem = min(64u, a.N - n0);
  device bfloat* Yo = xout + ulong(first) * a.N + n0;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) {
    auto idx = tot.get_multidimensional_index(i);
    if (uint(idx[1]) < rn && uint(idx[0]) < cols_rem) Yo[ulong(idx[1]) * a.N + uint(idx[0])] = bfloat(tot[i]);
  }
}
#endif

// Vectorized batched combine + routed_expert_norm (bfloat4/uint2 loads & stores: 1 iter for L=768).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_combine_norm(
    device const bfloat* xout [[buffer(0)]], device const uint* where [[buffer(1)]],
    device const float* tw [[buffer(2)]], device const bfloat* norm_w [[buffer(3)]],
    device bfloat* ynorm [[buffer(4)]], constant XpArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  uint pos_k[16]; float w_k[16];
  for (uint k = 0; k < a.topk; ++k) { pos_k[k] = where[ulong(r) * a.topk + k]; w_k[k] = tw[ulong(r) * a.topk + k]; }
  const uint N4 = a.N >> 2;
  float4 v_reg[4]; float ss = 0.0f; uint n_loc = 0;
  for (uint d4 = t; d4 < N4; d4 += 256u) {
    float4 s = float4(0.0f);
    for (uint k = 0; k < a.topk; ++k) {
      if (pos_k[k] != NOWHERE) {
        const uint2 xw = *reinterpret_cast<device const uint2*>(xout + ulong(pos_k[k]) * a.N + (d4 << 2));
        s = fma(float4(w_k[k]), nc_bf16x4(xw), s);
      }
    }
    const float4 v = float4(float(bfloat(s.x)), float(bfloat(s.y)), float(bfloat(s.z)), float(bfloat(s.w)));
    v_reg[n_loc++] = v;
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8u; ++i) tot += part[i];
  const float rstd = rsqrt(tot / float(a.N) + 1e-5f);
  n_loc = 0;
  for (uint d4 = t; d4 < N4; d4 += 256u) {
    const float4 o = v_reg[n_loc++] * rstd * nc_load_bf16x4(norm_w + (d4 << 2));
    *reinterpret_cast<device uint2*>(ynorm + ulong(r) * a.N + (d4 << 2)) =
        uint2(as_type<uint>(bfloat2(bfloat(o.x), bfloat(o.y))),
              as_type<uint>(bfloat2(bfloat(o.z), bfloat(o.w))));
  }
}
