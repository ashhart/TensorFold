// NemoChonk 100% BIT-EXACT Metal 4 Direct Device-Memory BF16 NAX (Tree r=8..16, Tree LMHead, Prefill 128x128).
#include "dense_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Fused exact BF16 NAX 64x64x64 gate (F32) + down_proj (BF16) for prefill (reads x_shortcut ONCE, 640 TGs @ 2K!).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_nax_gate_down(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* Y_gate [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]],
    constant GateDownArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint total_N = a.N_gate + a.N_down;
  const uint n0 = tg.x * 64u;
  const uint row0 = tg.y * 64u;
  if (n0 >= total_N || row0 >= a.rows) return;
  const uint rows_rem = min(64u, a.rows - row0);
  const uint cols_rem = min(64u, total_N - n0);

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.K), dextents<int32_t, 2>(int(a.K), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device bfloat*>(W + ulong(n0) * a.K), dextents<int32_t, 2>(int(a.K), int(cols_rem)));
  auto a0 = tx.slice(0, 0); auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    auto ak = tx.slice(int(k0), 0);
    auto bk = tw.slice(int(k0), 0);
    op.run(ak, bk, tot);
  }
  const bool is_gate = (n0 < a.N_gate);
  if (rows_rem == 64u && cols_rem == 64u && (is_gate ? (n0 + 64u <= a.N_gate) : true)) {
    if (is_gate) {
      tensor<device float, dextents<int32_t, 2>, tensor_inline> ty(
          Y_gate + ulong(row0) * a.N_gate + n0, dextents<int32_t, 2>(int(a.N_gate), 64));
      tot.store(ty);
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
          Y_down + ulong(row0) * a.N_down + (n0 - a.N_gate), dextents<int32_t, 2>(int(a.N_down), 64));
      auto tot_bf = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
      tot_bf.store(ty);
    }
  } else {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rows_rem && c < cols_rem) {
        const uint gn = n0 + c;
        if (gn < a.N_gate) Y_gate[ulong(row0 + r) * a.N_gate + gn] = tot[i];
        else Y_down[ulong(row0 + r) * a.N_down + (gn - a.N_gate)] = bfloat(tot[i]);
      }
    }
  }
}

#endif

// 5. METAL 4 DIRECT DEVICE-MEMORY EXACT BF16 NAX (ZERO sm_w, ZERO BARRIERS!!)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <typename OutT, int TM, int TN, int TK, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void nc_bf16_nax_direct(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  uint n_tile = tg.x, m_tile = tg.y;
  if constexpr (TM >= 64 && TN >= 64) {
    const uint nx = (a.N + uint(TN) - 1u) / uint(TN);
    const uint ny = (a.rows + uint(TM) - 1u) / uint(TM);
    if (nx > 8u && ny > 1u) {
      constexpr uint GN = 8u;
      const uint lin = tg.y * nx + tg.x;
      const uint strip_tgs = GN * ny;
      const uint strip = lin / strip_tgs;
      const uint rem = lin - strip * strip_tgs;
      const uint n_base = strip * GN;
      const uint cur_gn = min(GN, nx - n_base);
      m_tile = rem / cur_gn;
      n_tile = n_base + (rem - m_tile * cur_gn);
    }
  }
  const uint n0 = n_tile * uint(TN);
  const uint row0 = m_tile * uint(TM);
  if (n0 >= a.N || row0 >= a.rows) return;
  const uint rows_rem = min(uint(TM), a.rows - row0);
  const uint cols_rem = min(uint(TN), a.N - n0);

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride),
      dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device bfloat*>(W + ulong(n0) * a.K),
      dextents<int32_t, 2>(int(a.K), int(cols_rem)));

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  for (uint k0 = 0u; k0 < a.K; k0 += uint(TK)) {
    auto ak = tx.slice(int(k0), 0);
    auto bk = tw.slice(int(k0), 0);
    op.run(ak, bk, tot);
  }
  const bool full = (rows_rem == uint(TM) && cols_rem == uint(TN) && a.y_stride == a.N);

  if (full) {
    if (a.clamp_scale > 0.0f) {
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = nc_clamped_relu2(tot[i], a.clamp_scale);
    }
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(row0) * a.y_stride + n0, dextents<int32_t, 2>(int(a.y_stride), TM));
    if constexpr (metal::is_same_v<OutT, float>) {
      tot.store(ty);
    } else {
      auto tot_bf = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
      tot_bf.store(ty);
    }
  } else {
    device OutT* Yo = Y + ulong(row0) * a.y_stride + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < rows_rem && c < cols_rem) {
          float v = tot[i];
          if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
          Yo[ulong(r) * a.y_stride + c] = OutT(v);
        }
      }
    }
  }
}

template [[host_name("nc_bf16_nax_tree_bf16")]]   kernel void nc_bf16_nax_direct<bfloat, 16,  64,  64, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("nc_bf16_nax_tree_f32")]]    kernel void nc_bf16_nax_direct<float,  16,  64,  64, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
template [[host_name("nc_bf16_nax_64_bf16")]]     kernel void nc_bf16_nax_direct<bfloat, 64,  64,  64, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("nc_bf16_nax_64_f32")]]      kernel void nc_bf16_nax_direct<float,  64,  64,  64, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
template [[host_name("nc_bf16_nax_direct_bf16")]] kernel void nc_bf16_nax_direct<bfloat, 128, 128, 64, 8>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("nc_bf16_nax_direct_f32")]]  kernel void nc_bf16_nax_direct<float,  128, 128, 64, 8>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);

// Full 262,144-vocab exact BF16 Tree LMHead + Argmax (rows <= 16): Grid (4096, 1, 1), TG (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_lmh_nax16_argmax(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device uint2* parts [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n_tiles = (a.N + 63u) / 64u;
  const uint tiles_per_tg = (n_tiles + ntg - 1u) / ntg;
  const uint t0 = tg * tiles_per_tg, t1 = min(n_tiles, t0 + tiles_per_tg);

  constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.x_stride), int(a.rows)));
  auto a0 = tx.slice(0, 0);

  threadgroup float tile_out[16u * 64u];
  float bv[16]; uint bi[16];
  for (uint r = 0; r < 16u; ++r) { bv[r] = -INFINITY; bi[r] = 0xFFFFFFFFu; }

  for (uint ti = t0; ti < t1; ++ti) {
    const uint n0 = ti * 64u;
    const uint cols_rem = min(64u, a.N - n0);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
        const_cast<device bfloat*>(W + ulong(n0) * a.K), dextents<int32_t, 2>(int(a.K), int(cols_rem)));
    auto b0 = tw.slice(0, 0);
    auto tot = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
    for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
      auto ak = tx.slice(int(k0), 0);
      auto bk = tw.slice(int(k0), 0);
      op.run(ak, bk, tot);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < a.rows && c < cols_rem) tile_out[r * 64u + c] = tot[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < a.rows; r += 4u) {
      const uint c0 = lane, c1 = lane + 32u;
      const float v0 = (c0 < cols_rem) ? tile_out[r * 64u + c0] : -INFINITY;
      const float v1 = (c1 < cols_rem) ? tile_out[r * 64u + c1] : -INFINITY;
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

// Roofline exact BF16 uint4 GEMV for tree batches (rows=6..16, NC=1, 4 cols/TG -> 100% GPU saturation, 1x W.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_tree_gemv(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * a.K);
  const ulong xs4 = ulong(a.x_stride >> 3);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = lane; b < blocks; b += 32u) {
    const uint4 wv = wr[b];
    const float4 w0 = nc_bf16x4(wv.xy), w1 = nc_bf16x4(wv.zw);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const uint rr = min(uint(r), a.rows - 1u);
      const uint4 xv = X4[ulong(rr) * xs4 + b];
      acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) {
      if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
      Y[ulong(r) * a.y_stride + n] = OutT(v);
    }
  }
}

#define NC_BF16_UT(T, NAME, RB) \
  template [[host_name("nc_bf16_u4_tree_" #NAME "_r" #RB)]] kernel void nc_bf16_u4_tree_gemv<T, RB>( \
      device const bfloat*, device const bfloat*, device T*, constant DenseArgs&, uint, uint, uint);
NC_BF16_UT(bfloat, bf16, 8)  NC_BF16_UT(bfloat, bf16, 12)  NC_BF16_UT(bfloat, bf16, 16)
NC_BF16_UT(float, f32, 8)    NC_BF16_UT(float, f32, 12)    NC_BF16_UT(float, f32, 16)

// Fused exact BF16 Tree gate[512] + down_proj[768] (rows=6..16, NC=1 -> 320 TGs!).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_tree_gd(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* Y_gate [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]],
    constant GateDownArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total_N = a.N_gate + a.N_down;
  const uint n = tg * 4u + sg;
  if (n >= total_N) return;
  const uint blocks = a.K >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * a.K);
  const ulong xs4 = ulong(a.K >> 3);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = lane; b < blocks; b += 32u) {
    const uint4 wv = wr[b];
    const float4 w0 = nc_bf16x4(wv.xy), w1 = nc_bf16x4(wv.zw);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const uint rr = min(uint(r), a.rows - 1u);
      const uint4 xv = X4[ulong(rr) * xs4 + b];
      acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) {
      if (n < a.N_gate) Y_gate[ulong(r) * a.N_gate + n] = v;
      else Y_down[ulong(r) * a.N_down + (n - a.N_gate)] = bfloat(v);
    }
  }
}

#define NC_BF16_UGD(RB) \
  template [[host_name("nc_bf16_u4_gate_down_r" #RB)]] kernel void nc_bf16_u4_tree_gd<RB>( \
      device const bfloat*, device const bfloat*, device float*, device bfloat*, constant GateDownArgs&, uint, uint, uint);
NC_BF16_UGD(8) NC_BF16_UGD(12) NC_BF16_UGD(16)

// 0-ULP bit-exact roofline BF16 uint4 Tree LMHead + Argmax (rows=6..16, NC=1, matches r=1 bit-for-bit!).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_lmhead_tree(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device uint2* parts [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[RB][4];
  threadgroup uint sg_id[RB][4];
  const uint chunk = (a.N + ntg - 1u) / ntg;
  const uint lo_n = tg * chunk, hi_n = min(a.N, lo_n + chunk);
  const uint blocks = a.K >> 3;
  const ulong xs4 = ulong(a.x_stride >> 3);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  float bv[RB]; uint bi[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) { bv[r] = -INFINITY; bi[r] = 0xFFFFFFFFu; }

  for (uint n = lo_n + sg; n < hi_n; n += 4u) {
    device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * a.K);
    float acc[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 wv = wr[b];
      const float4 w0 = nc_bf16x4(wv.xy), w1 = nc_bf16x4(wv.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
      }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (v > bv[r] || (v == bv[r] && n < bi[r]))) { bv[r] = v; bi[r] = n; }
    }
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) { sg_val[r][sg] = bv[r]; sg_id[r][sg] = bi[r]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    float v = -INFINITY; uint id = 0xFFFFFFFFu;
    for (uint g = 0; g < 4u; ++g) {
      if (sg_val[lane][g] > v || (sg_val[lane][g] == v && sg_id[lane][g] < id)) {
        v = sg_val[lane][g]; id = sg_id[lane][g];
      }
    }
    parts[ulong(lane) * ntg + tg] = uint2(as_type<uint>(v), id);
  }
}

#define NC_BF16_LMH_T(RB) \
  template [[host_name("nc_bf16_u4_lmhead_argmax_r" #RB)]] kernel void nc_bf16_u4_lmhead_tree<RB>( \
      device const bfloat*, device const bfloat*, device uint2*, constant DenseArgs&, uint, uint, uint, uint);
NC_BF16_LMH_T(8) NC_BF16_LMH_T(12) NC_BF16_LMH_T(16)

// Row-parallel exact BF16 GEMM for thin N (< 64, rows >= 17, K % 8 == 0), e.g. DSA indexer weights_proj [4, 3072].
template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_thin_n_gemm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg * 4u + sg;
  if (r >= a.rows) return;
  const uint blocks = a.K >> 3;
  device const uint4* xr = reinterpret_cast<device const uint4*>(X + ulong(r) * a.x_stride);
  device const uint4* W4 = reinterpret_cast<device const uint4*>(W);
  const ulong ws4 = ulong(blocks);
  for (uint n0 = 0u; n0 < a.N; n0 += 8u) {
    const uint nn = min(8u, a.N - n0);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 xv = xr[b];
      const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
      for (uint j = 0u; j < nn; ++j) {
        const uint4 wv = W4[ulong(n0 + j) * ws4 + b];
        acc[j] += dot(x0, nc_bf16x4(wv.xy)) + dot(x1, nc_bf16x4(wv.zw));
      }
    }
    for (uint j = 0u; j < nn; ++j) {
      float v = simd_sum(acc[j]);
      if (lane == 0u) {
        if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
        Y[ulong(r) * a.y_stride + n0 + j] = OutT(v);
      }
    }
  }
}

template [[host_name("nc_bf16_thin_n_bf16")]] kernel void nc_bf16_thin_n_gemm<bfloat>(
    device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint, uint, uint);
template [[host_name("nc_bf16_thin_n_f32")]] kernel void nc_bf16_thin_n_gemm<float>(
    device const bfloat*, device const bfloat*, device float*, constant DenseArgs&, uint, uint, uint);
