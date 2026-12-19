// Muse Glimmer 1.5 exact BF16 GEMV (decode, 8-byte aligned safe) and Metal 4 NAX GEMM (prefill).
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// 1. Exact BF16 GEMV using 8-byte aligned uint2 pairs (16B/iter, safe on raw mmap'd safetensors).
// 128 threads (4 SIMDgroups), NC=2 output columns per SIMDgroup = 8 output columns per TG.
template <typename OutT, int RB, uint NC>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_gemv(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * NC;
  if (n0 >= a.N) return;
  const uint blocks = a.K >> 3; // 8 bf16 elements per block = two uint2 loads
  device const uint2* wr[NC];
  #pragma clang loop unroll(full)
  for (uint c = 0; c < NC; ++c) {
    wr[c] = reinterpret_cast<device const uint2*>(W + ulong(min(n0 + c, a.N - 1u)) * a.K);
  }
  for (uint r0 = 0; r0 < a.rows; r0 += RB) {
    device const uint2* xp[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      xp[r] = reinterpret_cast<device const uint2*>(X + ulong(min(r0 + uint(r), a.rows - 1u)) * a.x_stride);
    }
    float acc[NC][RB];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NC; ++c) for (int r = 0; r < RB; ++r) acc[c][r] = 0.0f;

    for (uint b = lane; b < blocks; b += 32u) {
      const uint b2 = b << 1;
      float4 w0[NC], w1[NC];
      #pragma clang loop unroll(full)
      for (uint c = 0; c < NC; ++c) {
        w0[c] = mg_bf16x4(wr[c][b2]);
        w1[c] = mg_bf16x4(wr[c][b2 + 1u]);
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const float4 x0 = mg_bf16x4(xp[r][b2]);
        const float4 x1 = mg_bf16x4(xp[r][b2 + 1u]);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < NC; ++c) acc[c][r] += dot(x0, w0[c]) + dot(x1, w1[c]);
      }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NC; ++c) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const float v = simd_sum(acc[c][r]);
        if (lane == 0u && n0 + c < a.N && r0 + uint(r) < a.rows) {
          Y[ulong(r0 + uint(r)) * a.y_stride + n0 + c] = OutT(v);
        }
      }
    }
  }
}

#define MG_GEMV(T, NAME, RB, NC_VAL) \
  template [[host_name("mg_bf16_gemv_" #NAME "_r" #RB)]] kernel void mg_bf16_gemv<T, RB, NC_VAL>( \
      device const bfloat*, device const bfloat*, device T*, constant DenseArgs&, uint, uint, uint);
MG_GEMV(bfloat, bf16, 1, 4) MG_GEMV(bfloat, bf16, 2, 2) MG_GEMV(bfloat, bf16, 3, 2)
MG_GEMV(bfloat, bf16, 4, 2) MG_GEMV(bfloat, bf16, 5, 2)
MG_GEMV(float, f32, 1, 4)   MG_GEMV(float, f32, 2, 2)   MG_GEMV(float, f32, 3, 2)
MG_GEMV(float, f32, 4, 2)   MG_GEMV(float, f32, 5, 2)

// Tree/medium-batch GEMV (rows 6..16): NC=1, 4 cols/TG.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_tree_gemv(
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
  device const uint2* wr = reinterpret_cast<device const uint2*>(W + ulong(n) * a.K);
  const ulong xs2 = ulong(a.x_stride >> 2);
  device const uint2* X2 = reinterpret_cast<device const uint2*>(X);
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = lane; b < blocks; b += 32u) {
    const uint b2 = b << 1;
    const float4 w0 = mg_bf16x4(wr[b2]);
    const float4 w1 = mg_bf16x4(wr[b2 + 1u]);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (uint(r) < a.rows) {
        const ulong base = ulong(r) * xs2 + b2;
        acc[r] += dot(mg_bf16x4(X2[base]), w0) + dot(mg_bf16x4(X2[base + 1u]), w1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) Y[ulong(r) * a.y_stride + n] = OutT(v);
  }
}

template [[host_name("mg_bf16_tree_gemv_bf16_r8")]]  kernel void mg_bf16_tree_gemv<bfloat, 8>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint, uint, uint);
template [[host_name("mg_bf16_tree_gemv_bf16_r16")]] kernel void mg_bf16_tree_gemv<bfloat, 16>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint, uint, uint);
template [[host_name("mg_bf16_tree_gemv_f32_r8")]]   kernel void mg_bf16_tree_gemv<float, 8>(device const bfloat*, device const bfloat*, device float*, constant DenseArgs&, uint, uint, uint);
template [[host_name("mg_bf16_tree_gemv_f32_r16")]]  kernel void mg_bf16_tree_gemv<float, 16>(device const bfloat*, device const bfloat*, device float*, constant DenseArgs&, uint, uint, uint);

// 2. Metal 4 Direct Device-Memory Exact BF16 NAX GEMM (M5 Ultra tensor units).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <typename OutT, int TM, int TN, int TK, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void mg_bf16_nax_direct(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * uint(TN);
  const uint row0 = tg.y * uint(TM);
  if (n0 >= a.N || row0 >= a.rows) return;
  const uint rows_rem = min(uint(TM), a.rows - row0);
  const uint cols_rem = min(uint(TN), a.N - n0);

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride),
      dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device bfloat*>(W + ulong(n0) * a.K),
      dextents<int32_t, 2>(int(a.K), int(cols_rem)));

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
          Yo[ulong(r) * a.y_stride + c] = OutT(tot[i]);
        }
      }
    }
  }
}

template [[host_name("mg_bf16_nax_16_bf16")]]  kernel void mg_bf16_nax_direct<bfloat, 16,  64,  64, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_16_f32")]]   kernel void mg_bf16_nax_direct<float,  16,  64,  64, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_64_bf16")]]  kernel void mg_bf16_nax_direct<bfloat, 64,  64,  64, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_64_f32")]]   kernel void mg_bf16_nax_direct<float,  64,  64,  64, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_128_bf16")]] kernel void mg_bf16_nax_direct<bfloat, 128, 128, 64, 8>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_128_f32")]]  kernel void mg_bf16_nax_direct<float,  128, 128, 64, 8>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
#endif
