// Muse Glimmer 1.5 exact BF16 Metal 4 NAX Kernels (8-byte aligned safe):
// - K-split=4 BM=16 BN=32 BF16 NAX decode/verify (0-ULP bit-exact for rows 1..16, bf16 & f32 out)
// - Fused K-split=4 BM=16 BN=32 Gate+Up+SwiGLU (0-ULP bit-exact for rows 1..16)
// - Hardware-pipelined dynamic-K BF16 NAX prefill GEMM (BM=64 BN=128 & BM=64 BN=64) + fused Gate+Up+SwiGLU
// - Fallback scalar 8-byte-safe BF16 GEMV for non-NAX paths
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// 1. Scalar 8-byte-safe BF16 GEMV fallback (for Metal < 4 or unaligned sizes).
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
  const uint blocks = a.K >> 3;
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

// 2. Metal 4 NAX K-Split=4 Decode/Verify + Hardware-Pipelined Prefill GEMM.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 mg_ks4_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// K-split=4 Metal 4 NAX BM=16, BN=32, K=16 exact BF16 decode/verify GEMM (rows 1..16, N % 32 == 0, K % 64 == 0).
// 8-byte-safe bfloat4 loads directly from mmap'd safetensors; 0-ULP bit-exact across rows = 1..16.
// Grid: (N / 32, ceil(rows / 16), 1), TG: (128, 1, 1).
template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_nax_ks4(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tg.x * 32u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);

  const short2 hm = mg_ks4_frag_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;

  const uint k_per = a.K >> 2;
  const uint k0 = uint(sg) * k_per, k1 = k0 + k_per;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const bfloat* w0 = W + ulong(n0 + hy) * a.K + hx;
  device const bfloat* w1 = W + ulong(n0 + hy + 8u) * a.K + hx;
  device const bfloat* w2 = W + ulong(n0 + hy + 16u) * a.K + hx;
  device const bfloat* w3 = W + ulong(n0 + hy + 24u) * a.K + hx;

  using namespace mpp::tensor_ops;
  constexpr auto s0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto sa = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<s0, execution_simdgroup> op0;
  matmul2d<sa, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc   = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint k = k0; k < k1; k += 16u) {
    const bfloat4 lx0 = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k) : z4;
    const bfloat4 lx1 = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k) : z4;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    const bfloat4 rw0 = *reinterpret_cast<device const bfloat4*>(w0 + k);
    const bfloat4 rw1 = *reinterpret_cast<device const bfloat4*>(w1 + k);
    const bfloat4 rw2 = *reinterpret_cast<device const bfloat4*>(w2 + k);
    const bfloat4 rw3 = *reinterpret_cast<device const bfloat4*>(w3 + k);
    right[0] = rw0[0]; right[1] = rw0[1]; right[2] = rw0[2]; right[3] = rw0[3];
    right[4] = rw1[0]; right[5] = rw1[1]; right[6] = rw1[2]; right[7] = rw1[3];
    right[8] = rw2[0]; right[9] = rw2[1]; right[10] = rw2[2]; right[11] = rw2[3];
    right[12] = rw3[0]; right[13] = rw3[1]; right[14] = rw3[2]; right[15] = rw3[3];
    if (k == k0) op0.run(left, right, acc);
    else op.run(left, right, acc);
  }

  threadgroup float part[4][16][32];
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc[e];
    part[sg][hy][16u + hx + e] = acc[8 + e];
    part[sg][hy + 8u][hx + e] = acc[4 + e];
    part[sg][hy + 8u][16u + hx + e] = acc[12 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = uint(sg); r < m_rem; r += 4u) {
    const float v = part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane];
    Y[ulong(m0 + r) * a.y_stride + n0 + lane] = OutT(v);
  }
}

template [[host_name("mg_bf16_nax_ks4_bf16")]] kernel void mg_bf16_nax_ks4<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks4_f32")]]  kernel void mg_bf16_nax_ks4<float>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2, ushort, ushort);

// Fused K-split=4 Metal 4 NAX BM=16, BN=32 Gate + Up + SwiGLU (rows 1..16, N % 32 == 0, K % 64 == 0).
// Reads X once for both Wg and Wu, applies silu(bf16(gate)) * bf16(up) in registers, zero intermediate buffers.
// Grid: (N / 32, ceil(rows / 16), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_nax_ks4_gu_swiglu(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tg.x * 32u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);

  const short2 hm = mg_ks4_frag_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;

  const uint k_per = a.K >> 2;
  const uint k0 = uint(sg) * k_per, k1 = k0 + k_per;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;

  device const bfloat* wg0 = Wg + ulong(n0 + hy) * a.K + hx;
  device const bfloat* wg1 = Wg + ulong(n0 + hy + 8u) * a.K + hx;
  device const bfloat* wg2 = Wg + ulong(n0 + hy + 16u) * a.K + hx;
  device const bfloat* wg3 = Wg + ulong(n0 + hy + 24u) * a.K + hx;

  device const bfloat* wu0 = Wu + ulong(n0 + hy) * a.K + hx;
  device const bfloat* wu1 = Wu + ulong(n0 + hy + 8u) * a.K + hx;
  device const bfloat* wu2 = Wu + ulong(n0 + hy + 16u) * a.K + hx;
  device const bfloat* wu3 = Wu + ulong(n0 + hy + 24u) * a.K + hx;

  using namespace mpp::tensor_ops;
  constexpr auto s0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto sa = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<s0, execution_simdgroup> op0;
  matmul2d<sa, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc_g = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint k = k0; k < k1; k += 16u) {
    const bfloat4 lx0 = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k) : z4;
    const bfloat4 lx1 = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k) : z4;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];

    {
      const bfloat4 rw0 = *reinterpret_cast<device const bfloat4*>(wg0 + k);
      const bfloat4 rw1 = *reinterpret_cast<device const bfloat4*>(wg1 + k);
      const bfloat4 rw2 = *reinterpret_cast<device const bfloat4*>(wg2 + k);
      const bfloat4 rw3 = *reinterpret_cast<device const bfloat4*>(wg3 + k);
      right[0] = rw0[0]; right[1] = rw0[1]; right[2] = rw0[2]; right[3] = rw0[3];
      right[4] = rw1[0]; right[5] = rw1[1]; right[6] = rw1[2]; right[7] = rw1[3];
      right[8] = rw2[0]; right[9] = rw2[1]; right[10] = rw2[2]; right[11] = rw2[3];
      right[12] = rw3[0]; right[13] = rw3[1]; right[14] = rw3[2]; right[15] = rw3[3];
      if (k == k0) op0.run(left, right, acc_g);
      else op.run(left, right, acc_g);
    }
    {
      const bfloat4 rw0 = *reinterpret_cast<device const bfloat4*>(wu0 + k);
      const bfloat4 rw1 = *reinterpret_cast<device const bfloat4*>(wu1 + k);
      const bfloat4 rw2 = *reinterpret_cast<device const bfloat4*>(wu2 + k);
      const bfloat4 rw3 = *reinterpret_cast<device const bfloat4*>(wu3 + k);
      right[0] = rw0[0]; right[1] = rw0[1]; right[2] = rw0[2]; right[3] = rw0[3];
      right[4] = rw1[0]; right[5] = rw1[1]; right[6] = rw1[2]; right[7] = rw1[3];
      right[8] = rw2[0]; right[9] = rw2[1]; right[10] = rw2[2]; right[11] = rw2[3];
      right[12] = rw3[0]; right[13] = rw3[1]; right[14] = rw3[2]; right[15] = rw3[3];
      if (k == k0) op0.run(left, right, acc_u);
      else op.run(left, right, acc_u);
    }
  }

  threadgroup float part_g[4][16][32];
  threadgroup float part_u[4][16][32];
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) {
    part_g[sg][hy][hx + e] = acc_g[e];
    part_g[sg][hy][16u + hx + e] = acc_g[8 + e];
    part_g[sg][hy + 8u][hx + e] = acc_g[4 + e];
    part_g[sg][hy + 8u][16u + hx + e] = acc_g[12 + e];
    part_u[sg][hy][hx + e] = acc_u[e];
    part_u[sg][hy][16u + hx + e] = acc_u[8 + e];
    part_u[sg][hy + 8u][hx + e] = acc_u[4 + e];
    part_u[sg][hy + 8u][16u + hx + e] = acc_u[12 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = uint(sg); r < m_rem; r += 4u) {
    const float gv = float(bfloat(part_g[0][r][lane] + part_g[1][r][lane] + part_g[2][r][lane] + part_g[3][r][lane]));
    const float uv = float(bfloat(part_u[0][r][lane] + part_u[1][r][lane] + part_u[2][r][lane] + part_u[3][r][lane]));
    ACT[ulong(m0 + r) * a.y_stride + n0 + lane] = bfloat(mg_silu(gv) * uv);
  }
}

// Hardware-pipelined dynamic-K Metal 4 NAX BF16 Prefill GEMM (0 B TG SRAM).
template <typename OutT, int TM, int TN, int NSG>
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
      TM, TN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride),
      dextents<int32_t, 2>(int(a.K), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device bfloat*>(W + ulong(n0) * a.K),
      dextents<int32_t, 2>(int(a.K), int(cols_rem)));

  auto sA = tx.slice(0, 0);
  auto sB = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(sA)>, metal::remove_addrspace_t<decltype(sB)>, float>();
  op.run(sA, sB, tot);

  const bool full = (rows_rem == uint(TM) && cols_rem == uint(TN));
  device OutT* Yo = Y + ulong(row0) * a.y_stride + n0;
  if (full) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        const auto idx = tot.get_multidimensional_index(i);
        Yo[ulong(idx[1]) * a.y_stride + uint(idx[0])] = OutT(tot[i]);
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        const auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < rows_rem && c < cols_rem) {
          Yo[ulong(r) * a.y_stride + c] = OutT(tot[i]);
        }
      }
    }
  }
}

template [[host_name("mg_bf16_nax_64_bf16")]]  kernel void mg_bf16_nax_direct<bfloat, 64,  64, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_64_f32")]]   kernel void mg_bf16_nax_direct<float,  64,  64, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_128_bf16")]] kernel void mg_bf16_nax_direct<bfloat, 64, 128, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_128_f32")]]  kernel void mg_bf16_nax_direct<float,  64, 128, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);

// Prefill Fused Gate + Up + SwiGLU on Metal 4 NAX (BM=64, BN=128, 8 SGs, 0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_bf16_nax_prefill_gu_swiglu(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  constexpr int BM = 64, BN = 128;
  const uint n0 = tg.x * uint(BN);
  const uint row0 = tg.y * uint(BM);
  if (n0 >= a.N || row0 >= a.rows) return;
  const uint rows_rem = min(uint(BM), a.rows - row0);
  const uint cols_rem = min(uint(BN), a.N - n0);

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride),
      dextents<int32_t, 2>(int(a.K), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tg_w(
      const_cast<device bfloat*>(Wg + ulong(n0) * a.K),
      dextents<int32_t, 2>(int(a.K), int(cols_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tu_w(
      const_cast<device bfloat*>(Wu + ulong(n0) * a.K),
      dextents<int32_t, 2>(int(a.K), int(cols_rem)));

  auto sA = tx.slice(0, 0);
  auto sG = tg_w.slice(0, 0);
  auto sU = tu_w.slice(0, 0);
  auto acc_g = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(sA)>, metal::remove_addrspace_t<decltype(sG)>, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(sA)>, metal::remove_addrspace_t<decltype(sU)>, float>();
  op.run(sA, sG, acc_g);
  op.run(sA, sU, acc_u);

  device bfloat* Yo = ACT + ulong(row0) * a.y_stride + n0;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) {
      const auto idx = acc_g.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rows_rem && c < cols_rem) {
        const float gv = float(bfloat(acc_g[i]));
        const float uv = float(bfloat(acc_u[i]));
        Yo[ulong(r) * a.y_stride + c] = bfloat(mg_silu(gv) * uv);
      }
    }
  }
}
#endif
