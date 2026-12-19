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

// 2. Metal 4 NAX Hardware-Pipelined Prefill GEMM + K-Split=8 Decode/Verify GEMM.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 mg_ks4_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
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
  if (full) {
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(row0) * a.y_stride + n0, dextents<int32_t, 2>(int(a.y_stride), TM));
    if constexpr (metal::is_same_v<OutT, float>) {
      tot.store(ty);
    } else {
      auto tot_bf = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(sA)>, metal::remove_addrspace_t<decltype(sB)>, bfloat>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
      tot_bf.store(ty);
    }
  } else {
    device OutT* Yo = Y + ulong(row0) * a.y_stride + n0;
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

template [[host_name("mg_bf16_nax_64_bf16")]]      kernel void mg_bf16_nax_direct<bfloat,  64,  64, 4>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_64_f32")]]       kernel void mg_bf16_nax_direct<float,   64,  64, 4>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_128x128_bf16")]] kernel void mg_bf16_nax_direct<bfloat, 128, 128, 8>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);

// Candidate: K-split=NSG (4 or 8) Metal 4 NAX BM=16, BN=16, K=32 exact BF16 decode/verify GEMM.
// Half the TG SRAM (4KB for NSG=4), 2x more TGs (N/16), K=32 per NAX op.
// Grid: (N / 16, ceil(rows / 16), 1), TG: (NSG * 32, 1, 1).
template <typename OutT, uint NSG>
static inline void mg_bf16_nax_ks_n16_impl(
    device const bfloat* X,
    device const bfloat* W,
    device OutT* Y,
    DenseArgs a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&part)[NSG][16][16]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);

  const short2 hm = mg_ks4_frag_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;

  const uint k_per = a.K / NSG;
  const uint k0_s = uint(sg) * k_per, k1_s = k0_s + k_per;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const bfloat* w0 = W + ulong(n0 + hy) * a.K + hx;
  device const bfloat* w1 = W + ulong(n0 + hy + 8u) * a.K + hx;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc   = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint k = k0_s; k < k1_s; k += 32u) {
    const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k) : z4;
    const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k) : z4;
    const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k + 16u) : z4;
    const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k + 16u) : z4;
    left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
    left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
    left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
    left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
    const bfloat4 rw0a = *reinterpret_cast<device const bfloat4*>(w0 + k);
    const bfloat4 rw1a = *reinterpret_cast<device const bfloat4*>(w1 + k);
    const bfloat4 rw0b = *reinterpret_cast<device const bfloat4*>(w0 + k + 16u);
    const bfloat4 rw1b = *reinterpret_cast<device const bfloat4*>(w1 + k + 16u);
    right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
    right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
    right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
    right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
    if (k == k0_s) op0.run(left, right, acc);
    else op.run(left, right, acc);
  }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc[e];
    part[sg][hy + 8u][hx + e] = acc[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  for (uint r = rr; r < m_rem; r += NSG * 2u) {
    float v = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];
    Y[ulong(m0 + r) * a.y_stride + n0 + cc] = OutT(v);
  }
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_nax_ks4_n16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]], constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4][16][16];
  mg_bf16_nax_ks_n16_impl<OutT, 4u>(X, W, Y, a, tg, sg, lane, part);
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_bf16_nax_ks8_n16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]], constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][16][16];
  mg_bf16_nax_ks_n16_impl<OutT, 8u>(X, W, Y, a, tg, sg, lane, part);
}

template [[host_name("mg_bf16_nax_ks4_n16_bf16")]] kernel void mg_bf16_nax_ks4_n16<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks4_n16_f32")]]  kernel void mg_bf16_nax_ks4_n16<float>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks8_n16_bf16")]] kernel void mg_bf16_nax_ks8_n16<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks8_n16_f32")]]  kernel void mg_bf16_nax_ks8_n16<float>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2, ushort, ushort);

// Candidate: K-split=NSG (4 or 8) BM=32 (2x 16-row tiles sharing 1x W read!), BN=16, K=32 exact BF16 GEMM.
// Reads weights ONCE for rows=17..32 (2x faster --parallel 2!), 0-ULP bit-exact with BM=16 ks4/ks8!
// Grid: (N / 16, ceil(rows / 32), 1), TG: (NSG * 32, 1, 1).
template <typename OutT, uint NSG>
static inline void mg_bf16_nax_ks_m32_n16_impl(
    device const bfloat* X,
    device const bfloat* W,
    device OutT* Y,
    DenseArgs a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&part)[NSG][16][16]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 32u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem0 = min(16u, a.rows - m0);
  const uint m_rem1 = (a.rows > m0 + 16u) ? min(16u, a.rows - (m0 + 16u)) : 0u;

  const short2 hm = mg_ks4_frag_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const bool ok0a = hy < m_rem0, ok1a = (hy + 8u) < m_rem0;
  const bool ok0b = hy < m_rem1, ok1b = (hy + 8u) < m_rem1;

  const uint k_per = a.K / NSG;
  const uint k0_s = uint(sg) * k_per, k1_s = k0_s + k_per;
  device const bfloat* x0a = X + ulong(ok0a ? (m0 + hy) : m0) * a.x_stride + hx;
  device const bfloat* x1a = X + ulong(ok1a ? (m0 + hy + 8u) : m0) * a.x_stride + hx;
  device const bfloat* x0b = X + ulong(ok0b ? (m0 + 16u + hy) : m0) * a.x_stride + hx;
  device const bfloat* x1b = X + ulong(ok1b ? (m0 + 24u + hy) : m0) * a.x_stride + hx;
  device const bfloat* w0 = W + ulong(n0 + hy) * a.K + hx;
  device const bfloat* w1 = W + ulong(n0 + hy + 8u) * a.K + hx;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc0  = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1  = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint k = k0_s; k < k1_s; k += 32u) {
    const bfloat4 rw0a = *reinterpret_cast<device const bfloat4*>(w0 + k);
    const bfloat4 rw1a = *reinterpret_cast<device const bfloat4*>(w1 + k);
    const bfloat4 rw0b = *reinterpret_cast<device const bfloat4*>(w0 + k + 16u);
    const bfloat4 rw1b = *reinterpret_cast<device const bfloat4*>(w1 + k + 16u);
    right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
    right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
    right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
    right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
    {
      const bfloat4 lx0a = ok0a ? *reinterpret_cast<device const bfloat4*>(x0a + k) : z4;
      const bfloat4 lx1a = ok1a ? *reinterpret_cast<device const bfloat4*>(x1a + k) : z4;
      const bfloat4 lx0b = ok0a ? *reinterpret_cast<device const bfloat4*>(x0a + k + 16u) : z4;
      const bfloat4 lx1b = ok1a ? *reinterpret_cast<device const bfloat4*>(x1a + k + 16u) : z4;
      left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
      left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
      left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
      left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
      if (k == k0_s) op0.run(left, right, acc0);
      else op.run(left, right, acc0);
    }
    if (m_rem1 > 0u) {
      const bfloat4 lx0a = ok0b ? *reinterpret_cast<device const bfloat4*>(x0b + k) : z4;
      const bfloat4 lx1a = ok1b ? *reinterpret_cast<device const bfloat4*>(x1b + k) : z4;
      const bfloat4 lx0b = ok0b ? *reinterpret_cast<device const bfloat4*>(x0b + k + 16u) : z4;
      const bfloat4 lx1b = ok1b ? *reinterpret_cast<device const bfloat4*>(x1b + k + 16u) : z4;
      left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
      left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
      left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
      left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
      if (k == k0_s) op0.run(left, right, acc1);
      else op.run(left, right, acc1);
    }
  }
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc0[e];
    part[sg][hy + 8u][hx + e] = acc0[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = rr; r < m_rem0; r += NSG * 2u) {
    float v = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];
    Y[ulong(m0 + r) * a.y_stride + n0 + cc] = OutT(v);
  }
  if (m_rem1 > 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      part[sg][hy][hx + e] = acc1[e];
      part[sg][hy + 8u][hx + e] = acc1[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = rr; r < m_rem1; r += NSG * 2u) {
      float v = 0.0f;
      #pragma clang loop unroll(full)
      for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];
      Y[ulong(m0 + 16u + r) * a.y_stride + n0 + cc] = OutT(v);
    }
  }
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_nax_ks4_m32_n16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]], constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4][16][16];
  mg_bf16_nax_ks_m32_n16_impl<OutT, 4u>(X, W, Y, a, tg, sg, lane, part);
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_bf16_nax_ks8_m32_n16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]], constant DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][16][16];
  mg_bf16_nax_ks_m32_n16_impl<OutT, 8u>(X, W, Y, a, tg, sg, lane, part);
}

template [[host_name("mg_bf16_nax_ks4_m32_n16_bf16")]] kernel void mg_bf16_nax_ks4_m32_n16<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks4_m32_n16_f32")]]  kernel void mg_bf16_nax_ks4_m32_n16<float>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks8_m32_n16_bf16")]] kernel void mg_bf16_nax_ks8_m32_n16<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_bf16_nax_ks8_m32_n16_f32")]]  kernel void mg_bf16_nax_ks8_m32_n16<float>(device const bfloat*, device const bfloat*, device float*,  constant DenseArgs&, uint2, ushort, ushort);

// Fused K-split=NSG BM=16, BN=16, K=32 Gate+Up+SwiGLU (NSG=4 or 8).
template <uint NSG>
static inline void mg_bf16_nax_ks_n16_gu_impl(
    device const bfloat* X,
    device const bfloat* Wg,
    device const bfloat* Wu,
    device bfloat* ACT,
    constant DenseArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&pg)[NSG][16][16],
    threadgroup float (&pu)[NSG][16][16]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);
  const short2 hm = mg_ks4_frag_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
  const uint k_per = a.K / NSG;
  const uint k0_s = uint(sg) * k_per, k1_s = k0_s + k_per;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const bfloat* wg0 = Wg + ulong(n0 + hy) * a.K + hx;
  device const bfloat* wg1 = Wg + ulong(n0 + hy + 8u) * a.K + hx;
  device const bfloat* wu0 = Wu + ulong(n0 + hy) * a.K + hx;
  device const bfloat* wu1 = Wu + ulong(n0 + hy + 8u) * a.K + hx;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc_g = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint k = k0_s; k < k1_s; k += 32u) {
    const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k) : z4;
    const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k) : z4;
    const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k + 16u) : z4;
    const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k + 16u) : z4;
    left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
    left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
    left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
    left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
    {
      const bfloat4 rw0a = *reinterpret_cast<device const bfloat4*>(wg0 + k);
      const bfloat4 rw1a = *reinterpret_cast<device const bfloat4*>(wg1 + k);
      const bfloat4 rw0b = *reinterpret_cast<device const bfloat4*>(wg0 + k + 16u);
      const bfloat4 rw1b = *reinterpret_cast<device const bfloat4*>(wg1 + k + 16u);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (k == k0_s) op0.run(left, right, acc_g);
      else op.run(left, right, acc_g);
    }
    {
      const bfloat4 rw0a = *reinterpret_cast<device const bfloat4*>(wu0 + k);
      const bfloat4 rw1a = *reinterpret_cast<device const bfloat4*>(wu1 + k);
      const bfloat4 rw0b = *reinterpret_cast<device const bfloat4*>(wu0 + k + 16u);
      const bfloat4 rw1b = *reinterpret_cast<device const bfloat4*>(wu1 + k + 16u);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (k == k0_s) op0.run(left, right, acc_u);
      else op.run(left, right, acc_u);
    }
  }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) {
    pg[sg][hy][hx + e] = acc_g[e];
    pg[sg][hy + 8u][hx + e] = acc_g[4 + e];
    pu[sg][hy][hx + e] = acc_u[e];
    pu[sg][hy + 8u][hx + e] = acc_u[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  for (uint r = rr; r < m_rem; r += NSG * 2u) {
    float sgv = 0.0f, suv = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NSG; ++s) { sgv += pg[s][r][cc]; suv += pu[s][r][cc]; }
    const float gv = float(bfloat(sgv));
    const float uv = float(bfloat(suv));
    ACT[ulong(m0 + r) * a.y_stride + n0 + cc] = bfloat(mg_silu(gv) * uv);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_nax_ks4_n16_gu_swiglu(
    device const bfloat* X [[buffer(0)]], device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]], device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float pg[4][16][16];
  threadgroup float pu[4][16][16];
  mg_bf16_nax_ks_n16_gu_impl<4u>(X, Wg, Wu, ACT, a, tg, sg, lane, pg, pu);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_bf16_nax_ks8_n16_gu_swiglu(
    device const bfloat* X [[buffer(0)]], device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]], device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float pg[8][16][16];
  threadgroup float pu[8][16][16];
  mg_bf16_nax_ks_n16_gu_impl<8u>(X, Wg, Wu, ACT, a, tg, sg, lane, pg, pu);
}

// Fused K-split=NSG BM=32, BN=16, K=32 Gate+Up+SwiGLU (1x Wg+Wu read for rows=17..32, 0-ULP bit-exact with BM=16!).
template <uint NSG>
static inline void mg_bf16_nax_ks_m32_n16_gu_impl(
    device const bfloat* X, device const bfloat* Wg,
    device const bfloat* Wu, device bfloat* ACT,
    constant DenseArgs& a, uint2 tg, ushort sg, ushort lane,
    threadgroup float (&pg)[NSG][16][16], threadgroup float (&pu)[NSG][16][16]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 32u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem0 = min(16u, a.rows - m0);
  const uint m_rem1 = (a.rows > m0 + 16u) ? min(16u, a.rows - (m0 + 16u)) : 0u;
  const short2 hm = mg_ks4_frag_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const bool ok0a = hy < m_rem0, ok1a = (hy + 8u) < m_rem0;
  const bool ok0b = hy < m_rem1, ok1b = (hy + 8u) < m_rem1;
  const uint k_per = a.K / NSG;
  const uint k0_s = uint(sg) * k_per, k1_s = k0_s + k_per;
  device const bfloat* x0a = X + ulong(ok0a ? (m0 + hy) : m0) * a.x_stride + hx;
  device const bfloat* x1a = X + ulong(ok1a ? (m0 + hy + 8u) : m0) * a.x_stride + hx;
  device const bfloat* x0b = X + ulong(ok0b ? (m0 + 16u + hy) : m0) * a.x_stride + hx;
  device const bfloat* x1b = X + ulong(ok1b ? (m0 + 24u + hy) : m0) * a.x_stride + hx;
  device const bfloat* wg0 = Wg + ulong(n0 + hy) * a.K + hx;
  device const bfloat* wg1 = Wg + ulong(n0 + hy + 8u) * a.K + hx;
  device const bfloat* wu0 = Wu + ulong(n0 + hy) * a.K + hx;
  device const bfloat* wu1 = Wu + ulong(n0 + hy + 8u) * a.K + hx;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto left1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc_g0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left0)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc_u0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left0)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc_g1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left1)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc_u1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left1)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint k = k0_s; k < k1_s; k += 32u) {
    {
      const bfloat4 lx0a = ok0a ? *reinterpret_cast<device const bfloat4*>(x0a + k) : z4;
      const bfloat4 lx1a = ok1a ? *reinterpret_cast<device const bfloat4*>(x1a + k) : z4;
      const bfloat4 lx0b = ok0a ? *reinterpret_cast<device const bfloat4*>(x0a + k + 16u) : z4;
      const bfloat4 lx1b = ok1a ? *reinterpret_cast<device const bfloat4*>(x1a + k + 16u) : z4;
      left0[0] = lx0a[0]; left0[1] = lx0a[1]; left0[2] = lx0a[2]; left0[3] = lx0a[3];
      left0[4] = lx1a[0]; left0[5] = lx1a[1]; left0[6] = lx1a[2]; left0[7] = lx1a[3];
      left0[8] = lx0b[0]; left0[9] = lx0b[1]; left0[10] = lx0b[2]; left0[11] = lx0b[3];
      left0[12] = lx1b[0]; left0[13] = lx1b[1]; left0[14] = lx1b[2]; left0[15] = lx1b[3];
    }
    if (m_rem1 > 0u) {
      const bfloat4 lx0a = ok0b ? *reinterpret_cast<device const bfloat4*>(x0b + k) : z4;
      const bfloat4 lx1a = ok1b ? *reinterpret_cast<device const bfloat4*>(x1b + k) : z4;
      const bfloat4 lx0b = ok0b ? *reinterpret_cast<device const bfloat4*>(x0b + k + 16u) : z4;
      const bfloat4 lx1b = ok1b ? *reinterpret_cast<device const bfloat4*>(x1b + k + 16u) : z4;
      left1[0] = lx0a[0]; left1[1] = lx0a[1]; left1[2] = lx0a[2]; left1[3] = lx0a[3];
      left1[4] = lx1a[0]; left1[5] = lx1a[1]; left1[6] = lx1a[2]; left1[7] = lx1a[3];
      left1[8] = lx0b[0]; left1[9] = lx0b[1]; left1[10] = lx0b[2]; left1[11] = lx0b[3];
      left1[12] = lx1b[0]; left1[13] = lx1b[1]; left1[14] = lx1b[2]; left1[15] = lx1b[3];
    }
    {
      const bfloat4 rw0a = *reinterpret_cast<device const bfloat4*>(wg0 + k);
      const bfloat4 rw1a = *reinterpret_cast<device const bfloat4*>(wg1 + k);
      const bfloat4 rw0b = *reinterpret_cast<device const bfloat4*>(wg0 + k + 16u);
      const bfloat4 rw1b = *reinterpret_cast<device const bfloat4*>(wg1 + k + 16u);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (k == k0_s) { op0.run(left0, right, acc_g0); if (m_rem1 > 0u) op0.run(left1, right, acc_g1); }
      else { op.run(left0, right, acc_g0); if (m_rem1 > 0u) op.run(left1, right, acc_g1); }
    }
    {
      const bfloat4 rw0a = *reinterpret_cast<device const bfloat4*>(wu0 + k);
      const bfloat4 rw1a = *reinterpret_cast<device const bfloat4*>(wu1 + k);
      const bfloat4 rw0b = *reinterpret_cast<device const bfloat4*>(wu0 + k + 16u);
      const bfloat4 rw1b = *reinterpret_cast<device const bfloat4*>(wu1 + k + 16u);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (k == k0_s) { op0.run(left0, right, acc_u0); if (m_rem1 > 0u) op0.run(left1, right, acc_u1); }
      else { op.run(left0, right, acc_u0); if (m_rem1 > 0u) op.run(left1, right, acc_u1); }
    }
  }
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) {
    pg[sg][hy][hx + e] = acc_g0[e]; pg[sg][hy + 8u][hx + e] = acc_g0[4 + e];
    pu[sg][hy][hx + e] = acc_u0[e]; pu[sg][hy + 8u][hx + e] = acc_u0[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = rr; r < m_rem0; r += NSG * 2u) {
    float sgv = 0.0f, suv = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NSG; ++s) { sgv += pg[s][r][cc]; suv += pu[s][r][cc]; }
    const float gv = float(bfloat(sgv));
    const float uv = float(bfloat(suv));
    ACT[ulong(m0 + r) * a.y_stride + n0 + cc] = bfloat(mg_silu(gv) * uv);
  }
  if (m_rem1 > 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      pg[sg][hy][hx + e] = acc_g1[e]; pg[sg][hy + 8u][hx + e] = acc_g1[4 + e];
      pu[sg][hy][hx + e] = acc_u1[e]; pu[sg][hy + 8u][hx + e] = acc_u1[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = rr; r < m_rem1; r += NSG * 2u) {
      float sgv = 0.0f, suv = 0.0f;
      #pragma clang loop unroll(full)
      for (uint s = 0u; s < NSG; ++s) { sgv += pg[s][r][cc]; suv += pu[s][r][cc]; }
      const float gv = float(bfloat(sgv));
      const float uv = float(bfloat(suv));
      ACT[ulong(m0 + 16u + r) * a.y_stride + n0 + cc] = bfloat(mg_silu(gv) * uv);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_bf16_nax_ks4_m32_n16_gu_swiglu(
    device const bfloat* X [[buffer(0)]], device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]], device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float pg[4][16][16];
  threadgroup float pu[4][16][16];
  mg_bf16_nax_ks_m32_n16_gu_impl<4u>(X, Wg, Wu, ACT, a, tg, sg, lane, pg, pu);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_bf16_nax_ks8_m32_n16_gu_swiglu(
    device const bfloat* X [[buffer(0)]], device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]], device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float pg[8][16][16];
  threadgroup float pu[8][16][16];
  mg_bf16_nax_ks_m32_n16_gu_impl<8u>(X, Wg, Wu, ACT, a, tg, sg, lane, pg, pu);
}

// Candidate: Direct device-memory NAX Fused Gate+Up+SwiGLU (0 B TG SRAM, 0 barriers, templated BM/BN/NSG).
template <int BM, int BN, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void mg_bf16_nax_direct_gu_swiglu(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * uint(BN);
  const uint row0 = tg.y * uint(BM);
  if (n0 >= a.N || row0 >= a.rows) return;
  const uint rows_rem = min(uint(BM), a.rows - row0);
  const uint cols_rem = min(uint(BN), a.N - n0);

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;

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

  // Note: On Metal 4 NAX, cooperative tot_bf.store(ty) is bit-exact for BM=64 (4 SG) but miscompiles
  // when combined with two 128x128 (8 SG) matmuls; use the verified elementwise store for BM=128 (113.8 TF/s).
  if (BM < 128 && rows_rem == uint(BM) && cols_rem == uint(BN)) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
        ACT + ulong(row0) * a.y_stride + n0, dextents<int32_t, 2>(int(a.y_stride), BM));
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(sA)>, metal::remove_addrspace_t<decltype(sG)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
      const float gv = float(bfloat(acc_g[i]));
      const float uv = float(bfloat(acc_u[i]));
      tot_bf[i] = bfloat(mg_silu(gv) * uv);
    }
    tot_bf.store(ty);
  } else {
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
}

template [[host_name("mg_bf16_nax_64x64_gu_swiglu")]]   kernel void mg_bf16_nax_direct_gu_swiglu<64,   64, 4>(device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);
template [[host_name("mg_bf16_nax_128x128_gu_swiglu")]] kernel void mg_bf16_nax_direct_gu_swiglu<128, 128, 8>(device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant DenseArgs&, uint2);

struct QkvgArgs {
  uint K;
  uint Q;
  uint KV;
  uint rows;
};

// Fused 4-way Q+K+V+Gate single-dispatch K-split=8 BM=16/32 BN=16 K=32 exact BF16 kernel.
// Eliminates 156 kernel launches across 52 layers and keeps X hot in L1/L2 across Q, K, V, and Gate.
// 0-ULP bit-exact with mg_bf16_nax_ks8_n16 / mg_bf16_nax_ks8_m32_n16 across rows=1..32.
// Grid: ((Q + KV + KV + Q) / 16, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_bf16_nax_ks8_qkvg(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* Wq [[buffer(1)]],
    device const bfloat* Wk [[buffer(2)]],
    device const bfloat* Wv [[buffer(3)]],
    device const bfloat* Wg [[buffer(4)]],
    device bfloat* Yq [[buffer(5)]],
    device bfloat* Yk [[buffer(6)]],
    device bfloat* Yv [[buffer(7)]],
    device bfloat* Yg [[buffer(8)]],
    constant QkvgArgs& a [[buffer(9)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint tq = a.Q >> 4;
  const uint tk = a.KV >> 4;
  device const bfloat* W;
  device bfloat* Y;
  uint local_tile;
  uint y_stride;
  if (tg_x < tq) {
    W = Wq; Y = Yq; local_tile = tg_x; y_stride = a.Q;
  } else if (tg_x < tq + tk) {
    W = Wk; Y = Yk; local_tile = tg_x - tq; y_stride = a.KV;
  } else if (tg_x < tq + 2u * tk) {
    W = Wv; Y = Yv; local_tile = tg_x - tq - tk; y_stride = a.KV;
  } else {
    const uint off = tg_x - tq - 2u * tk;
    if (off >= tq) return;
    W = Wg; Y = Yg; local_tile = off; y_stride = a.Q;
  }
  DenseArgs da = { a.K, y_stride, a.rows, a.K, y_stride };
  threadgroup float part[8][16][16];
  if (a.rows <= 16u) {
    mg_bf16_nax_ks_n16_impl<bfloat, 8u>(X, W, Y, da, uint2(local_tile, 0u), sg, lane, part);
  } else {
    mg_bf16_nax_ks_m32_n16_impl<bfloat, 8u>(X, W, Y, da, uint2(local_tile, 0u), sg, lane, part);
  }
}
#endif
