// Muse Glimmer 1.5 fused BF16 Metal 4 NAX Gate+Up+SwiGLU kernels.
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

static inline short2 mg_ks4_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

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

  // Cooperative tot_bf.store(ty) is bit-exact for BM=64; use elementwise store for BM=128 (dual-matmul).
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
#endif
