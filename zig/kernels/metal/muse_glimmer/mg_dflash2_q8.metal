// Muse Glimmer 1.5 DFlash-2 Q8_g64 / Q4_g64 tile-coalesced packers and Metal 4 NAX K-split=8 kernels.
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct Q8SetupArgs {
  uint N;
  uint K;
};

// Pack row-major BF16 W[N, K] into tile-coalesced 16x64 symmetric Q8_g64 (8.25 bpw: uint4 Wp + half Sp).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q8g64_quant_packed(
    device const bfloat* W [[buffer(0)]],
    device uint4* Wp [[buffer(1)]],
    device half* Sp [[buffer(2)]],
    constant Q8SetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, n_tile = tg.y, groups = a.K >> 6;
  const uint n0 = n_tile * 16u;
  if (g >= groups || n0 >= a.N) return;
  threadgroup uint w_tmp[16][16];
  device half* sp_dst = Sp + (ulong(n_tile) * groups + g) * 16u;
  for (uint rr = sg; rr < 16u; rr += 4u) {
    const uint row = n0 + rr;
    const ulong base = ulong(row) * a.K + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float amax = simd_max(max(fabs(w0), fabs(w1)));
    const half h_sc_raw = half(amax > 0.0f ? (amax / 127.0f) : 0.0f);
    const float sc = float(h_sc_raw);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    const int q0 = int(clamp(rint(w0 * inv), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(w1 * inv), -127.0f, 127.0f));
    const uint p2 = (uint(q0) & 0xffu) | ((uint(q1) & 0xffu) << 8);
    const uint p4 = p2 | (simd_shuffle_down(p2, 1u) << 16);
    if ((lane & 1u) == 0u) w_tmp[rr][lane >> 1] = p4;
    if (lane == 0u) sp_dst[rr] = h_sc_raw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {
    const uint hx = (lane & 8u) + ((lane & 1u) << 2);
    const uint hy = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
    const uint u0 = (sg << 3) + (hx >> 2);
    const uint u1 = u0 + 4u;
    Wp[((ulong(n_tile) * groups + g) * 2u + sg) * 32u + lane] = uint4(
        w_tmp[hy][u0],
        w_tmp[hy][u1],
        w_tmp[hy + 8u][u0],
        w_tmp[hy + 8u][u1]);
  }
}

// Pack row-major BF16 W[N, K] into tile-coalesced 16x64 asymmetric Q4_g64 (4.5 bpw: uint4 Wp + half2 Sp).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q4g64_quant_packed(
    device const bfloat* W [[buffer(0)]],
    device uint4* Wp [[buffer(1)]],
    device half2* Sp [[buffer(2)]],
    constant Q8SetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, n_tile = tg.y, groups = a.K >> 6;
  const uint n0 = n_tile * 16u;
  if (g >= groups || n0 >= a.N) return;
  threadgroup uint w_tmp[16][8];
  device half2* sp_dst = Sp + (ulong(n_tile) * groups + g) * 16u;
  for (uint rr = sg; rr < 16u; rr += 4u) {
    const uint row = n0 + rr;
    const ulong base = ulong(row) * a.K + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float wmin = simd_min(min(w0, w1));
    const float wmax = simd_max(max(w0, w1));
    const half h_min_raw = half(wmin);
    const float h_min = float(h_min_raw);
    const float span = max(0.0f, wmax - h_min);
    const half h_sc_raw = half(span > 0.0f ? (span / 15.0f) : 0.0f);
    const float h_sc = float(h_sc_raw);
    const float inv = h_sc > 0.0f ? (1.0f / h_sc) : 0.0f;
    const uint q0 = uint(clamp(rint((w0 - h_min) * inv), 0.0f, 15.0f));
    const uint q1 = uint(clamp(rint((w1 - h_min) * inv), 0.0f, 15.0f));
    const uint p2 = q0 | (q1 << 4);
    const uint p4 = p2 | (simd_shuffle_down(p2, 1u) << 8);
    const uint p8 = p4 | (simd_shuffle_down(p4, 2u) << 16);
    if ((lane & 3u) == 0u) w_tmp[rr][lane >> 2] = p8;
    if (lane == 0u) sp_dst[rr] = half2(h_sc_raw, h_min_raw);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint hx = (lane & 8u) + ((lane & 1u) << 2);
    const uint hy = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
    const uint w_off = hx >> 3;
    const uint sub_w = (lane & 1u) << 2;
    Wp[(ulong(n_tile) * groups + g) * 32u + lane] = uint4(
        w_tmp[hy][sub_w + w_off],
        w_tmp[hy][sub_w + w_off + 2u],
        w_tmp[hy + 8u][sub_w + w_off],
        w_tmp[hy + 8u][sub_w + w_off + 2u]);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 mg_df_ks4_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline bfloat4 mg_dec_s8x4(uint word, float sc) {
  const char4 q = as_type<char4>(word);
  return bfloat4(float4(q) * sc);
}

template <typename R>
inline void mg_load_right(thread R& right, bfloat4 rw0a, bfloat4 rw0b, bfloat4 rw1a, bfloat4 rw1b) {
  right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
  right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
  right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
  right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
}

template <typename L>
inline void mg_load_left(
    thread L& left, device const bfloat* x0, device const bfloat* x1, uint k0, bool ok0, bool ok1) {
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0) : z4;
  const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0) : z4;
  const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0 + 16u) : z4;
  const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0 + 16u) : z4;
  left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
  left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
  left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
  left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
}

template <typename OutT, typename Acc, uint NSG>
inline void mg_store_q8_tile(
    threadgroup float (&part)[NSG][16][16], thread const Acc& acc, short base_e,
    device OutT* Y, constant DenseArgs& a, uint m0, uint n0, ushort sg, uint hx, uint hy, uint rr, uint cc) {
  if (m0 >= a.rows) return;
  const uint m_rem = min(16u, a.rows - m0);
  #pragma unroll
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc[base_e + e];
    part[sg][hy + 8u][hx + e] = acc[base_e + 4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = rr; r < m_rem; r += NSG * 2u) {
    float v = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];
    Y[ulong(m0 + r) * a.y_stride + n0 + cc] = OutT(v);
  }
}

template <typename Acc, uint NSG>
inline void mg_store_gu_tile(
    threadgroup float (&part_g)[NSG][16][16], threadgroup float (&part_u)[NSG][16][16],
    thread const Acc& acc_g, thread const Acc& acc_u, short base_e,
    device bfloat* ACT, constant DenseArgs& a, uint m0, uint n0, ushort sg, uint hx, uint hy, uint rr, uint cc) {
  if (m0 >= a.rows) return;
  const uint m_rem = min(16u, a.rows - m0);
  #pragma unroll
  for (short e = 0; e < 4; ++e) {
    part_g[sg][hy][hx + e] = acc_g[base_e + e];
    part_g[sg][hy + 8u][hx + e] = acc_g[base_e + 4 + e];
    part_u[sg][hy][hx + e] = acc_u[base_e + e];
    part_u[sg][hy + 8u][hx + e] = acc_u[base_e + 4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = rr; r < m_rem; r += NSG * 2u) {
    float sgv = 0.0f, suv = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NSG; ++s) {
      sgv += part_g[s][r][cc];
      suv += part_u[s][r][cc];
    }
    const float gv = float(bfloat(sgv));
    const float uv = float(bfloat(suv));
    ACT[ulong(m0 + r) * a.y_stride + n0 + cc] = bfloat(mg_silu(gv) * uv);
  }
}

// K-split=4/8 Metal 4 NAX BM=16*MB, BN=16, K=32 Q8_g64 GEMM (0-ULP SK=8 K-reduction; MB>=2 uses tA.slice<32,TM>).
template <typename OutT, uint NSG, uint MB = 1u>
static inline void mg_q8g64_nax_ks_impl(
    device const bfloat* X,
    device const uint4* Wp,
    device const half* Sp,
    device OutT* Y,
    constant DenseArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&part)[NSG][16][16]) {
  constexpr int TM = int(16u * MB);
  const uint n_tile = (MB >= 2u) ? tg.y : tg.x;
  const uint m_tile = (MB >= 2u) ? tg.x : tg.y;
  const uint n0 = n_tile * 16u;
  const uint m_base = m_tile * uint(TM);
  const uint groups = a.K >> 6;
  const uint g_per = groups / NSG;
  if (m_base >= a.rows || n0 >= a.N || g_per == 0u) return;
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  device const uint4* wp = Wp + (ulong(n_tile) * groups + g0) * 64u + uint(lane);
  device const half* sp = Sp + (ulong(n_tile) * groups + g0) * 16u;
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(TM, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(TM, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

  if constexpr (MB == 1u) {
    const uint m_rem = min(16u, a.rows - m_base);
    const uint r0 = m_base + hy, r1 = m_base + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    device const bfloat* x0 = X + ulong(ok0 ? r0 : m_base) * a.x_stride + hx;
    device const bfloat* x1 = X + ulong(ok1 ? r1 : m_base) * a.x_stride + hx;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    for (uint g = g0; g < g1; ++g) {
      const float sc0 = float(sp[hy]), sc1 = float(sp[hy + 8u]);
      sp += 16u;
      const uint kb = g << 6;
      #pragma unroll
      for (uint sub = 0u; sub < 2u; ++sub) {
        const uint k0 = kb + (sub << 5);
        const uint4 ws = *wp; wp += 32u;
        mg_load_left(left, x0, x1, k0, ok0, ok1);
        mg_load_right(right,
            mg_dec_s8x4(ws.x, sc0), mg_dec_s8x4(ws.y, sc0),
            mg_dec_s8x4(ws.z, sc1), mg_dec_s8x4(ws.w, sc1));
        if (g == g0 && sub == 0u) op0.run(left, right, acc);
        else op.run(left, right, acc);
      }
    }
    mg_store_q8_tile<OutT, decltype(acc), NSG>(part, acc, 0, Y, a, m_base, n0, sg, hx, hy, rr, cc);
  } else {
    const uint rows_rem = min(uint(TM), a.rows - m_base);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X + ulong(m_base) * a.x_stride),
        dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
    auto a0 = tA.slice<32, TM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(a0), metal::remove_addrspace_t<decltype(right)>, float>();
    for (uint g = g0; g < g1; ++g) {
      const float sc0 = float(sp[hy]), sc1 = float(sp[hy + 8u]);
      sp += 16u;
      const uint kb = g << 6;
      #pragma unroll
      for (uint sub = 0u; sub < 2u; ++sub) {
        const uint k0 = kb + (sub << 5);
        const uint4 ws = *wp; wp += 32u;
        mg_load_right(right,
            mg_dec_s8x4(ws.x, sc0), mg_dec_s8x4(ws.y, sc0),
            mg_dec_s8x4(ws.z, sc1), mg_dec_s8x4(ws.w, sc1));
        auto sa = tA.slice<32, TM>(int(k0), 0);
        if (g == g0 && sub == 0u) op0.run(sa, right, acc);
        else op.run(sa, right, acc);
      }
    }
    #pragma unroll
    for (uint b = 0u; b < MB; ++b) {
      if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      mg_store_q8_tile<OutT, decltype(acc), NSG>(part, acc, short(b * 8u), Y, a, m_base + b * 16u, n0, sg, hx, hy, rr, cc);
    }
  }
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q8g64_nax_ks4(
    device const bfloat* X [[buffer(0)]], device const uint4* Wp [[buffer(1)]],
    device const half* Sp [[buffer(2)]], device OutT* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4][16][16];
  mg_q8g64_nax_ks_impl<OutT, 4u, 1u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

template <typename OutT, uint MB = 1u>
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q8g64_nax_ks8(
    device const bfloat* X [[buffer(0)]], device const uint4* Wp [[buffer(1)]],
    device const half* Sp [[buffer(2)]], device OutT* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][16][16];
  mg_q8g64_nax_ks_impl<OutT, 8u, MB>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

template [[host_name("mg_q8g64_nax_ks4_bf16")]]    kernel void mg_q8g64_nax_ks4<bfloat>(device const bfloat*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks4_f32")]]     kernel void mg_q8g64_nax_ks4<float>(device const bfloat*, device const uint4*, device const half*, device float*,  constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_bf16")]]    kernel void mg_q8g64_nax_ks8<bfloat, 1u>(device const bfloat*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_f32")]]     kernel void mg_q8g64_nax_ks8<float,  1u>(device const bfloat*, device const uint4*, device const half*, device float*,  constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_m2_bf16")]] kernel void mg_q8g64_nax_ks8<bfloat, 2u>(device const bfloat*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_m2_f32")]]  kernel void mg_q8g64_nax_ks8<float,  2u>(device const bfloat*, device const uint4*, device const half*, device float*,  constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_m4_bf16")]] kernel void mg_q8g64_nax_ks8<bfloat, 4u>(device const bfloat*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_m4_f32")]]  kernel void mg_q8g64_nax_ks8<float,  4u>(device const bfloat*, device const uint4*, device const half*, device float*,  constant DenseArgs&, uint2, ushort, ushort);

// Fused K-split=8 Metal 4 NAX Q8_g64 Gate + Up + SwiGLU (BM=16*MB, BN=16, K=32; MB=2 uses direct tA.slice<32,32>).
template <uint MB = 1u>
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q8g64_nax_ks8_gu_swiglu_t(
    device const bfloat* X [[buffer(0)]],
    device const uint4* Wgp [[buffer(1)]],
    device const half* Sgp [[buffer(2)]],
    device const uint4* Wup [[buffer(3)]],
    device const half* Sup [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int TM = int(16u * MB);
  const uint n_tile = (MB >= 2u) ? tg.y : tg.x;
  const uint m_tile = (MB >= 2u) ? tg.x : tg.y;
  const uint n0 = n_tile * 16u;
  const uint m_base = m_tile * uint(TM);
  const uint groups = a.K >> 6;
  const uint g_per = groups >> 3;
  if (m_base >= a.rows || n0 >= a.N || g_per == 0u) return;
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  device const uint4* wgp = Wgp + (ulong(n_tile) * groups + g0) * 64u + uint(lane);
  device const half* sgp = Sgp + (ulong(n_tile) * groups + g0) * 16u;
  device const uint4* wup = Wup + (ulong(n_tile) * groups + g0) * 64u + uint(lane);
  device const half* sup = Sup + (ulong(n_tile) * groups + g0) * 16u;
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(TM, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(TM, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  threadgroup float part_g[8][16][16];
  threadgroup float part_u[8][16][16];

  if constexpr (MB == 1u) {
    const uint m_rem = min(16u, a.rows - m_base);
    const uint r0 = m_base + hy, r1 = m_base + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    device const bfloat* x0 = X + ulong(ok0 ? r0 : m_base) * a.x_stride + hx;
    device const bfloat* x1 = X + ulong(ok1 ? r1 : m_base) * a.x_stride + hx;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc_g = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    for (uint g = g0; g < g1; ++g) {
      const float scg0 = float(sgp[hy]), scg1 = float(sgp[hy + 8u]); sgp += 16u;
      const float scu0 = float(sup[hy]), scu1 = float(sup[hy + 8u]); sup += 16u;
      const uint kb = g << 6;
      #pragma unroll
      for (uint sub = 0u; sub < 2u; ++sub) {
        const uint k0 = kb + (sub << 5);
        const bool first = (g == g0 && sub == 0u);
        const uint4 wgs = *wgp; wgp += 32u;
        const uint4 wus = *wup; wup += 32u;
        mg_load_left(left, x0, x1, k0, ok0, ok1);
        mg_load_right(right, mg_dec_s8x4(wgs.x, scg0), mg_dec_s8x4(wgs.y, scg0), mg_dec_s8x4(wgs.z, scg1), mg_dec_s8x4(wgs.w, scg1));
        if (first) op0.run(left, right, acc_g); else op.run(left, right, acc_g);
        mg_load_right(right, mg_dec_s8x4(wus.x, scu0), mg_dec_s8x4(wus.y, scu0), mg_dec_s8x4(wus.z, scu1), mg_dec_s8x4(wus.w, scu1));
        if (first) op0.run(left, right, acc_u); else op.run(left, right, acc_u);
      }
    }
    mg_store_gu_tile<decltype(acc_g), 8u>(part_g, part_u, acc_g, acc_u, 0, ACT, a, m_base, n0, sg, hx, hy, rr, cc);
  } else {
    const uint rows_rem = min(uint(TM), a.rows - m_base);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X + ulong(m_base) * a.x_stride),
        dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
    auto a0 = tA.slice<32, TM>(0, 0);
    auto acc_g = op.template get_destination_cooperative_tensor<
        decltype(a0), metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<
        decltype(a0), metal::remove_addrspace_t<decltype(right)>, float>();
    for (uint g = g0; g < g1; ++g) {
      const float scg0 = float(sgp[hy]), scg1 = float(sgp[hy + 8u]); sgp += 16u;
      const float scu0 = float(sup[hy]), scu1 = float(sup[hy + 8u]); sup += 16u;
      const uint kb = g << 6;
      #pragma unroll
      for (uint sub = 0u; sub < 2u; ++sub) {
        const uint k0 = kb + (sub << 5);
        const bool first = (g == g0 && sub == 0u);
        const uint4 wgs = *wgp; wgp += 32u;
        const uint4 wus = *wup; wup += 32u;
        auto sa = tA.slice<32, TM>(int(k0), 0);
        mg_load_right(right, mg_dec_s8x4(wgs.x, scg0), mg_dec_s8x4(wgs.y, scg0), mg_dec_s8x4(wgs.z, scg1), mg_dec_s8x4(wgs.w, scg1));
        if (first) op0.run(sa, right, acc_g); else op.run(sa, right, acc_g);
        mg_load_right(right, mg_dec_s8x4(wus.x, scu0), mg_dec_s8x4(wus.y, scu0), mg_dec_s8x4(wus.z, scu1), mg_dec_s8x4(wus.w, scu1));
        if (first) op0.run(sa, right, acc_u); else op.run(sa, right, acc_u);
      }
    }
    #pragma unroll
    for (uint b = 0u; b < MB; ++b) {
      if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      mg_store_gu_tile<decltype(acc_g), 8u>(part_g, part_u, acc_g, acc_u, short(b * 8u), ACT, a, m_base + b * 16u, n0, sg, hx, hy, rr, cc);
    }
  }
}

template [[host_name("mg_q8g64_nax_ks8_gu_swiglu")]]    kernel void mg_q8g64_nax_ks8_gu_swiglu_t<1u>(device const bfloat*, device const uint4*, device const half*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_m2_gu_swiglu")]] kernel void mg_q8g64_nax_ks8_gu_swiglu_t<2u>(device const bfloat*, device const uint4*, device const half*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);

// K-split=8 Metal 4 NAX BM=16, BN=16, K=32 Q4_g64 LM Head (K % 512 == 0, N % 16 == 0, rows 1..16).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q4g64_nax_ks8_f32(
    device const bfloat* X [[buffer(0)]],
    device const uint4* Wp [[buffer(1)]],
    device const half2* Sp [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
  const uint groups = a.K >> 6;
  const uint g_per = groups >> 3;
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  const uint nib_shift = (hx & 4u) << 2;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const uint4* wp = Wp + (ulong(tg.x) * groups + g0) * 32u + uint(lane);
  device const half2* sp = Sp + (ulong(tg.x) * groups + g0) * 16u;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc   = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  auto dec4 = [&](uint word, float2 sm) -> bfloat4 {
    const uint p = word >> nib_shift;
    return bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sm.x + sm.y);
  };
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  const bool odd = (lane & 1u) != 0u;
  for (uint g = g0; g < g1; ++g) {
    const float2 sm0 = float2(sp[hy]), sm1 = float2(sp[hy + 8u]);
    sp += 16u;
    const uint4 w_my = *wp; wp += 32u;
    const uint kb = g << 6;
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint k0 = kb + (sub << 5);
      const uint4 ws = ((sub == 0u) == !odd) ? w_my : simd_shuffle_xor(w_my, 1u);
      const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0) : z4;
      const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0) : z4;
      const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0 + 16u) : z4;
      const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0 + 16u) : z4;
      left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
      left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
      left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
      left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
      const bfloat4 rw0a = dec4(ws.x, sm0), rw0b = dec4(ws.y, sm0);
      const bfloat4 rw1a = dec4(ws.z, sm1), rw1b = dec4(ws.w, sm1);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (g == g0 && sub == 0u) op0.run(left, right, acc);
      else op.run(left, right, acc);
    }
  }
  threadgroup float part[8][16][16];
  #pragma unroll
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc[e];
    part[sg][hy + 8u][hx + e] = acc[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  for (uint r = rr; r < m_rem; r += 16u) {
    float v = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) v += part[s][r][cc];
    Y[ulong(m0 + r) * a.y_stride + n0 + cc] = v;
  }
}

inline bfloat4 mg_dec_u4x4(uint word, uint nib_shift, float2 sm) {
  const uint nibs = word >> nib_shift;
  return bfloat4(float4(
      float(nibs & 15u), float((nibs >> 4) & 15u), float((nibs >> 8) & 15u), float((nibs >> 12) & 15u)) * sm.x + sm.y);
}

// Batched K-split=8 Metal 4 NAX BM=16*MB (MB=2,4), BN=16, K=32 Q4_g64 LM Head (0-ULP with mg_q4g64_nax_ks8_f32).
template <uint MB>
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q4g64_nax_ks8_batch_t(
    device const bfloat* X [[buffer(0)]],
    device const uint4* Wp [[buffer(1)]],
    device const half2* Sp [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int TM = int(16u * MB);
  const uint n_tile = tg.y, m_tile = tg.x;
  const uint n0 = n_tile * 16u, m_base = m_tile * uint(TM);
  const uint groups = a.K >> 6, g_per = groups >> 3;
  if (m_base >= a.rows || n0 >= a.N || g_per == 0u) return;
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  const uint nib_shift = (hx & 4u) << 2;
  device const uint4* wp = Wp + (ulong(n_tile) * groups + g0) * 32u + uint(lane);
  device const half2* sp = Sp + (ulong(n_tile) * groups + g0) * 16u;
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  const bool odd = (lane & 1u) != 0u;
  const uint rows_rem = min(uint(TM), a.rows - m_base);

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(TM, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(TM, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X + ulong(m_base) * a.x_stride),
      dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
  auto a0 = tA.slice<32, TM>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), metal::remove_addrspace_t<decltype(right)>, float>();

  for (uint g = g0; g < g1; ++g) {
    const float2 sm0 = float2(sp[hy]), sm1 = float2(sp[hy + 8u]);
    sp += 16u;
    const uint4 w_my = *wp; wp += 32u;
    const uint4 w_peer = simd_shuffle_xor(w_my, 1u);
    const uint kb = g << 6;
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint k0 = kb + (sub << 5);
      const uint4 ws = ((sub == 0u) == !odd) ? w_my : w_peer;
      mg_load_right(right,
          mg_dec_u4x4(ws.x, nib_shift, sm0), mg_dec_u4x4(ws.y, nib_shift, sm0),
          mg_dec_u4x4(ws.z, nib_shift, sm1), mg_dec_u4x4(ws.w, nib_shift, sm1));
      auto sa = tA.slice<32, TM>(int(k0), 0);
      if (g == g0 && sub == 0u) op0.run(sa, right, acc);
      else op.run(sa, right, acc);
    }
  }
  threadgroup float part[8][16][16];
  #pragma unroll
  for (uint b = 0u; b < MB; ++b) {
    if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    mg_store_q8_tile<float, decltype(acc), 8u>(part, acc, short(b * 8u), Y, a, m_base + b * 16u, n0, sg, hx, hy, rr, cc);
  }
}

template [[host_name("mg_q4g64_nax_ks8_m2_f32")]] kernel void mg_q4g64_nax_ks8_batch_t<2u>(device const bfloat*, device const uint4*, device const half2*, device float*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q4g64_nax_ks8_m4_f32")]] kernel void mg_q4g64_nax_ks8_batch_t<4u>(device const bfloat*, device const uint4*, device const half2*, device float*, constant DenseArgs&, uint2, ushort, ushort);
#endif
