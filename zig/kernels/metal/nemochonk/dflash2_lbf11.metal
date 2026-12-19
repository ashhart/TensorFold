// NemoChonk DFlash2 LBF11 Warp-Specialized Metal 4 NAX GEMM (8KB TN=8 & 16KB TN=16 ping-pong, 0-ULP exact).
#include "lbf11_common.h"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct Df2SkArgs {
  uint K, N, rows, x_stride, y_stride, k_splits, e_base, base_pair;
  uint x_rows, row_off, row_esc_stride, _pad;
};

// Precompute per-(row, wave) starting escape offsets once at drafter load for split-K LBF11 NAX.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_df2_lbf11_wave_esc(
    device const uchar* data [[buffer(0)]],
    device const uint* row_esc [[buffer(1)]],
    device uint* wave_esc [[buffer(2)]],
    constant Df2SkArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint n_waves = ((a.K >> 3) + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  uint cur = row_esc[ulong(n) * a.row_esc_stride];
  for (uint wv = 0u; wv < n_waves; ++wv) {
    if (lane == 0u) wave_esc[ulong(n) * n_waves + wv] = cur;
    device const uchar* wp = dp + ulong(wv) * LBF11_WAVE_BYTES;
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane])
                      | (uint(wp[320u + lane]) << 16);
    const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
    cur += simd_sum(popcount(m7));
  }
}

// Vectorized float4 split-K reduction: sum [k_splits, rows, N] FP32 -> [rows, y_stride] BF16.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_df2_sk_reduce(
    device const float* part [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant Df2SkArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint n = gid.x << 2, r = gid.y;
  if (n >= a.N || r >= a.rows) return;
  const ulong st = ulong(a.rows) * a.N;
  const ulong off = ulong(r) * a.N + n;
  float4 s = float4(0.0f);
  for (uint ks = 0u; ks < a.k_splits; ++ks) {
    s += *reinterpret_cast<device const float4*>(part + ulong(ks) * st + off);
  }
  *reinterpret_cast<device bfloat4*>(Y + ulong(r) * a.y_stride + n) = bfloat4(s);
}

inline uint4 nc_lbf11_unpack8_ctz(
    uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur, uint base_pair) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint my_esc = popcount(m7);
  const uint pfx = simd_prefix_exclusive_sum(my_esc);
  uint le = esc_cur + pfx;
  esc_cur += simd_broadcast(pfx + my_esc, 31u);
  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) <<  8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >>11) + ((bits24 & 0xE00000u) <<  2);
  uint b[4] = {
    ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01,
    (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23,
    ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45,
    (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67,
  };
  uint m = m7;
  while (m != 0u) {
    const uint bit = ctz(m);
    m &= m - 1u;
    const uint idx = (bit * 11u) >> 5;
    const uint sh = ((idx & 1u) != 0u) ? 23u : 7u;
    b[idx >> 1] = (b[idx >> 1] & ~(0xFFu << sh)) | (uint(esc[le++]) << sh);
  }
  return uint4(b[0], b[1], b[2], b[3]);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Warp-Specialized Ping-Pong LBF11 NAX: PROD_SG unpack wave wv+1 into sm_w[cur^1] while 1 SG runs 16xTNx256 MMA.
template <uint TN, uint PROD_SG, bool USE_XP, bool SPLITK>
[[kernel, max_total_threads_per_threadgroup((PROD_SG + 1u) * 32u)]] void nc_df2_wsc1_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint* esc_tbl [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    device float* part [[buffer(5)]],
    constant Df2SkArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat sm_w[2][TN * 256u];

  const uint n0 = tg.x * TN;
  if (n0 >= a.N) return;
  const uint cr = min(TN, a.N - n0);
  const uint ks = SPLITK ? tg.z : 0u;
  const uint n_waves = ((a.K >> 3) + 31u) >> 5;
  const uint w_per = SPLITK ? ((n_waves + a.k_splits - 1u) / a.k_splits) : n_waves;
  const uint w0 = ks * w_per, w1 = min(n_waves, w0 + w_per);
  if (w0 >= w1) return;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;

  if (sg < PROD_SG) {
    constexpr uint PASSES = TN / PROD_SG;
    uint esc_cur[PASSES];
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < PASSES; ++p) {
      const uint ng = n0 + p * PROD_SG + sg;
      esc_cur[p] = (ng < a.N)
          ? (SPLITK ? esc_tbl[ulong(ng) * n_waves + w0] : esc_tbl[ulong(ng) * a.row_esc_stride]) : 0u;
    }
    auto load_wave = [&](uint wv, uint buf) {
      #pragma clang loop unroll(full)
      for (uint p = 0u; p < PASSES; ++p) {
        const uint rloc = p * PROD_SG + sg, ng = n0 + rloc;
        if (ng < a.N) {
          device const uchar* wp = data + ulong(ng) * row_stride + ulong(wv) * LBF11_WAVE_BYTES;
          const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
          const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane])
                            | (uint(wp[320u + lane]) << 16);
          *reinterpret_cast<threadgroup uint4*>(sm_w[buf] + rloc * 256u + (lane << 3)) =
              nc_lbf11_unpack8_ctz(sm2, bits24, esc, esc_cur[p], a.base_pair);
        }
      }
    };
    load_wave(w0, 0u);
    uint cur = 0u;
    for (uint wv = w0; wv < w1; ++wv) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (wv + 1u < w1) load_wave(wv + 1u, cur ^ 1u);
      cur ^= 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    constexpr auto desc = matmul2d_descriptor(
        16, int(TN), 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup bfloat, extents<int32_t, 256, int(TN)>, tensor_inline> tw0(
        sm_w[0], extents<int32_t, 256, int(TN)>());
    tensor<threadgroup bfloat, extents<int32_t, 256, int(TN)>, tensor_inline> tw1(
        sm_w[1], extents<int32_t, 256, int(TN)>());

    if constexpr (USE_XP) {
      tensor<device bfloat, extents<int32_t, 256, 16>, tensor_inline> tx0(
          const_cast<device bfloat*>(X), extents<int32_t, 256, 16>());
      auto tot = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(tx0)>, metal::remove_addrspace_t<decltype(tw0)>, float>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
      uint cur = 0u;
      for (uint wv = w0; wv < w1; ++wv) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device bfloat, extents<int32_t, 256, 16>, tensor_inline> txw(
            const_cast<device bfloat*>(X + ulong(wv) * 4096ul), extents<int32_t, 256, 16>());
        if (cur == 0u) op.run(txw, tw0, tot); else op.run(txw, tw1, tot);
        cur ^= 1u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
          auto idx = tot.get_multidimensional_index(i);
          const uint r = uint(idx[1]), col = uint(idx[0]);
          if (r < a.rows && col < cr) {
            if constexpr (SPLITK) part[(ulong(ks) * a.rows + r) * a.N + n0 + col] = tot[i];
            else Y[ulong(r) * a.y_stride + n0 + col] = bfloat(tot[i]);
          }
        }
      }
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
          const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.x_stride), int(a.rows)));
      auto a0 = tx.slice(0, 0);
      auto tot = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(tw0)>, float>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
      uint cur = 0u;
      for (uint wv = w0; wv < w1; ++wv) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak = tx.slice(int(wv * 256u), 0);
        if (cur == 0u) op.run(ak, tw0, tot); else op.run(ak, tw1, tot);
        cur ^= 1u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
          auto idx = tot.get_multidimensional_index(i);
          const uint r = uint(idx[1]), col = uint(idx[0]);
          if (r < a.rows && col < cr) {
            if constexpr (SPLITK) part[(ulong(ks) * a.rows + r) * a.N + n0 + col] = tot[i];
            else Y[ulong(r) * a.y_stride + n0 + col] = bfloat(tot[i]);
          }
        }
      }
    }
  }
}

// Non-WS 8KB 4-SG kernel for short K-splits (convp k=6, o_proj k=4) and 16K head where zero prologue bubble wins.
template <bool USE_XP, bool SPLITK>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_df2_wvnax16_4sg_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint* esc_tbl [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    device float* part [[buffer(5)]],
    constant Df2SkArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat sm_w[16u * 256u];
  const uint n0 = tg.x * 16u;
  if (n0 >= a.N) return;
  const uint cr = min(16u, a.N - n0);
  const uint ks = SPLITK ? tg.z : 0u;
  const uint n_waves = ((a.K >> 3) + 31u) >> 5;
  const uint w_per = SPLITK ? ((n_waves + a.k_splits - 1u) / a.k_splits) : n_waves;
  const uint w0 = ks * w_per, w1 = min(n_waves, w0 + w_per);
  if (w0 >= w1) return;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  uint esc_cur[4];
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < 4u; ++p) {
    const uint ng = n0 + p * 4u + sg;
    esc_cur[p] = (ng < a.N)
        ? (SPLITK ? esc_tbl[ulong(ng) * n_waves + w0] : esc_tbl[ulong(ng) * a.row_esc_stride]) : 0u;
  }
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline> tw(sm_w, extents<int32_t, 256, 16>());
  if constexpr (USE_XP) {
    tensor<device bfloat, extents<int32_t, 256, 16>, tensor_inline> tx0(
        const_cast<device bfloat*>(X), extents<int32_t, 256, 16>());
    auto tot = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(tx0)>, metal::remove_addrspace_t<decltype(tw)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
    for (uint wv = w0; wv < w1; ++wv) {
      if (wv > w0) threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint p = 0u; p < 4u; ++p) {
        const uint rloc = p * 4u + sg, ng = n0 + rloc;
        if (ng < a.N) {
          device const uchar* wp = data + ulong(ng) * row_stride + ulong(wv) * LBF11_WAVE_BYTES;
          const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
          const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane])
                            | (uint(wp[320u + lane]) << 16);
          *reinterpret_cast<threadgroup uint4*>(sm_w + rloc * 256u + (lane << 3)) =
              nc_lbf11_unpack8_ctz(sm2, bits24, esc, esc_cur[p], a.base_pair);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tensor<device bfloat, extents<int32_t, 256, 16>, tensor_inline> txw(
          const_cast<device bfloat*>(X + ulong(wv) * 4096ul), extents<int32_t, 256, 16>());
      op.run(txw, tw, tot);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), col = uint(idx[0]);
        if (r < a.rows && col < cr) {
          if constexpr (SPLITK) part[(ulong(ks) * a.rows + r) * a.N + n0 + col] = tot[i];
          else Y[ulong(r) * a.y_stride + n0 + col] = bfloat(tot[i]);
        }
      }
    }
  } else {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.x_stride), int(a.rows)));
    auto a0 = tx.slice(0, 0);
    auto tot = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(tw)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
    for (uint wv = w0; wv < w1; ++wv) {
      if (wv > w0) threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint p = 0u; p < 4u; ++p) {
        const uint rloc = p * 4u + sg, ng = n0 + rloc;
        if (ng < a.N) {
          device const uchar* wp = data + ulong(ng) * row_stride + ulong(wv) * LBF11_WAVE_BYTES;
          const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
          const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane])
                            | (uint(wp[320u + lane]) << 16);
          *reinterpret_cast<threadgroup uint4*>(sm_w + rloc * 256u + (lane << 3)) =
              nc_lbf11_unpack8_ctz(sm2, bits24, esc, esc_cur[p], a.base_pair);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto ak = tx.slice(int(wv * 256u), 0);
      op.run(ak, tw, tot);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), col = uint(idx[0]);
        if (r < a.rows && col < cr) {
          if constexpr (SPLITK) part[(ulong(ks) * a.rows + r) * a.N + n0 + col] = tot[i];
          else Y[ulong(r) * a.y_stride + n0 + col] = bfloat(tot[i]);
        }
      }
    }
  }
}

template [[host_name("nc_df2_ws16_p4_c1_rm")]]     kernel void nc_df2_wsc1_impl<16u, 4u, false, false>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*, device float*, constant Df2SkArgs&, uint3, uint, uint);
template [[host_name("nc_df2_ws16_p4_c1_xp")]]     kernel void nc_df2_wsc1_impl<16u, 4u, true,  false>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*, device float*, constant Df2SkArgs&, uint3, uint, uint);
template [[host_name("nc_df2_ws16_p4_c1_xp_sk")]]  kernel void nc_df2_wsc1_impl<16u, 4u, true,  true>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*, device float*, constant Df2SkArgs&, uint3, uint, uint);
template [[host_name("nc_df2_ws8_p2_c1_rm")]]      kernel void nc_df2_wsc1_impl<8u,  2u, false, false>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*, device float*, constant Df2SkArgs&, uint3, uint, uint);
template [[host_name("nc_df2_wvnax16_4sg_rm")]]    kernel void nc_df2_wvnax16_4sg_impl<false, false>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*, device float*, constant Df2SkArgs&, uint3, uint, uint);
template [[host_name("nc_df2_wvnax16_4sg_xp_sk")]] kernel void nc_df2_wvnax16_4sg_impl<true,  true>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device bfloat*, device float*, constant Df2SkArgs&, uint3, uint, uint);
#endif
