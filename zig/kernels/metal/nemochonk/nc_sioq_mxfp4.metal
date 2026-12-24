// NemoChonk SiOQ v0.9.8 standalone OCP MXFP4 (E2M1 low-nibble-first + UE8M0 1x32) kernels.
#include "nc_common.h"
#include "experts_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

#ifndef HINT_UNROLL
#define HINT_UNROLL _Pragma("clang loop unroll(full)")
#endif

struct NcSioqMxfp4Args {
  uint M;
  uint N;
  uint K;
  uint x_stride; // in bfloat elements
  uint y_stride; // in float elements
  uint pad;
};

// Exact split-scale fma(p * 2^14 * 2^(e-127), 1, acc) for all finite UE8M0 codes e in [0..254].
inline float nc_sioq_mxfp4_e8m0_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) {
    return fma(p, as_type<float>((uint(e) + 14u) << 23), acc);
  }
  if (e == 255u) return NAN;
  const int d = int(e) - 127;
  const int d1 = d / 2;
  const float s1 = as_type<float>(uint(d1 + 127) << 23);
  const float s2 = as_type<float>(uint(d - d1 + 127) << 23);
  return fma((p * 16384.0f) * s1, s2, acc);
}

inline float nc_sioq_mxfp4_dot32_bf(device const uchar* wp16, device const bfloat* xp32) {
  const uint4 q = *reinterpret_cast<device const uint4*>(wp16);
  float g = 0.0f;
  HINT_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint4 xv = *reinterpret_cast<device const uint4*>(xp32 + j * 8u);
    g = nc_xp_fp4_dot8(q[j], nc_bf16x4(xv.xy), nc_bf16x4(xv.zw), g);
  }
  return g;
}

template <uint TM>
inline void nc_sioq_mxfp4_decode_impl(
    const device bfloat* x_bf16,
    const device uchar*  wp_row,
    const device uchar*  ws_row,
    device float*        out_C,
    uint K, uint n, uint x_stride, uint y_stride, uint lane) {
  const uint ng = K >> 5u;
  float acc[TM];
  HINT_UNROLL
  for (uint m = 0u; m < TM; ++m) acc[m] = 0.0f;

  for (uint g = lane; g < ng; g += 32u) {
    const uchar e = ws_row[g];
    const uint4 q = *reinterpret_cast<const device uint4*>(wp_row + size_t(g) * 16u);
    float4 wa[4], wb[4];
    HINT_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      nc_xp_fp4_unpack8(q[j], wa[j], wb[j]);
    }
    HINT_UNROLL
    for (uint m = 0u; m < TM; ++m) {
      const device bfloat* xp = x_bf16 + size_t(m) * x_stride + size_t(g) * 32u;
      float p = 0.0f;
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint4 xv = *reinterpret_cast<const device uint4*>(xp + j * 8u);
        p += dot(nc_bf16x4(xv.xy), wa[j]) + dot(nc_bf16x4(xv.zw), wb[j]);
      }
      acc[m] = nc_sioq_mxfp4_e8m0_fma(p, e, acc[m]);
    }
  }

  HINT_UNROLL
  for (uint m = 0u; m < TM; ++m) {
    const float sum = simd_sum(acc[m]);
    if (lane == 0u) out_C[size_t(m) * y_stride + n] = sum;
  }
}

// MXFP4 decode (M=1..8, 4 rows/TG, 1 row/SG); grid (ceil(N/4), 1, 1), TG (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_mxfp4_decode_f32(
    const device bfloat*     x_bf16 [[buffer(0)]],
    const device uchar*      codes  [[buffer(1)]],
    const device uchar*      scales [[buffer(2)]],
    device float*            out_C  [[buffer(3)]],
    constant NcSioqMxfp4Args& a     [[buffer(4)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u || (a.K & 31u) != 0u) return;
  const uint n = tgid.x * 4u + sg;
  if (n >= a.N) return;
  const device uchar* wp_row = codes + size_t(n) * (a.K >> 1u);
  const device uchar* ws_row = scales + size_t(n) * (a.K >> 5u);

  switch (a.M) {
    case 1u: nc_sioq_mxfp4_decode_impl<1u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    case 2u: nc_sioq_mxfp4_decode_impl<2u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    case 3u: nc_sioq_mxfp4_decode_impl<3u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    case 4u: nc_sioq_mxfp4_decode_impl<4u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    case 5u: nc_sioq_mxfp4_decode_impl<5u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    case 6u: nc_sioq_mxfp4_decode_impl<6u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    case 7u: nc_sioq_mxfp4_decode_impl<7u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
    default: nc_sioq_mxfp4_decode_impl<8u>(x_bf16, wp_row, ws_row, out_C, a.K, n, a.x_stride, a.y_stride, lane); break;
  }
}

// MXFP4 prefill Metal 3.2 SIMD (M>8, 4 rows-N/TG, 8-row M-tiles); grid (ceil(N/4), ceil(M/8)), TG (128).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_mxfp4_prefill_simd_f32(
    const device bfloat*      x_bf16 [[buffer(0)]],
    const device uchar*       codes  [[buffer(1)]],
    const device uchar*       scales [[buffer(2)]],
    device float*             out_C  [[buffer(3)]],
    constant NcSioqMxfp4Args& a      [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]) {
  if ((a.K & 31u) != 0u) return;
  const uint n = tgid.x * 4u + sg;
  const uint m0 = tgid.y * 8u;
  if (n >= a.N || m0 >= a.M) return;
  const uint live_m = metal::min(8u, a.M - m0);
  const uint ng = a.K >> 5u;
  const device uchar* wp_row = codes + size_t(n) * (a.K >> 1u);
  const device uchar* ws_row = scales + size_t(n) * ng;

  float acc[8];
  HINT_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

  for (uint g = lane; g < ng; g += 32u) {
    const uchar e = ws_row[g];
    const uint4 q = *reinterpret_cast<const device uint4*>(wp_row + size_t(g) * 16u);
    float4 wa[4], wb[4];
    HINT_UNROLL
    for (uint j = 0u; j < 4u; ++j) nc_xp_fp4_unpack8(q[j], wa[j], wb[j]);

    for (uint m = 0u; m < live_m; ++m) {
      const device bfloat* xp = x_bf16 + size_t(m0 + m) * a.x_stride + size_t(g) * 32u;
      float p = 0.0f;
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint4 xv = *reinterpret_cast<const device uint4*>(xp + j * 8u);
        p += dot(nc_bf16x4(xv.xy), wa[j]) + dot(nc_bf16x4(xv.zw), wb[j]);
      }
      acc[m] = nc_sioq_mxfp4_e8m0_fma(p, e, acc[m]);
    }
  }

  for (uint m = 0u; m < live_m; ++m) {
    const float sum = simd_sum(acc[m]);
    if (lane == 0u) out_C[size_t(m0 + m) * a.y_stride + n] = sum;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// MXFP4 prefill Metal 4.1 NAX (64x64 tile); grid (ceil(N/64), ceil(M/64)), TG (128).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_mxfp4_prefill_nax_f32(
    const device bfloat*      x_bf16 [[buffer(0)]],
    const device uchar*       codes  [[buffer(1)]],
    const device uchar*       scales [[buffer(2)]],
    device float*             out_C  [[buffer(3)]],
    constant NcSioqMxfp4Args& a      [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N || (a.K & 63u) != 0u) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint ng = a.K >> 5u;
  const uint rowb = a.K >> 1u;

  threadgroup bfloat sm_x[64 * 64];
  threadgroup bfloat sm_w[64 * 64];

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tx(sm_x, extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw(sm_w, extents<int32_t, 64, 64>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  HINT_UNROLL
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // 128 threads cooperatively fill 64x64 sm_w (128 32-element MXFP4 groups => 1 group/thread!)
  const uint rw = tid >> 1u;       // 0..63
  const uint g_half = tid & 1u;    // 0 or 1 (32 elems each)
  const bool live_w = (rw < live_cols);
  const device uchar* wp_row = codes + size_t(col0 + (live_w ? rw : 0u)) * rowb;
  const device uchar* ws_row = scales + size_t(col0 + (live_w ? rw : 0u)) * ng;

  // 128 threads cooperatively fill 64x64 sm_x (512 uint4 loads = 4 uint4/thread)
  const uint xr = tid >> 1u;       // 0..63
  const uint xh = (tid & 1u) * 32u;

  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    if (xr < live_rows) {
      const device uint4* sx = reinterpret_cast<const device uint4*>(x_bf16 + size_t(row0 + xr) * a.x_stride + k0 + xh);
      threadgroup uint4*  dx = reinterpret_cast<threadgroup uint4*>(sm_x + xr * 64u + xh);
      dx[0] = sx[0]; dx[1] = sx[1]; dx[2] = sx[2]; dx[3] = sx[3];
    } else {
      threadgroup uint4* dx = reinterpret_cast<threadgroup uint4*>(sm_x + xr * 64u + xh);
      dx[0] = uint4(0u); dx[1] = uint4(0u); dx[2] = uint4(0u); dx[3] = uint4(0u);
    }

    if (live_w) {
      const uint g = (k0 >> 5u) + g_half;
      const uint4 q = *reinterpret_cast<const device uint4*>(wp_row + size_t(g) * 16u);
      nc_xp_fp4_dequant32_bf_fast(q, ws_row[g], sm_w + rw * 64u + g_half * 32u);
    } else {
      threadgroup uint4* dw = reinterpret_cast<threadgroup uint4*>(sm_w + rw * 64u + g_half * 32u);
      dw[0] = uint4(0u); dw[1] = uint4(0u); dw[2] = uint4(0u); dw[3] = uint4(0u);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a0, b0, tot);
    if (k0 + 64u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      const uint cc = uint(idx[0]);
      const uint rr = uint(idx[1]);
      if (rr < live_rows && cc < live_cols) {
        out_C[size_t(row0 + rr) * a.y_stride + (col0 + cc)] = tot[i];
      }
    }
  }
}
#endif // __METAL_VERSION__ >= 400
