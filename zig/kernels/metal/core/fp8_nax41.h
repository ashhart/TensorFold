// Shared Metal 4.1 native half x metal_fp8_e4m3_format NAX helpers for lossless 128x128 block-FP8 GEMM.
#ifndef TF_CORE_FP8_NAX41_H
#define TF_CORE_FP8_NAX41_H

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410) && defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TF_HAS_FP8_NAX41 1

namespace tf_fp8nax41 {
using namespace metal;
using namespace mpp::tensor_ops;

// Exact IEEE/OCP E4M3FN -> float decode for cold FP32 fallback paths.
inline float decode_e4m3(uchar code) {
  const uint c = uint(code);
  const uint sign = (c & 0x80u) << 24u;
  const uint exp = (c >> 3u) & 0x0Fu;
  const uint mant = c & 0x07u;
  if (exp == 15u && mant == 7u) return as_type<float>(0x7FC00000u);
  if (exp == 0u) {
    if (mant == 0u) return as_type<float>(sign);
    const float mag = float(mant) * (1.0f / 512.0f);
    return as_type<float>(as_type<uint>(mag) | sign);
  }
  return as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

// Block scale reader supporting FP32 (0), BF16 (1), and FP16 (2).
inline float read_scale(const device uchar* s, uint scale_dtype, ulong idx) {
  if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];
  if (scale_dtype == 1u) return float(reinterpret_cast<const device bfloat*>(s)[idx]);
  return float(reinterpret_cast<const device half*>(s)[idx]);
}

// L2-friendly 2D grid swizzle for zero-TGSM Metal 4.1 FP8 NAX tiles.
inline uint2 swizzle_2d(uint2 tg, uint2 grid) {
  const uint sw = (grid.x <= 400u) ? 4u : 8u;
  const uint id = tg.y * grid.x + tg.x;
  const uint band = id / (grid.x * sw);
  const uint rem = id % (grid.x * sw);
  const uint rows_in_band = min(sw, grid.y - band * sw);
  return uint2(rem / rows_in_band, band * sw + rem % rows_in_band);
}

// Reject the native result if any input loses precision in half.
struct RangeState {
  uint inexact;
};

inline void init_range(thread RangeState& st) {
  st.inexact = 0u;
}

inline bool scale_ok(float sc) {
  return isfinite(sc) && fabs(sc) <= 64.0f;
}

inline bool range_ok(RangeState st) {
  return !simd_any(st.inexact != 0u);
}

// Loads four BF16 operands without accepting any lossy conversion.
template <typename LtT>
inline void put4(thread LtT& lt, ushort o, uint2 p, thread RangeState& st) {
  const ushort4 u = as_type<ushort4>(p);
  _Pragma("clang loop unroll(full)") for (ushort j = 0u; j < 4u; ++j) {
    const half h = half(float(as_type<bfloat>(u[j])));
    st.inexact |= uint(!tf_fp8_half_exact(u[j]) || as_type<uint>(float(h)) != (uint(u[j]) << 16u));
    lt[o + j] = h;
  }
}

template <typename LtT>
inline void zero4(thread LtT& lt, ushort o) {
  lt[o + 0u] = half(0.0h);
  lt[o + 1u] = half(0.0h);
  lt[o + 2u] = half(0.0h);
  lt[o + 3u] = half(0.0h);
}

// Loads a single 16-row x 64-K half slice into lt[off..off+31] from two row pointers (xr0, xr1).
template <typename LtT>
inline void load_lt_pair16(thread LtT& lt, ushort off, const device ushort* xr0, bool v0,
                           const device ushort* xr1, bool v1, uint ko, thread RangeState& st) {
  if (v0) {
    put4(lt, off + 0u, *(const device uint2*)(xr0 + ko), st);
    put4(lt, off + 8u, *(const device uint2*)(xr0 + ko + 16u), st);
    put4(lt, off + 16u, *(const device uint2*)(xr0 + ko + 32u), st);
    put4(lt, off + 24u, *(const device uint2*)(xr0 + ko + 48u), st);
  } else {
    zero4(lt, off + 0u);
    zero4(lt, off + 8u);
    zero4(lt, off + 16u);
    zero4(lt, off + 24u);
  }
  if (v1) {
    put4(lt, off + 4u, *(const device uint2*)(xr1 + ko), st);
    put4(lt, off + 12u, *(const device uint2*)(xr1 + ko + 16u), st);
    put4(lt, off + 20u, *(const device uint2*)(xr1 + ko + 32u), st);
    put4(lt, off + 28u, *(const device uint2*)(xr1 + ko + 48u), st);
  } else {
    zero4(lt, off + 4u);
    zero4(lt, off + 12u);
    zero4(lt, off + 20u);
    zero4(lt, off + 28u);
  }
}

// Loads contiguous X[r0..r0+nr][ko..ko+64) into cooperative half tensor lt for MT_DESC in {16, 32}.
template <int MT_DESC, typename LtT>
inline void load_lt_contig(thread LtT& lt, const device ushort* Xr, uint x_stride,
                           uint nr, uint m_l, uint k_q, uint ko, thread RangeState& st) {
  const bool v0 = (m_l < nr);
  const bool v1 = (m_l + 8u < nr);
  const device ushort* xr0 = v0 ? (Xr + ulong(m_l) * x_stride + k_q) : nullptr;
  const device ushort* xr1 = v1 ? (Xr + ulong(m_l + 8u) * x_stride + k_q) : nullptr;
  load_lt_pair16(lt, 0u, xr0, v0, xr1, v1, ko, st);
  if constexpr (MT_DESC == 32) {
    const bool v2 = (m_l + 16u < nr);
    const bool v3 = (m_l + 24u < nr);
    const device ushort* xr2 = v2 ? (Xr + ulong(m_l + 16u) * x_stride + k_q) : nullptr;
    const device ushort* xr3 = v3 ? (Xr + ulong(m_l + 24u) * x_stride + k_q) : nullptr;
    load_lt_pair16(lt, 32u, xr2, v2, xr3, v3, ko, st);
  }
}

// Checks finiteness across all cooperative accumulator lanes in the simdgroup.
template <typename TotT>
inline bool tot_all_finite(thread const TotT& tot) {
  uint bad = 0u;
  _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot.get_capacity(); ++i) {
    bad |= uint(!isfinite(tot[i]));
  }
  return !simd_any(bad != 0u);
}

// Scatters rows [rb..rb+bnr) of cooperative accumulator tot into row-major TGSM dst[bnr * NT].
template <uint NT, typename TotT>
inline void scatter_rows_to_tg(thread const TotT& tot, threadgroup float* dst, uint rb, uint bnr) {
  _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot.get_capacity(); ++i) {
    if (!tot.is_valid_element(i)) continue;
    auto idx = tot.get_multidimensional_index(i);
    const uint rr = uint(idx[1]), cc = uint(idx[0]);
    if (rr >= rb && rr < rb + bnr) dst[(rr - rb) * NT + cc] = tot[i];
  }
}

// Zero-TGSM, zero-barrier 1-SG 128x128 block-FP8 K-loop in ascending block order
template <int MT_DESC, int NT, typename TotT>
inline bool accum_block128_contig(
    const device ushort* Xr, uint x_stride, const device uchar* W, const device uchar* S,
    uint nr, uint n0, uint K, uint kb, uint scale_dtype, thread TotT& tot) {
  constexpr auto d_mul = matmul2d_descriptor(MT_DESC, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(MT_DESC, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroup> op_mul;
  matmul2d<d_mac, execution_simdgroup> op_mac;
  auto lt = op_mac.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
  using LtT = metal::remove_addrspace_t<decltype(lt)>;
  using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
  WtT wt((device uchar*)(W + ulong(n0) * K), dextents<int32_t, 2>(int(K), NT));
  auto part = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();

  _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  const uint k_q = uint(lt.get_multidimensional_index(ushort(0))[0]);
  const uint m_l = uint(lt.get_multidimensional_index(ushort(0))[1]);
  const ulong rb128 = ulong(n0 >> 7u);
  RangeState st;
  init_range(st);
  uint bad_scale = 0u;

  for (uint cb = 0u; cb < kb; ++cb) {
    const float sc = read_scale(S, scale_dtype, rb128 * kb + cb);
    bad_scale |= uint(!scale_ok(sc));
    const uint k0 = cb * 128u;
    load_lt_contig<MT_DESC>(lt, Xr, x_stride, nr, m_l, k_q, k0, st);
    auto ws0 = wt.template slice<64, NT>(int(k0), 0);
    op_mul.run(lt, ws0, part);
    load_lt_contig<MT_DESC>(lt, Xr, x_stride, nr, m_l, k_q, k0 + 64u, st);
    auto ws1 = wt.template slice<64, NT>(int(k0 + 64u), 0);
    op_mac.run(lt, ws1, part);
    _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot.get_capacity(); ++i) {
      tot[i] = fma(sc, part[i], tot[i]);
    }
  }
  return !simd_any(bad_scale != 0u) && range_ok(st) && tot_all_finite(tot);
}

// Zero-TGSM dual-N (MT_DESC x 64) 1-SG block-128 loop reusing register lt across two NT=32 weight tiles.
template <int MT_DESC, typename TotT>
inline bool accum_block128_contig_2n(
    const device ushort* Xr, uint x_stride, const device uchar* W, const device uchar* S,
    uint nr, uint n0, uint K, uint kb, uint scale_dtype, thread TotT& tot0, thread TotT& tot1) {
  constexpr auto d_mul = matmul2d_descriptor(MT_DESC, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(MT_DESC, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroup> op_mul;
  matmul2d<d_mac, execution_simdgroup> op_mac;
  auto lt = op_mac.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
  using LtT = metal::remove_addrspace_t<decltype(lt)>;
  using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
  WtT wt0((device uchar*)(W + ulong(n0) * K), dextents<int32_t, 2>(int(K), 32));
  WtT wt1((device uchar*)(W + ulong(n0 + 32u) * K), dextents<int32_t, 2>(int(K), 32));
  auto part0 = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
  auto part1 = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();

  _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot0.get_capacity(); ++i) {
    tot0[i] = 0.0f;
    tot1[i] = 0.0f;
  }
  const uint k_q = uint(lt.get_multidimensional_index(ushort(0))[0]);
  const uint m_l = uint(lt.get_multidimensional_index(ushort(0))[1]);
  const ulong rb128 = ulong(n0 >> 7u);
  RangeState st;
  init_range(st);
  uint bad_scale = 0u;

  for (uint cb = 0u; cb < kb; ++cb) {
    const float sc = read_scale(S, scale_dtype, rb128 * kb + cb);
    bad_scale |= uint(!scale_ok(sc));
    const uint k0 = cb * 128u;
    load_lt_contig<MT_DESC>(lt, Xr, x_stride, nr, m_l, k_q, k0, st);
    auto w0a = wt0.template slice<64, 32>(int(k0), 0);
    auto w1a = wt1.template slice<64, 32>(int(k0), 0);
    op_mul.run(lt, w0a, part0);
    op_mul.run(lt, w1a, part1);
    load_lt_contig<MT_DESC>(lt, Xr, x_stride, nr, m_l, k_q, k0 + 64u, st);
    auto w0b = wt0.template slice<64, 32>(int(k0 + 64u), 0);
    auto w1b = wt1.template slice<64, 32>(int(k0 + 64u), 0);
    op_mac.run(lt, w0b, part0);
    op_mac.run(lt, w1b, part1);
    _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot0.get_capacity(); ++i) {
      tot0[i] = fma(sc, part0[i], tot0[i]);
      tot1[i] = fma(sc, part1[i], tot1[i]);
    }
  }
  return !simd_any(bad_scale != 0u) && range_ok(st) && tot_all_finite(tot0) && tot_all_finite(tot1);
}

// Stores cooperative float accumulator tot[MT_DESC x NT] to device bfloat Yg[r0..r0+nr][n0..n0+NT].
template <int MT_DESC, int NT, typename TotT>
inline void store_coop_bf16(thread const TotT& tot, device bfloat* Yg, uint y_stride,
                            uint r0, uint nr, uint n0, uint N) {
  if (nr == uint(MT_DESC) && n0 + uint(NT) <= N) {
    constexpr auto d_mac = matmul2d_descriptor(MT_DESC, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto lt_t = op_mac.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt_t)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    auto ob = op_mac.template get_destination_cooperative_tensor<LtT, WtT, bfloat>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot.get_capacity(); ++i) ob[i] = bfloat(tot[i]);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> yt(
        Yg + ulong(r0) * y_stride + n0, dextents<int32_t, 2>(int(y_stride), MT_DESC));
    ob.store(yt);
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0u; i < tot.get_capacity(); ++i) {
      if (!tot.is_valid_element(i)) continue;
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < nr && cc < N) Yg[ulong(r0 + rr) * y_stride + cc] = bfloat(tot[i]);
    }
  }
}

// Cold exact FP32 fallback for a contiguous [nr x NT] tile (triggered on overflow, extreme scale, or tail N).
template <uint NT>
[[clang::noinline]]
inline void exact_tile_contig_bf16(const device ushort* Xr, uint x_stride, const device uchar* W,
                                   const device uchar* S, device bfloat* Yr, uint y_stride,
                                   uint nr, uint n0, uint N, uint K, uint kb,
                                   uint row_block, uint scale_dtype, uint lane) {
  if (lane >= NT || n0 + lane >= N) return;
  const uint col = n0 + lane;
  const device uchar* wr = W + ulong(col) * K;
  const ulong s_row = ulong(col / row_block) * kb;
  for (uint r = 0u; r < nr; ++r) {
    const device ushort* xr = Xr + ulong(r) * x_stride;
    float acc = 0.0f;
    for (uint cb = 0u; cb < kb; ++cb) {
      const float sc = read_scale(S, scale_dtype, s_row + cb);
      float ba = 0.0f;
      const uint k0 = cb * 128u;
      for (uint k = 0u; k < 128u; ++k) {
        ba = fma(float(as_type<bfloat>(xr[k0 + k])), decode_e4m3(wr[k0 + k]), ba);
      }
      acc = fma(sc, ba, acc);
    }
    Yr[ulong(r) * y_stride + col] = bfloat(acc);
  }
}

}  // namespace tf_fp8nax41
#endif
#endif
