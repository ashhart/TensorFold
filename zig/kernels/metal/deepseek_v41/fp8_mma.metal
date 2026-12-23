// DeepSeek V4.1 dense FP8 prompt rows: M5+ NAX BF16xBF16->FP32 matmul2d, with TF_SIMD_FRAGS exact fallback.
#include <metal_stdlib>
using namespace metal;

#if defined(TF_DSV41_NAX_QUALIFIED) && !defined(TF_SIMD_FRAGS) && __METAL_VERSION__ >= 400
#if __METAL_VERSION__ >= 410
#include <metal_packed_numeric>
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TF_DSV41_NAX 1
#else
#define TF_DSV41_NAX 0
#endif

#ifndef TF_CTL
#define TF_CTL 0
#endif

// Release blockGroups at hidden 5120: K x N, world 1.
#define TF_DSV41_WQ_A_K 5120
#define TF_DSV41_WQ_A_N 1280
#define TF_DSV41_WKV_K 5120
#define TF_DSV41_WKV_N 512
#define TF_DSV41_WQ_B_K 1280
#define TF_DSV41_WQ_B_N 32768
#define TF_DSV41_WO_A_K 4096
#define TF_DSV41_WO_A_N 1024
#define TF_DSV41_WO_B_K 8192
#define TF_DSV41_WO_B_N 5120
#define TF_DSV41_COMP_WKV_K 5120
#define TF_DSV41_COMP_WKV_N 512
#define TF_DSV41_COMP_WGATE_K 5120
#define TF_DSV41_COMP_WGATE_N 512
#define TF_DSV41_IX_WK_K 512
#define TF_DSV41_IX_WK_N 128
#define TF_DSV41_IX_WQ_B_K 1280
#define TF_DSV41_IX_WQ_B_N 4096
#define TF_DSV41_SHARED_W1_K 5120
#define TF_DSV41_SHARED_W1_N 2304
#define TF_DSV41_SHARED_W2_K 2304
#define TF_DSV41_SHARED_W2_N 5120
#define TF_DSV41_SHARED_W3_K 5120
#define TF_DSV41_SHARED_W3_N 2304
#define TF_DSV41_ENGRAM_WKV_K 6144
#define TF_DSV41_ENGRAM_WKV_N 25600

struct TfDsv41Fp8MmaArgs {
  uint K, N, R;
};

struct TfDsv41Fp8Mma128Args {
  uint K, N, R, x_stride, w_stride, s_stride, y_stride;
};

#ifndef TF_RS
#define TF_RS 4
#endif
#define TF_T (TF_RS * 32)

inline float tf_dsv41_mma_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float tf_dsv41_mma_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

// Two codes of a word (bytes b, b + 2) as a half2 holding value / 256, sign included.
inline half2 tf_dsv41_mma_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

#if TF_DSV41_NAX

// E4M3 (3 mantissa bits) x power-of-two UE8M0 fits bit-exactly in bfloat (7 mantissa bits, 8 exponent bits).
inline void tf_dsv41_nax_stage16(threadgroup bfloat* dst, uint4 w, uint scode) {
  const uint4 mag = w & 0x7F7F7F7Fu;
  if (scode > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_mma_e8m0(scode);
    for (uint j = 0; j < 4; ++j) {
      bfloat4 v;
      for (uint b = 0; b < 4; ++b) v[b] = bfloat(tf_dsv41_mma_e4m3((w[j] >> (8 * b)) & 0xFFu) * sc);
      *(threadgroup bfloat4*)(dst + 4 * j) = v;
    }
    return;
  }
  const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
    const half2 p = tf_dsv41_mma_h2(w[j]), q = tf_dsv41_mma_h2(w[j] >> 8);
    *(threadgroup bfloat4*)(dst + 4 * j) = bfloat4(float4(p.x, q.x, p.y, q.y) * x256);
  }
}

inline void tf_dsv41_nax_stage32_fast(threadgroup bfloat* dst, uint4 w0, uint4 w1, uint scode) {
#if __METAL_VERSION__ >= 410
  if (scode >= 10u && scode <= 246u) {
    const bfloat sc_bf = bfloat(as_type<float>(scode << 23u));
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
      packed_metal_fp8_e4m3<8> pk0, pk1;
      *(thread ulong*)&pk0 = ((const thread ulong*)&w0)[j];
      *(thread ulong*)&pk1 = ((const thread ulong*)&w1)[j];
      const vec<bfloat, 8> u0 = unpack<bfloat>(pk0);
      const vec<bfloat, 8> u1 = unpack<bfloat>(pk1);
      *(threadgroup bfloat4*)(dst + 8u * j) = bfloat4(u0[0], u0[1], u0[2], u0[3]) * sc_bf;
      *(threadgroup bfloat4*)(dst + 8u * j + 4u) = bfloat4(u0[4], u0[5], u0[6], u0[7]) * sc_bf;
      *(threadgroup bfloat4*)(dst + 16u + 8u * j) = bfloat4(u1[0], u1[1], u1[2], u1[3]) * sc_bf;
      *(threadgroup bfloat4*)(dst + 16u + 8u * j + 4u) = bfloat4(u1[4], u1[5], u1[6], u1[7]) * sc_bf;
    }
    return;
  }
#endif
  tf_dsv41_nax_stage16(dst, w0, scode);
  tf_dsv41_nax_stage16(dst + 16u, w1, scode);
}

inline void tf_dsv41_nax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 16; j += 4) *(threadgroup bfloat4*)(dst + j) = bfloat4(0);
}

// Group 8-row strips across N so active X strips and W tiles stay SLC-resident.
inline uint2 tf_dsv41_nax_swizzle(uint2 tg, uint2 grid) {
  const uint sw = (grid.x <= 96u) ? 16u : 8u;
  const uint id = tg.y * grid.x + tg.x;
  const uint band = id / (grid.x * sw);
  const uint rem = id % (grid.x * sw);
  const uint rows_in_band = min(sw, grid.y - band * sw);
  return uint2(rem / rows_in_band, band * sw + rem % rows_in_band);
}

// Stage 16 BF16 activations per thread into a 64x32 threadgroup block for partial row tiles or TF_CTL == 1.
inline void tf_dsv41_nax_stage_x(threadgroup bfloat* dst, const device ushort* X, uint r0, uint g, uint K, uint R,
                                 uint tid) {
  const uint xr = tid >> 1, xc = (tid & 1u) * 16u;
  threadgroup bfloat* out = dst + xr * 32u + xc;
  if (r0 + xr >= R) {
    tf_dsv41_nax_zero16(out);
    return;
  }
  const uint4 raw = *(const device uint4*)(X + ulong(r0 + xr) * K + g * 32u + xc);
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
    bfloat2 p = as_type<bfloat2>(raw[j]);
    if (TF_CTL == 1) {
      if (!isfinite(float(p.x))) p.x = bfloat(0.0f);
      if (!isfinite(float(p.y))) p.y = bfloat(0.0f);
    }
    *(threadgroup bfloat2*)(out + 2 * j) = p;
  }
  const uint4 raw2 = *(const device uint4*)(X + ulong(r0 + xr) * K + g * 32u + xc + 8u);
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
    bfloat2 p = as_type<bfloat2>(raw2[j]);
    if (TF_CTL == 1) {
      if (!isfinite(float(p.x))) p.x = bfloat(0.0f);
      if (!isfinite(float(p.y))) p.y = bfloat(0.0f);
    }
    *(threadgroup bfloat2*)(out + 8u + 2 * j) = p;
  }
}

// M5+ NAX 64x64x32 tile on 4 simdgroups (128 threads, 8192 B TG memory): 8-group blocked FP32 sums.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(TF_T)]] void tf_dsv41_fp8_mma(
    const device ushort* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]],
    constant TfDsv41Fp8MmaArgs& a [[buffer(4)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  (void)lane;
  (void)sg;
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  const uint2 tg = tf_dsv41_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K / 32u;
  const uint e0 = tid * 16u, wrow = e0 / 32u, wcol = e0 % 32u;
  const bool wlive = n0 + wrow < a.N;
  const device uchar* Wt = W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol;
  const device uchar* Sn = S + ulong(min(tg.x * 2u + (wrow >> 5), a.N / 32u - 1u)) * groups;
  constexpr auto d_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb0(wt[0], dextents<int32_t, 2>(32, 64));
  auto tot = op_mac.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  auto blk = op_mac.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] = 0.0f;

  if (r0 + 64u <= a.R && TF_CTL != 1) {
    uint4 wnx = wlive ? *(const device uint4*)(Wt) : uint4(0);
    uint snx = wlive ? Sn[0] : 127u;
    if (wlive) tf_dsv41_nax_stage16(wt[0] + e0, wnx, snx);
    else tf_dsv41_nax_zero16(wt[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(X + ulong(r0) * a.K),
                                                                  dextents<int32_t, 2>(int(a.K), 64));
    for (uint g = 0; g < groups; ++g) {
      const bool more = g + 1u < groups;
      if (more && wlive) {
        wnx = *(const device uint4*)(Wt + (g + 1u) * 32u);
        snx = Sn[g + 1u];
      }
      auto xg = xt.slice<32, 64>(int(g * 32u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb(wt[g & 1u], dextents<int32_t, 2>(32, 64));
      if (TF_CTL == 3) {
        op_mul.run(xg, tb, blk);
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += float(half(blk[i]));
      } else {
        if ((g & 7u) == 0u) op_mul.run(xg, tb, blk);
        else op_mac.run(xg, tb, blk);
        if (TF_CTL == 2 && g == 0u) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
        if ((g & 7u) == 7u || !more) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
      }
      if (more) {
        if (wlive) tf_dsv41_nax_stage16(wt[(g + 1u) & 1u] + e0, wnx, snx);
        else tf_dsv41_nax_zero16(wt[(g + 1u) & 1u] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    // Partial row tile or TF_CTL == 1: reuse wt[1] for staged X to stay at 8192 B TG memory with zero OOB reads.
    for (uint g = 0; g < groups; ++g) {
      if (wlive) tf_dsv41_nax_stage16(wt[0] + e0, *(const device uint4*)(Wt + g * 32u), Sn[g]);
      else tf_dsv41_nax_zero16(wt[0] + e0);
      tf_dsv41_nax_stage_x(wt[1], X, r0, g, a.K, a.R, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xs(wt[1], dextents<int32_t, 2>(32, 64));
      if (TF_CTL == 3) {
        op_mul.run(xs, tb0, blk);
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += float(half(blk[i]));
      } else {
        if ((g & 7u) == 0u) op_mul.run(xs, tb0, blk);
        else op_mac.run(xs, tb0, blk);
        if (TF_CTL == 2 && g == 0u) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
        if ((g & 7u) == 7u || g + 1u == groups) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
      }
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (r0 + 64u <= a.R && n0 + 64u <= a.N) {
    tensor<device T, dextents<int32_t, 2>, tensor_inline> yt(Y + ulong(r0) * a.N + n0,
                                                             dextents<int32_t, 2>(int(a.N), 64));
    if constexpr (is_same_v<T, float>) {
      tot.store(yt);
    } else {
      auto out_bf = op_mac.template get_destination_cooperative_tensor<
          tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
          metal::remove_addrspace_t<decltype(tb0)>, bfloat>();
      _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) out_bf[i] = bfloat(tot[i]);
      out_bf.store(yt);
    }
  } else {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.R && cc < a.N) Y[ulong(rr) * a.N + cc] = T(tot[i]);
    }
  }
  if (TF_CTL == 4 && tg_raw.x == 0u && tg_raw.y == 0u && tid == 0u) Y[ulong(a.R) * a.N] = T(1.0f);
}

#if TF_CTL == 0
// M5+ NAX 128x64x64 tile on 4 simdgroups (128T, 16 KiB TGSM, HW FP8 unpack, zero dynamic_extent, tg.z batch).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_mma_nax128(
    const device ushort* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]],
    constant TfDsv41Fp8Mma128Args& a [[buffer(4)]],
    uint3 tg_raw [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat wt[2][64 * 64];
  const uint2 tg = tf_dsv41_nax_swizzle(tg_raw.xy, grid.xy);
  const uint batch = tg_raw.z;
  const uint n0 = tg.x * 64u, r0 = tg.y * 128u;
  if (r0 >= a.R || n0 >= a.N) return;
  const uint nr = min(128u, a.R - r0);
  const uint rbase = (r0 + 128u <= a.R) ? r0 : (a.R - 128u);
  const uint roff = r0 - rbase;
  const uint groups = a.K / 32u, steps = a.K / 64u;

  const device ushort* Xg = X + ulong(batch) * a.x_stride;
  const device uchar* Wg = W + ulong(batch) * a.w_stride;
  const device uchar* Sg = S + ulong(batch) * a.s_stride;
  device T* Yg = Y + ulong(batch) * a.y_stride;

  const uint wrow = tid >> 1u;
  const uint wg = tid & 1u;
  const uint wcol = wg * 32u;
  const uint dst_off = wrow * 64u + wcol;
  const bool wlive = n0 + wrow < a.N;
  const device uchar* Wt = Wg + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol;
  const device uchar* Sn = Sg + ulong(min(tg.x * 2u + (wrow >> 5u), a.N / 32u - 1u)) * groups;

  if (wlive) {
    tf_dsv41_nax_stage32_fast(wt[0] + dst_off, *(const device uint4*)(Wt), *(const device uint4*)(Wt + 16u), Sn[wg]);
  } else {
    tf_dsv41_nax_zero16(wt[0] + dst_off);
    tf_dsv41_nax_zero16(wt[0] + dst_off + 16u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(Xg + ulong(rbase) * a.K),
                                                                dextents<int32_t, 2>(int(a.K), 128));
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tb0(wt[0], extents<int, 64, 64>{});
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tb1(wt[1], extents<int, 64, 64>{});
  auto tot = op_mac.template get_destination_cooperative_tensor<decltype(xt), decltype(tb0), float>();

  for (uint s = 0u; s < steps; s += 2u) {
    auto xg0 = xt.slice<64, 128>(int(s * 64u), 0);
    if (s == 0u) op_mul.run(xg0, tb0, tot);
    else op_mac.run(xg0, tb0, tot);
    if (s + 1u < steps) {
      if (wlive) {
        const device uchar* Wn1 = Wt + (s + 1u) * 64u;
        tf_dsv41_nax_stage32_fast(wt[1] + dst_off, *(const device uint4*)(Wn1), *(const device uint4*)(Wn1 + 16u), Sn[(s + 1u) * 2u + wg]);
      } else {
        tf_dsv41_nax_zero16(wt[1] + dst_off);
        tf_dsv41_nax_zero16(wt[1] + dst_off + 16u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto xg1 = xt.slice<64, 128>(int((s + 1u) * 64u), 0);
      op_mac.run(xg1, tb1, tot);
      if (s + 2u < steps) {
        if (wlive) {
          const device uchar* Wn2 = Wt + (s + 2u) * 64u;
          tf_dsv41_nax_stage32_fast(wt[0] + dst_off, *(const device uint4*)(Wn2), *(const device uint4*)(Wn2 + 16u), Sn[(s + 2u) * 2u + wg]);
        } else {
          tf_dsv41_nax_zero16(wt[0] + dst_off);
          tf_dsv41_nax_zero16(wt[0] + dst_off + 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (nr == 128u && roff == 0u && n0 + 64u <= a.N) {
    tensor<device T, dextents<int32_t, 2>, tensor_inline> yt(Yg + ulong(r0) * a.N + n0,
                                                             dextents<int32_t, 2>(int(a.N), 128));
    if constexpr (is_same_v<T, float>) {
      tot.store(yt);
    } else {
      auto out_bf = op_mac.template get_destination_cooperative_tensor<decltype(xt), decltype(tb0), bfloat>();
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) out_bf[i] = bfloat(tot[i]);
      out_bf.store(yt);
    }
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (!tot.is_valid_element(i)) continue;
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr >= roff && rr < roff + nr && cc < a.N) Yg[ulong(r0 + rr - roff) * a.N + cc] = T(tot[i]);
    }
  }
}

template [[host_name("tf_dsv41_fp8_mma_nax128_f32")]] [[kernel]] decltype(tf_dsv41_fp8_mma_nax128<float>) tf_dsv41_fp8_mma_nax128<float>;
template [[host_name("tf_dsv41_fp8_mma_nax128_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_mma_nax128<bfloat>) tf_dsv41_fp8_mma_nax128<bfloat>;
#endif

#else

#define TF_CPT (1024 / TF_T)
#define TF_LV 12
#define TF_LD 36
#define TF_BLK (2 * 32 * TF_LD)

// A bf16 already in a float's high half.
inline float tf_dsv41_mma_x(uint bits) {
  const float v = as_type<float>(bits);
  return (TF_CTL == 1 && !isfinite(v)) ? 0.0f : v;
}

// What a thread reads for two K groups before they are needed: weight codes, block scales, two X values a step.
struct TfDsv41MmaLoad {
  uint2 w[2];
  uint sc[2];
  uint x[2][4];
};

// The thread's fixed places: its weight codes (Wt), the column scales (Sn), its X row (Xt) and its staging slot.
struct TfDsv41MmaAt {
  const device uchar* Wt;
  const device uchar* Sn;
  const device ushort* Xt;
  bool live;
  uint groups, slot;
};

// Groups g0, g0 + 1 (those that exist): weight codes of the 32x32 blocks and the X row at k 8s + fn, 8s + fn + 1.
inline void tf_dsv41_mma_fetch(thread TfDsv41MmaLoad& l, thread const TfDsv41MmaAt& p, uint g0) {
  for (uint i = 0; i < 2; ++i) {
    const uint g = g0 + i;
    if (g >= p.groups) break;
#if TF_CPT == 8
    l.w[i] = *(const device uint2*)(p.Wt + g * 32);
#else
    l.w[i] = uint2(*(const device uint*)(p.Wt + g * 32), 0u);
#endif
    l.sc[i] = p.Sn[g];
    for (uint s = 0; s < 4; ++s) l.x[i][s] = p.live ? *(const device uint*)(p.Xt + g * 32 + 8 * s) : 0u;
  }
}

// One group's weight codes, decoded and scaled, into its block wt[column][k] at this thread's slot.
inline void tf_dsv41_mma_stage1(threadgroup float* blk, uint2 w, uint scode) {
  float v[8];
  const uint2 mag = w & 0x7F7F7F7Fu;
  if (scode > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_mma_e8m0(scode);
    for (uint b = 0; b < TF_CPT; ++b) v[b] = tf_dsv41_mma_e4m3(((b < 4 ? w.x : w.y) >> (8 * (b % 4))) & 0xFFu) * sc;
  } else {
    const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
    for (uint j = 0; j < TF_CPT / 4; ++j) {
      const uint word = j == 0 ? w.x : w.y;
      const half2 p = tf_dsv41_mma_h2(word), q = tf_dsv41_mma_h2(word >> 8);
      v[4 * j] = float(p.x) * x256;
      v[4 * j + 1] = float(q.x) * x256;
      v[4 * j + 2] = float(p.y) * x256;
      v[4 * j + 3] = float(q.y) * x256;
    }
  }
  threadgroup float4* dst = (threadgroup float4*)blk;
  for (uint i = 0; i < TF_CPT / 4; ++i) dst[i] = float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// One group root a cell: four 8-wide MMA steps in k order from zero, X rows (left) times the staged weights (right).
inline void tf_dsv41_mma_root(thread float4 (&cur)[2], const threadgroup float* wt, thread const uint (&x)[4]) {
  simdgroup_matrix<float, 8, 8> acc[4];
  for (uint j = 0; j < 4; ++j) acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint s = 0; s < 4; ++s) {
    simdgroup_matrix<float, 8, 8> xa;
    xa.thread_elements()[0] = tf_dsv41_mma_x(x[s] << 16);
    xa.thread_elements()[1] = tf_dsv41_mma_x(x[s] & 0xFFFF0000u);
    for (uint j = 0; j < 4; ++j) {
      simdgroup_matrix<float, 8, 8> wb;
      simdgroup_load(wb, wt + 8 * j * TF_LD + 8 * s, TF_LD, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[j], xa, wb, acc[j]);
    }
  }
  for (uint h = 0; h < 2; ++h) {
    const float4 v = float4(acc[2 * h].thread_elements()[0], acc[2 * h].thread_elements()[1],
                            acc[2 * h + 1].thread_elements()[0], acc[2 * h + 1].thread_elements()[1]);
    cur[h] = TF_CTL == 3 ? float4(half4(v)) : v;
  }
}

// Groups g0, g0 + 1 from buffer b & 1 into r0, r1, while the next two are read and then staged in the other buffer.
inline void tf_dsv41_mma_pair(thread float4 (&r0)[2], thread float4 (&r1)[2], thread const TfDsv41MmaLoad& ld,
                              thread TfDsv41MmaLoad& nx, threadgroup float (&wt)[2][TF_BLK],
                              thread const TfDsv41MmaAt& p, uint g0, uint b) {
  const bool more = g0 + 2 < p.groups;
  if (more) tf_dsv41_mma_fetch(nx, p, g0 + 2);
  tf_dsv41_mma_root(r0, wt[b & 1], ld.x[0]);
  if (g0 + 1 < p.groups) tf_dsv41_mma_root(r1, wt[b & 1] + 32 * TF_LD, ld.x[1]);
  if (more) {
    for (uint i = 0; i < 2; ++i)
      if (g0 + 2 + i < p.groups) tf_dsv41_mma_stage1(wt[(b + 1) & 1] + i * 32 * TF_LD + p.slot, nx.w[i], nx.sc[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pending left nodes of levels 0-2; higher levels sit in a separate indexed array, so these three stay in registers.
struct TfDsv41MmaTree {
  float4 s0[2], s1[2], s2[2];
};

// A level-2 node with index q (groups 4q to 4q + 3) joins the tree.
inline void tf_dsv41_mma_push2(thread TfDsv41MmaTree& t, thread float4 (&up)[TF_LV][2], thread float4 (&cur)[2],
                               uint q) {
  if (!(q & 1u)) {
    t.s2[0] = cur[0], t.s2[1] = cur[1];
    return;
  }
  cur[0] = t.s2[0] + cur[0], cur[1] = t.s2[1] + cur[1];
  uint lv = 3;
  for (; (q >> (lv - 2)) & 1u; ++lv) cur[0] = up[lv][0] + cur[0], cur[1] = up[lv][1] + cur[1];
  up[lv][0] = cur[0], up[lv][1] = cur[1];
}

inline float4 tf_dsv41_mma_at(thread const TfDsv41MmaTree& t, thread const float4 (&up)[TF_LV][2], uint lv, uint h) {
  return lv == 0 ? t.s0[h] : lv == 1 ? t.s1[h] : lv == 2 ? t.s2[h] : up[lv][h];
}

// The root once the real groups are in: the zero roots up to 2^levels add +0 wherever the full tree adds them.
inline float4 tf_dsv41_mma_close(thread const TfDsv41MmaTree& t, thread const float4 (&up)[TF_LV][2], uint groups,
                                 uint levels, uint h) {
  if (groups == (1u << levels)) return tf_dsv41_mma_at(t, up, levels, h);
  float4 z = float4(0.0f);
  bool open = false;
  for (uint lv = 0; lv < levels; ++lv) {
    if ((groups >> lv) & 1u) {
      z = tf_dsv41_mma_at(t, up, lv, h) + z;
      open = true;
    } else if (open) {
      z = z + float4(0.0f);
    }
  }
  return z;
}

// TF_RS simdgroups of 8 rows x 32 columns; two groups are read and staged while the previous two multiply.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(TF_T)]] void tf_dsv41_fp8_mma(
    const device ushort* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]],
    constant TfDsv41Fp8MmaArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float wt[2][TF_BLK];
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4);
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint n0 = tg.x * 32, r = (tg.y * TF_RS + sg) * 8 + fm;
  const uint groups = a.K / 32, e0 = tid * TF_CPT;
  uint levels = 0;
  while ((1u << levels) < groups) ++levels;
  const TfDsv41MmaAt p = {W + ulong(n0 + e0 / 32) * a.K + e0 % 32, S + ulong(tg.x) * groups,
                          X + ulong(min(r, a.R - 1)) * a.K + fn, r < a.R, groups, (e0 / 32) * TF_LD + e0 % 32};
  TfDsv41MmaLoad ld, nx;
  tf_dsv41_mma_fetch(ld, p, 0);
  for (uint i = 0; i < 2 && i < groups; ++i) tf_dsv41_mma_stage1(wt[0] + i * 32 * TF_LD + p.slot, ld.w[i], ld.sc[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  TfDsv41MmaTree t;
  float4 up[TF_LV][2];
  float4 chain[2] = {float4(0.0f), float4(0.0f)};
  for (uint g0 = 0, q = 0; g0 < groups; g0 += 4, ++q) {
    float4 cur[2];
    tf_dsv41_mma_pair(t.s0, cur, ld, nx, wt, p, g0, 2 * q);
    if (TF_CTL == 2) {
      chain[0] += t.s0[0], chain[1] += t.s0[1];
      if (g0 + 1 < groups) chain[0] += cur[0], chain[1] += cur[1];
    } else if (g0 + 1 < groups) {
      t.s1[0] = t.s0[0] + cur[0], t.s1[1] = t.s0[1] + cur[1];
    }
    if (g0 + 2 >= groups) break;
    tf_dsv41_mma_pair(t.s0, cur, nx, ld, wt, p, g0 + 2, 2 * q + 1);
    if (TF_CTL == 2) {
      chain[0] += t.s0[0], chain[1] += t.s0[1];
      if (g0 + 3 < groups) chain[0] += cur[0], chain[1] += cur[1];
    } else if (g0 + 3 < groups) {
      cur[0] = t.s0[0] + cur[0], cur[1] = t.s0[1] + cur[1];
      cur[0] = t.s1[0] + cur[0], cur[1] = t.s1[1] + cur[1];
      tf_dsv41_mma_push2(t, up, cur, q);
    }
  }
  float4 out[2];
  for (uint h = 0; h < 2; ++h) out[h] = TF_CTL == 2 ? chain[h] : tf_dsv41_mma_close(t, up, groups, levels, h);
  if (p.live)
    for (uint j = 0; j < 4; ++j)
      for (uint d = 0; d < 2; ++d) Y[ulong(r) * a.N + n0 + 8 * j + fn + d] = T(out[j / 2][(j % 2) * 2 + d]);
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && tid == 0) Y[ulong(a.R) * a.N] = T(1.0f);
}

#endif

template [[host_name("tf_dsv41_fp8_mma_f32")]] [[kernel]] decltype(tf_dsv41_fp8_mma<float>) tf_dsv41_fp8_mma<float>;
template [[host_name("tf_dsv41_fp8_mma_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_mma<bfloat>) tf_dsv41_fp8_mma<bfloat>;
