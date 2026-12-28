// FITQ 2.0 prefill (M4 INT8 MPP 64x128/64x64 & M3.2 simdgroup); assemble after fitq2_decode.h.
#ifndef TF_FITQ2_PREFILL_METAL
#define TF_FITQ2_PREFILL_METAL
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct TfFitq2QuantArgs { uint rows, k, has_sign_in, do_fwht; };
struct TfFitq2DecodeArgs { uint n_tiles, k_tiles, n_panel0, n_panels; };
struct TfFitq2PrefillArgs { uint m, n, k, out_f32, n_panel0, code; };

inline void tf_fq2_q_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}

inline ushort tf_fq2_to_bf16(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline void tf_fq2_p_store_y(device uchar* y, ulong at, float val, uint out_f32) {
  if (out_f32 != 0u) reinterpret_cast<device float*>(y)[at] = val;
  else reinterpret_cast<device ushort*>(y)[at] = tf_fq2_to_bf16(val);
}

inline void tf_fq2_load_rot_blk(const device float* x, const device uint* sign_in,
                                uint row, uint k, uint kb, uint has_sign_in, uint do_fwht,
                                uint lane, thread float (&v)[4]) {
  const uint base = kb << 7u;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = x[ulong(row) * k + c];
    if (has_sign_in != 0u && ((tf_fq2_rd_u32(sign_in, c >> 5u) >> (c & 31u)) & 1u) != 0u) val = -val;
    v[q] = val;
  }
  if (do_fwht != 0u) {
    tf_fq2_q_fwht128(v, lane);
    const float inv_sqrt128 = 0.08838834764831845f;
    for (uint q = 0u; q < 4u; ++q) v[q] *= inv_sqrt128;
  }
}

// Block-128 dynamic A8 quantizer: 1 SG per (row, 128-block). Optional sign_in + FWHT128.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_quant_a8(const device float* x [[buffer(0)]], const device uint* sign_in [[buffer(1)]],
                       device int8_t* a8 [[buffer(2)]], device float* a_scale [[buffer(3)]],
                       device int* a_sum [[buffer(4)]], constant TfFitq2QuantArgs& a [[buffer(5)]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, row = tg.y, k_blocks = a.k >> 7u;
  if (kb >= k_blocks || row >= a.rows) return;
  float v[4];
  tf_fq2_load_rot_blk(x, sign_in, row, a.k, kb, a.has_sign_in, a.do_fwht, lane, v);
  const float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
  const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int lsum = 0;
  const uint base = kb << 7u;
  for (uint q = 0u; q < 4u; ++q) {
    const int qi = clamp(int(round(v[q] * inv)), -127, 127);
    lsum += qi;
    a8[ulong(row) * a.k + base + lane + 32u * q] = int8_t(qi);
  }
  const int bsum = simd_sum(lsum);
  if (lane == 0u) {
    const ulong si = ulong(row) * k_blocks + kb;
    a_scale[si] = scale;
    a_sum[si] = bsum;
  }
}

// Per-row dynamic A8 quantizer: 1 TG (4 SGs = 128 threads) per row. Optional sign_in + FWHT128.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_quant_a8_row(const device float* x [[buffer(0)]], const device uint* sign_in [[buffer(1)]],
                           device int8_t* a8 [[buffer(2)]], device float* a_scale [[buffer(3)]],
                           device int* a_sum [[buffer(4)]], constant TfFitq2QuantArgs& a [[buffer(5)]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) {
  const uint row = tg, k_blocks = a.k >> 7u;
  if (row >= a.rows) return;
  threadgroup float tg_max[4];
  threadgroup int tg_sum[4];
  float lmax = 0.0f;
  for (uint kb = sg; kb < k_blocks; kb += 4u) {
    float v[4];
    tf_fq2_load_rot_blk(x, sign_in, row, a.k, kb, a.has_sign_in, a.do_fwht, lane, v);
    lmax = max(lmax, max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
  }
  lmax = simd_max(lmax);
  if (lane == 0u) tg_max[sg] = lmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
  const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int lsum = 0;
  for (uint kb = sg; kb < k_blocks; kb += 4u) {
    float v[4];
    tf_fq2_load_rot_blk(x, sign_in, row, a.k, kb, a.has_sign_in, a.do_fwht, lane, v);
    const uint base = kb << 7u;
    for (uint q = 0u; q < 4u; ++q) {
      const int qi = clamp(int(round(v[q] * inv)), -127, 127);
      lsum += qi;
      a8[ulong(row) * a.k + base + lane + 32u * q] = int8_t(qi);
    }
  }
  lsum = simd_sum(lsum);
  if (lane == 0u) tg_sum[sg] = lsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    a_scale[row] = scale;
    a_sum[row] = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
  }
}

inline void tf_fq2_zero_tile_i8(device int8_t* dst, uint lane, uint ld) {
  for (uint i = lane; i < 64u; i += 32u)
    tf_fq2_wr_u32(reinterpret_cast<device uchar*>(dst + (i >> 2u) * ld + ((i & 3u) << 2u)), 0u);
}

// Pass-1 unpack (L2-chunked [n_panel0, n_panel0+n_panels) or full): -> W8[lp, kb, 128, 128] int8_t.
template <uint CODE>
inline void tf_fq2_decode_w8_panel_impl(const device uint* W, device int8_t* W8,
                                        constant TfFitq2DecodeArgs& a, uint sg, uint lane, uint2 tg) {
  using M = TfFitq2Meta<CODE>;
  const uint nt_local = tg.x * 4u + sg;
  if (nt_local >= a.n_panels * 8u || tg.y >= a.k_tiles) return;
  const uint nt = a.n_panel0 * 8u + nt_local, tk = tg.y;
  const uint lp = nt_local >> 3u, sub_n = nt_local & 7u, kb = tk >> 3u, sub_k = tk & 7u;
  device int8_t* dst = W8 + (ulong(lp) * (a.k_tiles >> 3u) + kb) * 16384u + sub_n * 2048u + sub_k * 16u;
  if (nt >= a.n_tiles) { tf_fq2_zero_tile_i8(dst, lane, 128u); return; }
  tf_fq2_unpack_tile_i8_dev<CODE>(W + (ulong(tk) * a.n_tiles + nt) * M::W, lane, dst, 128u);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_decode_w8_panel_gen(const device uint* W [[buffer(0)]], device int8_t* W8 [[buffer(1)]],
                                  constant TfFitq2DecodeArgs& a [[buffer(2)]],
                                  constant uint& code [[buffer(3)]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  if (code >= 15u) return;
  const uint nt_local = tg.x * 4u + sg;
  if (nt_local >= a.n_panels * 8u || tg.y >= a.k_tiles) return;
  const uint nt = a.n_panel0 * 8u + nt_local, tk = tg.y;
  const uint lp = nt_local >> 3u, sub_n = nt_local & 7u, kb = tk >> 3u, sub_k = tk & 7u;
  device int8_t* dst = W8 + (ulong(lp) * (a.k_tiles >> 3u) + kb) * 16384u + sub_n * 2048u + sub_k * 16u;
  if (nt >= a.n_tiles) { tf_fq2_zero_tile_i8(dst, lane, 128u); return; }
  const uint w_words = TF_FQ2_SPECS[code].W;
  tf_fq2_unpack_tile_i8_dyn_dev(code, W + (ulong(tk) * a.n_tiles + nt) * w_words, lane, dst, 128u);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fitq2_decode_w8_panel_plain8(const device uchar* W [[buffer(0)]], device int8_t* W8 [[buffer(1)]],
                                     constant TfFitq2DecodeArgs& a [[buffer(2)]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  const uint nt_local = tg.x * 4u + sg;
  if (nt_local >= a.n_panels * 8u || tg.y >= a.k_tiles) return;
  const uint nt = a.n_panel0 * 8u + nt_local, tk = tg.y, k = a.k_tiles << 4u;
  const uint lp = nt_local >> 3u, sub_n = nt_local & 7u, kb = tk >> 3u, sub_k = tk & 7u;
  device int8_t* dst = W8 + (ulong(lp) * (a.k_tiles >> 3u) + kb) * 16384u + sub_n * 2048u + sub_k * 16u;
  if (nt >= a.n_tiles) { tf_fq2_zero_tile_i8(dst, lane, 128u); return; }
  if (lane < 16u) {
    const uint row = (nt << 4u) + lane;
    const device uchar* src = W + ulong(row) * k + (tk << 4u);
    device uchar* out = reinterpret_cast<device uchar*>(dst + lane * 128u);
    for (uint j = 0u; j < 16u; ++j) out[j] = src[j] ^ 0x80u;
  }
}

#define TF_FQ2_DEF_DECP(NAME, CODE) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_fitq2_decode_w8_panel_##NAME( \
      const device uint* W [[buffer(0)]], device int8_t* W8 [[buffer(1)]], \
      constant TfFitq2DecodeArgs& a [[buffer(2)]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    tf_fq2_decode_w8_panel_impl<CODE>(W, W8, a, sg, lane, tg); \
  }
TF_FQ2_DEF_DECP(fq2, 6u)
TF_FQ2_DEF_DECP(fq3, 8u)
TF_FQ2_DEF_DECP(fq3p5, 9u)
TF_FQ2_DEF_DECP(fq4, 10u)
#undef TF_FQ2_DEF_DECP

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline float tf_fq2_spec_bias(uint code) {
  return (code == 15u) ? 0.0f : (128.0f - float(TF_FQ2_SPECS[code].centre256) * (1.0f / 256.0f));
}
inline float tf_fq2_spec_unit(uint code) {
  return (code == 15u) ? 1.0f : as_type<float>(TF_FQ2_SPECS[code].unit_bits);
}

// Fused Metal 4 INT8 MPP matmul2d (small-M): unpacks into TG int8_t[128, 128] (BM=64, BN=128, 8 SGs).
template <uint CODE, bool DYN>
inline void tf_fq2_prefill_int8_m4_impl(const device int8_t* a8, const device float* a_scale,
                                        const device int* a_sum, const device uint* weights,
                                        const device float* s_row, device uchar* y,
                                        constant TfFitq2PrefillArgs& a, uint sg, uint lane, uint2 tg,
                                        threadgroup int8_t* ws, threadgroup float* tg_sc,
                                        threadgroup float* tg_az) {
  using namespace mpp::tensor_ops;
  const uint c_id = DYN ? a.code : CODE;
  if (DYN && c_id >= 15u) return;
  const uint w_words = DYN ? TF_FQ2_SPECS[c_id].W : TfFitq2Meta<DYN ? 0u : CODE>::W;
  constexpr uint BM = 64u, BN = 128u, BK = 128u, SG = 8u, NT = 8u;
  const uint n0 = tg.x * BN, m0 = tg.y * BM;
  const uint n_tiles = a.n >> 4u, k_blocks = a.k >> 7u;
  const uint k_stride = n_tiles * w_words;
  const float bias_c = tf_fq2_spec_bias(c_id), unit = tf_fq2_spec_unit(c_id);
  const uint tid = sg * 32u + lane;
  constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SG>> op;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      (device int8_t*)a8, dextents<int32_t, 2>(int(a.k), int(a.m)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tW(
      ws, dextents<int32_t, 2>(int(BK), int(BN)));
  auto sA0 = tA.template slice<BK, BM>(0, int(m0));
  auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();
  constexpr ushort CAP = ushort(BM * BN / (SG * 32u));
  float acc[BM * BN / (SG * 32u)];
  ushort rloc[BM * BN / (SG * 32u)];
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) {
    acc[e] = 0.0f;
    rloc[e] = ushort(cT.get_multidimensional_index(e)[1]);
  }
  const uint n_tile0 = n0 >> 4u;
  for (uint kb = 0u; kb < k_blocks; ++kb) {
    for (uint ti = sg; ti < 64u; ti += SG) {
      const uint kr = ti / NT, nt = ti % NT, tk = (kb << 3u) + kr;
      threadgroup int8_t* dst = ws + (nt * 16u) * BK + (kr * 16u);
      if (n_tile0 + nt < n_tiles) {
        const device uint* tile = weights + ulong(tk) * k_stride + ulong(n_tile0 + nt) * w_words;
        if (DYN) tf_fq2_unpack_tile_i8_dyn_tg(c_id, tile, lane, dst, BK);
        else tf_fq2_unpack_tile_i8_tg<DYN ? 0u : CODE>(tile, lane, dst, BK);
      } else if (lane < 16u) {
        *reinterpret_cast<threadgroup uint4*>(dst + lane * BK) = uint4(0u);
      }
    }
    if (tid < BM) {
      const uint rr = m0 + tid;
      if (rr < a.m) {
        const ulong si = ulong(rr) * k_blocks + kb;
        tg_sc[tid] = a_scale[si];
        tg_az[tid] = bias_c * float(a_sum[si]);
      } else { tg_sc[tid] = 0.0f; tg_az[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA = tA.template slice<BK, BM>(int(kb << 7u), int(m0));
    op.run(sA, tW, cT);
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < CAP; ++e) {
      const ushort lr = rloc[e];
      acc[e] = fma(tg_sc[lr], float(cT[e]) + tg_az[lr], acc[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) {
    const auto idx = cT.get_multidimensional_index(e);
    const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
    if (row < a.m && col < a.n)
      tf_fq2_p_store_y(y, ulong(row) * a.n + col, (acc[e] * unit) * s_row[col], a.out_f32);
  }
}

// Pass-2 panel-major W8 -> 2x8KB TG -> matmul2d<64,64,128> (4 SGs); chunked or full n_panel0.
template <uint CODE, bool PER_ROW, bool DYN>
inline void tf_fq2_prefill_panel64_impl(const device int8_t* a8, const device float* a_scale,
                                        const device int* a_sum, const device int8_t* W8,
                                        const device float* s_row, device uchar* y,
                                        constant TfFitq2PrefillArgs& a, uint sg, uint lane, uint2 tg,
                                        threadgroup int8_t* ws_all) {
  using namespace mpp::tensor_ops;
  const uint c_id = DYN ? a.code : CODE;
  if (DYN && c_id >= 15u) return;
  constexpr uint BM = 64u, BN = 64u, BK = 128u, SG = 4u, PBYTES = 8192u;
  const uint n_blk = tg.y, lp = n_blk >> 1u, sub = n_blk & 1u;
  const uint n0 = a.n_panel0 * 128u + n_blk * BN, m0 = tg.x * BM;
  const uint k_blocks = a.k >> 7u;
  const float bias_c = tf_fq2_spec_bias(c_id), unit = tf_fq2_spec_unit(c_id);
  const uint tid = sg * 32u + lane;
  const bool w8_aligned = ((ulong(W8) & 15ul) == 0ul);
  constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, true, false,
      PER_ROW ? matmul2d_descriptor::mode::multiply_accumulate : matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SG>> op;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      (device int8_t*)a8, dextents<int32_t, 2>(int(a.k), int(a.m)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
      ws_all, dextents<int32_t, 2>(int(BK), int(BN)));
  auto sA0 = tA.template slice<BK, BM>(0, int(m0));
  auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW0), int32_t>();
  constexpr ushort CAP = ushort(BM * BN / (SG * 32u));
  float acc[BM * BN / (SG * 32u)];
  uint row_base[BM * BN / (SG * 32u)];
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) {
    if (PER_ROW) cT[e] = 0;
    else {
      acc[e] = 0.0f;
      const uint rr = m0 + uint(cT.get_multidimensional_index(e)[1]);
      row_base[e] = (rr < a.m) ? (rr * k_blocks) : 0u;
    }
  }
  const device int8_t* panel0 = W8 + ulong(lp) * k_blocks * 16384u + ulong(sub) * PBYTES;
  auto load_p = [&](uint kb, threadgroup int8_t* dst) {
    const device int8_t* src = panel0 + ulong(kb) * 16384u;
    if (w8_aligned) {
      const device uint4* s4 = reinterpret_cast<const device uint4*>(src);
      threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
      d4[tid] = s4[tid]; d4[tid + 128u] = s4[tid + 128u];
      d4[tid + 256u] = s4[tid + 256u]; d4[tid + 384u] = s4[tid + 384u];
    } else {
      for (uint i = tid; i < PBYTES; i += 128u) dst[i] = src[i];
    }
  };
  load_p(0u, ws_all);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint kb = 0u; kb < k_blocks; ++kb) {
    threadgroup int8_t* wcur = ws_all + (kb & 1u) * PBYTES;
    threadgroup int8_t* wnxt = ws_all + ((kb + 1u) & 1u) * PBYTES;
    if (kb + 1u < k_blocks) load_p(kb + 1u, wnxt);
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tW(
        wcur, dextents<int32_t, 2>(int(BK), int(BN)));
    auto sA = tA.template slice<BK, BM>(int(kb << 7u), int(m0));
    op.run(sA, tW, cT);
    if (!PER_ROW) {
#pragma clang loop unroll(full)
      for (ushort e = 0u; e < CAP; ++e) {
        const ulong si = ulong(row_base[e]) + kb;
        acc[e] = fma(a_scale[si], float(cT[e]) + bias_c * float(a_sum[si]), acc[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < CAP; ++e) {
    const auto idx = cT.get_multidimensional_index(e);
    const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
    if (row < a.m && col < a.n) {
      const float val = PER_ROW
          ? (((float(cT[e]) + bias_c * float(a_sum[row])) * a_scale[row] * unit) * s_row[col])
          : ((acc[e] * unit) * s_row[col]);
      tf_fq2_p_store_y(y, ulong(row) * a.n + col, val, a.out_f32);
    }
  }
}

#define TF_FQ2_M4_SIG const device int8_t* A8 [[buffer(0)]], const device float* AS [[buffer(1)]], \
  const device int* AZ [[buffer(2)]], const device uint* W [[buffer(3)]], \
  const device float* S [[buffer(4)]], device uchar* Y [[buffer(5)]], \
  constant TfFitq2PrefillArgs& a [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_PN_SIG const device int8_t* A8 [[buffer(0)]], const device float* AS [[buffer(1)]], \
  const device int* AZ [[buffer(2)]], const device int8_t* W8 [[buffer(3)]], \
  const device float* S [[buffer(4)]], device uchar* Y [[buffer(5)]], \
  constant TfFitq2PrefillArgs& a [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]

#define TF_FQ2_DEF_M4(NAME, CODE) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_fitq2_prefill_##NAME##_64x128(TF_FQ2_M4_SIG) { \
    threadgroup int8_t ws[16384u]; \
    threadgroup float tgs[64], tgz[64]; \
    tf_fq2_prefill_int8_m4_impl<CODE, false>(A8, AS, AZ, W, S, Y, a, sg, lane, tg, ws, tgs, tgz); \
  }
#define TF_FQ2_DEF_PANEL(NAME, CODE) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_fitq2_prefill_panel_##NAME##_64x64(TF_FQ2_PN_SIG) { \
    threadgroup int8_t ws[2u * 8192u]; \
    tf_fq2_prefill_panel64_impl<CODE, false, false>(A8, AS, AZ, W8, S, Y, a, sg, lane, tg, ws); \
  } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_fitq2_prefill_panel_row_##NAME##_64x64(TF_FQ2_PN_SIG) { \
    threadgroup int8_t ws[2u * 8192u]; \
    tf_fq2_prefill_panel64_impl<CODE, true, false>(A8, AS, AZ, W8, S, Y, a, sg, lane, tg, ws); \
  }

TF_FQ2_DEF_M4(fq2, 6u)
TF_FQ2_DEF_M4(fq3, 8u)
TF_FQ2_DEF_M4(fq3p5, 9u)
TF_FQ2_DEF_M4(fq4, 10u)
TF_FQ2_DEF_M4(fq5, 12u)
TF_FQ2_DEF_M4(fq6, 14u)
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_fitq2_prefill_gen_64x128(TF_FQ2_M4_SIG) {
  threadgroup int8_t ws[16384u];
  threadgroup float tgs[64], tgz[64];
  tf_fq2_prefill_int8_m4_impl<0u, true>(A8, AS, AZ, W, S, Y, a, sg, lane, tg, ws, tgs, tgz);
}
TF_FQ2_DEF_PANEL(fq2, 6u)
TF_FQ2_DEF_PANEL(fq3, 8u)
TF_FQ2_DEF_PANEL(fq3p5, 9u)
TF_FQ2_DEF_PANEL(fq4, 10u)
TF_FQ2_DEF_PANEL(plain8, 15u)
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_fitq2_prefill_panel_gen_64x64(TF_FQ2_PN_SIG) {
  threadgroup int8_t ws[2u * 8192u];
  tf_fq2_prefill_panel64_impl<0u, false, true>(A8, AS, AZ, W8, S, Y, a, sg, lane, tg, ws);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_fitq2_prefill_panel_row_gen_64x64(TF_FQ2_PN_SIG) {
  threadgroup int8_t ws[2u * 8192u];
  tf_fq2_prefill_panel64_impl<0u, true, true>(A8, AS, AZ, W8, S, Y, a, sg, lane, tg, ws);
}
#undef TF_FQ2_M4_SIG
#undef TF_FQ2_PN_SIG
#undef TF_FQ2_DEF_M4
#undef TF_FQ2_DEF_PANEL
#endif

// Metal 3.2 simdgroup_matrix fallback (M1-M4): BM=64, BN=64, BK=32, 4 SGs (128 thr), 20 KB TG memory.
template <uint CODE, bool DYN, bool PLAIN8>
inline void tf_fq2_prefill_m32_impl(const device float* x, const device uchar* weights,
                                    const device float* s_row, device uchar* y,
                                    constant TfFitq2PrefillArgs& a, uint sg, uint lane, uint2 tg,
                                    threadgroup half* xs, threadgroup half* ws) {
  const uint c_id = DYN ? a.code : CODE;
  if (DYN && c_id >= 15u) return;
  const uint w_words = (PLAIN8 ? 0u : (DYN ? TF_FQ2_SPECS[c_id].W : TfFitq2Meta<(DYN || PLAIN8) ? 0u : CODE>::W));
  const uint n0 = tg.x * 64u, m0 = tg.y * 64u;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint k_stride = n_tiles * w_words;
  const uint sg_r = (sg >> 1u) * 32u, sg_c = (sg & 1u) * 32u;
  const float unit = PLAIN8 ? 1.0f : as_type<float>(TF_FQ2_SPECS[PLAIN8 ? 0u : c_id].unit_bits);
  simdgroup_float8x8 acc[4][4];
  for (uint i = 0u; i < 4u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = simdgroup_float8x8(0.0f);
  const uint tid = sg * 32u + lane, n_tile0 = n0 >> 4u;
  for (uint k0 = 0u; k0 < a.k; k0 += 32u) {
    for (uint i = tid; i < 2048u; i += 128u) {
      const uint r = i >> 5u, c = i & 31u;
      xs[i] = (m0 + r < a.m && k0 + c < a.k) ? half(x[ulong(m0 + r) * a.k + k0 + c]) : half(0.0h);
    }
    const uint kr = sg >> 1u, tk = (k0 >> 4u) + kr;
    for (uint nt = sg & 1u; nt < 4u; nt += 2u) {
      threadgroup half* dst = ws + (nt * 16u) * 32u + (kr * 16u);
      if (tk < k_tiles && n_tile0 + nt < n_tiles) {
        if (PLAIN8) {
          if (lane < 16u) {
            const uint row = ((n_tile0 + nt) << 4u) + lane;
            const device uchar* src = weights + ulong(row) * a.k + (tk << 4u);
            for (uint j = 0u; j < 16u; ++j) dst[lane * 32u + j] = half(float(src[j]) - 128.0f);
          }
        } else {
          const device uint* wp = reinterpret_cast<const device uint*>(weights);
          const device uint* tile = wp + ulong(tk) * k_stride + ulong(n_tile0 + nt) * w_words;
          if (DYN) tf_fq2_unpack_tile_f16_dyn_tg(c_id, tile, lane, dst, 32u);
          else tf_fq2_unpack_tile_f16_tg<(DYN || PLAIN8) ? 0u : CODE>(tile, lane, dst, 32u);
        }
      } else {
        for (uint i = lane; i < 256u; i += 32u) dst[(i >> 4u) * 32u + (i & 15u)] = half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma[4], mb[4];
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], xs + (sg_r + i * 8u) * 32u + kk, 32u);
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_load(mb[j], ws + (sg_c + j * 8u) * 32u + kk, 32u, ulong2(0), true);
      for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* zs = reinterpret_cast<threadgroup float*>(xs);
  for (uint i = 0u; i < 4u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_store(acc[i][j], zs + (sg_r + i * 8u) * 64u + (sg_c + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 4096u; i += 128u) {
    const uint r = i >> 6u, c = i & 63u;
    if (m0 + r < a.m && n0 + c < a.n)
      tf_fq2_p_store_y(y, ulong(m0 + r) * a.n + n0 + c, (zs[i] * unit) * s_row[n0 + c], a.out_f32);
  }
}

#define TF_FQ2_M32_SIG const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]], \
  const device float* S [[buffer(2)]], device uchar* Y [[buffer(3)]], \
  constant TfFitq2PrefillArgs& a [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
#define TF_FQ2_DEF_M32(NAME, CODE, DYN, P8) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_fitq2_prefill_m32_##NAME(TF_FQ2_M32_SIG) { \
    threadgroup union { half x[2048u]; float z[4096u]; } u; \
    threadgroup half ws[2048u]; \
    tf_fq2_prefill_m32_impl<CODE, DYN, P8>(X, W, S, Y, a, sg, lane, tg, u.x, ws); \
  }
TF_FQ2_DEF_M32(fq2, 6u, false, false)
TF_FQ2_DEF_M32(fq3, 8u, false, false)
TF_FQ2_DEF_M32(fq3p5, 9u, false, false)
TF_FQ2_DEF_M32(fq4, 10u, false, false)
TF_FQ2_DEF_M32(gen, 0u, true, false)
TF_FQ2_DEF_M32(plain8, 15u, false, true)
#undef TF_FQ2_M32_SIG
#undef TF_FQ2_DEF_M32
#endif
