// DeepSeek V4.1 native MXFP4 grouped MoE prefill on M5+ Metal 4 NAX (MT=128, BK=64, 8-SG, 16 KiB TGSM).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint XNAX_MT = 128u;
constant constexpr uint XNAX_BN = 64u;

struct XnaxExpertPtrs {
  device const uchar* w1p;
  device const uchar* w1s;
  device const uchar* w3p;
  device const uchar* w3s;
  device const uchar* w2p;
  device const uchar* w2s;
};

struct XnaxTileArgs {
  uint gx_up, gx_dn, max_tiles;
};

struct XnaxArgs {
  uint K, N, topk, pairs;
  float limit;
};

inline float2 xnax_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

inline void xnax_stage16(threadgroup bfloat* dst, uint2 raw, uchar scode) {
  if (scode > 240u) {
    if (scode == 255u) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j)
        *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(bfloat(NAN));
      return;
    }
    const int d = int(scode) - 127, d1 = d / 2;
    const float f1 = 16384.0f * as_type<float>(uint(d1 + 127) << 23);
    const float f2 = as_type<float>(uint(d - d1 + 127) << 23);
    _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 2u; ++w) {
      const uint v = raw[w];
      _Pragma("clang loop unroll(full)") for (uint b = 0u; b < 4u; ++b) {
        const float2 p = xnax_fp4_pair((v >> (8u * b)) & 0xFFu);
        *(threadgroup bfloat2*)(dst + 8u * w + 2u * b) = bfloat2((p * f1) * f2);
      }
    }
    return;
  }
  const float sc = as_type<float>((uint(scode) + 14u) << 23);
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 2u; ++w) {
    const uint v = raw[w];
    const uint even = ((v & 0x07070707u) << 1u) | ((v & 0x08080808u) << 4u);
    const uint odd  = ((v & 0x70707070u) >> 3u) | (v & 0x80808080u);
    const float2 p04 = float2(as_type<half2>((even & 0x00ff00ffu) << 8u)) * sc;
    const float2 p15 = float2(as_type<half2>((odd & 0x00ff00ffu) << 8u)) * sc;
    const float2 p26 = float2(as_type<half2>(even & 0xff00ff00u)) * sc;
    const float2 p37 = float2(as_type<half2>(odd & 0xff00ff00u)) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p04.x, p15.x, p26.x, p37.x));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p04.y, p15.y, p26.y, p37.y));
  }
}

inline void xnax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j)
    *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(0);
}

inline int xnax_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
inline float xnax_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline uint xnax_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}
inline float xnax_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}
inline float xnax_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

// Build MT=128 tiles from route plan slots and populate indirect dispatch grids for up and down.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xnax_tiles(
    device const uint* slots [[buffer(0)]], device const uint* nslots [[buffer(1)]],
    device uint4* tiles [[buffer(2)]], device uint4* ind [[buffer(3)]],
    constant XnaxTileArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
  if (t != 0u) return;
  uint n = 0u;
  const uint ns = nslots[0];
  for (uint s = 0u; s < ns; ++s) {
    const uint e = slots[3u * s];
    const uint start = slots[3u * s + 1u];
    const uint cnt = slots[3u * s + 2u];
    for (uint r = 0u; r < cnt; r += XNAX_MT) {
      if (n < a.max_tiles) tiles[1u + n] = uint4(e, start + r, min(XNAX_MT, cnt - r), 0u);
      ++n;
    }
  }
  const uint clamped = min(n, a.max_tiles);
  tiles[0] = uint4(clamped, 0u, 0u, 0u);
  ind[0] = uint4(clamped > 0u ? a.gx_up : 0u, clamped, 1u, 0u);
  ind[1] = uint4(clamped > 0u ? a.gx_dn : 0u, clamped, 1u, 0u);
}

// Coalesced gather of routed token rows X[pairs[p]/topk] -> contiguous X_gath[p] (reuses idle s.eout, 0 extra bytes).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xnax_gather_x(
    device const bfloat* X [[buffer(0)]], device const uint* pairs [[buffer(1)]],
    device bfloat* X_gath [[buffer(2)]], constant XnaxArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (tg >= a.pairs) return;
  const uint src_row = pairs[tg] / a.topk;
  const device uint4* src = (const device uint4*)(X + ulong(src_row) * a.K);
  device uint4* dst = (device uint4*)(X_gath + ulong(tg) * a.K);
  const uint nvec = a.K >> 3u;
  for (uint i = tid; i < nvec; i += 128u) dst[i] = src[i];
}

// Direct-X_gath BK=64 fused gate+up+SwiGLU+act_quant tile (16 KiB ping-pong sm_w, 256T MXFP4 decode).
template <int MT>
inline void xnax_up_body(device const bfloat* X_gath, XnaxExpertPtrs w, device const uint* pairs,
                         device const float* rweights, uint n0, uint first, uint nr,
                         threadgroup bfloat (&sm_w)[2][64 * 64], device bfloat* act, constant XnaxArgs& a, uint tid) {
  using namespace mpp::tensor_ops;
  const uint G = a.K / 32u;
  const uint S = (G + 1u) / 2u;
  const uint rowb = a.K / 2u;

  // All 256 threads = 64 cols x 4 half-groups (16 weights = uint2 per thread across BK=64).
  const uint col = tid >> 2u;
  const uint hg = tid & 3u;
  const uint wg = hg >> 1u;
  const uint half_off = (hg & 1u) * 8u;
  const bool wlive = n0 + col < a.N;
  const device uchar* w1p = w.w1p + ulong(n0 + col) * rowb;
  const device uchar* w1s = w.w1s + ulong(n0 + col) * G;
  const device uchar* w3p = w.w3p + ulong(n0 + col) * rowb;
  const device uchar* w3s = w.w3s + ulong(n0 + col) * G;
  const uint dst_off = col * 64u + hg * 16u;

  // Pre-stage W1(s=0) into sm_w[0].
  const bool ok0 = wlive && (wg < G);
  const uint2 w1_0 = ok0 ? *(const device uint2*)(w1p + wg * 16u + half_off) : uint2(0);
  const uchar s1_0 = ok0 ? w1s[wg] : 127u;
  if (ok0) xnax_stage16(sm_w[0] + dst_off, w1_0, s1_0);
  else xnax_zero16(sm_w[0] + dst_off);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<8>> op_mul;
  matmul2d<d_mac, execution_simdgroups<8>> op_mac;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tXg((device bfloat*)(X_gath + ulong(first) * a.K),
                                                                dextents<int32_t, 2>(int(a.K), int(nr)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW0(sm_w[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW1(sm_w[1], dextents<int32_t, 2>(64, 64));
  auto acc1 = op_mac.template get_destination_cooperative_tensor<decltype(tXg), decltype(tW0), float>();
  auto acc3 = op_mac.template get_destination_cooperative_tensor<decltype(tXg), decltype(tW1), float>();

  for (uint s = 0u; s < S; ++s) {
    const uint g0 = s * 2u;
    const bool ok_cur = wlive && (g0 + wg < G);
    const uint2 w3_reg = ok_cur ? *(const device uint2*)(w3p + (g0 + wg) * 16u + half_off) : uint2(0);
    const uchar s3_reg = ok_cur ? w3s[g0 + wg] : 127u;

    if (nr == uint(MT)) {
      auto tA = tXg.slice<64, MT>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA, tW0, acc1);
      else op_mac.run(tA, tW0, acc1);
    } else {
      auto tA = tXg.slice<64, dynamic_extent>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA, tW0, acc1);
      else op_mac.run(tA, tW0, acc1);
    }

    if (ok_cur) xnax_stage16(sm_w[1] + dst_off, w3_reg, s3_reg);
    else xnax_zero16(sm_w[1] + dst_off);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool more = (s + 1u) < S;
    const uint gnext = (s + 1u) * 2u;
    const bool ok_nxt = more && wlive && (gnext + wg < G);
    const uint2 w1_reg = ok_nxt ? *(const device uint2*)(w1p + (gnext + wg) * 16u + half_off) : uint2(0);
    const uchar s1_reg = ok_nxt ? w1s[gnext + wg] : 127u;

    if (nr == uint(MT)) {
      auto tA = tXg.slice<64, MT>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA, tW1, acc3);
      else op_mac.run(tA, tW1, acc3);
    } else {
      auto tA = tXg.slice<64, dynamic_extent>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA, tW1, acc3);
      else op_mac.run(tA, tW1, acc3);
    }

    if (more) {
      if (ok_nxt) xnax_stage16(sm_w[0] + dst_off, w1_reg, s1_reg);
      else xnax_zero16(sm_w[0] + dst_off);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reuse 16 KiB TGSM as bfloat[128][64] for single-pass SwiGLU + 256-thread act_quant (0-ULP exact).
  threadgroup bfloat* sm_out = &sm_w[0][0];
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) {
    if (!acc1.is_valid_element(i)) continue;
    auto idx = acc1.get_multidimensional_index(i);
    const uint col_o = uint(idx[0]), row_o = uint(idx[1]);
    if (row_o < nr) {
      const float g_bf = float(bfloat(acc1[i]));
      const float g_v = g_bf != g_bf ? g_bf : min(g_bf, a.limit);
      const float u_v = xnax_clip(float(bfloat(acc3[i])), -a.limit, a.limit);
      const float sw = (g_v / (1.0f + precise::exp(-g_v))) * u_v;
      sm_out[row_o * 64u + col_o] = bfloat(sw * rweights[pairs[first + row_o]]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < nr * 2u) {
    const uint rl = tid >> 1u;
    const uint col0 = (tid & 1u) * 32u;
    if (n0 + col0 < a.N) {
      threadgroup const bfloat* src = sm_out + rl * 64u + col0;
      float vals[32];
      float amax = 0.0f;
      bool bad = false;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 32u; ++j) {
        const float v = float(src[j]);
        vals[j] = v;
        bad |= !isfinite(v);
        amax = max(amax, fabs(v));
      }
      const int e = xnax_exp(amax);
      const float inv = xnax_pow2(-e), sc = xnax_pow2(e);
      device bfloat* dst = act + ulong(first + rl) * a.N + n0 + col0;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 32u; j += 4u) {
        bfloat4 out4;
        _Pragma("clang loop unroll(full)") for (uint k = 0u; k < 4u; ++k) {
          const float v = vals[j + k];
          const float qv = bad ? NAN : xnax_e4m3_val(xnax_e4m3_code(min(fabs(v) * inv, 448.0f), signbit(v))) * sc;
          out4[k] = bfloat(qv);
        }
        *(device bfloat4*)(dst + j) = out4;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xnax_up(
    device const bfloat* X_gath [[buffer(0)]], device const XnaxExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* pairs [[buffer(3)]],
    device const float* rweights [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XnaxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1u + tg.y];
  const uint e = tile.x, first = tile.y, nr = tile.z;
  const uint n0 = tg.x * XNAX_BN;
  if (n0 >= a.N) return;
  const XnaxExpertPtrs w = table[e];

  // Exactly 16,384 B TGSM -> 2 threadgroups/core on M5.
  alignas(16) threadgroup bfloat sm_w[2][64 * 64];
  if (nr <= 32u) xnax_up_body<32>(X_gath, w, pairs, rweights, n0, first, nr, sm_w, act, a, tid);
  else if (nr <= 64u) xnax_up_body<64>(X_gath, w, pairs, rweights, n0, first, nr, sm_w, act, a, tid);
  else xnax_up_body<128>(X_gath, w, pairs, rweights, n0, first, nr, sm_w, act, a, tid);
}

// Run one MT-row MXFP4 down projection reading contiguous act directly from device memory (ZERO sm_x!),
template <int MT>
inline void xnax_down_body(device const bfloat* act, XnaxExpertPtrs w, uint n0, uint first, uint nr,
                           threadgroup bfloat (&sm_w)[2][64 * 64], device bfloat* out, constant XnaxArgs& a, uint tid) {
  using namespace mpp::tensor_ops;
  const uint G = a.K / 32u;
  const uint S = (G + 1u) / 2u;
  const uint rowb = a.K / 2u;

  // 256 threads = 64 cols x 4 half-groups (16 weights = uint2 per thread across BK=64).
  const uint col = tid >> 2u;
  const uint hg = tid & 3u;
  const uint wg = hg >> 1u;
  const uint half_off = (hg & 1u) * 8u;
  const bool wlive = n0 + col < a.N;
  const device uchar* wp = w.w2p + ulong(n0 + col) * rowb;
  const device uchar* ws = w.w2s + ulong(n0 + col) * G;
  const uint dst_off = col * 64u + hg * 16u;

  uint2 wnx = (wlive && wg < G) ? *(const device uint2*)(wp + wg * 16u + half_off) : uint2(0);
  uchar snx = (wlive && wg < G) ? ws[wg] : 127u;
  if (wlive && wg < G) xnax_stage16(sm_w[0] + dst_off, wnx, snx);
  else xnax_zero16(sm_w[0] + dst_off);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<8>> op_mul;
  matmul2d<d_mac, execution_simdgroups<8>> op_mac;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tAct((device bfloat*)(act + ulong(first) * a.K),
                                                                  dextents<int32_t, 2>(int(a.K), int(nr)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW0(sm_w[0], dextents<int32_t, 2>(64, 64));
  auto acc = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), float>();

  for (uint s = 0u; s < S; ++s) {
    const uint cur = s & 1u, nxt = cur ^ 1u;
    const bool more = (s + 1u) < S;
    const uint gnext = (s + 1u) * 2u;
    if (more && wlive && gnext + wg < G) {
      wnx = *(const device uint2*)(wp + (gnext + wg) * 16u + half_off);
      snx = ws[gnext + wg];
    }
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW(sm_w[cur], dextents<int32_t, 2>(64, 64));
    if (nr == uint(MT)) {
      auto tA = tAct.slice<64, MT>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA, tW, acc);
      else op_mac.run(tA, tW, acc);
    } else {
      auto tA = tAct.slice<64, dynamic_extent>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA, tW, acc);
      else op_mac.run(tA, tW, acc);
    }
    if (more) {
      if (wlive && gnext + wg < G) xnax_stage16(sm_w[nxt] + dst_off, wnx, snx);
      else xnax_zero16(sm_w[nxt] + dst_off);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (nr == uint(MT) && n0 + 64u <= a.N) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tOut(out + ulong(first) * a.N + n0,
                                                                    dextents<int32_t, 2>(int(a.N), MT));
    auto out_bf = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), bfloat>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) out_bf[i] = bfloat(acc[i]);
    out_bf.store(tOut);
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint col_o = uint(idx[0]), row_o = uint(idx[1]);
      if (row_o < nr && n0 + col_o < a.N) out[ulong(first + row_o) * a.N + n0 + col_o] = bfloat(acc[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xnax_down(
    device const bfloat* act [[buffer(0)]], device const XnaxExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant XnaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1u + tg.y];
  const uint e = tile.x, first = tile.y, nr = tile.z;
  const uint n0 = tg.x * XNAX_BN;
  if (n0 >= a.N) return;
  const XnaxExpertPtrs w = table[e];

  // Exactly 16,384 B TGSM -> 2 threadgroups/core on M5.
  alignas(16) threadgroup bfloat sm_w[2][64 * 64];
  if (nr <= 32u) xnax_down_body<32>(act, w, n0, first, nr, sm_w, out, a, tid);
  else if (nr <= 64u) xnax_down_body<64>(act, w, n0, first, nr, sm_w, out, a, tid);
  else xnax_down_body<128>(act, w, n0, first, nr, sm_w, out, a, tid);
}
#endif
