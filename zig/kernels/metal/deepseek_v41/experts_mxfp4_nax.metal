// DeepSeek V4.1 native MXFP4 grouped MoE prefill on M5+ Metal 4 NAX (4-SG double-buf 128x64x64, 0-ULP bf16).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint XNAX_MT = 128u;
constant constexpr uint XNAX_UP_BN = 32u;
constant constexpr uint XNAX_DN_BN = 64u;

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
    const float2 p0 = xnax_fp4_pair(v & 0xFFu) * sc;
    const float2 p1 = xnax_fp4_pair((v >> 8u) & 0xFFu) * sc;
    const float2 p2 = xnax_fp4_pair((v >> 16u) & 0xFFu) * sc;
    const float2 p3 = xnax_fp4_pair((v >> 24u) & 0xFFu) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
  }
}

inline void xnax_stage32(threadgroup bfloat* dst, uint4 raw, uchar scode) {
  if (scode > 240u) {
    xnax_stage16(dst, raw.xy, scode);
    xnax_stage16(dst + 16u, raw.zw, scode);
    return;
  }
  const float sc = as_type<float>((uint(scode) + 14u) << 23);
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v = raw[w];
    const float2 p0 = xnax_fp4_pair(v & 0xFFu) * sc;
    const float2 p1 = xnax_fp4_pair((v >> 8u) & 0xFFu) * sc;
    const float2 p2 = xnax_fp4_pair((v >> 16u) & 0xFFu) * sc;
    const float2 p3 = xnax_fp4_pair((v >> 24u) & 0xFFu) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
  }
}

inline void xnax_zero32(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j)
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
inline bfloat xnax_q1(float v, float inv, float sc, bool bad) {
  return bad ? bfloat(NAN) : bfloat(xnax_e4m3_val(xnax_e4m3_code(min(fabs(v) * inv, 448.0f), signbit(v))) * sc);
}

// Vectorized 8-lane x 4-elem (32-elem block) exact E4M3 act_quant (0-ULP bit-exact).
inline bfloat4 xnax_simd_actq4(float4 v) {
  bool bad = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
  float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
  uint bu = bad ? 1u : 0u;
  bu |= simd_shuffle_xor(bu, ushort(1));
  bu |= simd_shuffle_xor(bu, ushort(2));
  bu |= simd_shuffle_xor(bu, ushort(4));
  bad = (bu != 0u);
  const int e = xnax_exp(amax);
  const float inv = xnax_pow2(-e), sc = xnax_pow2(e);
  return bfloat4(xnax_q1(v.x, inv, sc, bad), xnax_q1(v.y, inv, sc, bad),
                 xnax_q1(v.z, inv, sc, bad), xnax_q1(v.w, inv, sc, bad));
}

// Bucket tiles into MT=128/96/64/32 slices; tiles[0]=counts, tiles[1]=offsets, ind[0..7]=dispatches.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xnax_tiles(
    device const uint* slots [[buffer(0)]], device const uint* nslots [[buffer(1)]],
    device uint4* tiles [[buffer(2)]], device uint4* ind [[buffer(3)]],
    constant XnaxTileArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
  if (t != 0u) return;
  const uint ns = nslots[0];
  uint tot_pairs = 0u;
  for (uint s = 0u; s < ns; ++s) tot_pairs += slots[3u * s + 2u];
  const uint max_t = a.max_tiles > 1u ? (a.max_tiles - 1u) : 0u;
  uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
  const uint step = tot_pairs >= 128u ? XNAX_MT : 32u;
  for (uint s = 0u; s < ns; ++s) {
    const uint cnt = slots[3u * s + 2u];
    for (uint r = 0u; r < cnt; r += step) {
      const uint nr = min(step, cnt - r);
      if (tot_pairs >= 128u) {
        if (nr > 96u) ++c0;
        else if (nr > 64u) ++c1;
        else if (nr > 32u) ++c2;
        else ++c3;
      } else {
        ++c3;
      }
    }
  }
  const uint o0 = 0u;
  const uint o1 = min(c0, max_t);
  const uint o2 = min(o1 + c1, max_t);
  const uint o3 = min(o2 + c2, max_t);
  uint i0 = o0, i1 = o1, i2 = o2, i3 = o3;
  for (uint s = 0u; s < ns; ++s) {
    const uint e = slots[3u * s], start = slots[3u * s + 1u], cnt = slots[3u * s + 2u];
    for (uint r = 0u; r < cnt; r += step) {
      const uint nr = min(step, cnt - r);
      const uint4 entry = uint4(e, start + r, nr, 0u);
      if (tot_pairs >= 128u) {
        if (nr > 96u) { if (i0 < max_t) tiles[2u + i0++] = entry; }
        else if (nr > 64u) { if (i1 < max_t) tiles[2u + i1++] = entry; }
        else if (nr > 32u) { if (i2 < max_t) tiles[2u + i2++] = entry; }
        else { if (i3 < max_t) tiles[2u + i3++] = entry; }
      } else {
        if (i3 < max_t) tiles[2u + i3++] = entry;
      }
    }
  }
  const uint n0 = i0 - o0, n1 = i1 - o1, n2 = i2 - o2, n3 = i3 - o3;
  tiles[0] = uint4(n0, n1, n2, n3);
  tiles[1] = uint4(o0, o1, o2, o3);
  ind[0] = uint4(n0, n0 > 0u ? a.gx_up : 0u, 1u, 0u);
  ind[1] = uint4(n1, n1 > 0u ? a.gx_up : 0u, 1u, 0u);
  ind[2] = uint4(n2, n2 > 0u ? a.gx_up : 0u, 1u, 0u);
  ind[3] = uint4(n3, n3 > 0u ? a.gx_up : 0u, 1u, 0u);
  ind[4] = uint4(n0, n0 > 0u ? a.gx_dn : 0u, 1u, 0u);
  ind[5] = uint4(n1, n1 > 0u ? a.gx_dn : 0u, 1u, 0u);
  ind[6] = uint4(n2, n2 > 0u ? a.gx_dn : 0u, 1u, 0u);
  ind[7] = uint4(n3, n3 > 0u ? a.gx_dn : 0u, 1u, 0u);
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

// 4-SG (128T) double-buffered MTx64x64 Up kernel: packs 32 W1 + 32 W3 cols into one 4-SG NAX op + 1-pass epilogue.
template <int MT, int BKT, bool ALLOW_DYN>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xnax_up4_n32(
    device const bfloat* X_gath [[buffer(0)]], device const XnaxExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* pairs [[buffer(3)]],
    device const float* rweights [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XnaxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint cnt_b = tiles[0][BKT];
  if (tg.x >= cnt_b) return;
  const uint4 tile = tiles[2u + tiles[1][BKT] + tg.x];
  const uint e = tile.x, first = tile.y, nr = tile.z;
  const uint n0 = tg.y * XNAX_UP_BN;
  if (n0 >= a.N) return;
  const XnaxExpertPtrs w = table[e];

  alignas(16) threadgroup bfloat sm_w[2][64 * 64];
  const uint G = a.K / 32u, S = (G + 1u) / 2u, rowb = a.K / 2u;
  const uint wrow = tid >> 1u, wg = tid & 1u;
  const bool is_w3 = (wrow >= 32u);
  const uint col = wrow & 31u;
  const bool wlive = n0 + col < a.N;
  const device uchar* wp = (is_w3 ? w.w3p : w.w1p) + ulong(n0 + col) * rowb + wg * 16u;
  const device uchar* ws = (is_w3 ? w.w3s : w.w1s) + ulong(n0 + col) * G + wg;
  const uint dst_off = wrow * 64u + wg * 32u;

  if (wlive && wg < G) xnax_stage32(sm_w[0] + dst_off, *(const device uint4*)(wp), ws[0]);
  else xnax_zero32(sm_w[0] + dst_off);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;

  const bool stat_x = !ALLOW_DYN || (a.pairs >= uint(MT));
  const uint rbase = stat_x ? ((first + uint(MT) <= a.pairs) ? first : (a.pairs - uint(MT))) : first;
  const uint roff = first - rbase;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tXg(
      (device bfloat*)(X_gath + ulong(rbase) * a.K), dextents<int32_t, 2>(int(a.K), stat_x ? MT : int(nr)));
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW0(sm_w[0], extents<int, 64, 64>{});
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW1(sm_w[1], extents<int, 64, 64>{});
  auto acc = op_mac.template get_destination_cooperative_tensor<decltype(tXg), decltype(tW0), float>();

  for (uint s = 0u; s < S; s += 2u) {
    if (stat_x) {
      auto tA0 = tXg.slice<64, MT>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA0, tW0, acc);
      else op_mac.run(tA0, tW0, acc);
    } else {
      auto tA0 = tXg.slice<64, dynamic_extent>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA0, tW0, acc);
      else op_mac.run(tA0, tW0, acc);
    }
    if (s + 1u < S) {
      const uint g1 = (s + 1u) * 2u;
      if (wlive && g1 + wg < G) xnax_stage32(sm_w[1] + dst_off, *(const device uint4*)(wp + ulong((s + 1u) * 32u)), ws[g1]);
      else xnax_zero32(sm_w[1] + dst_off);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (stat_x) {
        auto tA1 = tXg.slice<64, MT>(int((s + 1u) * 64u), 0);
        op_mac.run(tA1, tW1, acc);
      } else {
        auto tA1 = tXg.slice<64, dynamic_extent>(int((s + 1u) * 64u), 0);
        op_mac.run(tA1, tW1, acc);
      }
      if (s + 2u < S) {
        const uint g2 = (s + 2u) * 2u;
        if (wlive && g2 + wg < G) xnax_stage32(sm_w[0] + dst_off, *(const device uint4*)(wp + ulong((s + 2u) * 32u)), ws[g2]);
        else xnax_zero32(sm_w[0] + dst_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup bfloat* sm_out = &sm_w[0][0];
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint col_o = uint(idx[0]), rr = uint(idx[1]);
    if (rr >= roff && rr < roff + nr) sm_out[(rr - roff) * 64u + col_o] = bfloat(acc[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c4 = (tid & 7u) * 4u;
  const bool clive = n0 + c4 < a.N;
  for (uint r = tid >> 3u; r < nr; r += 16u) {
    const float rw = rweights[pairs[first + r]];
    float4 sv = float4(0.0f);
    if (clive) {
      const float4 gv = float4(*(threadgroup bfloat4*)(sm_out + r * 64u + c4));
      const float4 uv = float4(*(threadgroup bfloat4*)(sm_out + r * 64u + 32u + c4));
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const float g_v = gv[j] != gv[j] ? gv[j] : min(gv[j], a.limit);
        const float u_v = xnax_clip(uv[j], -a.limit, a.limit);
        sv[j] = float(bfloat(((g_v / (1.0f + precise::exp(-g_v))) * u_v) * rw));
      }
    }
    const bfloat4 q4 = xnax_simd_actq4(sv);
    if (clive) *(device bfloat4*)(act + ulong(first + r) * a.N + n0 + c4) = q4;
  }
}

// 4-SG (128T) double-buffered unrolled-2 Down kernel: lean registers + 1 barrier/step.
template <int MT, int BKT, bool ALLOW_DYN>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xnax_down4(
    device const bfloat* act [[buffer(0)]], device const XnaxExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant XnaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint cnt_b = tiles[0][BKT];
  if (tg.x >= cnt_b) return;
  const uint4 tile = tiles[2u + tiles[1][BKT] + tg.x];
  const uint e = tile.x, first = tile.y, nr = tile.z;
  const uint n0 = tg.y * XNAX_DN_BN;
  if (n0 >= a.N) return;
  const XnaxExpertPtrs w = table[e];

  alignas(16) threadgroup bfloat sm_w[2][64 * 64];
  const uint G = a.K / 32u, S = (G + 1u) / 2u, rowb = a.K / 2u;
  const uint col = tid >> 1u, wg = tid & 1u;
  const bool wlive = n0 + col < a.N;
  const device uchar* wp = w.w2p + ulong(n0 + col) * rowb + wg * 16u;
  const device uchar* ws = w.w2s + ulong(n0 + col) * G + wg;
  const uint dst_off = col * 64u + wg * 32u;

  if (wlive && wg < G) xnax_stage32(sm_w[0] + dst_off, *(const device uint4*)(wp), ws[0]);
  else xnax_zero32(sm_w[0] + dst_off);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;

  const bool stat_x = !ALLOW_DYN || (a.pairs >= uint(MT));
  const uint rbase = stat_x ? ((first + uint(MT) <= a.pairs) ? first : (a.pairs - uint(MT))) : first;
  const uint roff = first - rbase;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tAct(
      (device bfloat*)(act + ulong(rbase) * a.K), dextents<int32_t, 2>(int(a.K), stat_x ? MT : int(nr)));
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW0(sm_w[0], extents<int, 64, 64>{});
  tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW1(sm_w[1], extents<int, 64, 64>{});
  auto acc = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), float>();

  for (uint s = 0u; s < S; s += 2u) {
    if (stat_x) {
      auto tA0 = tAct.slice<64, MT>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA0, tW0, acc);
      else op_mac.run(tA0, tW0, acc);
    } else {
      auto tA0 = tAct.slice<64, dynamic_extent>(int(s * 64u), 0);
      if (s == 0u) op_mul.run(tA0, tW0, acc);
      else op_mac.run(tA0, tW0, acc);
    }
    if (s + 1u < S) {
      const uint g1 = (s + 1u) * 2u;
      if (wlive && g1 + wg < G) xnax_stage32(sm_w[1] + dst_off, *(const device uint4*)(wp + ulong((s + 1u) * 32u)), ws[g1]);
      else xnax_zero32(sm_w[1] + dst_off);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (stat_x) {
        auto tA1 = tAct.slice<64, MT>(int((s + 1u) * 64u), 0);
        op_mac.run(tA1, tW1, acc);
      } else {
        auto tA1 = tAct.slice<64, dynamic_extent>(int((s + 1u) * 64u), 0);
        op_mac.run(tA1, tW1, acc);
      }
      if (s + 2u < S) {
        const uint g2 = (s + 2u) * 2u;
        if (wlive && g2 + wg < G) xnax_stage32(sm_w[0] + dst_off, *(const device uint4*)(wp + ulong((s + 2u) * 32u)), ws[g2]);
        else xnax_zero32(sm_w[0] + dst_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (nr == uint(MT) && roff == 0u && n0 + 64u <= a.N) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tOut(out + ulong(first) * a.N + n0,
                                                                    dextents<int32_t, 2>(int(a.N), MT));
    auto out_bf = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), bfloat>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) out_bf[i] = bfloat(acc[i]);
    out_bf.store(tOut);
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint col_o = uint(idx[0]), rr = uint(idx[1]);
      if (rr >= roff && rr < roff + nr && n0 + col_o < a.N)
        out[ulong(first + rr - roff) * a.N + n0 + col_o] = bfloat(acc[i]);
    }
  }
}

template [[host_name("tf_dsv41_xnax_up_128")]] [[kernel]] decltype(tf_dsv41_xnax_up4_n32<128, 0, false>) tf_dsv41_xnax_up4_n32<128, 0, false>;
template [[host_name("tf_dsv41_xnax_up_96")]] [[kernel]] decltype(tf_dsv41_xnax_up4_n32<96, 1, false>) tf_dsv41_xnax_up4_n32<96, 1, false>;
template [[host_name("tf_dsv41_xnax_up_64")]] [[kernel]] decltype(tf_dsv41_xnax_up4_n32<64, 2, false>) tf_dsv41_xnax_up4_n32<64, 2, false>;
template [[host_name("tf_dsv41_xnax_up_32")]] [[kernel]] decltype(tf_dsv41_xnax_up4_n32<32, 3, true>) tf_dsv41_xnax_up4_n32<32, 3, true>;
template [[host_name("tf_dsv41_xnax_down_128")]] [[kernel]] decltype(tf_dsv41_xnax_down4<128, 0, false>) tf_dsv41_xnax_down4<128, 0, false>;
template [[host_name("tf_dsv41_xnax_down_96")]] [[kernel]] decltype(tf_dsv41_xnax_down4<96, 1, false>) tf_dsv41_xnax_down4<96, 1, false>;
template [[host_name("tf_dsv41_xnax_down_64")]] [[kernel]] decltype(tf_dsv41_xnax_down4<64, 2, false>) tf_dsv41_xnax_down4<64, 2, false>;
template [[host_name("tf_dsv41_xnax_down_32")]] [[kernel]] decltype(tf_dsv41_xnax_down4<32, 3, true>) tf_dsv41_xnax_down4<32, 3, true>;
#endif
