// DeepSeek V4.1 native MXFP4 decode on M5+ Metal 4 (1-ahead SW-pipelined 256T GEMV + concurrent 128T NAX).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct XdecExpertPtrs {
  device const uchar* w1p;
  device const uchar* w1s;
  device const uchar* w3p;
  device const uchar* w3s;
  device const uchar* w2p;
  device const uchar* w2s;
};

struct XdecArgs {
  uint K, N, topk, rows_max;
  float limit;
};

inline float2 xdec_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

// Shift-only 4-pair decode of 8 FP4 nibbles in a 32-bit word into (n0,n4), (n1,n5), (n2,n6), (n3,n7) * 2^-14.
inline half2 xdec_h04(uint v) { return as_type<half2>(((v & 0x00070007u) << 9u) | ((v & 0x00080008u) << 12u)); }
inline half2 xdec_h15(uint v) { return as_type<half2>(((v & 0x00700070u) << 5u) | ((v & 0x00800080u) << 8u)); }
inline half2 xdec_h26(uint v) { return as_type<half2>(((v & 0x07000700u) << 1u) | ((v & 0x08000800u) << 4u)); }
inline half2 xdec_h37(uint v) { return as_type<half2>(((v & 0x70007000u) >> 3u) | (v & 0x80008000u)); }

inline float xdec_scaled_fma(float p, uchar e, float acc) {
  if (e <= 240u) return fma(p, as_type<float>((uint(e) + 14u) << 23), acc);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23), as_type<float>(uint(d - d1 + 127) << 23), acc);
}

inline void xdec_stage32(threadgroup bfloat* dst, uint4 raw, uchar scode) {
  if (scode > 240u) {
    if (scode == 255u) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j)
        *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(bfloat(NAN));
      return;
    }
    const int d = int(scode) - 127, d1 = d / 2;
    const float f1 = 16384.0f * as_type<float>(uint(d1 + 127) << 23);
    const float f2 = as_type<float>(uint(d - d1 + 127) << 23);
    _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
      const uint v = raw[w];
      _Pragma("clang loop unroll(full)") for (uint b = 0u; b < 4u; ++b) {
        const float2 p = xdec_fp4_pair((v >> (8u * b)) & 0xFFu);
        *(threadgroup bfloat2*)(dst + 8u * w + 2u * b) = bfloat2((p * f1) * f2);
      }
    }
    return;
  }
  const float sc = as_type<float>((uint(scode) + 14u) << 23);
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v = raw[w];
    const float2 p0 = xdec_fp4_pair(v & 0xFFu) * sc;
    const float2 p1 = xdec_fp4_pair((v >> 8u) & 0xFFu) * sc;
    const float2 p2 = xdec_fp4_pair((v >> 16u) & 0xFFu) * sc;
    const float2 p3 = xdec_fp4_pair((v >> 24u) & 0xFFu) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
  }
}

inline void xdec_zero32(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j)
    *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(0);
}

inline int xdec_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
inline float xdec_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline uint xdec_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}
inline float xdec_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}
inline float xdec_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float xdec_swiglu(float g_in, float u_in, float lim, float rw) {
  const float gbf = float(bfloat(g_in));
  const float gv = gbf != gbf ? gbf : min(gbf, lim);
  const float uv = xdec_clip(float(bfloat(u_in)), -lim, lim);
  return float(bfloat((gv / (1.0f + precise::exp(-gv))) * uv * rw));
}

inline float xdec_sum8(float v) {
  v += simd_shuffle_xor(v, 1u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 4u);
  return v;
}

template <uint RP>
inline void xdec_up_step(uint4 q1, uint4 q3, uchar s1, uchar s3, device const uint4* X4,
                         const thread uint (&xoff)[RP], uint g, thread float (&a1)[RP], thread float (&a3)[RP]) {
  float p1[RP], p3[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) p1[r] = 0.0f, p3[r] = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint ww = 0u; ww < 4u; ++ww) {
    const uint v1 = q1[ww], v3 = q3[ww];
    const half2 h04 = xdec_h04(v1), h15 = xdec_h15(v1), h26 = xdec_h26(v1), h37 = xdec_h37(v1);
    const half2 k04 = xdec_h04(v3), k15 = xdec_h15(v3), k26 = xdec_h26(v3), k37 = xdec_h37(v3);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
      const uint4 xv = X4[xoff[r] + 4u * g + ww];
      const float2 x0 = float2(as_type<bfloat2>(xv.x)), x1 = float2(as_type<bfloat2>(xv.y));
      const float2 x2 = float2(as_type<bfloat2>(xv.z)), x3 = float2(as_type<bfloat2>(xv.w));
      p1[r] = fma(x0.x, float(h04.x), fma(x2.x, float(h04.y), p1[r]));
      p1[r] = fma(x0.y, float(h15.x), fma(x2.y, float(h15.y), p1[r]));
      p1[r] = fma(x1.x, float(h26.x), fma(x3.x, float(h26.y), p1[r]));
      p1[r] = fma(x1.y, float(h37.x), fma(x3.y, float(h37.y), p1[r]));
      p3[r] = fma(x0.x, float(k04.x), fma(x2.x, float(k04.y), p3[r]));
      p3[r] = fma(x0.y, float(k15.x), fma(x2.y, float(k15.y), p3[r]));
      p3[r] = fma(x1.x, float(k26.x), fma(x3.x, float(k26.y), p3[r]));
      p3[r] = fma(x1.y, float(k37.x), fma(x3.y, float(k37.y), p3[r]));
    }
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    a1[r] = xdec_scaled_fma(p1[r], s1, a1[r]);
    a3[r] = xdec_scaled_fma(p3[r], s3, a3[r]);
  }
}

template <uint RP>
inline void xdec_down_step(uint4 q, uchar s, device const uint4* xp0, uint k_u4, uint g, thread float (&acc)[RP]) {
  float p[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) p[r] = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint ww = 0u; ww < 4u; ++ww) {
    const uint v = q[ww];
    const half2 h04 = xdec_h04(v), h15 = xdec_h15(v), h26 = xdec_h26(v), h37 = xdec_h37(v);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
      const uint4 xv = xp0[r * k_u4 + 4u * g + ww];
      const float2 x0 = float2(as_type<bfloat2>(xv.x)), x1 = float2(as_type<bfloat2>(xv.y));
      const float2 x2 = float2(as_type<bfloat2>(xv.z)), x3 = float2(as_type<bfloat2>(xv.w));
      p[r] = fma(x0.x, float(h04.x), fma(x2.x, float(h04.y), p[r]));
      p[r] = fma(x0.y, float(h15.x), fma(x2.y, float(h15.y), p[r]));
      p[r] = fma(x1.x, float(h26.x), fma(x3.x, float(h26.y), p[r]));
      p[r] = fma(x1.y, float(h37.x), fma(x3.y, float(h37.y), p[r]));
    }
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) acc[r] = xdec_scaled_fma(p[r], s, acc[r]);
}

inline void xdec_quant_row32(threadgroup const float* vals, device bfloat* dst, uint lane) {
  const float v = vals[lane];
  const bool bad = simd_any(!isfinite(v));
  const float amax = simd_max(fabs(v));
  const int e = xdec_exp(amax);
  const float qv = bad ? NAN : xdec_e4m3_val(xdec_e4m3_code(min(fabs(v) * xdec_pow2(-e), 448.0f), signbit(v))) * xdec_pow2(e);
  dst[lane] = bfloat(qv);
}

template <uint RP>
inline void xdec_up_multi(device const bfloat* X, XdecExpertPtrs w, device const uint* pairs,
                          device const float* rweights, device bfloat* act, threadgroup float* sm_v,
                          constant XdecArgs& a, uint first, uint n0, uint col, uint c, uint sg, uint lane) {
  const uint G = a.K / 32u, rowb = a.K / 2u, k_u4 = a.K >> 3u;
  const device uchar* w1p = w.w1p + ulong(n0 + col) * rowb;
  const device uchar* w1s = w.w1s + ulong(n0 + col) * G;
  const device uchar* w3p = w.w3p + ulong(n0 + col) * rowb;
  const device uchar* w3s = w.w3s + ulong(n0 + col) * G;
  device const uint4* X4 = (device const uint4*)X;
  uint xoff[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) xoff[r] = (pairs[first + r] / a.topk) * k_u4;
  float a1[RP], a3[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) a1[r] = 0.0f, a3[r] = 0.0f;
  if (c < G) {
    uint4 q1 = *(const device uint4*)(w1p + 16u * c);
    uint4 q3 = *(const device uint4*)(w3p + 16u * c);
    uchar s1 = w1s[c], s3 = w3s[c];
    uint g = c;
    for (; g + 8u < G; g += 8u) {
      const uint gn = g + 8u;
      const uint4 q1n = *(const device uint4*)(w1p + 16u * gn);
      const uint4 q3n = *(const device uint4*)(w3p + 16u * gn);
      const uchar s1n = w1s[gn], s3n = w3s[gn];
      xdec_up_step<RP>(q1, q3, s1, s3, X4, xoff, g, a1, a3);
      q1 = q1n; q3 = q3n; s1 = s1n; s3 = s3n;
    }
    xdec_up_step<RP>(q1, q3, s1, s3, X4, xoff, g, a1, a3);
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    const float v1 = xdec_sum8(a1[r]), v3 = xdec_sum8(a3[r]);
    if (c == 0u) sm_v[r * 32u + col] = xdec_swiglu(v1, v3, a.limit, rweights[pairs[first + r]]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < RP) xdec_quant_row32(sm_v + sg * 32u, act + ulong(first + sg) * a.N + n0, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_up(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u || (a.rows_max > 32u && count >= 5u)) return;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  const XdecExpertPtrs w = table[e];
  const uint col = sg * 4u + (lane >> 3u), c = lane & 7u;
  threadgroup float sm_v[128];
  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rem = count - r0;
    if (rem == 1u) xdec_up_multi<1>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    else if (rem == 2u) xdec_up_multi<2>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    else if (rem == 3u) xdec_up_multi<3>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    else xdec_up_multi<4>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    if (r0 + 4u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// One row per slot: the multi-row chain at RP=1, so a row's bits never depend on its expert's row count.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_up_r1(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u) return;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  threadgroup float sm_v[32];
  xdec_up_multi<1>(X, table[e], pairs, rweights, act, sm_v, a, first, n0, sg * 4u + (lane >> 3u), lane & 7u, sg, lane);
}

template <int MT>
inline void xdec_up_nax_body(device const bfloat* X, XdecExpertPtrs w, device const uint* pairs,
                             device const float* rweights, device bfloat* act, threadgroup bfloat (&sm_x)[2][16 * 64],
                             threadgroup bfloat (&sm_w1)[2][32 * 64], threadgroup bfloat (&sm_w3)[2][32 * 64],
                             constant XdecArgs& a, uint first, uint count, uint n0, uint tid, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  const uint G = a.K / 32u, S = (G + 1u) / 2u, rowb = a.K / 2u;
  const bool is_w1 = tid < 64u;
  const uint wtid = tid & 63u, wcol = wtid >> 1u, wg = wtid & 1u, woff = wtid * 32u;
  const device uchar* wp = is_w1 ? (w.w1p + ulong(n0 + wcol) * rowb) : (w.w3p + ulong(n0 + wcol) * rowb);
  const device uchar* ws = is_w1 ? (w.w1s + ulong(n0 + wcol) * G) : (w.w3s + ulong(n0 + wcol) * G);
  constexpr auto d_mul = matmul2d_descriptor(MT, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(MT, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tX0(sm_x[0], dextents<int32_t, 2>(64, MT));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW0(sm_w1[0], dextents<int32_t, 2>(64, 32));
  for (uint r0 = 0u; r0 < count; r0 += uint(MT)) {
    const uint nr = min(uint(MT), count - r0);
    const uint x_r = tid >> 3u, x_q = tid & 7u;
    const bool x_act = x_r < uint(MT);
    const uint x_src = (x_act && x_r < nr) ? (pairs[first + r0 + x_r] / a.topk) : 0u;
    uint4 wnx = (wg < G) ? *(const device uint4*)(wp + wg * 16u) : uint4(0);
    uchar snx = (wg < G) ? ws[wg] : 127u;
    uint4 xnx = (x_act && x_r < nr && x_q * 8u < a.K) ? *((const device uint4*)(X + ulong(x_src) * a.K) + x_q) : uint4(0);
    if (wg < G) xdec_stage32((is_w1 ? sm_w1[0] : sm_w3[0]) + woff, wnx, snx);
    else xdec_zero32((is_w1 ? sm_w1[0] : sm_w3[0]) + woff);
    if (x_act) *((threadgroup uint4*)(sm_x[0] + x_r * 64u) + x_q) = xnx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc1 = op_mac.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW0), float>();
    auto acc3 = op_mac.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW0), float>();
    for (uint s = 0u; s < S; ++s) {
      const uint cur = s & 1u, nxt = cur ^ 1u, gnext = (s + 1u) * 2u;
      const bool more = (s + 1u) < S;
      if (more) {
        if (gnext + wg < G) { wnx = *(const device uint4*)(wp + (gnext + wg) * 16u); snx = ws[gnext + wg]; }
        if (x_act) xnx = (x_r < nr && gnext * 32u + x_q * 8u < a.K) ? *((const device uint4*)(X + ulong(x_src) * a.K + gnext * 32u) + x_q) : uint4(0);
      }
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tX(sm_x[cur], dextents<int32_t, 2>(64, MT));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW1(sm_w1[cur], dextents<int32_t, 2>(64, 32));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW3(sm_w3[cur], dextents<int32_t, 2>(64, 32));
      if (s == 0u) { op_mul.run(tX, tW1, acc1); op_mul.run(tX, tW3, acc3); }
      else { op_mac.run(tX, tW1, acc1); op_mac.run(tX, tW3, acc3); }
      if (more) {
        if (gnext + wg < G) xdec_stage32((is_w1 ? sm_w1[nxt] : sm_w3[nxt]) + woff, wnx, snx);
        else xdec_zero32((is_w1 ? sm_w1[nxt] : sm_w3[nxt]) + woff);
        if (x_act) *((threadgroup uint4*)(sm_x[nxt] + x_r * 64u) + x_q) = xnx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sm_out = (threadgroup float*)sm_w1[0];
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (!acc1.is_valid_element(i)) continue;
      auto idx = acc1.get_multidimensional_index(i);
      const uint col = uint(idx[0]), row = uint(idx[1]);
      if (row < nr) sm_out[row * 32u + col] = xdec_swiglu(acc1[i], acc3[i], a.limit, rweights[pairs[first + r0 + row]]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < nr; r += 4u) xdec_quant_row32(sm_out + r * 32u, act + ulong(first + r0 + r) * a.N + n0, lane);
    if (r0 + uint(MT) < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xdec_up_nax(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count < 5u) return;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  alignas(16) threadgroup bfloat sm_x[2][16 * 64];
  alignas(16) threadgroup bfloat sm_w1[2][32 * 64];
  alignas(16) threadgroup bfloat sm_w3[2][32 * 64];
  if (count <= 8u) xdec_up_nax_body<8>(X, table[e], pairs, rweights, act, sm_x, sm_w1, sm_w3, a, first, count, n0, tid, sg, lane);
  else xdec_up_nax_body<16>(X, table[e], pairs, rweights, act, sm_x, sm_w1, sm_w3, a, first, count, n0, tid, sg, lane);
}

template <uint RP>
inline void xdec_down_multi(device const bfloat* act, XdecExpertPtrs w, device bfloat* out, constant XdecArgs& a,
                            uint first, uint n0, uint col, uint c) {
  const uint G = a.K / 32u, rowb = a.K / 2u, k_u4 = a.K >> 3u;
  const device uchar* wp = w.w2p + ulong(n0 + col) * rowb;
  const device uchar* ws = w.w2s + ulong(n0 + col) * G;
  device const uint4* xp0 = (device const uint4*)(act + ulong(first) * a.K);
  float acc[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;
  if (c < G) {
    uint4 q = *(const device uint4*)(wp + 16u * c);
    uchar s = ws[c];
    uint g = c;
    for (; g + 8u < G; g += 8u) {
      const uint gn = g + 8u;
      const uint4 qn = *(const device uint4*)(wp + 16u * gn);
      const uchar sn = ws[gn];
      xdec_down_step<RP>(q, s, xp0, k_u4, g, acc);
      q = qn; s = sn;
    }
    xdec_down_step<RP>(q, s, xp0, k_u4, g, acc);
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    const float v = xdec_sum8(acc[r]);
    if (c == 0u) out[ulong(first + r) * a.N + n0 + col] = bfloat(v);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xdec_down(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u || (a.rows_max > 32u && count >= 5u)) return;
  const uint n0 = tg.x * 16u;
  if (n0 >= a.N) return;
  const XdecExpertPtrs w = table[e];
  const uint col = sg * 4u + (lane >> 3u), c = lane & 7u;
  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rem = count - r0;
    if (rem == 1u) xdec_down_multi<1>(act, w, out, a, first + r0, n0, col, c);
    else if (rem == 2u) xdec_down_multi<2>(act, w, out, a, first + r0, n0, col, c);
    else if (rem == 3u) xdec_down_multi<3>(act, w, out, a, first + r0, n0, col, c);
    else xdec_down_multi<4>(act, w, out, a, first + r0, n0, col, c);
  }
}

// One row per slot: the multi-row chain at RP=1, so a row's bits never depend on its expert's row count.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xdec_down_r1(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u) return;
  const uint n0 = tg.x * 16u;
  if (n0 >= a.N) return;
  xdec_down_multi<1>(act, table[e], out, a, first, n0, sg * 4u + (lane >> 3u), lane & 7u);
}

template <int MT>
inline void xdec_dn_nax_body(device const bfloat* act, XdecExpertPtrs w, device bfloat* out,
                             threadgroup bfloat (&sm_w)[2][32 * 64], constant XdecArgs& a,
                             uint first, uint count, uint n0, uint tid) {
  using namespace mpp::tensor_ops;
  const uint G = a.K / 32u, S = (G + 1u) / 2u, rowb = a.K / 2u;
  const bool w_act = tid < 64u;
  const uint wcol = tid >> 1u, wg = tid & 1u;
  const device uchar* wp = w.w2p + ulong(n0 + wcol) * rowb;
  const device uchar* ws = w.w2s + ulong(n0 + wcol) * G;
  constexpr auto d_mul = matmul2d_descriptor(MT, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(MT, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW0(sm_w[0], dextents<int32_t, 2>(64, 32));
  for (uint r0 = 0u; r0 < count; r0 += uint(MT)) {
    const uint nr = min(uint(MT), count - r0);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tAct((device bfloat*)(act + ulong(first + r0) * a.K),
                                                                    dextents<int32_t, 2>(int(a.K), int(nr)));
    uint4 wnx = (w_act && wg < G) ? *(const device uint4*)(wp + wg * 16u) : uint4(0);
    uchar snx = (w_act && wg < G) ? ws[wg] : 127u;
    if (w_act) {
      if (wg < G) xdec_stage32(sm_w[0] + tid * 32u, wnx, snx);
      else xdec_zero32(sm_w[0] + tid * 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), float>();
    for (uint s = 0u; s < S; ++s) {
      const uint cur = s & 1u, nxt = cur ^ 1u, gnext = (s + 1u) * 2u;
      const bool more = (s + 1u) < S;
      if (more && w_act && gnext + wg < G) { wnx = *(const device uint4*)(wp + (gnext + wg) * 16u); snx = ws[gnext + wg]; }
      auto tA = tAct.slice<64, dynamic_extent>(int(s * 64u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW(sm_w[cur], dextents<int32_t, 2>(64, 32));
      if (s == 0u) op_mul.run(tA, tW, acc);
      else op_mac.run(tA, tW, acc);
      if (more) {
        if (w_act) {
          if (gnext + wg < G) xdec_stage32(sm_w[nxt] + tid * 32u, wnx, snx);
          else xdec_zero32(sm_w[nxt] + tid * 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint col = uint(idx[0]), row = uint(idx[1]);
      if (row < nr) out[ulong(first + r0 + row) * a.N + n0 + col] = bfloat(acc[i]);
    }
    if (r0 + uint(MT) < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xdec_down_nax(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count < 5u) return;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  alignas(16) threadgroup bfloat sm_w[2][32 * 64];
  if (count <= 8u) xdec_dn_nax_body<8>(act, table[e], out, sm_w, a, first, count, n0, tid);
  else xdec_dn_nax_body<16>(act, table[e], out, sm_w, a, first, count, n0, tid);
}
#endif
