// DeepSeek V4.1 native MXFP4 decode on M5+ Metal 4 (256T GEMV for count<=4 + concurrent 128T 4-SG BK=64 NAX).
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

inline void xdec_planes(uint w, thread half2& a, thread half2& b, thread half2& c, thread half2& d) {
  const uint even = ((w & 0x07070707u) << 1u) | ((w & 0x08080808u) << 4u);
  const uint odd  = ((w & 0x70707070u) >> 3u) | (w & 0x80808080u);
  a = as_type<half2>((even & 0x00ff00ffu) << 8u);
  b = as_type<half2>((odd & 0x00ff00ffu) << 8u);
  c = as_type<half2>(even & 0xff00ff00u);
  d = as_type<half2>(odd & 0xff00ff00u);
}

inline float xdec_scaled_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) return fma(p, as_type<float>((uint(e) + 14u) << 23), acc);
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
    half2 h04, h15, h26, h37;
    xdec_planes(v, h04, h15, h26, h37);
    const float2 p04 = float2(h04) * sc;
    const float2 p15 = float2(h15) * sc;
    const float2 p26 = float2(h26) * sc;
    const float2 p37 = float2(h37) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p04.x, p15.x, p26.x, p37.x));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p04.y, p15.y, p26.y, p37.y));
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
inline void xdec_dot32_multi(uint4 q, device const uint4* const thread (&xp)[RP], uint g, thread float (&p)[RP]) {
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) p[r] = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v = q[w];
    half2 h04, h15, h26, h37;
    xdec_planes(v, h04, h15, h26, h37);
    const float2 f0 = float2(h04.x, h15.x);
    const float2 f1 = float2(h26.x, h37.x);
    const float2 f2 = float2(h04.y, h15.y);
    const float2 f3 = float2(h26.y, h37.y);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
      const uint4 xv = xp[r][4u * g + w];
      const float2 a0 = float2(as_type<bfloat2>(xv.x));
      const float2 a1 = float2(as_type<bfloat2>(xv.y));
      const float2 a2 = float2(as_type<bfloat2>(xv.z));
      const float2 a3 = float2(as_type<bfloat2>(xv.w));
      p[r] = fma(a0.x, f0.x, fma(a0.y, f0.y, p[r]));
      p[r] = fma(a1.x, f1.x, fma(a1.y, f1.y, p[r]));
      p[r] = fma(a2.x, f2.x, fma(a2.y, f2.y, p[r]));
      p[r] = fma(a3.x, f3.x, fma(a3.y, f3.y, p[r]));
    }
  }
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
  const uint G = a.K / 32u, rowb = a.K / 2u;
  const device uchar* w1p = w.w1p + ulong(n0 + col) * rowb;
  const device uchar* w1s = w.w1s + ulong(n0 + col) * G;
  const device uchar* w3p = w.w3p + ulong(n0 + col) * rowb;
  const device uchar* w3s = w.w3s + ulong(n0 + col) * G;
  device const uint4* xp[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r)
    xp[r] = (device const uint4*)(X + ulong(pairs[first + r] / a.topk) * a.K);
  float a1[RP], a3[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) a1[r] = 0.0f, a3[r] = 0.0f;
  for (uint g = c; g < G; g += 8u) {
    const uint4 q1 = *(const device uint4*)(w1p + 16u * g);
    const uint4 q3 = *(const device uint4*)(w3p + 16u * g);
    const uchar s1 = w1s[g], s3 = w3s[g];
    float p1[RP], p3[RP];
    xdec_dot32_multi<RP>(q1, xp, g, p1);
    xdec_dot32_multi<RP>(q3, xp, g, p3);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
      a1[r] = xdec_scaled_fma(p1[r], s1, a1[r]);
      a3[r] = xdec_scaled_fma(p3[r], s3, a3[r]);
    }
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    const float v1 = xdec_sum8(a1[r]), v3 = xdec_sum8(a3[r]);
    if (c == 0u) sm_v[r * 32u + col] = xdec_swiglu(v1, v3, a.limit, rweights[pairs[first + r]]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < RP) xdec_quant_row32(sm_v + sg * 32u, act + ulong(first + sg) * a.N + n0, lane);
}

// Lean 256-thread (32 cols/TG, 512 B TGSM) gate+up+SwiGLU+act_quant (defers count>=5 when rows>16).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_up(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u || (a.rows_max > 16u && count >= 5u)) return;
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
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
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
    uint4 xnx = (x_act && x_r < nr && x_q * 8u < a.K)
                    ? *((const device uint4*)(X + ulong(x_src) * a.K) + x_q)
                    : uint4(0);
    if (wg < G) xdec_stage32((is_w1 ? sm_w1[0] : sm_w3[0]) + woff, wnx, snx);
    else xdec_zero32((is_w1 ? sm_w1[0] : sm_w3[0]) + woff);
    if (x_act) *((threadgroup uint4*)(sm_x[0] + x_r * 64u) + x_q) = xnx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc1 = op_mac.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW0), float>();
    auto acc3 = op_mac.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW0), float>();

    for (uint s = 0u; s < S; ++s) {
      const uint cur = s & 1u, nxt = cur ^ 1u;
      const bool more = (s + 1u) < S;
      const uint gnext = (s + 1u) * 2u;
      if (more) {
        if (gnext + wg < G) {
          wnx = *(const device uint4*)(wp + (gnext + wg) * 16u);
          snx = ws[gnext + wg];
        }
        if (x_act) {
          xnx = (x_r < nr && gnext * 32u + x_q * 8u < a.K)
                    ? *((const device uint4*)(X + ulong(x_src) * a.K + gnext * 32u) + x_q)
                    : uint4(0);
        }
      }
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tX(sm_x[cur], dextents<int32_t, 2>(64, MT));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW1(sm_w1[cur], dextents<int32_t, 2>(64, 32));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW3(sm_w3[cur], dextents<int32_t, 2>(64, 32));
      if (s == 0u) {
        op_mul.run(tX, tW1, acc1);
        op_mul.run(tX, tW3, acc3);
      } else {
        op_mac.run(tX, tW1, acc1);
        op_mac.run(tX, tW3, acc3);
      }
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

// 128-thread (4-SG) double-buffered BK=64 NAX (8x32x64 for count<=8, 16x32x64 for count>8: 1 weight pass).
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
  const uint G = a.K / 32u, rowb = a.K / 2u;
  const device uchar* wp = w.w2p + ulong(n0 + col) * rowb;
  const device uchar* ws = w.w2s + ulong(n0 + col) * G;
  device const uint4* xp[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r)
    xp[r] = (device const uint4*)(act + ulong(first + r) * a.K);
  float acc[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;
  for (uint g = c; g < G; g += 8u) {
    const uint4 q = *(const device uint4*)(wp + 16u * g);
    const uchar s = ws[g];
    float p[RP];
    xdec_dot32_multi<RP>(q, xp, g, p);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) acc[r] = xdec_scaled_fma(p[r], s, acc[r]);
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    const float v = xdec_sum8(acc[r]);
    if (c == 0u) out[ulong(first + r) * a.N + n0 + col] = bfloat(v);
  }
}

// Zero-TGSM 256-thread (32 cols/TG) MXFP4 down projection (defers count>=5 only when rows>16).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_down(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u || (a.rows_max > 16u && count >= 5u)) return;
  const uint n0 = tg.x * 32u;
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
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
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
      const uint cur = s & 1u, nxt = cur ^ 1u;
      const bool more = (s + 1u) < S;
      const uint gnext = (s + 1u) * 2u;
      if (more && w_act && gnext + wg < G) {
        wnx = *(const device uint4*)(wp + (gnext + wg) * 16u);
        snx = ws[gnext + wg];
      }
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

// 128-thread (4-SG) direct-device act, double-buffered BK=64 NAX (8x32x64 if count<=8, else 16x32x64; 8 KiB).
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
