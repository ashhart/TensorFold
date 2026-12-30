// DeepSeek V4.1 native MXFP4 decode on M5+ Metal 4 (256T GEMV for count<=4 + concurrent 128T 4-SG BK=64 NAX).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#ifndef TF_CTL
#define TF_CTL 0
#endif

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

inline float xdec_ctl_sum(float r) { return (TF_CTL == 3) ? float(half(r)) : r; }
inline float2 xdec_x2(uint word) {
  float2 v = float2(as_type<bfloat2>(word));
  if (TF_CTL == 1) v = float2(isfinite(v.x) ? v.x : 0.0f, isfinite(v.y) ? v.y : 0.0f);
  return v;
}
inline float xdec_scaled_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) return xdec_ctl_sum(fma(p, as_type<float>((uint(e) + 14u) << 23), acc));
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return xdec_ctl_sum(fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23), as_type<float>(uint(d - d1 + 127) << 23), acc));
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
inline void xdec_dot32_multi(uint4 q, const device uint4* X4, const thread uint (&xoff)[RP], uint g, thread float (&p)[RP]) {
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) p[r] = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v = q[w];
    const float2 f0 = xdec_fp4_pair(v & 0xFFu);
    const float2 f1 = xdec_fp4_pair((v >> 8u) & 0xFFu);
    const float2 f2 = xdec_fp4_pair((v >> 16u) & 0xFFu);
    const float2 f3 = xdec_fp4_pair((v >> 24u) & 0xFFu);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
      const uint4 xv = X4[xoff[r] + 4u * g + w];
      const float2 a0 = xdec_x2(xv.x);
      const float2 a1 = xdec_x2(xv.y);
      const float2 a2 = xdec_x2(xv.z);
      const float2 a3 = xdec_x2(xv.w);
      p[r] = fma(a0.x, f0.x, fma(a0.y, f0.y, p[r]));
      p[r] = fma(a1.x, f1.x, fma(a1.y, f1.y, p[r]));
      p[r] = fma(a2.x, f2.x, fma(a2.y, f2.y, p[r]));
      p[r] = fma(a3.x, f3.x, fma(a3.y, f3.y, p[r]));
    }
  }
}

inline void xdec_dot32_dual1(uint4 q1, uint4 q3, const device uint4* xp0, uint g, thread float& p1, thread float& p3) {
  p1 = 0.0f;
  p3 = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v1 = q1[w], v3 = q3[w];
    const uint4 xv = xp0[4u * g + w];
    const float2 g0 = xdec_fp4_pair(v1 & 0xFFu), u0 = xdec_fp4_pair(v3 & 0xFFu), a0 = xdec_x2(xv.x);
    p1 = fma(a0.x, g0.x, fma(a0.y, g0.y, p1));
    p3 = fma(a0.x, u0.x, fma(a0.y, u0.y, p3));
    const float2 g1 = xdec_fp4_pair((v1 >> 8u) & 0xFFu), u1 = xdec_fp4_pair((v3 >> 8u) & 0xFFu), a1 = xdec_x2(xv.y);
    p1 = fma(a1.x, g1.x, fma(a1.y, g1.y, p1));
    p3 = fma(a1.x, u1.x, fma(a1.y, u1.y, p3));
    const float2 g2 = xdec_fp4_pair((v1 >> 16u) & 0xFFu), u2 = xdec_fp4_pair((v3 >> 16u) & 0xFFu), a2 = xdec_x2(xv.z);
    p1 = fma(a2.x, g2.x, fma(a2.y, g2.y, p1));
    p3 = fma(a2.x, u2.x, fma(a2.y, u2.y, p3));
    const float2 g3 = xdec_fp4_pair((v1 >> 24u) & 0xFFu), u3 = xdec_fp4_pair((v3 >> 24u) & 0xFFu), a3 = xdec_x2(xv.w);
    p1 = fma(a3.x, g3.x, fma(a3.y, g3.y, p1));
    p3 = fma(a3.x, u3.x, fma(a3.y, u3.y, p3));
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

template <uint RP, bool DUAL = false>
inline void xdec_up_multi(device const bfloat* X, XdecExpertPtrs w, device const uint* pairs,
                          device const float* rweights, device bfloat* act, threadgroup float* sm_v,
                          constant XdecArgs& a, uint first, uint n0, uint col, uint c, uint sg, uint lane) {
  const uint G = a.K / 32u, rowb = a.K / 2u, k8 = a.K >> 3u;
  const device uchar* w1p = w.w1p + ulong(n0 + col) * rowb;
  const device uchar* w1s = w.w1s + ulong(n0 + col) * G;
  const device uchar* w3p = w.w3p + ulong(n0 + col) * rowb;
  const device uchar* w3s = w.w3s + ulong(n0 + col) * G;
  const device uint4* X4 = (const device uint4*)X;
  uint xoff[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r)
    xoff[r] = (pairs[first + r] / a.topk) * k8;
  float a1[RP], a3[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) a1[r] = 0.0f, a3[r] = 0.0f;
  for (uint g = c; g < G; g += 8u) {
    if (TF_CTL == 2 && g + 1u == G) continue;
    if constexpr (DUAL && RP == 1u) {
      const uint4 q1 = *(const device uint4*)(w1p + 16u * g);
      const uint4 q3 = *(const device uint4*)(w3p + 16u * g);
      const uchar s1 = w1s[g], s3 = w3s[g];
      float p1, p3;
      xdec_dot32_dual1(q1, q3, X4 + xoff[0], g, p1, p3);
      a1[0] = xdec_scaled_fma(p1, s1, a1[0]);
      a3[0] = xdec_scaled_fma(p3, s3, a3[0]);
    } else {
      float p[RP];
      const uint4 q1 = *(const device uint4*)(w1p + 16u * g);
      const uchar s1 = w1s[g];
      xdec_dot32_multi<RP>(q1, X4, xoff, g, p);
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) a1[r] = xdec_scaled_fma(p[r], s1, a1[r]);
      const uint4 q3 = *(const device uint4*)(w3p + 16u * g);
      const uchar s3 = w3s[g];
      xdec_dot32_multi<RP>(q3, X4, xoff, g, p);
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) a3[r] = xdec_scaled_fma(p[r], s3, a3[r]);
    }
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    const float v1 = xdec_sum8(a1[r]), v3 = xdec_sum8(a3[r]);
    if (c == 0u) sm_v[r * 32u + col] = xdec_swiglu(v1, v3, a.limit, rweights[pairs[first + r]]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < RP) xdec_quant_row32(sm_v + sg * 32u, act + ulong(first + sg) * a.N + n0, lane);
  if (TF_CTL == 4 && first == 0u && n0 == 0u && sg == 0u && lane == 0u) act[ulong(a.rows_max) * a.topk * a.N] = bfloat(1.0f);
}

template <uint MAX_RP>
inline void xdec_up_dispatch(device const bfloat* X, device const XdecExpertPtrs* table,
                             device const uint* slots, device const uint* nslots,
                             device const uint* pairs, device const float* rweights,
                             device bfloat* act, constant XdecArgs& a,
                             uint2 tg, uint sg, uint lane, threadgroup float* sm_v) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u || (a.rows_max > 16u && count >= 5u)) return;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  const XdecExpertPtrs w = table[e];
  const uint col = sg * 4u + (lane >> 3u), c = lane & 7u;
  for (uint r0 = 0u; r0 < count; r0 += MAX_RP) {
    const uint rem = count - r0;
    if constexpr (MAX_RP == 1u) {
      xdec_up_multi<1, true>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    } else if constexpr (MAX_RP == 2u) {
      if (rem == 1u) xdec_up_multi<1>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
      else xdec_up_multi<2>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    } else {
      if (rem == 1u) xdec_up_multi<1>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
      else if (rem == 2u) xdec_up_multi<2>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
      else if (rem == 3u) xdec_up_multi<3>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
      else if (rem == 4u) xdec_up_multi<4>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
      else if (rem == 5u) xdec_up_multi<5>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
      else xdec_up_multi<6>(X, w, pairs, rweights, act, sm_v, a, first + r0, n0, col, c, sg, lane);
    }
    if (r0 + MAX_RP < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Lean 256-thread (32 cols/TG) gate+up+SwiGLU+act_quant with MAX_RP=1/2/6 register-lean specializations.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_up_r1(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm_v[32];
  xdec_up_dispatch<1>(X, table, slots, nslots, pairs, rweights, act, a, tg, sg, lane, sm_v);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_up_r2(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm_v[64];
  xdec_up_dispatch<2>(X, table, slots, nslots, pairs, rweights, act, a, tg, sg, lane, sm_v);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_up(
    device const bfloat* X [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device const float* rweights [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XdecArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm_v[192];
  xdec_up_dispatch<6>(X, table, slots, nslots, pairs, rweights, act, a, tg, sg, lane, sm_v);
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
  const uint G = a.K / 32u, rowb = a.K / 2u, k8 = a.K >> 3u;
  const device uchar* wp = w.w2p + ulong(n0 + col) * rowb;
  const device uchar* ws = w.w2s + ulong(n0 + col) * G;
  const device uint4* X4 = (const device uint4*)act;
  uint xoff[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r)
    xoff[r] = (first + r) * k8;
  float acc[RP];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;
  for (uint g = c; g < G; g += 8u) {
    if (TF_CTL == 2 && g + 1u == G) continue;
    const uint4 q = *(const device uint4*)(wp + 16u * g);
    const uchar s = ws[g];
    float p[RP];
    xdec_dot32_multi<RP>(q, X4, xoff, g, p);
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) acc[r] = xdec_scaled_fma(p[r], s, acc[r]);
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RP; ++r) {
    const float v = xdec_sum8(acc[r]);
    if (c == 0u) out[ulong(first + r) * a.N + n0 + col] = bfloat(v);
  }
  if (TF_CTL == 4 && first == 0u && n0 == 0u && col == 0u && c == 0u) out[ulong(a.rows_max) * a.topk * a.N] = bfloat(1.0f);
}

template <uint MAX_RP>
inline void xdec_down_dispatch(device const bfloat* act, device const XdecExpertPtrs* table,
                               device const uint* slots, device const uint* nslots,
                               device bfloat* out, constant XdecArgs& a,
                               uint2 tg, uint sg, uint lane) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  if (count == 0u || (a.rows_max > 16u && count >= 5u)) return;
  const uint n0 = tg.x * 32u;
  if (n0 >= a.N) return;
  const XdecExpertPtrs w = table[e];
  const uint col = sg * 4u + (lane >> 3u), c = lane & 7u;
  for (uint r0 = 0u; r0 < count; r0 += MAX_RP) {
    const uint rem = count - r0;
    if constexpr (MAX_RP == 1u) {
      xdec_down_multi<1>(act, w, out, a, first + r0, n0, col, c);
    } else if constexpr (MAX_RP == 2u) {
      if (rem == 1u) xdec_down_multi<1>(act, w, out, a, first + r0, n0, col, c);
      else xdec_down_multi<2>(act, w, out, a, first + r0, n0, col, c);
    } else {
      if (rem == 1u) xdec_down_multi<1>(act, w, out, a, first + r0, n0, col, c);
      else if (rem == 2u) xdec_down_multi<2>(act, w, out, a, first + r0, n0, col, c);
      else if (rem == 3u) xdec_down_multi<3>(act, w, out, a, first + r0, n0, col, c);
      else if (rem == 4u) xdec_down_multi<4>(act, w, out, a, first + r0, n0, col, c);
      else if (rem == 5u) xdec_down_multi<5>(act, w, out, a, first + r0, n0, col, c);
      else xdec_down_multi<6>(act, w, out, a, first + r0, n0, col, c);
    }
  }
}

// Zero-TGSM 256-thread (32 cols/TG) MXFP4 down projection with MAX_RP=1/2/6 register-lean specializations.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_down_r1(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  xdec_down_dispatch<1>(act, table, slots, nslots, out, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_down_r2(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  xdec_down_dispatch<2>(act, table, slots, nslots, out, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xdec_down(
    device const bfloat* act [[buffer(0)]], device const XdecExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XdecArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  xdec_down_dispatch<6>(act, table, slots, nslots, out, a, tg, sg, lane);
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
