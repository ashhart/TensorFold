// DeepSeek V4.1 M5+ Metal 4 dense FP8 NAX32 kernels for the DSpark drafter's wq_b (fast1 is in fp8_nax_dec).
#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct TfDsv41Fp8NaxDecArgs { uint K, N, R; long xs, ws, ss, ys; };

inline float fp8d_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  return (code & 0x7Fu) == 0x7Fu ? NAN : ((code & 0x80u) ? -v : v);
}
inline float fp8d_e8m0(uint code) {
  return code == 255u ? NAN : as_type<float>(code == 0u ? 0x00400000u : code << 23);
}
inline half2 fp8d_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

inline void fp8d_stage16(threadgroup bfloat* dst, uint4 w, uint scode) {
  const uint4 mag = w & 0x7F7F7F7Fu;
  if (scode > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = fp8d_e8m0(scode);
    for (uint j = 0u; j < 4u; ++j) {
      bfloat4 v;
      for (uint b = 0u; b < 4u; ++b) v[b] = bfloat(fp8d_e4m3((w[j] >> (8u * b)) & 0xFFu) * sc);
      *(threadgroup bfloat4*)(dst + 4u * j) = v;
    }
    return;
  }
  const float x256 = fp8d_e8m0(scode) * 256.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const half2 p = fp8d_h2(w[j]), q = fp8d_h2(w[j] >> 8u);
    *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(float4(p.x, q.x, p.y, q.y) * x256);
  }
}

inline void fp8d_stage16_pair(threadgroup bfloat* dst0, threadgroup bfloat* dst1, uint4 r0, uint4 r1, uint scode) {
  const uint4 chk = ((r0 & 0x7F7F7F7Fu) + 0x01010101u) | ((r1 & 0x7F7F7F7Fu) + 0x01010101u);
  if (scode > 246u || any((chk & 0x80808080u) != 0u)) {
    fp8d_stage16(dst0, r0, scode); fp8d_stage16(dst1, r1, scode); return;
  }
  const float x256 = fp8d_e8m0(scode) * 256.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const half2 p0 = fp8d_h2(r0[j]), q0 = fp8d_h2(r0[j] >> 8u);
    const half2 p1 = fp8d_h2(r1[j]), q1 = fp8d_h2(r1[j] >> 8u);
    *(threadgroup bfloat4*)(dst0 + 4u * j) = bfloat4(float4(p0.x, q0.x, p0.y, q0.y) * x256);
    *(threadgroup bfloat4*)(dst1 + 4u * j) = bfloat4(float4(p1.x, q1.x, p1.y, q1.y) * x256);
  }
}

// Single-buffered coalesced K-split NT=32 BK=32 Metal 4 NAX32: KS=8 (16KB, 256T) or KS=16 (32KB, 512T).
template <int MT, uint KS, typename T>
inline void fp8d_nax32_body(const device bfloat* X, const device uchar* W, const device uchar* S, device T* Y,
                            uint K, uint N, uint R, uint n0, uint tid, uint sg, uint lane,
                            threadgroup bfloat (&wt)[KS][32u * 32u]) {
  using namespace mpp::tensor_ops;
  const uint groups = K >> 5u; const device uchar* Sn = S + ulong(n0 >> 5u) * groups;
  const uint wrow0 = lane >> 1u, whalf = lane & 1u;
  const uint woff0 = wrow0 * 32u + whalf * 16u, woff1 = (wrow0 + 16u) * 32u + whalf * 16u;
  const device uchar* Wt0 = W + ulong(n0 + wrow0) * K + whalf * 16u;
  const device uchar* Wt1 = W + ulong(n0 + wrow0 + 16u) * K + whalf * 16u;
  constexpr auto d_mul = matmul2d_descriptor(MT, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(MT, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroup> op_mul; matmul2d<d_mac, execution_simdgroup> op_mac;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)X, dextents<int32_t, 2>(int(K), int(R)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb(wt[sg], dextents<int32_t, 2>(32, 32));
  auto acc = op_mac.template get_destination_cooperative_tensor<decltype(xt), decltype(tb), float>();
  if (sg < groups) {
    uint4 r0 = *(const device uint4*)(Wt0 + sg * 32u), r1 = *(const device uint4*)(Wt1 + sg * 32u); uint sc = Sn[sg];
    for (uint g = sg; g < groups; g += KS) {
      fp8d_stage16_pair(wt[sg] + woff0, wt[sg] + woff1, r0, r1, sc);
      const uint gn = g + KS;
      if (gn < groups) { r0 = *(const device uint4*)(Wt0 + gn * 32u); r1 = *(const device uint4*)(Wt1 + gn * 32u); sc = Sn[gn]; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (R == uint(MT)) { auto xg = xt.slice<32, MT>(int(g * 32u), 0); if (g == sg) op_mul.run(xg, tb, acc); else op_mac.run(xg, tb, acc); }
      else { auto xg = xt.slice<32, dynamic_extent>(int(g * 32u), 0); if (g == sg) op_mul.run(xg, tb, acc); else op_mac.run(xg, tb, acc); }
      if (gn < groups) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = (threadgroup float*)&wt[0][0];
  constexpr uint RH = MT > 16 ? 16u : uint(MT);
  for (uint rb = 0u; rb < R; rb += RH) {
    const uint nr = min(RH, R - rb);
    if (sg < groups) {
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i); const uint c = uint(idx[0]), r = uint(idx[1]);
        if (r >= rb && r < rb + nr) red[(sg * RH + (r - rb)) * 32u + c] = acc[i];
      }
    } else for (uint o = lane; o < nr * 32u; o += 32u) red[sg * RH * 32u + o] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tid; o < nr * 32u; o += KS * 32u) {
      const uint lr = o >> 5u, c = o & 31u;
      float s = ((red[(0u * RH + lr) * 32u + c] + red[(1u * RH + lr) * 32u + c]) +
                 (red[(2u * RH + lr) * 32u + c] + red[(3u * RH + lr) * 32u + c])) +
                ((red[(4u * RH + lr) * 32u + c] + red[(5u * RH + lr) * 32u + c]) +
                 (red[(6u * RH + lr) * 32u + c] + red[(7u * RH + lr) * 32u + c]));
      if constexpr (KS == 16u) {
        s += ((red[(8u * RH + lr) * 32u + c] + red[(9u * RH + lr) * 32u + c]) +
              (red[(10u * RH + lr) * 32u + c] + red[(11u * RH + lr) * 32u + c])) +
             ((red[(12u * RH + lr) * 32u + c] + red[(13u * RH + lr) * 32u + c]) +
              (red[(14u * RH + lr) * 32u + c] + red[(15u * RH + lr) * 32u + c]));
      }
      Y[ulong(rb + lr) * N + n0 + c] = T(s);
    }
    if (rb + RH < R) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <int MT, uint KS, typename T>
[[kernel, max_total_threads_per_threadgroup(KS * 32u)]] void tf_dsv41_fp8_nax32(
    const device uchar* X0 [[buffer(0)]], const device uchar* W0 [[buffer(1)]], const device uchar* S0 [[buffer(2)]],
    device uchar* Y0 [[buffer(3)]], constant TfDsv41Fp8NaxDecArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat wt[KS][32u * 32u];
  fp8d_nax32_body<MT, KS, T>((const device bfloat*)(X0 + long(tg.y) * a.xs), W0 + long(tg.y) * a.ws,
                             S0 + long(tg.y) * a.ss, (device T*)(Y0 + long(tg.y) * a.ys), a.K, a.N, a.R, tg.x * 32u, tid, sg, lane, wt);
}

template [[host_name("tf_dsv41_fp8_nax32_r8_f32")]] [[kernel]] decltype(tf_dsv41_fp8_nax32<8, 8, float>) tf_dsv41_fp8_nax32<8, 8, float>;
template [[host_name("tf_dsv41_fp8_nax32_r8_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_nax32<8, 8, bfloat>) tf_dsv41_fp8_nax32<8, 8, bfloat>;
template [[host_name("tf_dsv41_fp8_nax32_r16_f32")]] [[kernel]] decltype(tf_dsv41_fp8_nax32<16, 8, float>) tf_dsv41_fp8_nax32<16, 8, float>;
template [[host_name("tf_dsv41_fp8_nax32_r16_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_nax32<16, 8, bfloat>) tf_dsv41_fp8_nax32<16, 8, bfloat>;
#endif
