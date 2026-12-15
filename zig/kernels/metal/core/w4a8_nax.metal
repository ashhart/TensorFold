// Additive int8 activation x signed int4/int8 prefill, with unsigned int4 TG-XOR and pre-M5 fallback.
#include <metal_stdlib>
using namespace metal;
#if !defined(TF_SIMD_FRAGS) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TF_W4_NAX 1
using namespace mpp::tensor_ops;
#else
#define TF_W4_NAX 0
#endif
struct W4A8Args { int M, N, K, G, sums_stride; uint tile_first; };
constant constexpr int GS = 64, NT = 32, W4_CODES = 1024, W4_BLOCK = 1152, W8_CODES = 2048, W8_BLOCK = 2176;

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_w4a8_quant_x_g64(const device bfloat* X [[buffer(0)]], device int8_t* XQ [[buffer(1)]],
    device float* XS [[buffer(2)]], device float* SUMS [[buffer(3)]], constant W4A8Args& p [[buffer(4)]],
    uint2 grp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const int g = int(grp.x), row = int(grp.y);
  if (g >= p.G || row >= p.M) return;
  const size_t base = size_t(row) * p.K + size_t(g) * GS;
  const float x0 = float(X[base + lane]), x1 = float(X[base + 32 + lane]);
  const bool bad = simd_any(!isfinite(x0) || !isfinite(x1));
  if (bad) {
    XQ[base + lane] = 0;
    XQ[base + 32 + lane] = 0;
    if (lane == 0) { const size_t at = size_t(g) * p.sums_stride + row; XS[at] = NAN; SUMS[at] = NAN; }
    return;
  }
  const float sum = simd_sum(x0 + x1);
  const float amax = simd_max(max(fabs(x0), fabs(x1)));
  const float candidate = amax / 127.0f;
  const float sx = candidate > 0.0f ? candidate : 1.0f;
  XQ[base + lane] = int8_t(clamp(rint(x0 / sx), -127.0f, 127.0f));
  XQ[base + 32 + lane] = int8_t(clamp(rint(x1 / sx), -127.0f, 127.0f));
  if (lane == 0) {
    const size_t at = size_t(g) * p.sums_stride + row;
    XS[at] = sx;
    SUMS[at] = sum;
  }
}

#if TF_W4_NAX
// A partial 128-row tile is zero-staged by the whole threadgroup before any simdgroup load.
template <typename L>
inline void load_x(thread L& left, const device int8_t* XQ, threadgroup int8_t* tail,
    constant W4A8Args& p, uint2 grp, uint tid, uint sg, int g) {
  const int base = int(grp.x) * 128;
  if (base + 128 <= p.M) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> x((device int8_t*)XQ, dextents<int32_t, 2>(p.K, p.M));
    left.load(x.slice(g * GS, base + int(sg) * 32));
  } else {
    for (uint i = tid; i < 128u * GS; i += 128u) {
      const int row = base + int(i / GS);
      tail[i] = row < p.M ? XQ[size_t(row) * p.K + size_t(g) * GS + i % GS] : int8_t(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> x(tail, dextents<int32_t, 2>(GS, 128));
    left.load(x.slice(0, int(sg) * 32));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Scalar logical indices avoid fragment-layout assumptions and misaligned vector metadata loads.
template <typename Weight, int BLOCK, int CODES, bool XOR8>
inline void nax_gemm(const device int8_t* XQ, const device uchar* W, const device float* XS,
    const device float* SUMS, device bfloat* Y, constant W4A8Args& p, uint2 grp, uint tid, uint sg,
    threadgroup uint4* codes0, threadgroup uint4* codes1, threadgroup uint* metadata,
    threadgroup int8_t* tail) {
  const int row0 = int(grp.x) * 128 + int(sg) * 32;
  const uint tile = p.tile_first + grp.y;
  if (tile >= uint(p.N / NT)) return;
  const device uchar* blocks = W + size_t(tile) * p.G * BLOCK;
  constexpr auto desc = matmul2d_descriptor(32, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device Weight, dextents<int32_t, 2>, tensor_inline> first((device Weight*)blocks, dextents<int32_t, 2>(GS, NT));
  auto left = op.template get_left_input_cooperative_tensor<int8_t, Weight, int32_t>();
  auto dot = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>, decltype(first), int32_t>();
  float acc[32];
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
  for (int g = 0; g < p.G; ++g) {
    const device uchar* block = blocks + size_t(g) * BLOCK;
    if constexpr (XOR8) {
      threadgroup uint2* staging = (threadgroup uint2*)((g & 1) ? codes1 : codes0);
      staging[tid] = ((const device uint2*)block)[tid] ^ uint2(0x88888888u);
      if (tid < 32) metadata[tid] = ((const device uint*)(block + CODES))[tid];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    load_x(left, XQ, tail, p, grp, tid, sg, g);
    if constexpr (XOR8) {
      tensor<threadgroup Weight, dextents<int32_t, 2>, tensor_inline> weights(
          (threadgroup Weight*)((g & 1) ? codes1 : codes0), dextents<int32_t, 2>(GS, NT));
      op.run(left, weights, dot);
    } else {
      tensor<device Weight, dextents<int32_t, 2>, tensor_inline> weights((device Weight*)block, dextents<int32_t, 2>(GS, NT));
      op.run(left, weights, dot);
    }
    for (ushort i = 0; i < 32; ++i) {
      const auto index = dot.get_multidimensional_index(i);
      const int col = int(index[0]), row = row0 + int(index[1]);
      if (row >= p.M) continue;
      const uint sb = XOR8 ? metadata[col] : ((const device uint*)(block + CODES))[col];
      const float scale = as_type<float>(sb << 16);
      float bias = as_type<float>(sb & 0xffff0000u);
      if constexpr (XOR8) bias = fma(8.0f, scale, bias);
      const size_t at = size_t(g) * p.sums_stride + row;
      acc[i] = fma(scale * XS[at], float(dot[i]), fma(bias, SUMS[at], acc[i]));
    }
    if constexpr (XOR8) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (ushort i = 0; i < 32; ++i) {
    const auto index = dot.get_multidimensional_index(i);
    const int row = row0 + int(index[1]), col = int(tile) * NT + int(index[0]);
    if (row < p.M && col < p.N) Y[size_t(row) * p.N + col] = bfloat(acc[i]);
  }
}
#define W4_PARAMS const device int8_t* XQ [[buffer(0)]], const device uchar* W [[buffer(1)]], \
  const device float* XS [[buffer(2)]], const device float* SUMS [[buffer(3)]], device bfloat* Y [[buffer(4)]], \
  constant W4A8Args& p [[buffer(5)]], uint2 grp [[threadgroup_position_in_grid]], \
  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_w4a8_nax_i4_128x32(W4_PARAMS) {
  threadgroup uint4 tail[512], unused[1];
  threadgroup uint meta[1];
  nax_gemm<int4b_format, W4_BLOCK, W4_CODES, false>(XQ, W, XS, SUMS, Y, p, grp, tid, sg, unused, unused, meta, (threadgroup int8_t*)tail);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_w4a8_nax_u4_tgxor_128x32(W4_PARAMS) {
  threadgroup uint4 tail[512], codes0[64], codes1[64];
  threadgroup uint meta[32];
  nax_gemm<int4b_format, W4_BLOCK, W4_CODES, true>(XQ, W, XS, SUMS, Y, p, grp, tid, sg, codes0, codes1, meta, (threadgroup int8_t*)tail);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_w8a8_nax_i8_128x32(W4_PARAMS) {
  threadgroup uint4 tail[512], unused[1];
  threadgroup uint meta[1];
  nax_gemm<int8_t, W8_BLOCK, W8_CODES, false>(XQ, W, XS, SUMS, Y, p, grp, tid, sg, unused, unused, meta, (threadgroup int8_t*)tail);
}
#else
// Scalar fallback keeps each group integer-exact and uses the same ordered scale/bias FMAs.
template <int BLOCK, int CODES, bool I8, bool XOR8>
inline void fallback(const device int8_t* XQ, const device uchar* W, const device float* XS,
    const device float* SUMS, device bfloat* Y, constant W4A8Args& p, uint2 grp, uint sg, uint lane) {
  const int row0 = int(grp.x) * 128 + int(sg) * 32;
  const uint tile = p.tile_first + grp.y;
  const int col = int(tile) * NT + int(lane);
  if (col >= p.N) return;
  for (int row = row0; row < min(row0 + 32, p.M); ++row) {
    float acc = 0.0f;
    for (int g = 0; g < p.G; ++g) {
      const device uchar* block = W + (size_t(tile) * p.G + g) * BLOCK;
      const uint sb = ((const device uint*)(block + CODES))[lane];
      const float scale = as_type<float>(sb << 16);
      float bias = as_type<float>(sb & 0xffff0000u);
      if constexpr (XOR8) bias = fma(8.0f, scale, bias);
      int dot = 0;
      for (int k = 0; k < GS; ++k) {
        int code;
        if constexpr (I8) code = int(((const device int8_t*)block)[lane * GS + k]);
        else {
          const uchar byte = block[lane * 32 + k / 2];
          code = (k & 1) ? int(byte >> 4) : int(byte & 15);
          if constexpr (XOR8) code ^= 8;
          if (code >= 8) code -= 16;
        }
        dot += int(XQ[size_t(row) * p.K + size_t(g) * GS + k]) * code;
      }
      const size_t at = size_t(g) * p.sums_stride + row;
      acc = fma(scale * XS[at], float(dot), fma(bias, SUMS[at], acc));
    }
    Y[size_t(row) * p.N + col] = bfloat(acc);
  }
}
#define W4_PARAMS const device int8_t* XQ [[buffer(0)]], const device uchar* W [[buffer(1)]], \
  const device float* XS [[buffer(2)]], const device float* SUMS [[buffer(3)]], device bfloat* Y [[buffer(4)]], \
  constant W4A8Args& p [[buffer(5)]], uint2 grp [[threadgroup_position_in_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_w4a8_nax_i4_128x32(W4_PARAMS) { fallback<W4_BLOCK, W4_CODES, false, false>(XQ,W,XS,SUMS,Y,p,grp,sg,lane); }
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_w4a8_nax_u4_tgxor_128x32(W4_PARAMS) { fallback<W4_BLOCK, W4_CODES, false, true>(XQ,W,XS,SUMS,Y,p,grp,sg,lane); }
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_w8a8_nax_i8_128x32(W4_PARAMS) { fallback<W8_BLOCK, W8_CODES, true, false>(XQ,W,XS,SUMS,Y,p,grp,sg,lane); }
#endif
