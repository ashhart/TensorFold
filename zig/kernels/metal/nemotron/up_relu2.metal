// Packed Nemotron cooperative matmul kernel template (up_relu2.metal).
#ifndef TF_NEMOTRON_UP_RELU2_METAL
#define TF_NEMOTRON_UP_RELU2_METAL
#include <metal_stdlib>
using namespace metal;
#ifndef TF_NEMOTRON_METAL_TYPES
#define TF_NEMOTRON_METAL_TYPES
typedef bfloat bfloat16_t;
typedef half float16_t;
#endif

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
template <int TMR, int N, int K, int SK, int GS, int EDGE>
[[kernel]] void nemotron_lane_up_relu2(
  const device bfloat16_t* X [[buffer(0)]],
  const device float* XS [[buffer(1)]],
  const device uint32_t* Wq [[buffer(2)]],
  const device bfloat16_t* SBt [[buffer(3)]],
  const device int32_t* mdims [[buffer(4)]],
  device bfloat16_t* Y [[buffer(5)]],
  device float* XSO [[buffer(6)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {

  const ushort sg = simdgroup_index_in_threadgroup;
  const ushort slice = sg >> 1;
  const ushort tip = ushort(thread_position_in_threadgroup.x) - slice * 64;
  const int M = mdims[0], MP = mdims[1];
  constexpr int KG = K / GS;
  const int n0 = threadgroup_position_in_grid.x * 64;
  const int rb = threadgroup_position_in_grid.y * 16 * TMR;
  const int g_begin = (slice * KG) / SK;
  const int g_end = ((slice + 1) * KG) / SK;
  constexpr auto desc = matmul2d_descriptor(16 * TMR, 64, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X + (int64_t)rb * K, dextents<int32_t, 2>(K, M - rb));
  auto a0 = tA.slice(0, 0);
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)Wq, dextents<int32_t, 2>(GS, 64));
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  constexpr int CAP = 16 * TMR;
  short ecol[CAP], erow[CAP];
  for (int i = 0; i < CAP; i++) { auto ids = P.get_multidimensional_index(i); ecol[i] = ids[0]; erow[i] = ids[1]; }
  float C[CAP];
  for (int i = 0; i < CAP; i++) C[i] = 0.0f;
  const device uint* sbw = (const device uint*)SBt;
  for (int g = g_begin; g < g_end; g++) {
    auto a = tA.slice(g * GS, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (int64_t)(threadgroup_position_in_grid.x * KG + g) * (64 * GS / 2), dextents<int32_t, 2>(GS, 64));
    op.run(a, b, P);
    for (int i = 0; i < CAP; i++) {
      const vec<bfloat, 2> sb = as_type<vec<bfloat, 2>>(sbw[g * N + n0 + ecol[i]]);
      const float xs = !EDGE || rb + erow[i] < MP ? XS[g * MP + rb + erow[i]] : 0.0f;
      C[i] = fma(float(sb[0]), P[i], fma(float(sb[1]), xs, C[i]));
    }
  }
  threadgroup float part[(SK > 1 ? SK - 1 : 1) * 16 * 64];
  if (SK > 1)
    for (int c0 = 0; c0 < CAP; c0 += 16) {
      if (slice > 0) for (int i = 0; i < 16; i++) part[((slice - 1) * 16 + i) * 64 + tip] = C[c0 + i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (slice == 0)
        for (int s2 = 1; s2 < SK; s2++) for (int i = 0; i < 16; i++) C[c0 + i] += part[((s2 - 1) * 16 + i) * 64 + tip];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  threadgroup bfloat tile[16 * TMR * 64];
  if (slice == 0)
    for (int i = 0; i < CAP; i++) {
      const float h = metal::max(float(static_cast<bfloat>(C[i])), 0.0f);
      const bfloat y = static_cast<bfloat>(h * h);
      tile[erow[i] * 64 + ecol[i]] = y;
      const int m = rb + erow[i], n = n0 + ecol[i];
      if (m < M) Y[m * N + n] = y;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(thread_position_in_threadgroup.x);
  if (tid < 16 * TMR && rb + tid < MP) {
    float acc = 0.0f;
    if (rb + tid < M) for (int i = 0; i < 64; i++) acc += float(tile[tid * 64 + i]);
    XSO[(n0 / 64) * MP + rb + tid] = acc;
  }

}
#endif
