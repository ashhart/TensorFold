// Packed Nemotron cooperative matmul kernel template (coop_sk.metal).
#ifndef TF_NEMOTRON_COOP_SK_METAL
#define TF_NEMOTRON_COOP_SK_METAL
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
[[kernel]] void nemotron_lane_qmm_coop_sk(
  const device bfloat16_t* X [[buffer(0)]],
  const device float* XS [[buffer(1)]],
  const device uint32_t* Wq [[buffer(2)]],
  const device bfloat16_t* SBt [[buffer(3)]],
  const device int32_t* mdims [[buffer(4)]],
  device float* PART [[buffer(5)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {

  const ushort slice = threadgroup_position_in_grid.z;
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
  for (int i = 0; i < CAP; i++) {
    const int m = rb + erow[i], n = n0 + ecol[i];
    if (m < M) PART[((int64_t)slice * MP + m) * N + n] = C[i];
  }

}
#endif
