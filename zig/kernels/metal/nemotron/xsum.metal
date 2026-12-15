// Shared Nemotron lane-QMM xsum template for K in {2688, 3712, 4096, 5376}.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
typedef half float16_t;

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
template <int K>
[[kernel]] void nemotron_lane_qmm_xsum(
  const device bfloat16_t* X [[buffer(0)]],
  const device int32_t* mdims [[buffer(1)]],
  device float* XS [[buffer(2)]],
  uint3 thread_position_in_grid [[thread_position_in_grid]]) {
  constexpr int GS = 64;

  const int M = mdims[0], MP = mdims[1];
  const uint m = thread_position_in_grid.y;
  const uint g = thread_position_in_grid.x;
  if (g >= K / GS || int(m) >= MP) return;
  float acc = 0.0f;
  if (int(m) < M) for (int i = 0; i < GS; i++) acc += float(X[m * K + g * GS + i]);
  XS[g * MP + m] = acc;

}
