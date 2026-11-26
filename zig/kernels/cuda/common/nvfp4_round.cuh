// NVFP4 round trip of 16 fp32 values, as core/nvfp4_round.zig (Kolibri 1.1's reference, transformers L45-58).
#pragma once
#include <cuda_fp8.h>
#include <math.h>

namespace tf_fp4 {

// A group's scale: amax / 6 (fp32), clamped to [2^-9, 448], to e4m3 by nearest, ties to even (a NaN amax: NaN).
__device__ __forceinline__ float scale_of(float amax) {
  if (amax != amax) return amax;
  const float s = fminf(fmaxf(__fdiv_rn(amax, 6.0f), 1.0f / 512.0f), 448.0f);
  return float(__nv_fp8_e4m3(s));
}

// One value under its group's scale: x / s (fp32), the nearest e2m1 magnitude (ties to even, at most 6), times s.
__device__ __forceinline__ float round_value(float x, float s) {
  const float q = __fdiv_rn(x, s);
  const float m = fminf(fabsf(q), 6.0f);
  const float step = m < 2.0f ? 0.5f : (m < 4.0f ? 1.0f : 2.0f);
  return __fmul_rn(copysignf(__fmul_rn(rintf(__fdiv_rn(m, step)), step), q), s);
}

}  // namespace tf_fp4
