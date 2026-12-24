// Test-only image: GLM's and Ling's SwiGLU clamp orders, then GLM's behind the fminf/fmaxf clamps it had.
#include "glm_swiglu.cuh"

// OUT[3 i]: GLM's order, Ling's order, GLM's order on a gate and up already through the old clamps.
extern "C" __global__ void tf_ctl_glm_swiglu(const float* __restrict__ G, const float* __restrict__ U,
                                             float* __restrict__ OUT, float lim, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = G[i], u = U[i];
  float* o = OUT + 3 * i;
  o[0] = glm_moe::swiglu1<false>(g, u, lim);
  o[1] = glm_moe::swiglu1<true>(g, u, lim);
  o[2] = glm_moe::swiglu1<false>(fminf(g, lim), fminf(fmaxf(u, 0.0f - lim), lim), lim);
}
