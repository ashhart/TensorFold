// The shipped glm_swiglu.cuh on the host: scalar stand-ins for the CUDA intrinsics and Triton ops it names.
#include <math.h>
#include <stdint.h>
#include <string.h>
#define __device__
#define __forceinline__ inline

static float __shfl_xor_sync(unsigned, float v, int) { return v; }
static float __fmul_rn(float a, float b) { return a * b; }

namespace glm_triton {
// Round to nearest even bf16 and back; a NaN stays a quiet NaN of its sign.
static float rbf(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  const bool nan = (u & 0x7fffffffu) > 0x7f800000u;
  u = (nan ? u | 0x00400000u : u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  memcpy(&v, &u, 4);
  return v;
}
static float div_full(float a, float b) { return a / b; }
static float exp_approx(float x) { return expf(x); }
}  // namespace glm_triton

#include "glm_swiglu.cuh"

// One gate and up through swiglu1, GLM's order (after 0) or Ling's (after 1): the float the kernels store as bf16.
extern "C" float glm_swiglu_host(int after, float g, float u, float limit) {
  return after ? glm_moe::swiglu1<true>(g, u, limit) : glm_moe::swiglu1<false>(g, u, limit);
}

// GLM's order with the fminf/fmaxf clamps it had, the control.
extern "C" float old_glm_swiglu_host(float g, float u, float limit) {
  g = fminf(g, limit);
  u = fminf(fmaxf(u, 0.0f - limit), limit);
  const float s = glm_triton::rbf(glm_triton::div_full(g, glm_triton::exp_approx(0.0f - g) + 1.0f));
  return glm_triton::rbf(__fmul_rn(u, s));
}
