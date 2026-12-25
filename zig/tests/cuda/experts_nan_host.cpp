// The shipped experts.cuh on the host: scalar stand-ins for the CUDA types and intrinsics it names.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define __device__
#define __forceinline__ inline

struct uint4 {
  uint32_t x, y, z, w;
};
struct float2 {
  float x, y;
};
struct __nv_bfloat16 {
  uint16_t bits;
};
struct __nv_bfloat162 {
  __nv_bfloat16 x, y;
};

static float __uint_as_float(uint32_t v) {
  float f;
  memcpy(&f, &v, 4);
  return f;
}
static float __bfloat162float(__nv_bfloat16 v) { return __uint_as_float((uint32_t)v.bits << 16); }
static __nv_bfloat16 __float2bfloat16_rn(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return {(uint16_t)(v != v ? 0x7fff : (u + (((u >> 16) & 1u) + 0x7fffu)) >> 16)};
}
static __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16_rn(a), __float2bfloat16_rn(b)}; }
static __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) {
  return __floats2bfloat162_rn(__bfloat162float(a.x) - __bfloat162float(b.x), __bfloat162float(a.y) - __bfloat162float(b.y));
}
static float2 make_float2(float x, float y) { return {x, y}; }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fmul_rn(float a, float b) { return a * b; }
static float __fdiv_rn(float a, float b) { return a / b; }

namespace tf_common {
static void cp16(void*, const void*) {}
static void cp_commit() {}
static void cp_wait() {}
}  // namespace tf_common
namespace qmm_frag {
static void mma(float (&)[4], uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
}  // namespace qmm_frag

#include "experts.cuh"

// One gate and up sum through the gated pair's epilogue: the bf16 bits both rows hold in every column it writes, or -1.
extern "C" int experts_swiglu_host(float g, float u, float limit) {
  float acc[2][1][NTW][4];
  for (int j = 0; j < NTW; ++j)
    for (int c = 0; c < 4; ++c) acc[0][0][j][c] = g, acc[1][0][j][c] = u;
  uint16_t out[2 * COLS];
  epilogue<2, 2, 1>(acc, 0, out, COLS, 0, 0, 1, true, true, limit);
  for (int row = 0; row < 2; ++row)
    for (int j = 0; j < NTW; ++j)
      for (int c = 0; c < 2; ++c)
        if (out[row * COLS + 8 * j + c] != out[0]) return -1;
  return out[0];
}

// The same arithmetic with the fminf/fmaxf clamps it had, the control.
extern "C" int old_swiglu_host(float g, float u, float limit) {
  const float gv = fminf(bf(g), limit), uv = fminf(fmaxf(bf(u), -limit), limit);
  return __float2bfloat16_rn(bf(gv / (1.f + expf(-gv))) * uv).bits;
}
