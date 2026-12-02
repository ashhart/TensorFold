// bfloat16 for the host emulation: the scalar, its packed pair and the pair's conversions, with the float2 they fill.
#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t x; };
struct alignas(4) __nv_bfloat162 { __nv_bfloat16 x, y; };
struct float2 { float x, y; };
inline float __bfloat162float(__nv_bfloat16 v) {
  const uint32_t b = (uint32_t)v.x << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return {(uint16_t)((b + 0x7FFF + ((b >> 16) & 1)) >> 16)};
}
// The packed pair's two exact widenings and its pair rounding, as common/vec.cuh takes them.
inline float2 __bfloat1622float2(__nv_bfloat162 v) { return {__bfloat162float(v.x), __bfloat162float(v.y)}; }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return {__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
}
