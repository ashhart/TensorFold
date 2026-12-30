// Full GLM's cache rows in fewer bits: a latent row as two TFQ v6 tiles and an int8 roped key, and int8 index keys.
#pragma once
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace tf_kvt {

// A row's bytes: a 4.5-bit tile's words for each 256 latent values, 64 int8 rotary codes, an fp32 scale for each part.
constexpr int LATENT = 512, TILE = 256, ROPE = 64, RATE_X2 = 9, WORDS = 4 * RATE_X2;
constexpr int AT_ROPE = LATENT / TILE * WORDS * 4, AT_SCALE = AT_ROPE + ROPE, ROW = AT_SCALE + 8;
static_assert(ROW == 360 && ROW % 8 == 0 && AT_ROPE % 8 == 0, "rows are copied eight bytes at a time");
// An index key's bytes: 128 int8 codes, then its fp32 scale.
constexpr int KEY = 128, KEY_ROW = KEY + 4;

// |x|'s bits, which order as the magnitudes do: an infinity above every number, a NaN above both.
__device__ __forceinline__ uint32_t magnitude(float x) { return __float_as_uint(x) & 0x7fffffffu; }
// The least power of two s from 2^-125 on with |x| / s <= 128, as fp32's exponent field; 255 where one x is no number.
__device__ __forceinline__ uint32_t scale_field(uint32_t top) {
  const int f = (int)(top >> 23) + ((top & 0x7fffffu) != 0u) - 7;
  return top == 0u ? 128u : top >= 0x7f800000u ? 255u : (uint32_t)(f < 2 ? 2 : f);
}
// The scale a field stands for: NaN for 255, so that all the values it holds for read back as NaN.
__device__ __forceinline__ float scale_of(uint32_t field) { return field == 255u ? NAN : __uint_as_float(field << 23); }
__device__ __forceinline__ float inverse_of(uint32_t field) { return __uint_as_float((254u - field) << 23); }

// A value's code, nearest even; and eight codes times s as bf16 pairs, exact.
__device__ __forceinline__ uint32_t code(float x, float inv) {
  return (uint32_t)(int)fminf(fmaxf(rintf(x * inv), -127.0f), 127.0f) & 0xffu;
}
__device__ __forceinline__ uint32_t pair(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void eight(const unsigned char* codes, float s, uint32_t* out) {
  for (int j = 0; j < 4; ++j) out[j] = pair((float)(signed char)codes[2 * j] * s, (float)(signed char)codes[2 * j + 1] * s);
}

}  // namespace tf_kvt
