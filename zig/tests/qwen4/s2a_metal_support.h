// Host primitives for source-derived router parity against the existing projection bodies.
#include "coupled_metal_support.h"
namespace q4cv_rt {
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using float4 = float __attribute__((ext_vector_type(4)));
template <class T> float4 unpack(T words) {
  float4 out;
  for (uint i = 0; i < 4; ++i) out[i] = as_type<float>(((words[i / 2] >> (16 * (i % 2))) & 0xffffu) << 16);
  return out;
}
inline float dot(float4 a, float4 b) {
  return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]);
}
inline float simd_sum(float x) {
  for (ushort off = 16; off; off >>= 1) x = x + simd_shuffle_xor(x, off);
  return x;
}
template <class T> T simd_shuffle(T x, ushort lane) {
  return simd_shuffle_xor(x, ushort(here.lane ^ lane));
}
namespace metal {
namespace precise { inline float exp(float x) { return math_exp(x); } }
inline float abs(float x) { return fabsf(x); }
}
}
