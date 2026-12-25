// Host stand-ins for the Metal names the megakernel uses, and one threadgroup's 32 lanes on one thread.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace fm_host {
namespace metal {}
using uint = unsigned;
using ushort = uint16_t;
using ulong = uint64_t;

template <class To, class From> To as_type(From from) {
  static_assert(sizeof(To) == sizeof(From));
  To to;
  memcpy(&to, &from, sizeof(To));
  return to;
}

// Converts from float as Metal does: ties to even, and a NaN stays one.
struct bfloat {
  uint16_t bits;
  bfloat() = default;
  explicit bfloat(float v) {
    const uint u = as_type<uint>(v);
    bits = v != v ? uint16_t((u >> 16) | 0x40u) : uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  }
  operator float() const { return as_type<float>(uint(bits) << 16); }
};
static_assert(sizeof(bfloat) == 2);

struct uint2 {
  uint x, y;
};

struct uint4 {
  uint v[4];
  explicit uint4(uint a) : v{a, a, a, a} {}
  uint4(uint a, uint b, uint c, uint d) : v{a, b, c, d} {}
};
inline uint4 operator<<(uint4 a, uint n) { return {a.v[0] << n, a.v[1] << n, a.v[2] << n, a.v[3] << n}; }
inline uint4 operator>>(uint4 a, uint n) { return {a.v[0] >> n, a.v[1] >> n, a.v[2] >> n, a.v[3] >> n}; }
inline uint4 operator&(uint4 a, uint m) { return {a.v[0] & m, a.v[1] & m, a.v[2] & m, a.v[3] & m}; }

struct float4 {
  float v[4];
  float4() = default;
  explicit float4(float a) : v{a, a, a, a} {}
  explicit float4(uint4 u) : v{float(u.v[0]), float(u.v[1]), float(u.v[2]), float(u.v[3])} {}
  float4(float a, float b, float c, float d) : v{a, b, c, d} {}
  float& operator[](uint i) { return v[i]; }
};
inline float4& operator+=(float4& a, float4 b) {
  for (uint i = 0; i < 4u; ++i) a.v[i] += b.v[i];
  return a;
}

inline float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline float4 fma(float4 a, float4 b, float4 c) {
  for (uint i = 0; i < 4u; ++i) a.v[i] = fma(a.v[i], b.v[i], c.v[i]);
  return a;
}
inline float fabs(float v) { return __builtin_fabsf(v); }
inline float min(float a, float b) { return a != a || b < a ? b : a; }
inline uint min(uint a, uint b) { return b < a ? b : a; }
namespace precise {
inline float divide(float a, float b) { return a / b; }
inline float sqrt(float v) { return __builtin_sqrtf(v); }
}  // namespace precise

// A buffer argument: it becomes whatever pointer the kernel's parameter asks for.
struct Slot {
  void* data;
  template <class T> operator T*() const { return static_cast<T*>(data); }
};

constexpr uint kLanes = 32, kShuffles = 256;

// What every lane sent to every shuffle, on this pass over the lanes and on the one before.
struct Group {
  unsigned char sent[2][kShuffles][kLanes][16];
  uint pass, lane, shuffle, shuffles;
};
inline Group group;

template <class T> T simd_shuffle_xor(T v, ushort mask) {
  static_assert(sizeof(T) <= 16);
  if (group.shuffle == kShuffles) abort();
  const uint at = group.shuffle++;
  memcpy(group.sent[group.pass & 1u][at][group.lane], &v, sizeof(T));
  memcpy(&v, group.sent[~group.pass & 1u][at][group.lane ^ mask], sizeof(T));
  return v;
}

// Runs the lanes in turn, shuffles answered from the pass before, until nothing sent changes: each answer is real.
template <class F> void run_group(F lane_body) {
  memset(&group, 0, sizeof(group));
  for (;; ++group.pass) {
    for (group.lane = 0; group.lane < kLanes; ++group.lane) {
      group.shuffle = 0;
      lane_body(group.lane);
      if (group.lane == 0) group.shuffles = group.shuffle;
      if (group.shuffle != group.shuffles) abort();
    }
    if (memcmp(group.sent[0], group.sent[1], sizeof(group.sent[0][0]) * group.shuffles) == 0) return;
    if (group.pass > kShuffles) abort();
  }
}
}  // namespace fm_host
