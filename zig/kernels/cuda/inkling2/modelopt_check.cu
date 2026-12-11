// Exhaustive check of the shipped NVFP4 decode() against main's arithmetic at 4c379f9f2, with planted failing arms.
#include <cuda_bf16.h>
#include <stdint.h>
#include "modelopt_decode.cuh"

namespace ink2c {

// main's NVFP4 decode at 4c379f9f2, verbatim: branching e2m1, e4m3, two scalar BF16 conversions, ordered multiplies.
__device__ __forceinline__ float e2m1(uint32_t n) {
  const uint32_t s = (n & 8) ? 0x80000000u : 0;
  const uint32_t e = (n >> 1) & 3, m = n & 1;
  if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0));
  return __uint_as_float(s | ((e + 126) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3(uint32_t n) {
  const uint32_t s = (n & 128) ? 0x80000000u : 0;
  const uint32_t e = (n >> 3) & 15, m = n & 7;
  if (e == 15 && m == 7) return __uint_as_float(s | 0x7fc00000u);
  if (!e) return (s ? -1.f : 1.f) * (float)m * 0.001953125f;
  return __uint_as_float(s | ((e + 120) << 23) | (m << 20));
}

__device__ __forceinline__ uint32_t pair(float lo, float hi) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(lo)) | (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16;
}

__device__ __forceinline__ uint4 reference(const ink2o::Raw& r, float outer) {
  float v[8];
  const float s0 = e4m3(r.sc & 255), s1 = e4m3(r.sc >> 8);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __fmul_rn(__fmul_rn(e2m1((r.lo >> (4 * i)) & 15), s0), outer);
    v[4 + i] = __fmul_rn(__fmul_rn(e2m1((r.hi >> (4 * i)) & 15), s1), outer);
  }
  return make_uint4(pair(v[0], v[1]), pair(v[2], v[3]), pair(v[4], v[5]), pair(v[6], v[7]));
}

// The shipped e2m1_at with its multiply flushed to zero, as an -ftz build of __fmul_rn would emit.
__device__ __forceinline__ float e2m1_ftz(uint32_t r, int i) {
  const uint32_t x = r << (22 - 4 * i);
  const float placed = __uint_as_float((x & 0x01C00000u) | ((x << 6) & 0x80000000u));
  float v;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(v) : "f"(placed), "f"(0x1p126f));
  return v;
}

enum Arm { kShipped = 0, kFactored = 1, kPremultiplied = 2, kFtz = 3 };

// Arm 0 is the shipped decode(); arms 1-3 are planted faults that the check must count as mismatches.
__device__ __forceinline__ uint4 candidate(int arm, const ink2o::Raw& r, float outer) {
  ink2o::Weight w{};
  w.format = 0;
  if (arm == kShipped) return ink2o::decode(w, r, outer);
  float v[8];
  const float s0 = ink2o::e4m3(r.sc & 255), s1 = ink2o::e4m3(r.sc >> 8);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = ink2o::e2m1_at(r.lo, i), b = ink2o::e2m1_at(r.hi, i);
    if (arm == kFactored) {  // scales left for after the dot product: the fragment holds bare codes
      v[i] = a;
      v[4 + i] = b;
    } else if (arm == kPremultiplied) {  // s0 * outer once per group, then one multiply per weight
      v[i] = __fmul_rn(a, __fmul_rn(s0, outer));
      v[4 + i] = __fmul_rn(b, __fmul_rn(s1, outer));
    } else {
      v[i] = __fmul_rn(__fmul_rn(e2m1_ftz(r.lo, i), s0), outer);
      v[4 + i] = __fmul_rn(__fmul_rn(e2m1_ftz(r.hi, i), s1), outer);
    }
  }
  return make_uint4(ink2o::pair(v[0], v[1]), ink2o::pair(v[2], v[3]), ink2o::pair(v[4], v[5]), ink2o::pair(v[6], v[7]));
}

}  // namespace ink2c

// Every code word (hi = an odd multiple, a bijection) x scale byte (s1 = 255 - s0) x outer: counts differing pairs.
extern "C" __global__ void tf_ink2_unpack_check(const float* outers, int arm, unsigned long long* counts) {
  const uint32_t s0 = blockIdx.x, s1 = 255 - s0;
  const float outer = outers[blockIdx.y];
  unsigned long long bad = 0, seen = 0;
  for (uint32_t word = threadIdx.x; word < 65536; word += blockDim.x) {
    const ink2o::Raw r{word, (word * 40503u) & 0xffffu, s0 | s1 << 8};
    const uint4 got = ink2c::candidate(arm, r, outer), want = ink2c::reference(r, outer);
    bad += (got.x != want.x) + (got.y != want.y) + (got.z != want.z) + (got.w != want.w);
    seen += 4;
  }
  atomicAdd(counts, bad);
  atomicAdd(counts + 1, seen);
}

// Literal edges through the shipped decode(): -0, 6 x 448, BF16 ties and both FTZ-sensitive cells, unflushed.
extern "C" __global__ void tf_ink2_unpack_edges(uint32_t* out) {
  ink2o::Weight w{};
  w.format = 0;
  const uint32_t one = 0x38;  // e4m3 1.0
  out[0] = ink2o::decode(w, ink2o::Raw{0x8, 0x0, one | one << 8}, 1.0f).x;              // -0 then +0
  out[1] = ink2o::decode(w, ink2o::Raw{0x7, 0xF, 0x7E | 0x7Eu << 8}, 1.0f).x;           // 6 x 448 = 2688
  out[2] = ink2o::decode(w, ink2o::Raw{0x2, 0x0, one | one << 8}, 1.0f + 0x1p-8f).x;     // tie to even: 1.0
  out[3] = ink2o::decode(w, ink2o::Raw{0x2, 0x0, one | one << 8}, 1.0f + 3 * 0x1p-8f).x;  // tie up: 1 + 2^-6
  out[4] = ink2o::decode(w, ink2o::Raw{0x1, 0x9, one | one << 8}, 0x1p-126f).x;          // 2^-127: 0x0040
  out[5] = ink2o::decode(w, ink2o::Raw{0x1, 0x9, one | one << 8}, 0x1p-126f).z;          // -2^-127: 0x8040
  out[6] = ink2o::decode(w, ink2o::Raw{0x1, 0x9, 0x08 | 0x08u << 8}, 0x1p-126f).x;       // 2^-133: 0x0001
  out[7] = ink2o::decode(w, ink2o::Raw{0x1, 0x9, 0x08 | 0x08u << 8}, 0x1p-126f).z;       // -2^-133: 0x8001
}
