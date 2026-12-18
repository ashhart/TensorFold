#pragma once
// NemoChonk 2-matrix MXFP4 routed experts (w1 [4096, 768] + clamped_relu2(16.0) + w2 [768, 4096]) on CUDA SM12.1.
#include "nc_common.cuh"

struct ExpertPtrs {
  const uint8_t* w1p;
  const uint8_t* w1s;
  const uint8_t* w2p;
  const uint8_t* w2s;
};

struct PlanArgs {
  uint32_t pairs;
  uint32_t experts;
  uint32_t I;
  uint32_t L;
};

struct XpArgs {
  uint32_t K;
  uint32_t N;
  uint32_t topk;
  uint32_t rows;
  float clamp_scale;
};

static constexpr uint32_t NOWHERE = 0xFFFFFFFFu;
static constexpr uint32_t XP_TM = 32u;

__device__ __forceinline__ float nc_fp4_dot8(uint32_t word, float4 xa, float4 xb, float acc) {
  const float2 f0 = nc_fp4_pair(word & 0xFFu);
  const float2 f1 = nc_fp4_pair((word >> 8) & 0xFFu);
  const float2 f2 = nc_fp4_pair((word >> 16) & 0xFFu);
  const float2 f3 = nc_fp4_pair(word >> 24);
  acc = fmaf(xa.x, f0.x, acc); acc = fmaf(xa.y, f0.y, acc);
  acc = fmaf(xa.z, f1.x, acc); acc = fmaf(xa.w, f1.y, acc);
  acc = fmaf(xb.x, f2.x, acc); acc = fmaf(xb.y, f2.y, acc);
  acc = fmaf(xb.z, f3.x, acc); acc = fmaf(xb.w, f3.y, acc);
  return acc;
}

template <int RN>
__device__ __forceinline__ void nc_fp4_dot8_rn(
    uint32_t word, const __nv_bfloat16* const (&xp)[RN], uint32_t k_off, float (&grp)[RN]) {
  const float2 f0 = nc_fp4_pair(word & 0xFFu);
  const float2 f1 = nc_fp4_pair((word >> 8) & 0xFFu);
  const float2 f2 = nc_fp4_pair((word >> 16) & 0xFFu);
  const float2 f3 = nc_fp4_pair(word >> 24);
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp[r] + k_off));
    const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 xb = nc_bf16x4(make_uint2(xv.z, xv.w));
    float g = grp[r];
    g = fmaf(xa.x, f0.x, g); g = fmaf(xa.y, f0.y, g);
    g = fmaf(xa.z, f1.x, g); g = fmaf(xa.w, f1.y, g);
    g = fmaf(xb.x, f2.x, g); g = fmaf(xb.y, f2.y, g);
    g = fmaf(xb.z, f3.x, g); g = fmaf(xb.w, f3.y, g);
    grp[r] = g;
  }
}
