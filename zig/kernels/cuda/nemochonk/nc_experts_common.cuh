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

struct PlanBucketArgs {
  uint32_t pairs;
  uint32_t experts;
  uint32_t I;
  uint32_t L;
  uint32_t b_stride;
  uint32_t verify_mode; // 0 = prefill 3-bucket (16/32/64); 1 = verify (n>=5 -> bucket 0)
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

// Zero-lookup 0-ULP bit-exact E2M1x2 -> BF16x2 via hardware cvt + integer exponent shift (UE8M0 e in [15..252]).
__device__ __forceinline__ uint32_t nc_fp4_byte_to_bf2_hw(uint32_t b, uint32_t e_sub15_sh7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b & 0xFFu), __NV_E2M1);
  const uint32_t h2 = *reinterpret_cast<const uint32_t*>(&hr);
  const uint32_t s = h2 & 0x80008000u;
  const uint32_t m = (h2 & 0x7FFF7FFFu) >> 3;
  const uint32_t nz = ((m >> 10) | (m >> 11)) & 0x00010001u;
  return s | (m + e_sub15_sh7 * nz);
#else
  const float2 f = nc_fp4_pair(b);
  const float sc = nc_e8m0_fp4(static_cast<uint8_t>((e_sub15_sh7 >> 7) + 15u));
  return nc_pack_bf2_u32(f.x * sc, f.y * sc);
#endif
}

__device__ __forceinline__ uint4 nc_fp4_word_to_bf8_hw(uint32_t w, uint32_t e_sub15_sh7) {
  return make_uint4(
      nc_fp4_byte_to_bf2_hw(w & 0xFFu, e_sub15_sh7),
      nc_fp4_byte_to_bf2_hw((w >> 8) & 0xFFu, e_sub15_sh7),
      nc_fp4_byte_to_bf2_hw((w >> 16) & 0xFFu, e_sub15_sh7),
      nc_fp4_byte_to_bf2_hw(w >> 24, e_sub15_sh7));
}

// 0-ULP bit-exact register-only E2M1->BF16 dequant of 32 weights (16B uint4 -> 4 uint4 smem stores).
__device__ __forceinline__ void nc_xp_fp4_dequant32_bf_fast(uint4 q, uint8_t e, __nv_bfloat16* dst_bf) {
  uint4* d4 = reinterpret_cast<uint4*>(dst_bf);
  if (e >= 15u && e <= 252u) {
    const uint32_t eb = (static_cast<uint32_t>(e) - 15u) << 7;
    d4[0] = nc_fp4_word_to_bf8_hw(q.x, eb);
    d4[1] = nc_fp4_word_to_bf8_hw(q.y, eb);
    d4[2] = nc_fp4_word_to_bf8_hw(q.z, eb);
    d4[3] = nc_fp4_word_to_bf8_hw(q.w, eb);
    return;
  }
  const float sc = nc_e8m0_fp4(e);
  uint2* d2 = reinterpret_cast<uint2*>(dst_bf);
  const uint32_t ws[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t w = ws[j];
    const float2 p0 = nc_fp4_pair(w & 0xFFu), p1 = nc_fp4_pair((w >> 8) & 0xFFu);
    const float2 p2 = nc_fp4_pair((w >> 16) & 0xFFu), p3 = nc_fp4_pair(w >> 24);
    d2[j * 2 + 0] = nc_pack_bf4(make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc));
    d2[j * 2 + 1] = nc_pack_bf4(make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc));
  }
}

__device__ __forceinline__ void nc_xp_fp4_dequant16_bf_fast(uint2 q, uint8_t e, __nv_bfloat16* dst_bf) {
  uint4* d4 = reinterpret_cast<uint4*>(dst_bf);
  if (e >= 15u && e <= 252u) {
    const uint32_t eb = (static_cast<uint32_t>(e) - 15u) << 7;
    d4[0] = nc_fp4_word_to_bf8_hw(q.x, eb);
    d4[1] = nc_fp4_word_to_bf8_hw(q.y, eb);
    return;
  }
  const float sc = nc_e8m0_fp4(e);
  uint2* d2 = reinterpret_cast<uint2*>(dst_bf);
  const uint32_t ws[2] = { q.x, q.y };
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t w = ws[j];
    const float2 p0 = nc_fp4_pair(w & 0xFFu), p1 = nc_fp4_pair((w >> 8) & 0xFFu);
    const float2 p2 = nc_fp4_pair((w >> 16) & 0xFFu), p3 = nc_fp4_pair(w >> 24);
    d2[j * 2 + 0] = nc_pack_bf4(make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc));
    d2[j * 2 + 1] = nc_pack_bf4(make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc));
  }
}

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

// 0-ULP bit-exact E2M1->BF16 dequant directly into 3-bit XOR-swizzled 64-bf16 shared row (8 uint4 chunks).
__device__ __forceinline__ void nc_xp_fp4_dequant32_swiz(
    uint4 q, uint8_t e, uint4* row_u4, uint32_t base_c8, uint32_t sw) {
  if (e >= 15u && e <= 252u) {
    const uint32_t eb = (static_cast<uint32_t>(e) - 15u) << 7;
    row_u4[(base_c8 + 0u) ^ sw] = nc_fp4_word_to_bf8_hw(q.x, eb);
    row_u4[(base_c8 + 1u) ^ sw] = nc_fp4_word_to_bf8_hw(q.y, eb);
    row_u4[(base_c8 + 2u) ^ sw] = nc_fp4_word_to_bf8_hw(q.z, eb);
    row_u4[(base_c8 + 3u) ^ sw] = nc_fp4_word_to_bf8_hw(q.w, eb);
    return;
  }
  const float sc = nc_e8m0_fp4(e);
  const uint32_t ws[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t w = ws[j];
    const float2 p0 = nc_fp4_pair(w & 0xFFu), p1 = nc_fp4_pair((w >> 8) & 0xFFu);
    const float2 p2 = nc_fp4_pair((w >> 16) & 0xFFu), p3 = nc_fp4_pair(w >> 24);
    const uint2 lo = nc_pack_bf4(make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc));
    const uint2 hi = nc_pack_bf4(make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc));
    row_u4[(base_c8 + j) ^ sw] = make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}

__device__ __forceinline__ void nc_xp_fp4_dequant16_swiz(
    uint2 q, uint8_t e, uint4* row_u4, uint32_t base_c8, uint32_t sw) {
  if (e >= 15u && e <= 252u) {
    const uint32_t eb = (static_cast<uint32_t>(e) - 15u) << 7;
    row_u4[(base_c8 + 0u) ^ sw] = nc_fp4_word_to_bf8_hw(q.x, eb);
    row_u4[(base_c8 + 1u) ^ sw] = nc_fp4_word_to_bf8_hw(q.y, eb);
    return;
  }
  const float sc = nc_e8m0_fp4(e);
  const uint32_t ws[2] = { q.x, q.y };
#pragma unroll
  for (uint32_t j = 0u; j < 2u; ++j) {
    const uint32_t w = ws[j];
    const float2 p0 = nc_fp4_pair(w & 0xFFu), p1 = nc_fp4_pair((w >> 8) & 0xFFu);
    const float2 p2 = nc_fp4_pair((w >> 16) & 0xFFu), p3 = nc_fp4_pair(w >> 24);
    const uint2 lo = nc_pack_bf4(make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc));
    const uint2 hi = nc_pack_bf4(make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc));
    row_u4[(base_c8 + j) ^ sw] = make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}
