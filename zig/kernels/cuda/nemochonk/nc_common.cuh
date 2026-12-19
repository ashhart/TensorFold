// NemoChonk (Mistral 5 Nano) shared CUDA helpers: exact BF16, checkpoint OCP MXFP4, FP8 indexer, BF16 MMA.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#include <cuda_fp4.h>
#endif
#include <cstdint>
#include <cmath>
#include "common/qmm_frag.cuh"

__device__ __forceinline__ float nc_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
  return x * nc_sigmoid(x);
}

__device__ __forceinline__ float nc_softplus(float x) {
  return x <= 20.0f ? logf(1.0f + expf(x)) : x;
}

__device__ __forceinline__ float nc_bf16_round(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

// Clamped squared ReLU matching ML5 reference (0-ULP fast-skip on x <= 0 or NaN).
__device__ __forceinline__ float nc_clamped_relu2(float x, float clamp_scale) {
  if (!(x > 0.0f)) return 0.0f;
  const float c = nc_bf16_round(clamp_scale * tanhf(x / clamp_scale));
  return c * c;
}

// Four bf16 values from 8-byte aligned uint2.
__device__ __forceinline__ float4 nc_bf16x4(uint2 w) {
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  const float2 fa = __bfloat1622float2(a);
  const float2 fb = __bfloat1622float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}

__device__ __forceinline__ uint32_t nc_pack_bf2_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint2 nc_pack_bf4(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

__device__ __forceinline__ float4 nc_round_bf4(float4 v) {
  return nc_bf16x4(nc_pack_bf4(v));
}

__device__ __forceinline__ float4 nc_load_bf16x4(const __nv_bfloat16* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return nc_bf16x4(__ldg(reinterpret_cast<const uint2*>(p)));
  }
  return make_float4(
      __bfloat162float(__ldg(p + 0)),
      __bfloat162float(__ldg(p + 1)),
      __bfloat162float(__ldg(p + 2)),
      __bfloat162float(__ldg(p + 3)));
}

__device__ __forceinline__ uint2 nc_load_bf4_u2(const __nv_bfloat16* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return __ldg(reinterpret_cast<const uint2*>(p));
  }
  const uint16_t u0 = __ldg(reinterpret_cast<const uint16_t*>(p + 0));
  const uint16_t u1 = __ldg(reinterpret_cast<const uint16_t*>(p + 1));
  const uint16_t u2 = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
  const uint16_t u3 = __ldg(reinterpret_cast<const uint16_t*>(p + 3));
  return make_uint2(uint32_t(u0) | (uint32_t(u1) << 16), uint32_t(u2) | (uint32_t(u3) << 16));
}

__device__ __forceinline__ float nc_dot4(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

// Warp reductions (full 32-lane mask).
__device__ __forceinline__ float nc_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ float nc_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  return v;
}

__device__ __forceinline__ float nc_tree8(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  return v;
}

__device__ __forceinline__ float nc_tree16(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  return v;
}

__device__ __forceinline__ uint32_t nc_warp_excl_scan_u32(uint32_t x, uint32_t lane) {
  uint32_t v = x;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += up;
  }
  return v - x;
}

__device__ __forceinline__ uint32_t nc_warp_max_u32(uint32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ uint32_t nc_warp_min_u32(uint32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o < v) v = o;
  }
  return v;
}

// UE8M0 scale 2^(e-127) as float32.
__device__ __forceinline__ float nc_e8m0(uint8_t e) {
  if (e == 255u) return nanf("");
  return __uint_as_float(e == 0u ? 0x00400000u : (uint32_t(e) << 23));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
// Native Blackwell SM120/SM121 hardware E2M1x2 -> half2 decode for checkpoint MXFP4 experts.
__device__ __forceinline__ float2 nc_fp4_pair(uint32_t b) {
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b & 0xFFu), __NV_E2M1);
  const __half2 h2(hr);
  return __half22float2(h2);
}

__device__ __forceinline__ float nc_e8m0_fp4(uint8_t e) {
  return nc_e8m0(e);
}
#else
// Two OCP E2M1 FP4 codes of a byte as half2 scaled by 2^-14 (low nibble first = even index).
__device__ __forceinline__ float2 nc_fp4_pair(uint32_t b) {
  const uint32_t mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint32_t signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  const uint32_t bits = mags | signs;
  return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

// UE8M0 scale 2^(e-127) * 2^14 undoing nc_fp4_pair's 2^-14 factor.
__device__ __forceinline__ float nc_e8m0_fp4(uint8_t e) {
  if (e == 255u) return nanf("");
  if (e == 0u) return __uint_as_float(14u << 23) * __uint_as_float(0x00400000u);
  return __uint_as_float((uint32_t(e) + 14u) << 23);
}
#endif

// Two E4M3FN bytes at positions 0 and 2 of word as half2 scaled by 2^-8 (checkpoint DSA FP8 indexer).
__device__ __forceinline__ float2 nc_e4m3_f2(uint32_t word) {
  const uint32_t bits = ((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8);
  return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

__device__ __forceinline__ float4 nc_e4m3x4(uint32_t word, float sc256) {
  const float2 a = nc_e4m3_f2(word);
  const float2 b = nc_e4m3_f2(word >> 8);
  return make_float4(a.x * sc256, b.x * sc256, a.y * sc256, b.y * sc256);
}

// Quantize finite float x (scaled into [-448, 448]) to OCP E4M3FN byte for checkpoint DSA FP8 indexer.
__device__ __forceinline__ uint8_t nc_fp8_quant(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t mag = bits & 0x7FFFFFFFu;
  const float ax = __uint_as_float(mag);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.015625f) {
    const uint32_t m = static_cast<uint32_t>(rintf(ax * 512.0f));
    return static_cast<uint8_t>(sign | (m < 8u ? m : 8u));
  }
  const uint32_t exp = (mag >> 23) & 0xFFu;
  const uint32_t r = (mag >> 20) & 7u;
  const uint32_t rem = mag & 0xFFFFFu;
  const uint32_t up = (rem > 0x80000u || (rem == 0x80000u && (r & 1u) != 0u)) ? 1u : 0u;
  const uint32_t code = ((exp - 120u) << 3) + r + up;
  return static_cast<uint8_t>(sign | (code < 0x7Eu ? code : 0x7Eu));
}

// Upward power-of-two UE8M0 exponent from amax / 448 for checkpoint DSA FP8 indexer.
__device__ __forceinline__ uint8_t nc_amax_to_e8m0(float amax) {
  const float s = amax * (1.0f / 448.0f);
  if (s <= 0.0f) return 0u;
  const uint32_t bits = __float_as_uint(s);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t round_up = (mant != 0u && (exp != 0u || mant > 0x400000u)) ? 1u : 0u;
  const uint32_t res = exp + round_up;
  return static_cast<uint8_t>(res < 254u ? res : 254u);
}

// BF16 Tensor Core MMA m16n8k16: D[16,8] += A[16,16] * B_T[8,16]^T (FP32 accumulators).
__device__ __forceinline__ void nc_mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  qmm_frag::mma(d, a0, a1, a2, a3, b0, b1);
}
