#pragma once
// NemoChonk dense projections on CUDA SM12.1: GPU weight packers: MXFP8, MXFP4, Affine Q4G32 (5.0bpw), Q4G64
#include "nc_common.cuh"

struct DenseArgs {
  uint32_t K;
  uint32_t N;
  uint32_t rows;
  uint32_t x_stride;
  uint32_t y_stride;
  float clamp_scale;
};

struct GateDownArgs {
  uint32_t K;
  uint32_t N_gate; // 512
  uint32_t N_down; // 768
  uint32_t rows;
};

struct PackArgs {
  uint32_t K;
  uint32_t N;
  uint32_t dst_row_off;
  uint32_t has_qscale;
};

template <typename OutT>
__device__ __forceinline__ OutT nc_cast_out(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 nc_cast_out<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ float nc_cast_out<float>(float v) { return v; }
