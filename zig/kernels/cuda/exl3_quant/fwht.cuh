// Batched 128-point normalized Sylvester Hadamard transforms for EXL3 quantization (in-place or out-of-place).
#pragma once

#include "common.cuh"

__device__ __forceinline__ float tf_exl3q_pre_scale(float v, const float* scale, uint32_t idx, uint32_t mode) {
    if (mode == 1u) return v * scale[idx];
    if (mode == 2u) {
        const float s = scale[idx];
        return (s != 0.0f) ? (v / s) : 0.0f;
    }
    return v;
}

__device__ __forceinline__ float tf_exl3q_post_scale(float v, const float* scale, uint32_t idx, uint32_t mode) {
    return (mode == 3u) ? (v * scale[idx]) : v;
}

// Batched 128-pt FWHT along columns (stride 1). Grid: (N / 128, K, 1), Block: (32, 1, 1). Safe in-place.
extern "C" __global__ void __launch_bounds__(32) tf_exl3q_fwht_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ scale,
    TfExl3qFwhtArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t base = blockIdx.x * 128u;
    if (row >= a.k || base + 128u > a.n) return;
    const uint64_t row_off = static_cast<uint64_t>(row) * static_cast<uint64_t>(a.n);
    float v[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t col = base + lane + 32u * j;
        v[j] = tf_exl3q_pre_scale(src[row_off + col], scale, col, a.scale_mode);
    }
    tf_exl3q_hadamard(v, lane);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t col = base + lane + 32u * j;
        dst[row_off + col] = tf_exl3q_post_scale(v[j] * TF_EXL3Q_INV_SQRT128, scale, col, a.scale_mode);
    }
}

// Batched 128-pt FWHT along rows (stride N), 128x32 tile. Grid: ((N + 31) / 32, K / 128, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_fwht_cols(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ scale,
    TfExl3qFwhtArgs a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sg = threadIdx.x >> 5;
    const uint32_t col_base = blockIdx.x * 32u;
    const uint32_t row_base = blockIdx.y * 128u;
    if (row_base + 128u > a.k || col_base >= a.n) return;

    __shared__ float tile[32][129];
    const uint32_t col = col_base + lane;
    const bool col_ok = col < a.n;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t r = sg + i * 8u;
        float val = col_ok ? src[static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(a.n) + col] : 0.0f;
        val = tf_exl3q_pre_scale(val, scale, row_base + r, a.scale_mode);
        tile[lane][r] = val;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t cc = sg + m * 8u;
        if (col_base + cc < a.n) {
            float v[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) v[j] = tile[cc][lane + 32u * j];
            tf_exl3q_hadamard(v, lane);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t r = lane + 32u * j;
                tile[cc][r] = tf_exl3q_post_scale(v[j] * TF_EXL3Q_INV_SQRT128, scale, row_base + r, a.scale_mode);
            }
        }
    }
    __syncthreads();

    if (col_ok) {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t r = sg + i * 8u;
            dst[static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(a.n) + col] = tile[lane][r];
        }
    }
}
