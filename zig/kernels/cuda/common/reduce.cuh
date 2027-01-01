// Warp and block reductions, one fixed order each; every lane that calls gets the same total.
#pragma once

#include <math.h>
#include <stdint.h>

#include "common/vec.cuh"

namespace tf_common {

// xor butterfly, offsets 16 down to 1
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ int warp_reduce_max_sm70(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int other = __shfl_xor_sync(mask, v, o);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ unsigned warp_reduce_max_sm70(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned other = __shfl_xor_sync(mask, v, o);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_min_sm70(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int other = __shfl_xor_sync(mask, v, o);
        if (other < v) v = other;
    }
    return v;
}

__device__ __forceinline__ unsigned warp_reduce_min_sm70(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned other = __shfl_xor_sync(mask, v, o);
        if (other < v) v = other;
    }
    return v;
}

#define __reduce_max_sync(mask, v) tf_common::warp_reduce_max_sm70((mask), (v))
#define __reduce_min_sync(mask, v) tf_common::warp_reduce_min_sm70((mask), (v))
#endif

// Tree order: each warp's butterfly, then one more butterfly over the `groups` warp sums (zeros past them).
__device__ __forceinline__ float block_sum_tree(float v, float* scratch, int groups) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    v = warp_sum(lane < groups ? scratch[lane] : 0.0f);
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_max_tree(float v, float* scratch, int groups) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    v = warp_max(lane < groups ? scratch[lane] : -INFINITY);
    __syncthreads();
    return v;
}

// A thread's 8 stored values in order, then the group's 8 lanes in a fixed tree (every lane of the warp calls).
__device__ __forceinline__ float group_sum8(const uint4& packed, bool live) {
    float f[8];
    unpack8(packed, f);
    float s = 0.f;
    if (live)
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __fadd_rn(s, f[i]);
    s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, 4));
    s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, 2));
    return __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, 1));
}

__device__ __forceinline__ float block_sum_serial(float v, float* scratch) {
    v = warp_sum(v);
    const int warps = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < warps; ++w) total = __fadd_rn(total, scratch[w]);
    __syncthreads();
    return total;
}

#ifdef __CUDACC__
__device__ __forceinline__ double block_sum_d_ru(double v, double* smem4) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __dadd_ru(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) smem4[warp] = v;
    __syncthreads();
    double out = 0.0;
    if (threadIdx.x == 0) {
        out = __dadd_ru(__dadd_ru(smem4[0], smem4[1]), __dadd_ru(smem4[2], smem4[3]));
    }
    __syncthreads();
    return out;
}
#endif

__device__ __forceinline__ float rms_scale(float ss, int width, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(width)), eps)));
}

}  // namespace tf_common
