// Shared Volta (sm_70) FP16 tensor-core (mma.m8n8k4) and exact BF16->FP16 power-of-two scaling helpers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_volta {

// Exact BF16 bit pattern to FP32.
__device__ __forceinline__ float bf2f(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) {
    return __uint_as_float(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&v)) << 16);
}

// Power-of-two exponent so finite nonzero amax lands in [2^14, 2^15) and 2^e stays a normal FP32 value.
__device__ __forceinline__ int row_exponent(float amax) {
    if (!(amax > 0.0f) || !isfinite(amax)) return 0;
    const int e = ilogbf(amax) - 14;
    return e < -126 ? -126 : (e > 112 ? 112 : e);
}

// Block-wide max reduction across warps into every thread (`red` holds one float per warp).
__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const int nw = static_cast<int>(blockDim.x >> 5);
    v = red[0];
    for (int w = 1; w < nw; ++w) v = fmaxf(v, red[w]);
    return v;
}

// Volta mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32; traps if accidentally entered on non-Volta targets.
__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

// Eight 4-bit unsigned nibbles -> eight exact FP16 values [0..15] in input order (k0,k1),(k2,k3),(k4,k5),(k6,k7).
__device__ __forceinline__ uint4 unpack8_q(uint32_t w) {
    const uint32_t magic = 0x64006400u;
    const __half2 k1024 = __halves2half2(__ushort_as_half(0x6400), __ushort_as_half(0x6400));
    __half2 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = ((w >> (4 * j)) & 0x000F000Fu) | magic;
        v[j] = __hsub2(*reinterpret_cast<const __half2*>(&u), k1024);
    }
    const __half2 o[4] = {
        __lows2half2(v[0], v[1]),
        __lows2half2(v[2], v[3]),
        __highs2half2(v[0], v[1]),
        __highs2half2(v[2], v[3]),
    };
    return *reinterpret_cast<const uint4*>(o);
}

// Convert two BF16 values scaled by 2^-e to one packed __half2 word.
__device__ __forceinline__ uint32_t bf2_to_h2_scaled(uint32_t bf2, int neg_e) {
    const float f0 = ldexpf(bf2f(static_cast<uint16_t>(bf2 & 0xFFFFu)), neg_e);
    const float f1 = ldexpf(bf2f(static_cast<uint16_t>(bf2 >> 16)), neg_e);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// XOR-swizzled 16-byte chunk offset for 256-half (512-byte) rows: avoids shared-memory bank conflicts.
__device__ __forceinline__ int swz256(int row, int chunk8) {
    return row * 32 + (chunk8 ^ ((row & 7) << 2));
}

}  // namespace tf_volta
