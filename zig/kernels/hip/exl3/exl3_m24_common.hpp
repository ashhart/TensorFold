#pragma once

// Shared EXL3 mul1 trellis decode, Hadamard transform, vectorized I/O, and gfx12 FP16 WMMA helpers.

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace tf {
namespace exl3 {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr float kHadScale = 0.08838834764831845f;  // 1 / sqrt(128), matching exl3.hip and CUDA HAD_SCALE
constexpr float kMul1Scale = 0.00676727294921875f;  // fp16 0x1eee
constexpr float kW8Scale = 4.0f * kMul1Scale;       // 0.027069091796875f
constexpr int kDenBM = 256;
constexpr int kDenLDE = 128 + 4;
constexpr int kDenBand = 4;
constexpr int kW8MaxGroup = 4;

// Prevents the compiler from folding fp32 multiply into fp16 rounding (keeps two roundings, matching exl3.hip).
__device__ __forceinline__ float opaque(float x) {
    asm volatile("" : "+v"(x));
    return x;
}

// Global address-space cast so global loads stay distinct from LDS operations.
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

// Promotes a block-uniform value or device pointer to SGPRs so LLVM keeps scalar addresses out of VGPRs.
__device__ __forceinline__ int uniform_i32(int v) { return __builtin_amdgcn_readfirstlane(v); }

template <typename T>
__device__ __forceinline__ const T* uniform_ptr(const T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    return reinterpret_cast<const T*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}

// Local-only workgroup barrier: orders LDS while keeping L0 cache intact (matches wmma12_step.hpp).
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Round-to-nearest-even BF16 bit pattern (NaN -> 0x7fc0), matching act.hip and CUDA exl3_plan.cuh.
__device__ __forceinline__ uint16_t bf16_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return (v != v) ? static_cast<uint16_t>(0x7fc0u)
                    : static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
}

__device__ __forceinline__ float bf16r(float v) {
    return __uint_as_float(static_cast<uint32_t>(bf16_bits(v)) << 16);
}

// Vectorized load of 4 elements from fp32 (kind 0), fp16 (kind 1), or bf16 (kind 2) into float[4].
__device__ __forceinline__ void load4(const void* ptr, int kind, long long idx, float (&v)[4]) {
    if (kind == 0) {
        const f32x4 u = *gl(reinterpret_cast<const f32x4*>(static_cast<const float*>(ptr) + idx));
        v[0] = u[0]; v[1] = u[1]; v[2] = u[2]; v[3] = u[3];
    } else if (kind == 1) {
        const h4 u = *gl(reinterpret_cast<const h4*>(static_cast<const _Float16*>(ptr) + idx));
        v[0] = static_cast<float>(u[0]); v[1] = static_cast<float>(u[1]);
        v[2] = static_cast<float>(u[2]); v[3] = static_cast<float>(u[3]);
    } else {
        const u32x2 u = *gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(ptr) + idx));
        v[0] = __uint_as_float((u[0] & 0xffffu) << 16);
        v[1] = __uint_as_float(u[0] & 0xffff0000u);
        v[2] = __uint_as_float((u[1] & 0xffffu) << 16);
        v[3] = __uint_as_float(u[1] & 0xffff0000u);
    }
}

// Vectorized load of 4 fp16 scales into float[4].
__device__ __forceinline__ void load4_f16(const __half* ptr, long long idx, float (&v)[4]) {
    const h4 u = *gl(reinterpret_cast<const h4*>(ptr + idx));
    v[0] = static_cast<float>(u[0]); v[1] = static_cast<float>(u[1]);
    v[2] = static_cast<float>(u[2]); v[3] = static_cast<float>(u[3]);
}

// Vectorized store of 4 fp16 values (after opaque rounding).
__device__ __forceinline__ void store4_f16(__half* ptr, long long idx, const float (&v)[4]) {
    const h4 o = {static_cast<_Float16>(__float2half_rn(opaque(v[0]))),
                  static_cast<_Float16>(__float2half_rn(opaque(v[1]))),
                  static_cast<_Float16>(__float2half_rn(opaque(v[2]))),
                  static_cast<_Float16>(__float2half_rn(opaque(v[3])))};
    *reinterpret_cast<h4*>(ptr + idx) = o;
}

// Vectorized store of 4 outputs in fp32 (kind 0), fp16 (kind 1), or bf16 (kind 2).
__device__ __forceinline__ void store4_out(void* ptr, int kind, long long idx, const float (&v)[4]) {
    if (kind == 0) {
        *reinterpret_cast<f32x4*>(static_cast<float*>(ptr) + idx) = f32x4{v[0], v[1], v[2], v[3]};
    } else if (kind == 1) {
        const h4 o = {static_cast<_Float16>(__float2half_rn(v[0])), static_cast<_Float16>(__float2half_rn(v[1])),
                      static_cast<_Float16>(__float2half_rn(v[2])), static_cast<_Float16>(__float2half_rn(v[3]))};
        *reinterpret_cast<h4*>(static_cast<_Float16*>(ptr) + idx) = o;
    } else {
        const uint32_t lo = static_cast<uint32_t>(bf16_bits(v[0])) | (static_cast<uint32_t>(bf16_bits(v[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(bf16_bits(v[2])) | (static_cast<uint32_t>(bf16_bits(v[3])) << 16);
        *reinterpret_cast<u32x2*>(static_cast<uint16_t*>(ptr) + idx) = u32x2{lo, hi};
    }
}

// Unscaled 128-point Walsh-Hadamard transform (4 values/lane, exact butterfly order; DPP/permlane on gfx11/gfx12).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#if defined(__GFX11__) || defined(__GFX12__)
    auto bfly = [&](int mask, auto xchg) {
        const bool neg = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __uint_as_float(xchg(__float_as_uint(v[j])));
            v[j] = neg ? (o - v[j]) : (v[j] + o);
        }
    };
    bfly(1, [](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    bfly(2, [](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    bfly(4, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    bfly(8, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    bfly(16, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
#else
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
#endif
}

// Wave-wide sum using 1-cycle DPP + permlane on gfx11/gfx12.
__device__ __forceinline__ float wave_sum_f32(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m, 32);
#endif
    return v;
}

__device__ __forceinline__ void band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = (b / (kDenBand * cols)) * kDenBand;
    const int in_band = b - first * cols;
    const int height = min(kDenBand, rows - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

}  // namespace exl3
}  // namespace tf
