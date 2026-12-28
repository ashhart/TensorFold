#pragma once
// Shared helpers for SiOQ v0.9.8 HI6, FWHT-128 quantization, and PTX tensor ops.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/cp_async.cuh"
#include "common/int8_mma.cuh"

namespace tf_sioq_v098 {

static __device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ uint32_t hi6_lut64_pack4_ldg(
    const int8_t* __restrict__ lut64, uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >> 0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >> 4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >> 8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    return ((uint32_t)(uint8_t)__ldg(lut64 + u0))
         | ((uint32_t)(uint8_t)__ldg(lut64 + u1) << 8u)
         | ((uint32_t)(uint8_t)__ldg(lut64 + u2) << 16u)
         | ((uint32_t)(uint8_t)__ldg(lut64 + u3) << 24u);
}

static __device__ __forceinline__ uint32_t hi6_unif_pack4(uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >> 0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >> 4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >> 8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

template <bool USE_LUT64>
static __device__ __forceinline__ uint32_t hi6_pack4(
    const int8_t* __restrict__ lut64, uint32_t lo16, uint32_t h8) {
    if constexpr (USE_LUT64) {
        return hi6_lut64_pack4_ldg(lut64, lo16, h8);
    } else {
        (void)lut64;
        return hi6_unif_pack4(lo16, h8);
    }
}

static __device__ __forceinline__ void store_out_elem(void* out_C, size_t idx, float v, bool bf16_out) {
    if (bf16_out) {
        reinterpret_cast<__nv_bfloat16*>(out_C)[idx] = __float2bfloat16_rn(v);
    } else {
        reinterpret_cast<float*>(out_C)[idx] = v;
    }
}

static __device__ __forceinline__ void fwht128_exact_simd4(float4& v, uint32_t lane) {
    { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
    { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
    { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
    { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
#pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float px = __shfl_xor_sync(0xFFFFFFFFu, v.x, (int)m);
        const float py = __shfl_xor_sync(0xFFFFFFFFu, v.y, (int)m);
        const float pz = __shfl_xor_sync(0xFFFFFFFFu, v.z, (int)m);
        const float pw = __shfl_xor_sync(0xFFFFFFFFu, v.w, (int)m);
        v.x = hi ? (px - v.x) : (v.x + px);
        v.y = hi ? (py - v.y) : (v.y + py);
        v.z = hi ? (pz - v.z) : (v.z + pz);
        v.w = hi ? (pw - v.w) : (v.w + pw);
    }
    constexpr float inv_sqrt128 = 0.088388347648318443f;
    v.x *= inv_sqrt128;
    v.y *= inv_sqrt128;
    v.z *= inv_sqrt128;
    v.w *= inv_sqrt128;
}

static __device__ __forceinline__ float4 load_x_f4(const void* x_row, uint32_t off, bool x_is_f32) {
    if (x_is_f32) {
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_row) + off);
    }
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x_row) + off;
    return make_float4(__bfloat162float(xp[0]), __bfloat162float(xp[1]),
                       __bfloat162float(xp[2]), __bfloat162float(xp[3]));
}

static __device__ __forceinline__ int8_t clamp_rint_i8(float x) {
    if (!isfinite(x)) return 0;
    int q = __float2int_rn(x);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static __device__ __forceinline__ void ptx_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    tf_common::cp16z(smem_ptr, gmem_ptr, pred);
#else
    uint4* dst = reinterpret_cast<uint4*>(smem_ptr);
    *dst = pred ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void ptx_cp_async_8(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    tf_common::cp8(smem_ptr, gmem_ptr);
#else
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void ptx_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    tf_common::cp_commit();
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void ptx_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    tf_common::cp_wait<N_WAIT>();
#endif
}

using tf_common::mma_m16n8k32_s8;

static __device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

// flags: bit 0 = per_row_act (act_mode=2 i8_rot), bit 1 = bf16_out
} // namespace tf_sioq_v098
