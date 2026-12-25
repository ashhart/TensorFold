#pragma once
// Shared lookup table, PTX, FWHT-128, and sm_70 helpers for SiOQ v0.9.8 HSQ4_GAUSS_G16.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/cp_async.cuh"
#include "common/int8_mma.cuh"
#include "common/volta_mma.cuh"

namespace tf_sioq_hsq4 {

static __constant__ int8_t d_hsq4_g16_tab[256] = {
    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
    -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
    -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
    -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
    -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
    -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
    -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
    -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
    -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
    -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
    -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
    -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

static __device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0x7FC0u;
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
#endif
}

static __device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

static __device__ __forceinline__ uint32_t hsq4_g16_pack4(uint32_t u16, const int8_t* rl) {
    return static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >>  0u) & 0x0Fu]))
         | (static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >>  4u) & 0x0Fu])) <<  8u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >>  8u) & 0x0Fu])) << 16u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >> 12u) & 0x0Fu])) << 24u);
}

static __device__ __forceinline__ uint32_t hi6_unif_pack4(uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

static __device__ __forceinline__ void ptx_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    tf_common::cp16z(smem_ptr, gmem_ptr, pred);
#else
    uint4* dst = reinterpret_cast<uint4*>(smem_ptr);
    *dst = pred ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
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

static __device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    tf_common::mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

// Exact FWHT-128 butterfly matching mg_sioq.metal::sioq_fwht128_exact_simd4 and C11 sioq_fwht128_1d bit-for-bit.
static __device__ __forceinline__ void fwht128_exact_warp4(float4& v, uint32_t lane) {
    { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
    { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
    { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
    { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
#pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float px = __shfl_xor_sync(0xFFFFFFFFu, v.x, m);
        const float py = __shfl_xor_sync(0xFFFFFFFFu, v.y, m);
        const float pz = __shfl_xor_sync(0xFFFFFFFFu, v.z, m);
        const float pw = __shfl_xor_sync(0xFFFFFFFFu, v.w, m);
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

static __device__ __forceinline__ int8_t clamp_i8_rn(float x) {
    if (!isfinite(x)) return 0;
    int q = __float2int_rn(x);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

static __device__ __forceinline__ float4 load_x4(const uint16_t* row_ptr, uint32_t off, bool is_f16) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row_ptr + off);
    const uint16_t h0 = static_cast<uint16_t>(raw.x & 0xFFFFu);
    const uint16_t h1 = static_cast<uint16_t>(raw.x >> 16u);
    const uint16_t h2 = static_cast<uint16_t>(raw.y & 0xFFFFu);
    const uint16_t h3 = static_cast<uint16_t>(raw.y >> 16u);
    if (is_f16) {
        return make_float4(f16_to_f32(h0), f16_to_f32(h1), f16_to_f32(h2), f16_to_f32(h3));
    }
    return make_float4(bf16_to_f32(h0), bf16_to_f32(h1), bf16_to_f32(h2), bf16_to_f32(h3));
}

// HSQ4_GAUSS_G16 Decode (M = 1..8, 8 rows/CTA, 2 rows/warp, odd-N active-lane safe)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
// Antisymmetric 128B half-table lookup (positive half q=8..15 stored as 16 x uint2, 0 bank conflicts on sm_70):
static __device__ __forceinline__ uint32_t sm70_hsq4_g16_pack4_prmt(uint2 t, uint32_t u16) {
    const uint32_t neg = (~u16) & 0x8888u;
    const uint32_t sel = (u16 ^ (neg - (neg >> 3u))) & 0x7777u;
    const uint32_t mags = __byte_perm(t.x, t.y, sel);
    const uint32_t n0 = (neg & 0x0088u) | ((neg & 0x8800u) << 8u);
    const uint32_t b01 = ((n0 >> 3u) & 0x00010001u) | ((n0 << 1u) & 0x01000100u);
    const uint32_t m_sign = b01 << 7u;
    const uint32_t m_7f = m_sign - b01;
    return ((mags ^ m_7f) + b01) ^ m_sign;
}

static __device__ __forceinline__ uint32_t sm70_hsub2_u32(uint32_t a, uint32_t b) {
    const half2 r = __hsub2(*reinterpret_cast<const half2*>(&a),
                            *reinterpret_cast<const half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Exact lossless INT8x8 -> FP16x8 via Volta biased16 trick:
static __device__ __forceinline__ uint4 sm70_i8x8_to_f16x8(uint2 v) {
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t u0 = v.x ^ 0x80808080u;
    const uint32_t u1 = v.y ^ 0x80808080u;
    return make_uint4(
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5342u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5342u), b1152));
}

// HSQ4_GAUSS_G16 x8 -> exact FP16x8 via 512B __shared__ uint16_t sm_tab_h[256].
static __device__ __forceinline__ uint4 sm70_hsq4_g16_x8_to_f16x8(
    const uint16_t* __restrict__ smh, uint32_t w32, uint32_t mg4) {
    const uint16_t* rh = smh + (mg4 << 4u);
    return make_uint4(
        static_cast<uint32_t>(rh[(w32 >>  0u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >>  4u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >>  8u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 12u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 16u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 20u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 24u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 28u) & 0x0Fu]) << 16u));
}

static __device__ __forceinline__ void sm70_mma884(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    tf_volta::mma884(d, a0, a1, b0, b1);
}

static __device__ __forceinline__ int32_t sm70_swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

static __device__ __forceinline__ uint32_t sm70_saddr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ uint4 sm70_lds128(uint32_t a) {
    uint4 v;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(a));
    return v;
}

static __device__ __forceinline__ void sm70_sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
#endif

} // namespace tf_sioq_hsq4
