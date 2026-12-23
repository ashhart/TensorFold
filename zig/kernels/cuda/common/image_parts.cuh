// Qwen-Image's and Ideogram 4.6's activation quantization and FA2 exponent parts (#6939), one copy each.
#pragma once

#include <cuda_fp8.h>
#include <stdint.h>

namespace tf_image_parts {

// fmax over the warp, xor offsets 16 down to 1
__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// Two fp32 to one e2m1x2 byte (the even value in the low nibble), nearest, ties to even, saturating
__device__ __forceinline__ uint8_t pack_e2m1x2(float even_v, float odd_v) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 tmp;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n\t"
        "cvt.u32.u8 %0, tmp;\n\t"
        "}" : "=r"(out) : "f"(even_v), "f"(odd_v));
    return static_cast<uint8_t>(out);
}

// A thread's 16 values of row r as NVFP4 under tensor scale t_s, e4m3 block scale by nearest, SWIZZLE_32_4_4 scales
__device__ __forceinline__ void emit_nvfp4_16(const float (&v)[16], float t_s, int r, int cb, int g, int n_cb,
                                              int K, uint8_t* q_out, uint8_t* s_out, float& bmax_out) {
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    bmax_out = bmax;

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip);
    }
    const int col_blk = cb * 4 + g;
    *reinterpret_cast<uint64_t*>(q_out + (size_t)r * (K / 2) + col_blk * 8) =
        *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = (threadIdx.x & 31) & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const int rb = r >> 7, r_hi = (r >> 5) & 3, r_lo = r & 31;
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// A padded row r: zero codes and a zero scale word in emit_nvfp4_16's layout
__device__ __forceinline__ void emit_zero_row(int r, int cb, int g, int n_cb, int K, uint8_t* q_out, uint8_t* s_out) {
    const int col_blk = cb * 4 + g;
    *reinterpret_cast<uint64_t*>(q_out + (size_t)r * (K / 2) + col_blk * 8) = 0ull;
    if (g == 0) {
        const int rb = r >> 7, r_hi = (r >> 5) & 3, r_lo = r & 31;
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = 0u;
    }
}

// 2^x as ex2.approx.f32
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// MXFP8 block exponent: ceil(log2(max(amax, 1e-4) / 448)) clamped to [-120, 120]
__device__ __forceinline__ int fp8_exp(float amax) {
    const float p = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(p);
    int e = (int)((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    if (e < -120) e = -120;
    if (e > 120) e = 120;
    return e;
}

// 2^e for e in [-126, 127], built from its exponent bits
__device__ __forceinline__ float pow2_f32(int e) {
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

}  // namespace tf_image_parts
