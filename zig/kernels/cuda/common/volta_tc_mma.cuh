// Shared Volta (sm_70) opt-in FP16 Tensor Core (mma.m8n8k4) helpers for TF_CUDA_VOLTA_FP16=1 fatbins.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "volta_mma.cuh"

namespace tf_volta_tc {

using tf_volta::bf2f;
using tf_volta::mma884;

// Clamp exponent to [-112, 112] so 2^e and 2^-e stay normal FP32 and all normal BF16 fits FP16.
__device__ __forceinline__ int row_exp_safe(float amax, bool bad) {
    if (bad || !(amax > 0.0f) || !isfinite(amax)) return 0;
    const int e = ilogbf(amax) - 14;
    return e < -112 ? -112 : (e > 112 ? 112 : e);
}

// Exact normal FP32 power of two 2^e for e in [-112, 112].
__device__ __forceinline__ float pow2f(int e) {
    return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

// Convert a packed BF16x2 word scaled by inv_s into packed FP16x2 bits.
__device__ __forceinline__ uint32_t bf2_to_h2_mul(uint32_t bf2, float inv_s) {
    const float f0 = __uint_as_float(bf2 << 16) * inv_s;
    const float f1 = __uint_as_float(bf2 & 0xFFFF0000u) * inv_s;
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact IEEE RN BF16x2 -> FP16x2 conversion (normal, subnormal, and +/-0.0 without rescaling).
__device__ __forceinline__ uint32_t bf2_to_h2_id(uint32_t bf2) {
    const __half2 h = __floats2half2_rn(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xFFFF0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Integer BF16 magnitude max (monotonic with fabsf; >= 0x7F80 iff Inf/NaN).
__device__ __forceinline__ uint32_t bf2_umax(uint32_t bf2, uint32_t acc) {
    const uint32_t u0 = bf2 & 0x7FFFu, u1 = (bf2 >> 16) & 0x7FFFu;
    const uint32_t m = u0 > u1 ? u0 : u1;
    return m > acc ? m : acc;
}

// True iff a column's 16-weight max BF16 magnitude is >= 2^14 (incl. Inf/NaN) or non-zero < 2^-14.
__device__ __forceinline__ bool umax_needs_scale(uint32_t wu) {
    return wu >= 0x4680u || (wu != 0u && wu < 0x3880u);
}

// Exact integer row_exp_safe from BF16 max magnitude bits (identical to row_exp_safe(amax, bad) for all BF16 values).
__device__ __forceinline__ int row_exp_bf16_u(uint32_t umax) {
    if (umax == 0u || umax >= 0x7F80u) return 0;
    const int e = static_cast<int>(umax >> 7) - 141;
    return e < -112 ? -112 : (e > 112 ? 112 : e);
}

// Decode two E2M1 FP4 nibbles (bits s..s+3 of each 16-bit half of w) directly to packed FP16x2 via Volta fma.rn.f16x2.
__device__ __forceinline__ uint32_t fp4pair_h2(uint32_t w, int s) {
    const uint32_t v = w >> s;
    const uint32_t t = ((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12);
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x74007400u), "r"(0x80008000u));
    return r;
}

// Fetch the 4 FP32 column scales for this lane's mma884 D[8] fragment from its quadpair (col idx in 0..7).
__device__ __forceinline__ void quadpair_s(float my_s, int lane, float (&sv)[4]) {
    const int q = (lane >> 2) & 3;
    const int pair = (lane >> 1) & 1;
    sv[0] = __shfl_sync(0xffffffffu, my_s, 4 * q + 2 * pair);
    sv[1] = __shfl_sync(0xffffffffu, my_s, 4 * q + 2 * pair + 1);
    sv[2] = __shfl_sync(0xffffffffu, my_s, 16 + 4 * q + 2 * pair);
    sv[3] = __shfl_sync(0xffffffffu, my_s, 16 + 4 * q + 2 * pair + 1);
}

// Track max magnitude and non-finite flag over a packed BF16x2 word.
__device__ __forceinline__ void scan_bf2(uint32_t bf2, float& amax, bool& bad) {
    const float f0 = __uint_as_float(bf2 << 16);
    const float f1 = __uint_as_float(bf2 & 0xFFFF0000u);
    bad = bad || !isfinite(f0) || !isfinite(f1);
    amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
}

// Convert one 64-BF16 row (loaded across 8 consecutive threads, 8 elements each) into scaled FP16 + row scale 2^e.
__device__ __forceinline__ void load_row64_fp16(const __nv_bfloat16* src, bool row_ok, bool chunk_ok, int rc,
                                                uint4* dst_chunk, float* dst_scale) {
    uint4 raw = (row_ok && chunk_ok) ? __ldg(reinterpret_cast<const uint4*>(src + rc * 8)) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t umax = bf2_umax(raw.x, bf2_umax(raw.y, bf2_umax(raw.z, bf2_umax(raw.w, 0u))));
    umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 1));
    umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 2));
    umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, 4));
    const int e = row_exp_bf16_u(umax);
    const float inv_s = pow2f(-e);
    *dst_chunk = make_uint4(bf2_to_h2_mul(raw.x, inv_s), bf2_to_h2_mul(raw.y, inv_s),
                            bf2_to_h2_mul(raw.z, inv_s), bf2_to_h2_mul(raw.w, inv_s));
    if (rc == 0) *dst_scale = pow2f(e);
}

}  // namespace tf_volta_tc
