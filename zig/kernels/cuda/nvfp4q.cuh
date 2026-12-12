// NVFP4 activation quantization: e2m1 codes with legacy amax/6 and opt-in fouroversix_mae UE4M3 block scaling.
#pragma once

#ifndef NVFP4Q_HOST_SHIM
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define NVFP4Q_FUNC __device__ __forceinline__
#else
#include <math.h>
#define NVFP4Q_FUNC static inline
#endif
#include <stdint.h>

namespace nvfp4q {

// |v| to the nearest e2m1 magnitude code (ties to the even code), saturating at 6, with v's sign.
NVFP4Q_FUNC uint32_t e2m1(float v) {
    const float a = fabsf(v);
    uint32_t c;
    if (a <= 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a <= 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a <= 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a <= 5.0f) c = 6;
    else c = 7;
    return (v < 0.0f && c != 0) ? (c | 8u) : c;
}

// Magnitude value of a 3-bit e2m1 magnitude code (0..7).
NVFP4Q_FUNC float e2m1_mag(uint32_t mag_code) {
    switch (mag_code & 7u) {
        case 0: return 0.0f;
        case 1: return 0.5f;
        case 2: return 1.0f;
        case 3: return 1.5f;
        case 4: return 2.0f;
        case 5: return 3.0f;
        case 6: return 4.0f;
        default: return 6.0f;
    }
}

// A block's e4m3 scale byte, and what each input is multiplied by before e2m1.
struct Scale {
    uint32_t sf8;
    float mul;
};

// A 16-input block's scale from amax under global scale g (1 / input_scale) with divisor inv_max (1/6 or 1/4).
NVFP4Q_FUNC Scale block_scale_with_inv_max(float amax, float g, float inv_max, float* sf_out = nullptr) {
    const __nv_fp8_storage_t sf8 = __nv_cvt_float_to_fp8(g * (amax * inv_max), __NV_SATFINITE, __NV_E4M3);
    const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf8, __NV_E4M3)));
    if (sf_out) *sf_out = sf;
    return {static_cast<uint32_t>(sf8), sf != 0.0f ? __fdiv_rn(g, sf) : 0.0f};
}

// A 16-input block's scale from its amax under the global scale `g` (1 / input_scale), legacy amax/6 rule.
NVFP4Q_FUNC Scale block_scale(float amax, float g) {
    return block_scale_with_inv_max(amax, g, 1.0f / 6.0f);
}

// Opt-in fouroversix_mae selection (16 values per thread): pick amax/4 over amax/6 only on strictly lower MAE.
NVFP4Q_FUNC Scale block_scale_fouroversix_16(const float (&f)[16], float amax, float g) {
    float sf6 = 0.0f, sf4 = 0.0f;
    const Scale sc6 = block_scale_with_inv_max(amax, g, 1.0f / 6.0f, &sf6);
    if (!(amax > 0.0f) || !(g > 0.0f)) return sc6;
    const Scale sc4 = block_scale_with_inv_max(amax, g, 1.0f / 4.0f, &sf4);
    if (sc4.sf8 == sc6.sf8 || !(sf4 > 0.0f)) return sc6;
    const float inv_g = __fdiv_rn(1.0f, g);
    const float deq6 = sf6 * inv_g;
    const float deq4 = sf4 * inv_g;
    float mae6 = 0.0f, mae4 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float a = fabsf(f[i]);
        const float q6 = e2m1_mag(e2m1(a * sc6.mul)) * deq6;
        const float q4 = e2m1_mag(e2m1(a * sc4.mul)) * deq4;
        mae6 += fabsf(a - q6);
        mae4 += fabsf(a - q4);
    }
    return (mae4 < mae6) ? sc4 : sc6;
}

// Warp-uniform fouroversix_mae selection across a 4-lane quad (4 values/lane = 16 total; no early returns).
NVFP4Q_FUNC Scale block_scale_fouroversix_quad(float v0, float v1, float v2, float v3, float amax, float g) {
    float sf6 = 0.0f, sf4 = 0.0f;
    const Scale sc6 = block_scale_with_inv_max(amax, g, 1.0f / 6.0f, &sf6);
    const Scale sc4 = block_scale_with_inv_max(amax, g, 1.0f / 4.0f, &sf4);
    const bool valid = (amax > 0.0f) && (g > 0.0f) && (sf4 > 0.0f) && (sc4.sf8 != sc6.sf8);
    const float inv_g = valid ? __fdiv_rn(1.0f, g) : 0.0f;
    const float deq6 = sf6 * inv_g;
    const float deq4 = sf4 * inv_g;
    const float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);
    float mae6 = valid ? (fabsf(a0 - e2m1_mag(e2m1(a0 * sc6.mul)) * deq6)
                        + fabsf(a1 - e2m1_mag(e2m1(a1 * sc6.mul)) * deq6)
                        + fabsf(a2 - e2m1_mag(e2m1(a2 * sc6.mul)) * deq6)
                        + fabsf(a3 - e2m1_mag(e2m1(a3 * sc6.mul)) * deq6))
                       : 0.0f;
    float mae4 = valid ? (fabsf(a0 - e2m1_mag(e2m1(a0 * sc4.mul)) * deq4)
                        + fabsf(a1 - e2m1_mag(e2m1(a1 * sc4.mul)) * deq4)
                        + fabsf(a2 - e2m1_mag(e2m1(a2 * sc4.mul)) * deq4)
                        + fabsf(a3 - e2m1_mag(e2m1(a3 * sc4.mul)) * deq4))
                       : 0.0f;
    mae6 += __shfl_xor_sync(0xffffffffu, mae6, 1);
    mae6 += __shfl_xor_sync(0xffffffffu, mae6, 2);
    mae4 += __shfl_xor_sync(0xffffffffu, mae4, 1);
    mae4 += __shfl_xor_sync(0xffffffffu, mae4, 2);
    return (valid && (mae4 < mae6)) ? sc4 : sc6;
}

}  // namespace nvfp4q
