// Planted control for muse_glimmer_nvfp4.cu: tf_mg_embed_nvfp4 omitting scale2 (drops global FP32 tensor scale).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "common/fp_pairs.cuh"

extern "C" __global__ void __launch_bounds__(256) tf_ctl_mg_embed_nvfp4(
    const int* __restrict__ ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float scale2,
    __nv_bfloat16* __restrict__ out,
    int d) {
    (void)scale2;
    const int64_t r = blockIdx.x;
    const int g = blockIdx.y * 256 + threadIdx.x;
    const int ng = d >> 4;
    if (g >= ng) return;
    static constexpr float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const int64_t tok = ids[r];
    const float sc = tf_common::e4m3f(scales[tok * ng + g]);
    const uint2 packed = *reinterpret_cast<const uint2*>(codes + (tok * ng + g) * 8);
    const uint32_t words[2] = { packed.x, packed.y };
    uint4 o0, o1;
    __nv_bfloat162* dst[2] = {
        reinterpret_cast<__nv_bfloat162*>(&o0),
        reinterpret_cast<__nv_bfloat162*>(&o1),
    };
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t v = words[w];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __fmul_rn(lut[(v >> (8 * i)) & 0xFu], sc);
            const float b = __fmul_rn(lut[(v >> (8 * i + 4)) & 0xFu], sc);
            dst[w][i] = __floats2bfloat162_rn(a, b);
        }
    }
    __nv_bfloat16* row = out + r * d + g * 16;
    *reinterpret_cast<uint4*>(row) = o0;
    *reinterpret_cast<uint4*>(row + 8) = o1;
}
