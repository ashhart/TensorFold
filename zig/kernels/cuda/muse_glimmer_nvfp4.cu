// Muse Glimmer 1.5 ModelOpt NVFP4 embedding rows: bf16(e2m1 * (e4m3 block scale * fp32 scale2)), groups of 16.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "common/fp_pairs.cuh"

namespace tf_muse_glimmer {

constexpr int NT = 256;

__device__ __forceinline__ float e2m1(uint32_t nib) {
    static constexpr float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[nib & 0xFu];
}

}  // namespace tf_muse_glimmer

using namespace tf_muse_glimmer;

// out[r, 16*g + i] = bf16(e2m1(nibble) * e4m3(scales[tok, g]) * scale2), tok = ids[r], d % 16 == 0.
extern "C" __global__ void __launch_bounds__(NT) tf_mg_embed_nvfp4(
    const int* __restrict__ ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float scale2,
    __nv_bfloat16* __restrict__ out,
    int d) {
    const int64_t r = blockIdx.x;
    const int g = blockIdx.y * NT + threadIdx.x;
    const int ng = d >> 4;
    if (g >= ng) return;
    const int64_t tok = ids[r];
    const float sc = __fmul_rn(tf_common::e4m3f(scales[tok * ng + g]), scale2);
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
            const float a = __fmul_rn(e2m1(v >> (8 * i)), sc);
            const float b = __fmul_rn(e2m1(v >> (8 * i + 4)), sc);
            dst[w][i] = __floats2bfloat162_rn(a, b);
        }
    }
    __nv_bfloat16* row = out + r * d + g * 16;
    *reinterpret_cast<uint4*>(row) = o0;
    *reinterpret_cast<uint4*>(row + 8) = o1;
}
