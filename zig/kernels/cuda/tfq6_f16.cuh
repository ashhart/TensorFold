// Tensor-core dots of TFQ v6 weights by inputs turned by su and FWHT-128 and rounded once to FP16; sums in FP32.
#pragma once
#include "common/qmm_frag.cuh"
#include "tfq6_common.cuh"

// A row's 128 halves of a column block in shared memory, and a gap that spreads eight rows over the banks.
constexpr uint32_t kTfq6F16Pitch = 272u;

template <uint32_t BM>
struct Tfq6F16Smem {
    alignas(16) union {
        uint8_t x[2][BM * kTfq6F16Pitch];
        float y[BM * 128u];
    } u;
};

// Four values as FP16 in the order 0, 2, 1, 3 that the weights' bytes unpack in.
__device__ __forceinline__ uint2 tfq6_f16_pack(float4 v) {
    const __half2 even = __float22half2_rn(make_float2(v.x, v.z)), odd = __float22half2_rn(make_float2(v.y, v.w));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&even), *reinterpret_cast<const uint32_t*>(&odd));
}

// Bytes 0 and 2 of four int8 weights as FP16: 1024 + (w + 128) less 1152, exact.
__device__ __forceinline__ uint32_t tfq6_f16_pair(uint32_t w) {
    const uint32_t raised = ((w ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u, base = 0x64806480u;
    const __half2 d = __hsub2(*reinterpret_cast<const __half2*>(&raised), *reinterpret_cast<const __half2*>(&base));
    return *reinterpret_cast<const uint32_t*>(&d);
}

// A warp's 16 outputs of a 128x128 block by 16 rows at a time, each summed from zero, then scaled into acc.
template <uint32_t MT>
__device__ __forceinline__ void tfq6_f16_dots(
    const uint32_t (&b)[8][4], float s, const uint8_t* x, uint32_t rows, uint32_t lane, float (&acc)[MT][2][4]
) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    #pragma unroll
    for (uint32_t m = 0u; m < MT; ++m) {
        if (m * 16u >= rows) break;
        float blk[2][4] = {};
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint8_t* p = x + (m * 16u + g) * kTfq6F16Pitch + i * 32u + t * 8u;
            const uint2 up = *reinterpret_cast<const uint2*>(p);
            const uint2 low = *reinterpret_cast<const uint2*>(p + 8u * kTfq6F16Pitch);
            const uint32_t a[4] = {up.x, low.x, up.y, low.y};
            qmm_frag::mma_f16(blk[0], a, b[i][0], b[i][1]);
            qmm_frag::mma_f16(blk[1], a, b[i][2], b[i][3]);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[m][i >> 2][i & 3u] = fmaf(blk[i >> 2][i & 3u], s, acc[m][i >> 2][i & 3u]);
    }
}

// Four int8 weights for each of two outputs as FP16 pairs.
__device__ __forceinline__ void tfq6_f16_weights(uint32_t lo, uint32_t hi, uint32_t (&b)[4]) {
    b[0] = tfq6_f16_pair(lo);
    b[1] = tfq6_f16_pair(lo >> 8);
    b[2] = tfq6_f16_pair(hi);
    b[3] = tfq6_f16_pair(hi >> 8);
}

// Rows m * 16 on of a warp's 16 outputs into y's rows of 128.
__device__ __forceinline__ void tfq6_f16_put(const float (&acc)[2][4], float* y, uint32_t warp, uint32_t lane) {
    y += (lane >> 2) * 128u + warp * 16u + (lane & 3u) * 2u;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        y[h * 8u] = acc[h][0];
        y[h * 8u + 1u] = acc[h][1];
        y[h * 8u + 8u * 128u] = acc[h][2];
        y[h * 8u + 8u * 128u + 1u] = acc[h][3];
    }
}
