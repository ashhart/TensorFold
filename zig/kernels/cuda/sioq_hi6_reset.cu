// SiOQ v0.9.8 canonical ReSET small-M nvfp4r decode kernels.
#include "sioq_hi6_common.cuh"

namespace tf_sioq_v098 {

static __device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24u;
    const uint32_t exp = (b >> 3u) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        const float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(0x7FC00000u);
    const uint32_t f_exp = (exp + 120u) << 23u;
    const uint32_t f_mant = mant << 20u;
    return __uint_as_float(sign | f_exp | f_mant);
}

static __device__ __forceinline__ float2 reset_e2m1x2_to_f32x2(uint32_t nib2_byte) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(LUT[nib2_byte & 0xFu], LUT[(nib2_byte >> 4u) & 0xFu]);
}

template <int MAX_M>
static __device__ __forceinline__ void reset_nvfp4r_decode_impl(
    const float* __restrict__ X_f32,
    const uint8_t* __restrict__ w_e2m1_packed,
    const uint8_t* __restrict__ w_e4m3,
    float global_scale,
    float* __restrict__ out_Y,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blk16 = K >> 4u;
    const uint8_t* wrow = w_e2m1_packed + (size_t)n * (K >> 1u);
    const uint8_t* srow = w_e4m3 + (size_t)n * n_blk16;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t blk = lane; blk < n_blk16; blk += 32u) {
        const float sc = e4m3fn_to_f32(srow[blk]);
        const uint2 pk = *reinterpret_cast<const uint2*>(wrow + (size_t)blk * 8u);
        const uint32_t k0 = blk << 4u;
        const float2 w01  = reset_e2m1x2_to_f32x2((pk.x >>  0u) & 0xFFu);
        const float2 w23  = reset_e2m1x2_to_f32x2((pk.x >>  8u) & 0xFFu);
        const float2 w45  = reset_e2m1x2_to_f32x2((pk.x >> 16u) & 0xFFu);
        const float2 w67  = reset_e2m1x2_to_f32x2((pk.x >> 24u) & 0xFFu);
        const float2 w89  = reset_e2m1x2_to_f32x2((pk.y >>  0u) & 0xFFu);
        const float2 w101 = reset_e2m1x2_to_f32x2((pk.y >>  8u) & 0xFFu);
        const float2 w123 = reset_e2m1x2_to_f32x2((pk.y >> 16u) & 0xFFu);
        const float2 w145 = reset_e2m1x2_to_f32x2((pk.y >> 24u) & 0xFFu);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)m * K + k0);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float dot = 0.0f;
                dot = fmaf(x0.x, w01.x,  dot); dot = fmaf(x0.y, w01.y,  dot);
                dot = fmaf(x0.z, w23.x,  dot); dot = fmaf(x0.w, w23.y,  dot);
                dot = fmaf(x1.x, w45.x,  dot); dot = fmaf(x1.y, w45.y,  dot);
                dot = fmaf(x1.z, w67.x,  dot); dot = fmaf(x1.w, w67.y,  dot);
                dot = fmaf(x2.x, w89.x,  dot); dot = fmaf(x2.y, w89.y,  dot);
                dot = fmaf(x2.z, w101.x, dot); dot = fmaf(x2.w, w101.y, dot);
                dot = fmaf(x3.x, w123.x, dot); dot = fmaf(x3.y, w123.y, dot);
                dot = fmaf(x3.z, w145.x, dot); dot = fmaf(x3.w, w145.y, dot);
                acc[m] = fmaf(dot, sc, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0u) out_Y[(size_t)m * N + n] = v * global_scale;
        }
    }
}

} // namespace tf_sioq_v098

extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m1(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<1>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m2(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<2>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m4(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<4>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m8(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<8>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

} // extern "C"
