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
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
    uint32_t h2_bits;
    uint16_t tmp = (uint16_t)nib2_byte;
    asm("{ .reg .b8 b0, b1;\n\t"
        "  mov.b16 {b0, b1}, %1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(h2_bits) : "h"(tmp));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(LUT[nib2_byte & 0xFu], LUT[(nib2_byte >> 4u) & 0xFu]);
#endif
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

// ReSET small-M CUDA-core nvfp4r decode operating directly on qmmf's packed NVFP4 layout:
template <int MAX_M, bool F32>
static __device__ __forceinline__ void qmmf_reset_nvfp4r_tile(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    float scale,
    void* __restrict__ out,
    int M, int N, int K, int ldx, uint32_t tile16) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_in_j = lane >> 2u;
    const uint32_t sub = lane & 3u;
    const uint32_t t = tile16 >> 2u;
    const uint32_t j = ((tile16 & 3u) << 1u) + warp;
    const uint32_t row_in_t = (j << 3u) + row_in_j;
    const uint32_t row = (t << 6u) + row_in_t;
    const uint32_t KG = (uint32_t)K >> 6u;

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w);
    const uint32_t* bs_u32 = reinterpret_cast<const uint32_t*>(bs);

    for (uint32_t g = 0u; g < KG; ++g) {
        const size_t tg = (size_t)t * (size_t)KG + (size_t)g;
        const uint2 u = __ldg(w_u2 + (tg * 8u + (size_t)j) * 32u + (size_t)lane);
        const uint32_t sc4 = __ldg(bs_u32 + tg * 64u + (size_t)row_in_t);
        const uint32_t k0 = (g << 6u) + (sub << 1u);

        // kt = 0: u.x bytes 0, 2 -> offsets +0,+8 and +1,+9
        {
            const float sc = e4m3fn_to_f32((uint8_t)(sc4 & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2(u.x & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.x >> 16u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
        // kt = 1: u.x bytes 1, 3 -> offsets +16,+24 and +17,+25
        {
            const float sc = e4m3fn_to_f32((uint8_t)((sc4 >> 8u) & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2((u.x >> 8u) & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.x >> 24u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0 + 16u;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
        // kt = 2: u.y bytes 0, 2 -> offsets +32,+40 and +33,+41
        {
            const float sc = e4m3fn_to_f32((uint8_t)((sc4 >> 16u) & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2(u.y & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.y >> 16u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0 + 32u;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
        // kt = 3: u.y bytes 1, 3 -> offsets +48,+56 and +49,+57
        {
            const float sc = e4m3fn_to_f32((uint8_t)((sc4 >> 24u) & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2((u.y >> 8u) & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.y >> 24u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0 + 48u;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < M) {
            float v = acc[r];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            if (sub == 0u && row < (uint32_t)N) {
                v *= scale;
                const size_t idx = (size_t)r * (size_t)N + (size_t)row;
                if constexpr (F32) {
                    reinterpret_cast<float*>(out)[idx] = v;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

struct ResetManyPart {
    const unsigned char* codes;
    const uint8_t* scales;
    void* out;
    float scale;
    int n, npad, tiles;
};
struct ResetManyParts {
    ResetManyPart p[4];
    int count;
};
static_assert(sizeof(ResetManyPart) == 40 && sizeof(ResetManyParts) == 168, "reset grouped launch ABI");

template <int MAX_M>
static __device__ __forceinline__ void qmmf_reset_nvfp4r_many_impl(
    const __nv_bfloat16* __restrict__ x,
    const ResetManyParts parts,
    int M, int K, int ldx) {
    int local_tile = (int)blockIdx.x;
    if (0 < parts.count) {
        if (local_tile < parts.p[0].tiles) {
            qmmf_reset_nvfp4r_tile<MAX_M, false>(x, parts.p[0].codes, parts.p[0].scales, parts.p[0].scale, parts.p[0].out, M, parts.p[0].n, K, ldx, (uint32_t)local_tile);
            return;
        }
        local_tile -= parts.p[0].tiles;
    }
    if (1 < parts.count) {
        if (local_tile < parts.p[1].tiles) {
            qmmf_reset_nvfp4r_tile<MAX_M, false>(x, parts.p[1].codes, parts.p[1].scales, parts.p[1].scale, parts.p[1].out, M, parts.p[1].n, K, ldx, (uint32_t)local_tile);
            return;
        }
        local_tile -= parts.p[1].tiles;
    }
    if (2 < parts.count) {
        if (local_tile < parts.p[2].tiles) {
            qmmf_reset_nvfp4r_tile<MAX_M, false>(x, parts.p[2].codes, parts.p[2].scales, parts.p[2].scale, parts.p[2].out, M, parts.p[2].n, K, ldx, (uint32_t)local_tile);
            return;
        }
        local_tile -= parts.p[2].tiles;
    }
    if (3 < parts.count && local_tile < parts.p[3].tiles) {
        qmmf_reset_nvfp4r_tile<MAX_M, false>(x, parts.p[3].codes, parts.p[3].scales, parts.p[3].scale, parts.p[3].out, M, parts.p[3].n, K, ldx, (uint32_t)local_tile);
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

#define TF_QMMF_RESET_NVFP4R(NAME, MAX_M, F32) \
__global__ void __launch_bounds__(64) NAME( \
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
    float scale, void* __restrict__ out, int M, int N, int K, int ldx) { \
    tf_sioq_v098::qmmf_reset_nvfp4r_tile<MAX_M, F32>(x, w, bs, scale, out, M, N, K, ldx, blockIdx.x); \
}

TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m1, 1, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m2, 2, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m4, 4, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m8, 8, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m1,  1, true)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m2,  2, true)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m4,  4, true)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m8,  8, true)
#undef TF_QMMF_RESET_NVFP4R

#define TF_QMMF_RESET_NVFP4R_MANY(NAME, MAX_M) \
__global__ void __launch_bounds__(64) NAME( \
    const __nv_bfloat16* __restrict__ x, tf_sioq_v098::ResetManyParts parts, int M, int K, int ldx) { \
    tf_sioq_v098::qmmf_reset_nvfp4r_many_impl<MAX_M>(x, parts, M, K, ldx); \
}

TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m1, 1)
TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m2, 2)
TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m4, 4)
TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m8, 8)
#undef TF_QMMF_RESET_NVFP4R_MANY

} // extern "C"
