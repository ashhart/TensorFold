#pragma once
// SiOQ v0.9.8: HI6 + 64B int8 LUT (SIOQ_TIER_HI6 = 23, SIOQ_SCALE_HI6_LUT64_G128 = 22)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

namespace tf_hip_sioq_v098 {

using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i32x8 d_wmma_iu8_w32(i32x4 a, i32x4 b, i32x8 c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ int32_t d_sdot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
#else
    int32_t acc = c;
    acc += static_cast<int32_t>(static_cast<int8_t>(a & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFFu));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 8u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8u) & 0xFFu));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 16u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16u) & 0xFFu));
    acc += static_cast<int32_t>(static_cast<int8_t>(a >> 24u)) * static_cast<int32_t>(static_cast<int8_t>(b >> 24u));
    return acc;
#endif
}

__device__ __forceinline__ float d_hi6_lut64_f16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ int32_t d_hi6_lut64_half16_sum(int32_t v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint32_t d_hi6_lut64_bperm_u8(uint32_t u6, uint32_t lut_pair) {
    const uint32_t p = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((u6 & 31u) << 2u), (int)lut_pair);
    return (p >> ((u6 & 32u) >> 2u)) & 0xFFu;
}

__device__ __forceinline__ uint32_t d_hi6_lut64_bperm_unpack4(uint32_t l16, uint32_t h8, uint32_t lut_pair) {
    const uint32_t b0 = d_hi6_lut64_bperm_u8(((l16 >>  0u) & 15u) | (((h8 >> 0u) & 3u) << 4u), lut_pair);
    const uint32_t b1 = d_hi6_lut64_bperm_u8(((l16 >>  4u) & 15u) | (((h8 >> 2u) & 3u) << 4u), lut_pair);
    const uint32_t b2 = d_hi6_lut64_bperm_u8(((l16 >>  8u) & 15u) | (((h8 >> 4u) & 3u) << 4u), lut_pair);
    const uint32_t b3 = d_hi6_lut64_bperm_u8(((l16 >> 12u) & 15u) | (((h8 >> 6u) & 3u) << 4u), lut_pair);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

__device__ __forceinline__ uint32_t d_hi6_lut64_lds8_unpack4(uint32_t l16, uint32_t h8, const uint8_t* sm_lut) {
    const uint32_t b0 = (uint32_t)sm_lut[((l16 >>  0u) & 15u) | (((h8 >> 0u) & 3u) << 4u)];
    const uint32_t b1 = (uint32_t)sm_lut[((l16 >>  4u) & 15u) | (((h8 >> 2u) & 3u) << 4u)];
    const uint32_t b2 = (uint32_t)sm_lut[((l16 >>  8u) & 15u) | (((h8 >> 4u) & 3u) << 4u)];
    const uint32_t b3 = (uint32_t)sm_lut[((l16 >> 12u) & 15u) | (((h8 >> 6u) & 3u) << 4u)];
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

template <int MT>
static __device__ __forceinline__ void d_tf_sioq_hi6_lut64_decode(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const uint32_t n_wave_base = blockIdx.x * 4u + wave * 2u;
    if (n_wave_base >= N) return;
    const uint32_t n = n_wave_base + half_w;
    const bool valid_n = (n < N);
    const uint32_t n_safe = valid_n ? n : 0u;

    const uint32_t lut_pair = (uint32_t)hi_scales_packed[lane]
                            | ((uint32_t)hi_scales_packed[lane + 32u] << 8u);

    const uint32_t nb = K >> 7u;
    const uint32_t lo_bytes = K >> 1u;
    const uint32_t row_bytes = lo_bytes + (K >> 2u);
    const uint32_t* lo4_32 = reinterpret_cast<const uint32_t*>(codes + (size_t)n_safe * row_bytes);
    const uint16_t* hi2_16 = reinterpret_cast<const uint16_t*>(codes + (size_t)n_safe * row_bytes + lo_bytes);
    const uint16_t* scales_f16 = reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u);
    const uint16_t* s_row = scales_f16 + (size_t)n_safe * nb;

    float facc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) facc[m] = 0.0f;

    uint32_t kb = 0u;
    for (; kb + 1u < nb; kb += 2u) {
        const uint32_t l32_0 = lo4_32[(kb + 0u) * 16u + l16];
        const uint32_t h16_0 = hi2_16[(kb + 0u) * 16u + l16];
        const uint32_t l32_1 = lo4_32[(kb + 1u) * 16u + l16];
        const uint32_t h16_1 = hi2_16[(kb + 1u) * 16u + l16];
        const uint16_t s0 = s_row[kb + 0u];
        const uint16_t s1 = s_row[kb + 1u];

        const uint32_t p00 = d_hi6_lut64_bperm_unpack4(l32_0 & 0xFFFFu, h16_0 & 0xFFu, lut_pair);
        const uint32_t p01 = d_hi6_lut64_bperm_unpack4(l32_0 >> 16u,    h16_0 >> 8u,   lut_pair);
        const float ws0 = d_hi6_lut64_f16_to_f32(s0);
        const uint32_t k0 = (kb + 0u) * 128u + l16 * 8u;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if ((uint32_t)m < M) {
                const float as = act_scales_blk128[(size_t)m * nb + kb];
                const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + (size_t)m * K + k0);
                int32_t d = d_sdot4(a8.x, p00, 0);
                d = d_sdot4(a8.y, p01, d);
                const int32_t dot = d_hi6_lut64_half16_sum(d);
                if (valid_n && l16 == 0u) facc[m] = facc[m] + (((float)dot * as) * ws0);
            }
        }

        const uint32_t p10 = d_hi6_lut64_bperm_unpack4(l32_1 & 0xFFFFu, h16_1 & 0xFFu, lut_pair);
        const uint32_t p11 = d_hi6_lut64_bperm_unpack4(l32_1 >> 16u,    h16_1 >> 8u,   lut_pair);
        const float ws1 = d_hi6_lut64_f16_to_f32(s1);
        const uint32_t k1 = (kb + 1u) * 128u + l16 * 8u;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if ((uint32_t)m < M) {
                const float as = act_scales_blk128[(size_t)m * nb + kb + 1u];
                const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + (size_t)m * K + k1);
                int32_t d = d_sdot4(a8.x, p10, 0);
                d = d_sdot4(a8.y, p11, d);
                const int32_t dot = d_hi6_lut64_half16_sum(d);
                if (valid_n && l16 == 0u) facc[m] = facc[m] + (((float)dot * as) * ws1);
            }
        }
    }

    if (kb < nb) {
        const uint32_t l32 = lo4_32[kb * 16u + l16];
        const uint32_t h16 = hi2_16[kb * 16u + l16];
        const uint32_t p0 = d_hi6_lut64_bperm_unpack4(l32 & 0xFFFFu, h16 & 0xFFu, lut_pair);
        const uint32_t p1 = d_hi6_lut64_bperm_unpack4(l32 >> 16u,    h16 >> 8u,   lut_pair);
        const float ws = d_hi6_lut64_f16_to_f32(s_row[kb]);
        const uint32_t k_off = kb * 128u + l16 * 8u;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if ((uint32_t)m < M) {
                const float as = act_scales_blk128[(size_t)m * nb + kb];
                const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + (size_t)m * K + k_off);
                int32_t d = d_sdot4(a8.x, p0, 0);
                d = d_sdot4(a8.y, p1, d);
                const int32_t dot = d_hi6_lut64_half16_sum(d);
                if (valid_n && l16 == 0u) facc[m] = facc[m] + (((float)dot * as) * ws);
            }
        }
    }

    if (valid_n && l16 == 0u) {
#pragma unroll
        for (int m = 0; m < MT; ++m) if ((uint32_t)m < M) out_C[(size_t)m * N + n] = facc[m];
    }
}

template <int MT>
__global__ void __launch_bounds__(64) k_tf_sioq_hi6_lut64_decode(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    d_tf_sioq_hi6_lut64_decode<MT>(act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

// Multi-token decode (M=2..8): 4 lanes/row x 32 weights/lane, 256 threads/CTA (64 rows/CTA),
template <int MT>
static __device__ __forceinline__ void d_tf_sioq_hi6_lut64_decode_4l(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    __shared__ uint8_t sm_lut8[64];
    const uint32_t tid = threadIdx.x;
    if (tid < 64u) sm_lut8[tid] = hi_scales_packed[tid];
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t sub = lane >> 2u;
    const uint32_t l4 = lane & 3u;
    const uint32_t n = blockIdx.x * 64u + wave * 8u + sub;
    if (n >= N) return;

    const uint32_t nb = K >> 7u;
    const uint32_t lo_bytes = K >> 1u;
    const uint32_t row_bytes = lo_bytes + (K >> 2u);
    const uint8_t* rp = codes + (size_t)n * row_bytes;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u) + (size_t)n * nb;

    float facc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) facc[m] = 0.0f;

    auto process_kb = [&](uint32_t kb, uint4 lo16, uint2 hi8, uint16_t sh) {
        const float ws = d_hi6_lut64_f16_to_f32(sh);
        const uint32_t w0 = d_hi6_lut64_lds8_unpack4(lo16.x & 0xFFFFu, (hi8.x >>  0u) & 0xFFu, sm_lut8);
        const uint32_t w1 = d_hi6_lut64_lds8_unpack4(lo16.x >> 16u,    (hi8.x >>  8u) & 0xFFu, sm_lut8);
        const uint32_t w2 = d_hi6_lut64_lds8_unpack4(lo16.y & 0xFFFFu, (hi8.x >> 16u) & 0xFFu, sm_lut8);
        const uint32_t w3 = d_hi6_lut64_lds8_unpack4(lo16.y >> 16u,    (hi8.x >> 24u) & 0xFFu, sm_lut8);
        const uint32_t w4 = d_hi6_lut64_lds8_unpack4(lo16.z & 0xFFFFu, (hi8.y >>  0u) & 0xFFu, sm_lut8);
        const uint32_t w5 = d_hi6_lut64_lds8_unpack4(lo16.z >> 16u,    (hi8.y >>  8u) & 0xFFu, sm_lut8);
        const uint32_t w6 = d_hi6_lut64_lds8_unpack4(lo16.w & 0xFFFFu, (hi8.y >> 16u) & 0xFFu, sm_lut8);
        const uint32_t w7 = d_hi6_lut64_lds8_unpack4(lo16.w >> 16u,    (hi8.y >> 24u) & 0xFFu, sm_lut8);
        const uint32_t k_off = kb * 128u + l4 * 32u;
        int32_t d[MT];
        float as[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if ((uint32_t)m < M) {
                as[m] = act_scales_blk128[(size_t)m * nb + kb];
                const uint4 a0 = *reinterpret_cast<const uint4*>(act_i8 + (size_t)m * K + k_off);
                const uint4 a1 = *reinterpret_cast<const uint4*>(act_i8 + (size_t)m * K + k_off + 16u);
                int32_t acc = d_sdot4(a0.x, w0, 0);
                acc = d_sdot4(a0.y, w1, acc);
                acc = d_sdot4(a0.z, w2, acc);
                acc = d_sdot4(a0.w, w3, acc);
                acc = d_sdot4(a1.x, w4, acc);
                acc = d_sdot4(a1.y, w5, acc);
                acc = d_sdot4(a1.z, w6, acc);
                acc = d_sdot4(a1.w, w7, acc);
                d[m] = acc;
            } else {
                as[m] = 0.0f;
                d[m] = 0;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if ((uint32_t)m < M) {
                int32_t dot = d[m] + __shfl_xor(d[m], 2, 32);
                dot += __shfl_xor(dot, 1, 32);
                if (l4 == 0u) facc[m] = facc[m] + (((float)dot * as[m]) * ws);
            }
        }
    };

    uint32_t kb = 0u;
    for (; kb + 1u < nb; kb += 2u) {
        const uint4 lo0 = *reinterpret_cast<const uint4*>(rp + (kb + 0u) * 64u + l4 * 16u);
        const uint2 hi0 = *reinterpret_cast<const uint2*>(rp + lo_bytes + (kb + 0u) * 32u + l4 * 8u);
        const uint16_t s0 = s_row[kb + 0u];
        const uint4 lo1 = *reinterpret_cast<const uint4*>(rp + (kb + 1u) * 64u + l4 * 16u);
        const uint2 hi1 = *reinterpret_cast<const uint2*>(rp + lo_bytes + (kb + 1u) * 32u + l4 * 8u);
        const uint16_t s1 = s_row[kb + 1u];
        process_kb(kb + 0u, lo0, hi0, s0);
        process_kb(kb + 1u, lo1, hi1, s1);
    }
    if (kb < nb) {
        const uint4 lo0 = *reinterpret_cast<const uint4*>(rp + kb * 64u + l4 * 16u);
        const uint2 hi0 = *reinterpret_cast<const uint2*>(rp + lo_bytes + kb * 32u + l4 * 8u);
        process_kb(kb, lo0, hi0, s_row[kb]);
    }

    if (l4 == 0u) {
#pragma unroll
        for (int m = 0; m < MT; ++m) if ((uint32_t)m < M) out_C[(size_t)m * N + n] = facc[m];
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_tf_sioq_hi6_lut64_decode_4l(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    d_tf_sioq_hi6_lut64_decode_4l<MT>(act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

static __device__ __forceinline__ void d_tf_sioq_hi6_lut64_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    constexpr int BM = 128, BN = 128, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 32u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const uint16_t* scales_f16 = reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u);

    __shared__ int8_t  smA[2][BM][LDS_STRIDE];
    __shared__ int8_t  smW[2][BN][LDS_STRIDE];
    __shared__ uint8_t sm_lut8[64];
    __shared__ float   smAs[128];
    __shared__ float   smWs[128];

    if (tid < 64u) sm_lut8[tid] = hi_scales_packed[tid];

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;

    auto store_w = [&](uint32_t st, uint4 lo16, uint2 hi8) {
        if (bn + w_row < N) {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                d_hi6_lut64_lds8_unpack4(lo16.x & 0xFFFFu, (hi8.x >>  0u) & 0xFFu, sm_lut8),
                d_hi6_lut64_lds8_unpack4(lo16.x >> 16u,    (hi8.x >>  8u) & 0xFFu, sm_lut8),
                d_hi6_lut64_lds8_unpack4(lo16.y & 0xFFFFu, (hi8.x >> 16u) & 0xFFu, sm_lut8),
                d_hi6_lut64_lds8_unpack4(lo16.y >> 16u,    (hi8.x >> 24u) & 0xFFu, sm_lut8));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                d_hi6_lut64_lds8_unpack4(lo16.z & 0xFFFFu, (hi8.y >>  0u) & 0xFFu, sm_lut8),
                d_hi6_lut64_lds8_unpack4(lo16.z >> 16u,    (hi8.y >>  8u) & 0xFFu, sm_lut8),
                d_hi6_lut64_lds8_unpack4(lo16.w & 0xFFFFu, (hi8.y >> 16u) & 0xFFu, sm_lut8),
                d_hi6_lut64_lds8_unpack4(lo16.w >> 16u,    (hi8.y >> 24u) & 0xFFu, sm_lut8));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u])       = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    i32x8 iacc[2][4];
    float facc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
        }

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) =
        (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) =
        (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    uint4 lo0 = make_uint4(0, 0, 0, 0);
    uint2 hi0 = make_uint2(0, 0);
    if (bn + w_row < N) {
        const uint8_t* rp = codes + (size_t)(bn + w_row) * row_stride;
        lo0 = *reinterpret_cast<const uint4*>(rp + w_half * 16u);
        hi0 = *reinterpret_cast<const uint2*>(rp + lo_bytes + w_half * 8u);
    }
    __syncthreads();
    store_w(0u, lo0, hi0);
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), glo = make_uint4(0, 0, 0, 0);
        uint2 ghi = make_uint2(0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M)       ga0 = *reinterpret_cast<const uint4*>(act_i8 + (size_t)(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + (size_t)(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                const uint8_t* rp = codes + (size_t)(bn + w_row) * row_stride;
                glo = *reinterpret_cast<const uint4*>(rp + (kn >> 1u) + w_half * 16u);
                ghi = *reinterpret_cast<const uint2*>(rp + lo_bytes + (kn >> 2u) + w_half * 8u);
            }
        }
        // Stage per-blk128 scales into LDS during even half-stage (zero extra barriers, zero extra VGPRs).
        if ((s & 1u) == 0u) {
            const uint32_t kb = s >> 1u;
            if (tid < 128u) {
                const uint32_t r = bm + tid;
                smAs[tid] = (r < M) ? act_scales_blk128[(size_t)r * nb + kb] : 0.0f;
            } else {
                const uint32_t c = bn + (tid - 128u);
                smWs[tid - 128u] = (c < N) ? d_hi6_lut64_f16_to_f32(scales_f16[(size_t)c * nb + kb]) : 0.0f;
            }
        }

        // Software-pipelined LDS fragment loads across ks=0..3.
        i32x4 a_cur[2], b_cur[4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][0]);
            a_cur[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][0]);
            b_cur[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            i32x4 a_nxt[2], b_nxt[4];
            if (ks + 1 < 4) {
                const uint32_t k_sub = (ks + 1) * 16u;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                    a_nxt[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                    b_nxt[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = d_wmma_iu8_w32(a_cur[mi], b_cur[ni], iacc[mi][ni]);
            if (ks + 1 < 4) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) a_cur[mi] = a_nxt[mi];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) b_cur[ni] = b_nxt[ni];
            }
        }

        if ((s & 1u) == 1u) {
            const float ws0 = smWs[wave_n + 0u  + lane16];
            const float ws1 = smWs[wave_n + 16u + lane16];
            const float ws2 = smWs[wave_n + 32u + lane16];
            const float ws3 = smWs[wave_n + 48u + lane16];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as = smAs[wave_m + mi * 16u + (uint32_t)(2 * i) + half_w];
                    facc[mi][0][i] = facc[mi][0][i] + (((float)iacc[mi][0][i] * as) * ws0);
                    facc[mi][1][i] = facc[mi][1][i] + (((float)iacc[mi][1][i] * as) * ws1);
                    facc[mi][2][i] = facc[mi][2][i] + (((float)iacc[mi][2][i] * as) * ws2);
                    facc[mi][3][i] = facc[mi][3][i] + (((float)iacc[mi][3][i] * as) * ws3);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        if (s + 1u < n_stages) {
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16])       = ga0;
            *reinterpret_cast<uint4*>(&smA[nxt][r64 + 64u][c16]) = ga1;
            store_w(nxt, glo, ghi);
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) out_C[(size_t)row * N + col] = facc[mi][ni][i];
            }
    }
}

__global__ void __launch_bounds__(256, 1) k_tf_sioq_hi6_lut64_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    d_tf_sioq_hi6_lut64_prefill(act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

inline hipError_t launch_hi6_lut64_gemm(
    const int8_t* act_i8, const float* act_scales_blk128,
    const uint8_t* codes, const uint8_t* hi_scales_packed,
    float* out_C, uint32_t M, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scales_blk128 || !codes || !hi_scales_packed || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL((k_tf_sioq_hi6_lut64_decode<1>), grid, 64, 0, stream, act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
    } else if (M <= 4u) {
        dim3 grid((N + 63u) / 64u);
        hipLaunchKernelGGL((k_tf_sioq_hi6_lut64_decode_4l<4>), grid, 256, 0, stream, act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 63u) / 64u);
        hipLaunchKernelGGL((k_tf_sioq_hi6_lut64_decode_4l<8>), grid, 256, 0, stream, act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
    } else {
        const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
        hipLaunchKernelGGL(k_tf_sioq_hi6_lut64_prefill, dim3(blocks), 256, 0, stream,
                           act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
    }
    return hipGetLastError();
}

} // namespace tf_hip_sioq_v098
