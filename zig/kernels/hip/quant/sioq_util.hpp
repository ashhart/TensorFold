#pragma once
// SiOQ v0.9.8 cast, concat, FWHT-128 quant, and uniform HI6 HIP kernels.
namespace tf_hip_sioq_util {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        return static_cast<uint16_t>(u >> 16u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

__device__ __forceinline__ void fwht128_wave32_4x(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
#pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float p0 = __shfl_xor(v0, m, 32);
        const float p1 = __shfl_xor(v1, m, 32);
        const float p2 = __shfl_xor(v2, m, 32);
        const float p3 = __shfl_xor(v3, m, 32);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
}

__device__ __forceinline__ uint32_t hi6_unif_unpack4(uint32_t lo16, uint32_t h8) {
    const uint32_t b0 = lo16 & 0xFFu, b1 = (lo16 >> 8u) & 0xFFu;
    const uint32_t u0 = (b0 & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = (b0 >> 4u)   | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = (b1 & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = (b1 >> 4u)   | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

__device__ __forceinline__ void load_4f(const void* x_in, uint32_t in_kind, size_t off,
                                        float& v0, float& v1, float& v2, float& v3) {
    if (in_kind == 2u) {
        const uint2 bv = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_in) + off);
        v0 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
        v1 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16u));
        v2 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
        v3 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16u));
    } else {
        const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(x_in) + off);
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }
}

__device__ __forceinline__ float silu_f32(float g) {
    return g / (1.0f + expf(-g));
}

__device__ __forceinline__ int8_t clamp_i8_rn(float x) {
    if (!isfinite(x)) return 0;
    const int32_t q = max(-127, min(127, static_cast<int32_t>(rintf(x))));
    return static_cast<int8_t>(q);
}

} // namespace tf_hip_sioq_util

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_f32_to_bf16(
    const float* __restrict__ in_f32,
    uint16_t* __restrict__ out_bf16,
    uint64_t count) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out_bf16[idx] = tf_hip_sioq_util::f32_to_bf16_bits(in_f32[idx]);
}

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_concat_cols_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    uint32_t rows,
    uint32_t cols_a,
    uint32_t cols_b) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    const uint32_t cols_out = cols_a + cols_b;
    const uint64_t total = static_cast<uint64_t>(rows) * cols_out;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / cols_out);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * cols_out);
    out[idx] = (c < cols_a)
        ? a[static_cast<size_t>(r) * cols_a + c]
        : b[static_cast<size_t>(r) * cols_b + (c - cols_a)];
}

// Signed FWHT-128 + INT8 Quantization (per-blk128 for HI6, per-row for HSQ4)

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_fwht128_quant_i8_blk128(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M,
    uint32_t K,
    uint32_t in_kind) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    #pragma clang fp contract(off)
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = K >> 7u;
    const float inv_sqrt128 = 0.088388347648318443f;

    const size_t row_off = static_cast<size_t>(row) * K;
    int8_t* q_row = act_i8 + row_off;
    float* s_row = act_scales_blk128 + static_cast<size_t>(row) * nb;

    for (uint32_t kb = wave_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float v0, v1, v2, v3;
        tf_hip_sioq_util::load_4f(x_in, in_kind, row_off + off, v0, v1, v2, v3);
        if (rot_signs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v0 *= rs.x; v1 *= rs.y; v2 *= rs.z; v3 *= rs.w;
            tf_hip_sioq_util::fwht128_wave32_4x(v0, v1, v2, v3, lane);
            v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
        }
        const bool nf = __any(!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3));
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sc = (nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            tf_hip_sioq_util::clamp_i8_rn(v0 * inv_sc), tf_hip_sioq_util::clamp_i8_rn(v1 * inv_sc),
            tf_hip_sioq_util::clamp_i8_rn(v2 * inv_sc), tf_hip_sioq_util::clamp_i8_rn(v3 * inv_sc));
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_fwht128_quant_i8_row(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale_row,
    uint32_t M,
    uint32_t K,
    uint32_t in_kind) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    #pragma clang fp contract(off)
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = K >> 7u;
    const float inv_sqrt128 = 0.088388347648318443f;
    const size_t row_off = static_cast<size_t>(row) * K;
    int8_t* q_row = act_i8 + row_off;

    __shared__ float sm_max[4];
    float lmax = 0.0f;
    bool nf = false;
    // Fast LDS cache when K <= 4096 (16 KiB) to avoid running FWHT twice.
    __shared__ float sm_rot[4096];
    const bool use_cache = (K <= 4096u);

    for (uint32_t kb = wave_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float v0, v1, v2, v3;
        tf_hip_sioq_util::load_4f(x_in, in_kind, row_off + off, v0, v1, v2, v3);
        if (rot_signs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v0 *= rs.x; v1 *= rs.y; v2 *= rs.z; v3 *= rs.w;
            tf_hip_sioq_util::fwht128_wave32_4x(v0, v1, v2, v3, lane);
            v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
        }
        if (use_cache) {
            *reinterpret_cast<float4*>(sm_rot + off) = make_float4(v0, v1, v2, v3);
        }
        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) nf = true;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    if (__any(nf)) lmax = NAN;
    if (lane == 0u) sm_max[wave_id] = lmax;
    __syncthreads();
    const bool row_nf = !isfinite(sm_max[0]) || !isfinite(sm_max[1]) || !isfinite(sm_max[2]) || !isfinite(sm_max[3]);
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (row_nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
    const float inv_sc = 1.0f / sc;
    if (tid == 0u) act_scale_row[row] = sc;

    for (uint32_t kb = wave_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float v0, v1, v2, v3;
        if (use_cache) {
            const float4 cv = *reinterpret_cast<const float4*>(sm_rot + off);
            v0 = cv.x; v1 = cv.y; v2 = cv.z; v3 = cv.w;
        } else {
            tf_hip_sioq_util::load_4f(x_in, in_kind, row_off + off, v0, v1, v2, v3);
            if (rot_signs) {
                const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
                v0 *= rs.x; v1 *= rs.y; v2 *= rs.z; v3 *= rs.w;
                tf_hip_sioq_util::fwht128_wave32_4x(v0, v1, v2, v3, lane);
                v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
            }
        }
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            tf_hip_sioq_util::clamp_i8_rn(v0 * inv_sc), tf_hip_sioq_util::clamp_i8_rn(v1 * inv_sc),
            tf_hip_sioq_util::clamp_i8_rn(v2 * inv_sc), tf_hip_sioq_util::clamp_i8_rn(v3 * inv_sc));
    }
}

// HI6 Uniform G128 (tier=23, scale_mode=12): Decode M=1/4/8 & Prefill WMMA

namespace tf_hip_hi6_unif {

using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
using tf_hip_sioq_v098::d_hi6_lut64_half16_sum;
using tf_hip_sioq_v098::d_sdot4;
using tf_hip_sioq_v098::i32x4;
using tf_hip_sioq_v098::i32x8;
using tf_hip_sioq_util::hi6_unif_unpack4;

template <int MT>
__device__ __forceinline__ void decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = static_cast<size_t>(K >> 1u);
    const size_t row_stride = lo_bytes + static_cast<size_t>(K >> 2u);
    const uint8_t* rp = codes + static_cast<size_t>(n) * row_stride;
    const uint16_t* sr = scales_f16 + static_cast<size_t>(n) * nb;

    float facc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) facc[m] = 0.0f;

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        const uint32_t kk = (kb << 7u) + (lane << 2u);
        const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(rp + (kk >> 1u));
        const uint8_t h8 = rp[lo_bytes + (kk >> 2u)];
        const uint32_t w4 = hi6_unif_unpack4(lo16, h8);
        const float ws = d_hi6_lut64_f16_to_f32(sr[kb]);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || static_cast<uint32_t>(m) < M) {
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_i8 + static_cast<size_t>(m) * K + kk);
                int32_t d = d_sdot4(a4, w4, 0);
                d += __shfl_xor(d, 16, 32);
                d += __shfl_xor(d, 8, 32);
                d += __shfl_xor(d, 4, 32);
                d += __shfl_xor(d, 2, 32);
                d += __shfl_xor(d, 1, 32);
                if (lane == 0u) {
                    const float as = act_scales_blk128[static_cast<size_t>(m) * nb + kb];
                    facc[m] = facc[m] + ((static_cast<float>(d) * as) * ws);
                }
            }
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || static_cast<uint32_t>(m) < M) {
                out_C[static_cast<size_t>(m) * N + n] = facc[m];
            }
        }
    }
}

} // namespace tf_hip_hi6_unif

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hi6_unif_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hi6_unif::decode_impl<1>(act_i8, act_scales_blk128, codes, scales_f16, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hi6_unif_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hi6_unif::decode_impl<4>(act_i8, act_scales_blk128, codes, scales_f16, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hi6_unif_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hi6_unif::decode_impl<8>(act_i8, act_scales_blk128, codes, scales_f16, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hi6_unif_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;
    using tf_hip_sioq_util::hi6_unif_unpack4;

    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min(static_cast<uint32_t>(GM), grid_m - first_pid_m);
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
    const size_t lo_bytes = static_cast<size_t>(K >> 1u);
    const size_t row_stride = lo_bytes + static_cast<size_t>(K >> 2u);

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ float smAs[BM];
    __shared__ float smWs[BN];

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

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;

    auto store_w = [&](uint32_t st, uint4 lo16, uint2 hi8) {
        if (bn + w_row < N) {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                hi6_unif_unpack4(lo16.x & 0xFFFFu, (hi8.x >>  0u) & 0xFFu),
                hi6_unif_unpack4(lo16.x >> 16u,    (hi8.x >>  8u) & 0xFFu),
                hi6_unif_unpack4(lo16.y & 0xFFFFu, (hi8.x >> 16u) & 0xFFu),
                hi6_unif_unpack4(lo16.y >> 16u,    (hi8.x >> 24u) & 0xFFu));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                hi6_unif_unpack4(lo16.z & 0xFFFFu, (hi8.y >>  0u) & 0xFFu),
                hi6_unif_unpack4(lo16.z >> 16u,    (hi8.y >>  8u) & 0xFFu),
                hi6_unif_unpack4(lo16.w & 0xFFFFu, (hi8.y >> 16u) & 0xFFu),
                hi6_unif_unpack4(lo16.w >> 16u,    (hi8.y >> 24u) & 0xFFu));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) = (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 lo0 = make_uint4(0, 0, 0, 0);
        uint2 hi0 = make_uint2(0, 0);
        if (bn + w_row < N) {
            const uint8_t* rp = codes + static_cast<size_t>(bn + w_row) * row_stride;
            lo0 = *reinterpret_cast<const uint4*>(rp + w_half * 16u);
            hi0 = *reinterpret_cast<const uint2*>(rp + lo_bytes + w_half * 8u);
        }
        store_w(0u, lo0, hi0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), glo = make_uint4(0, 0, 0, 0);
        uint2 ghi = make_uint2(0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M) ga0 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                const uint8_t* rp = codes + static_cast<size_t>(bn + w_row) * row_stride;
                glo = *reinterpret_cast<const uint4*>(rp + (kn >> 1u) + w_half * 16u);
                ghi = *reinterpret_cast<const uint2*>(rp + lo_bytes + (kn >> 2u) + w_half * 8u);
            }
        }
        if ((s & 1u) == 0u) {
            const uint32_t kb = s >> 1u;
            if (tid < 128u) {
                const uint32_t r = bm + tid;
                smAs[tid] = (r < M) ? act_scales_blk128[static_cast<size_t>(r) * nb + kb] : 0.0f;
            } else {
                const uint32_t c = bn + (tid - 128u);
                smWs[tid - 128u] = (c < N) ? d_hi6_lut64_f16_to_f32(scales_f16[static_cast<size_t>(c) * nb + kb]) : 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_cur[2], b_cur[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                a_cur[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                b_cur[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = tf_hip_sioq_v098::d_wmma_iu8_w32(a_cur[mi], b_cur[ni], iacc[mi][ni]);
        }
        if ((s & 1u) == 1u) {
            const float ws0 = smWs[wave_n + 0u + lane16];
            const float ws1 = smWs[wave_n + 16u + lane16];
            const float ws2 = smWs[wave_n + 32u + lane16];
            const float ws3 = smWs[wave_n + 48u + lane16];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as = smAs[wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w];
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
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga0;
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
                const uint32_t row = bm + wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) out_C[static_cast<size_t>(row) * N + col] = facc[mi][ni][i];
            }
    }
}
