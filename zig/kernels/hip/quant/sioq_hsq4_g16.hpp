#pragma once
// SiOQ v0.9.8 HSQ4_GAUSS_G16 decode and blk128 prefill HIP kernels.
namespace tf_hip_hsq4_g16 {

// Rows mg=1..16 (16 codes per row).
__device__ static constexpr int8_t k_hsq4_g16_tab[256] = {
      -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
     -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
     -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
     -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
     -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
     -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
     -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
     -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
     -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
     -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
     -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
     -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

__device__ __forceinline__ uint32_t unpack4(const uint8_t* sm_tab, uint32_t base16, uint32_t u16) {
    return ((uint32_t)sm_tab[base16 | ((u16 >> 0u) & 0x0Fu)])
         | ((uint32_t)sm_tab[base16 | ((u16 >> 4u) & 0x0Fu)] << 8u)
         | ((uint32_t)sm_tab[base16 | ((u16 >> 8u) & 0x0Fu)] << 16u)
         | ((uint32_t)sm_tab[base16 | ((u16 >> 12u) & 0x0Fu)] << 24u);
}

template <int MAX_M>
__device__ __forceinline__ void decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const bool valid_n = (n < N);
    const uint32_t n_safe = valid_n ? n : 0u;

    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_bytes = hsq_scales + static_cast<size_t>(N) * 2u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint8_t* row_codes = hsq_codes + static_cast<size_t>(n_safe) * code_stride;
    const uint8_t* row_subs = sub_bytes + static_cast<size_t>(n_safe) * sub_stride;

    int32_t iacc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) iacc[m] = 0;

    const uint32_t q_off = lane << 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
        const uint32_t k_idx = k0 + q_off;
        if (k_idx < K && valid_n) {
            const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + (k_idx >> 1u));
            const uint8_t sb = row_subs[k_idx >> 5u];
            const uint32_t base16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
            const uint32_t w0 = unpack4(sm_tab, base16, c8.x & 0xFFFFu);
            const uint32_t w1 = unpack4(sm_tab, base16, c8.x >> 16u);
            const uint32_t w2 = unpack4(sm_tab, base16, c8.y & 0xFFFFu);
            const uint32_t w3 = unpack4(sm_tab, base16, c8.y >> 16u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx);
                    int32_t d = iacc[m];
                    d = tf_hip_sioq_v098::d_sdot4(a16.x, w0, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.y, w1, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.z, w2, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.w, w3, d);
                    iacc[m] = d;
                }
            }
        }
    }

    const float ws = valid_n ? tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(super_f16[n_safe]) : 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        int32_t s = iacc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0u && valid_n && (MAX_M == 1 || static_cast<uint32_t>(m) < M)) {
            out_C[static_cast<size_t>(m) * N + n] = (static_cast<float>(s) * act_scale[m]) * ws;
        }
    }
}

} // namespace tf_hip_hsq4_g16

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hsq4_g16::decode_impl<1>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hsq4_g16::decode_impl<4>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hsq4_g16::decode_impl<8>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

// Per-128-K activation scale variant (act_mode = I8_BLK128, e.g. Muse-Glimmer mlp.down_proj).
namespace tf_hip_hsq4_g16 {

template <int MAX_M>
__device__ __forceinline__ void decode_blk128_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 3u;   // 0..3 -> 4 blocks of 128 per 512 K
    const uint32_t l8 = lane & 7u;     // 8 lanes x 16 elem = 128 elem
    const uint32_t n = blockIdx.x * 4u + wave;
    const bool valid_n = (n < N);
    const uint32_t n_safe = valid_n ? n : 0u;

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_bytes = hsq_scales + static_cast<size_t>(N) * 2u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint8_t* row_codes = hsq_codes + static_cast<size_t>(n_safe) * code_stride;
    const uint8_t* row_subs = sub_bytes + static_cast<size_t>(n_safe) * sub_stride;
    const float ws = valid_n ? tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(super_f16[n_safe]) : 0.0f;

    float facc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) facc[m] = 0.0f;

    const uint32_t q_off = lane << 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
        const uint32_t k_idx = k0 + q_off;
        const uint32_t kb = k_idx >> 7u;
        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (k_idx < K && valid_n) {
            const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + (k_idx >> 1u));
            const uint8_t sb = row_subs[k_idx >> 5u];
            const uint32_t base16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
            w0 = unpack4(sm_tab, base16, c8.x & 0xFFFFu);
            w1 = unpack4(sm_tab, base16, c8.x >> 16u);
            w2 = unpack4(sm_tab, base16, c8.y & 0xFFFFu);
            w3 = unpack4(sm_tab, base16, c8.y >> 16u);
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                int32_t d = 0;
                if (k_idx < K && valid_n) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx);
                    d = tf_hip_sioq_v098::d_sdot4(a16.x, w0, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.y, w1, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.z, w2, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.w, w3, d);
                }
                d += __shfl_xor(d, 4, 32);
                d += __shfl_xor(d, 2, 32);
                d += __shfl_xor(d, 1, 32);
                const float term = (l8 == 0u && k_idx < K && valid_n)
                    ? (static_cast<float>(d) * act_scales_blk128[static_cast<size_t>(m) * nb + kb])
                    : 0.0f;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float tb = __shfl(term, b * 8, 32);
                    if (lane == 0u && valid_n && (k0 + static_cast<uint32_t>(b * 128u)) < K) {
                        facc[m] += tb;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((MAX_M == 1 || static_cast<uint32_t>(m) < M) && lane == 0u && valid_n) {
            out_C[static_cast<size_t>(m) * N + n] = facc[m] * ws;
        }
    }
    (void)grp;
}

} // namespace tf_hip_hsq4_g16

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_blk128_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hsq4_g16::decode_blk128_impl<1>(act_i8, act_scales_blk128, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_blk128_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hsq4_g16::decode_blk128_impl<4>(act_i8, act_scales_blk128, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_blk128_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_hsq4_g16::decode_blk128_impl<8>(act_i8, act_scales_blk128, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_prefill_blk128(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ hsq4_scales,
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
    constexpr int BM = 128, BN = 128, LDS_STRIDE = 80, GM = 8;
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

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ float smAs[BM];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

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

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq4_scales);
    const uint8_t* sub_u4 = hsq4_scales + static_cast<size_t>(N) * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    __syncthreads();
    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (bn + w_row < N) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) = (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gsb0 = (bn + w_row < N) ? sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gsb0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gsb = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M) ga0 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gsb = sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }
        if ((s & 1u) == 0u) {
            const uint32_t kb = s >> 1u;
            if (tid < 128u) {
                const uint32_t r = bm + tid;
                smAs[tid] = (r < M) ? act_scales_blk128[static_cast<size_t>(r) * nb + kb] : 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = tf_hip_sioq_v098::d_wmma_iu8_w32(a_frag[mi], b_frag[ni], iacc[mi][ni]);
        }
        if ((s & 1u) == 1u) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as = smAs[wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w];
                    facc[mi][0][i] += static_cast<float>(iacc[mi][0][i]) * as;
                    facc[mi][1][i] += static_cast<float>(iacc[mi][1][i]) * as;
                    facc[mi][2][i] += static_cast<float>(iacc[mi][2][i]) * as;
                    facc[mi][3][i] += static_cast<float>(iacc[mi][3][i]) * as;
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (s + 1u < n_stages) {
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga0;
            *reinterpret_cast<uint4*>(&smA[nxt][r64 + 64u][c16]) = ga1;
            store_w(nxt, gpk, gsb);
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_hi6_lut64_f16_to_f32(super_f16[col]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    out_C[static_cast<size_t>(row) * N + col] = facc[mi][ni][i] * w_sc;
                }
            }
    }
}
