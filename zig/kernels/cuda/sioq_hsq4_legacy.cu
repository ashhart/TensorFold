// Legacy ABI SiOQ v0.9.8 HSQ4_GAUSS_G16 decode and prefill kernels (sm_70+).
#include "sioq_hsq4_legacy.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
#define TF_HSQ4_DEC_M1_LB __launch_bounds__(128, 10)
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256, 2)
#else
#define TF_HSQ4_DEC_M1_LB __launch_bounds__(128)
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256)
#endif

extern "C" __global__ void TF_HSQ4_DEC_M1_LB tf_sioq_hsq4_g16_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::legacy::hsq4_g16_decode_impl<1>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::legacy::hsq4_g16_decode_impl<4>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::legacy::hsq4_g16_decode_impl<8>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

// Prefill tile (BM=64 x BN=64, 256 threads, exact grid=((N+63)/64,(M+63)/64,1)).
extern "C" __global__ void TF_HSQ4_PREFILL_LB tf_sioq_hsq4_g16_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    constexpr int BM = 64, BN = 64, BK = 64, PAD = 16;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 2u) * 32u; // 2 warp rows x 32 = 64
    const uint32_t warp_n = (warp_id & 3u) * 16u;  // 4 warp cols x 16 = 64
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 6u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];
    __shared__ uint2 sm_half[16];
    tf_sioq_hsq4::legacy::load_sm_half(sm_half, tid);

    int32_t iacc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) iacc[mi][ni][r] = 0;

    const uint32_t r_loc = tid >> 2u; // 0..63
    const uint32_t q_k   = tid & 3u;  // 0..3 (16 weights/thread/stage)
    const uint32_t a_c   = q_k << 4u;
    const uint32_t gm_a  = bm + r_loc;
    const bool valid_a   = (gm_a < M);
    const uint32_t gr_w  = bn + r_loc;
    const bool valid_w   = (gr_w < N);

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        tf_sioq_hsq4::legacy::ptx_cp_async_16(
            &smA[st][r_loc][a_c],
            valid_a ? (const void*)(act_i8 + static_cast<size_t>(gm_a) * K + k0 + a_c)
                    : (const void*)act_i8,
            valid_a);
        tf_sioq_hsq4::legacy::ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_w) {
            const uint2 c8 = __ldcs(reinterpret_cast<const uint2*>(
                hsq_codes + static_cast<size_t>(gr_w) * (K >> 1u) + (k0 >> 1u) + (q_k << 3u)));
            const uint8_t sb = __ldg(sub_u4 + static_cast<size_t>(gr_w) * (K >> 5u) + (k0 >> 5u) + (q_k >> 1u));
            const uint2 t = sm_half[(q_k & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
            dst32[0] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x & 0xFFFFu);
            dst32[1] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x >> 16u);
            dst32[2] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y & 0xFFFFu);
            dst32[3] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y >> 16u);
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    __syncthreads();
    unpack_w(0u, 0u);
    tf_sioq_hsq4::legacy::ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        if (has_next) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tf_sioq_hsq4::legacy::ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (has_next) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            tf_sioq_hsq4::legacy::ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (r0 < M) ? __ldg(act_scale + r0) : 0.0f;
        const float as1 = (r1 < M) ? __ldg(act_scale + r1) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? tf_sioq_hsq4::f16_to_f32(__ldg(super_f16 + c0)) : 0.0f;
            const float ws1 = (c1 < N) ? tf_sioq_hsq4::f16_to_f32(__ldg(super_f16 + c1)) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r0) * N + c0] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][0]), as0), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r0) * N + c1] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][1]), as0), ws1);
            }
            if (r1 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r1) * N + c0] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][2]), as1), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r1) * N + c1] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][3]), as1), ws1);
            }
        }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    __shared__ __align__(16) uint8_t  sm_buf[2 * 8192];
    __shared__ __align__(16) uint16_t sm_tab_h[256];
    const uint32_t tid = threadIdx.x;
    sm_tab_h[tid] = __half_as_ushort(__float2half_rn(static_cast<float>(tf_sioq_hsq4::d_hsq4_g16_tab[tid])));
    __syncthreads();
    const bool full_tile = (blockIdx.y * 64u + 64u <= M) && (blockIdx.x * 64u + 64u <= N);
    if (full_tile) {
        tf_sioq_hsq4::legacy::hsq4_g16_sm70_prefill_64x64<true>(
            act_i8, act_scale, hsq_codes, super_f16, sub_u4, sm_buf, sm_tab_h, out_C, M, N, K);
    } else {
        tf_sioq_hsq4::legacy::hsq4_g16_sm70_prefill_64x64<false>(
            act_i8, act_scale, hsq_codes, super_f16, sub_u4, sm_buf, sm_tab_h, out_C, M, N, K);
    }
#else
    // Portable sm_75 (Turing) / fallback __dp4a prefill tile (BM=64 x BN=64 x BK=32, 256 thr)
    constexpr uint32_t BM = 64u, BN = 64u, BK = 32u;
    __shared__ uint2 sm_half[16];
    __shared__ uint32_t smA[BM][BK / 4u + 1u];
    __shared__ uint32_t smW[BN][BK / 4u + 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t ty = tid >> 4u;
    const uint32_t tx = tid & 15u;

    tf_sioq_hsq4::legacy::load_sm_half(sm_half, tid);
    __syncthreads();

    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);

    int32_t acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
#pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            const uint32_t idx = tid + u * 256u;
            const uint32_t r = idx >> 3u;
            const uint32_t c4 = idx & 7u;
            const uint32_t gm = bm + r;
            const uint32_t gk = k0 + (c4 << 2u);
            smA[r][c4] = (gm < M && gk < K)
                ? *reinterpret_cast<const uint32_t*>(act_i8 + static_cast<size_t>(gm) * K + gk)
                : 0u;
        }
        if (tid < 128u) {
            const uint32_t r = tid >> 1u;
            const uint32_t half = tid & 1u;
            const uint32_t gn = bn + r;
            const uint32_t dst_c = half * 4u;
            if (gn < N && k0 < K) {
                const uint8_t sb = sub_u4[static_cast<size_t>(gn) * sub_stride + (k0 >> 5u)];
                const uint2 t = sm_half[half ? (sb >> 4u) : (sb & 0x0Fu)];
                const uint2 c8 = *reinterpret_cast<const uint2*>(
                    hsq_codes + static_cast<size_t>(gn) * code_stride + (k0 >> 1u) + half * 8u);
                smW[r][dst_c + 0u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x & 0xFFFFu);
                smW[r][dst_c + 1u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x >> 16u);
                smW[r][dst_c + 2u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y & 0xFFFFu);
                smW[r][dst_c + 3u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y >> 16u);
            } else {
                smW[r][dst_c + 0u] = 0u;
                smW[r][dst_c + 1u] = 0u;
                smW[r][dst_c + 2u] = 0u;
                smW[r][dst_c + 3u] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t a4[4], w4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a4[i] = smA[ty * 4u + i][ks];
#pragma unroll
            for (int j = 0; j < 4; ++j) w4[j] = smW[tx * 4u + j][ks];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __dp4a(static_cast<int>(a4[i]), static_cast<int>(w4[j]), acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t gm = bm + ty * 4u + i;
        if (gm >= M) continue;
        const float as = __ldg(act_scale + gm);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t gn = bn + tx * 4u + j;
            if (gn < N) {
                const float ws = tf_sioq_hsq4::f16_to_f32(__ldg(super_f16 + gn));
                out_C[static_cast<size_t>(gm) * N + gn] =
                    __fmul_rn(__fmul_rn(static_cast<float>(acc[i][j]), as), ws);
            }
        }
    }
#endif
}
