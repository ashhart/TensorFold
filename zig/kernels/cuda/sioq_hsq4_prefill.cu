// SiOQ v0.9.8 HSQ4_GAUSS_G16 blk128 and per-row rotated prefill kernels (sm_70+).
#include "sioq_hsq4_sm70.cuh"

namespace tf_sioq_hsq4 {

template <bool BLK128>
static __device__ __forceinline__ void hsq4_g16_prefill_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t nb = K >> 7u;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    const uint32_t tile_n = blockIdx.x;
    const uint32_t tile_m = blockIdx.y;
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 6u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];
    __shared__ int8_t sm_hsq4_tab[256];
    sm_hsq4_tab[tid] = d_hsq4_g16_tab[tid];

    int32_t iacc[2][4][4];
    float facc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) { iacc[mi][ni][r] = 0; facc[mi][ni][r] = 0.0f; }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k = tid & 3u;
    const uint32_t a_c = q_k << 4u;
    const uint32_t gr = bn + r_loc;
    const bool valid_gr = (gr < N);

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void*)(act_i8 + static_cast<size_t>(bm + r_loc) * K + k0 + a_c) : (const void*)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void*)(act_i8 + static_cast<size_t>(bm + r_loc + 64u) * K + k0 + a_c) : (const void*)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_gr) {
            const uint32_t* cp32 = reinterpret_cast<const uint32_t*>(hsq_codes + static_cast<size_t>(gr) * (K >> 1u) + (k0 >> 1u) + (q_k << 3u));
            const uint8_t sb = __ldg(sub_u4 + static_cast<size_t>(gr) * (K >> 5u) + (k0 >> 5u) + (q_k >> 1u));
            const uint32_t m_off = static_cast<uint32_t>((q_k & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
            const int8_t* rl = sm_hsq4_tab + m_off;
            const uint32_t w0 = cp32[0];
            const uint32_t w1 = cp32[1];
            dst32[0] = hsq4_g16_pack4(w0 & 0xFFFFu, rl);
            dst32[1] = hsq4_g16_pack4(w0 >> 16u,    rl);
            dst32[2] = hsq4_g16_pack4(w1 & 0xFFFFu, rl);
            dst32[3] = hsq4_g16_pack4(w1 >> 16u,    rl);
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    __syncthreads();
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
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
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if constexpr (BLK128) {
            if ((s & 1u) == 1u) {
                const uint32_t kb = s >> 1u;
                const uint32_t r00 = bm + warp_m + gid;
                const uint32_t r01 = r00 + 8u;
                const uint32_t r10 = r00 + 16u;
                const uint32_t r11 = r10 + 8u;
                const float as00 = (r00 < M) ? __ldg(act_scales + static_cast<size_t>(r00) * nb + kb) : 0.0f;
                const float as01 = (r01 < M) ? __ldg(act_scales + static_cast<size_t>(r01) * nb + kb) : 0.0f;
                const float as10 = (r10 < M) ? __ldg(act_scales + static_cast<size_t>(r10) * nb + kb) : 0.0f;
                const float as11 = (r11 < M) ? __ldg(act_scales + static_cast<size_t>(r11) * nb + kb) : 0.0f;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn(static_cast<float>(iacc[0][ni][0]), as00));
                    facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn(static_cast<float>(iacc[0][ni][1]), as00));
                    facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn(static_cast<float>(iacc[0][ni][2]), as01));
                    facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn(static_cast<float>(iacc[0][ni][3]), as01));
                    facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn(static_cast<float>(iacc[1][ni][0]), as10));
                    facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn(static_cast<float>(iacc[1][ni][1]), as10));
                    facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn(static_cast<float>(iacc[1][ni][2]), as11));
                    facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn(static_cast<float>(iacc[1][ni][3]), as11));
                    iacc[0][ni][0] = iacc[0][ni][1] = iacc[0][ni][2] = iacc[0][ni][3] = 0;
                    iacc[1][ni][0] = iacc[1][ni][1] = iacc[1][ni][2] = iacc[1][ni][3] = 0;
                }
            }
        }
        if (has_next) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (!BLK128 && r0 < M) ? __ldg(act_scales + r0) : 0.0f;
        const float as1 = (!BLK128 && r1 < M) ? __ldg(act_scales + r1) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? f16_to_f32(__ldg(super_f16 + c0)) : 0.0f;
            const float ws1 = (c1 < N) ? f16_to_f32(__ldg(super_f16 + c1)) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r0) * N + c0] = BLK128 ? __fmul_rn(facc[mi][ni][0], ws0) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][0]), as0), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r0) * N + c1] = BLK128 ? __fmul_rn(facc[mi][ni][1], ws1) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][1]), as0), ws1);
            }
            if (r1 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r1) * N + c0] = BLK128 ? __fmul_rn(facc[mi][ni][2], ws0) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][2]), as1), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r1) * N + c1] = BLK128 ? __fmul_rn(facc[mi][ni][3], ws1) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][3]), as1), ws1);
            }
        }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    // Volta sm_70 HMMA.884 biased16 exact-integer prefill (BM=128, BN=64, BK=32, 256 thr, 2 CTAs/SM).
    if (M == 0u || N == 0u || K == 0u) return;
    constexpr int BM = 128, BN = 64, SB = (BM + BN) * 64;
    (void)BN;
    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_tab_h[256];
    __shared__ __align__(16) float    sm_as[2][BM];

    const int tid  = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    sm_tab_h[tid] = __half_as_ushort(__float2half_rn(static_cast<float>(d_hsq4_g16_tab[tid])));
    if constexpr (BLK128) {
        if (tid < BM) {
            sm_as[0][tid] = (row0 + tid < static_cast<int>(M))
                ? __ldg(act_scales + static_cast<size_t>(row0 + tid) * nb)
                : 0.0f;
        }
    }
    __syncthreads();

    // Dispatch single body (avoids dual-body register pressure / spilling under launch_bounds(256, 2)).
    hsq4_g16_sm70_prefill_body<BLK128, false>(
        act_i8, act_scales, hsq_codes, super_f16, sub_u4,
        sm_buf, sm_tab_h, sm_as, out_C, M, N, K);
#else
    // Generic fallback (grid covers (ceil(N/64), ceil(M/128)), 256 threads).
    const uint32_t bm = blockIdx.y * 128u;
    const uint32_t bn = blockIdx.x * 64u;
    const uint32_t tid = threadIdx.x;
    __shared__ int8_t sm_hsq4_tab[256];
    sm_hsq4_tab[tid] = d_hsq4_g16_tab[tid];
    __syncthreads();
    for (uint32_t idx = tid; idx < 128u * 64u; idx += 256u) {
        const uint32_t rm = idx >> 6u;
        const uint32_t rn = idx & 63u;
        const uint32_t m = bm + rm;
        const uint32_t n = bn + rn;
        if (m >= M || n >= N) continue;
        const uint32_t* codes32 = reinterpret_cast<const uint32_t*>(hsq_codes + static_cast<size_t>(n) * (K >> 1u));
        const uint8_t* sub_row = sub_u4 + static_cast<size_t>(n) * (K >> 5u);
        const int8_t* a_row = act_i8 + static_cast<size_t>(m) * K;
        float facc = 0.0f;
        int32_t iacc = 0;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            int32_t d = 0;
            for (uint32_t g16 = 0u; g16 < 8u; ++g16) {
                const uint8_t sub_byte = __ldg(sub_row + kb * 4u + (g16 >> 1u));
                const uint32_t mg4 = (g16 & 1u) ? static_cast<uint32_t>(sub_byte >> 4u) : static_cast<uint32_t>(sub_byte & 0x0Fu);
                const int8_t* rl = sm_hsq4_tab + (mg4 << 4u);
                const uint32_t w32a = __ldg(codes32 + kb * 16u + g16 * 2u + 0u);
                const uint32_t w32b = __ldg(codes32 + kb * 16u + g16 * 2u + 1u);
                const uint4 a16 = *reinterpret_cast<const uint4*>(a_row + (kb << 7u) + (g16 << 4u));
                d = __dp4a(static_cast<int>(a16.x), static_cast<int>(hsq4_g16_pack4(w32a & 0xFFFFu, rl)), d);
                d = __dp4a(static_cast<int>(a16.y), static_cast<int>(hsq4_g16_pack4(w32a >> 16u,    rl)), d);
                d = __dp4a(static_cast<int>(a16.z), static_cast<int>(hsq4_g16_pack4(w32b & 0xFFFFu, rl)), d);
                d = __dp4a(static_cast<int>(a16.w), static_cast<int>(hsq4_g16_pack4(w32b >> 16u,    rl)), d);
            }
            if constexpr (BLK128) {
                facc = __fadd_rn(facc, __fmul_rn(static_cast<float>(d), __ldg(act_scales + static_cast<size_t>(m) * nb + kb)));
            } else {
                iacc += d;
            }
        }
        const float ws = f16_to_f32(__ldg(super_f16 + n));
        out_C[static_cast<size_t>(m) * N + n] = BLK128
            ? __fmul_rn(facc, ws)
            : __fmul_rn(__fmul_rn(static_cast<float>(iacc), __ldg(act_scales + m)), ws);
    }
#endif
}

// Uniform HI6_G128 Decode & Prefill (for NemoChonk HI6_G128 on sm_80+/sm_121a/sm_70)

} // namespace tf_sioq_hsq4

extern "C" {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256, 2)
#else
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256)
#endif
__global__ void TF_HSQ4_PREFILL_LB tf_sioq_hsq4_g16_prefill_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_prefill_impl<true>(a, as, c, s, out, M, N, K);
}
__global__ void TF_HSQ4_PREFILL_LB tf_sioq_hsq4_g16_prefill_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_prefill_impl<false>(a, as, c, s, out, M, N, K);
}
#undef TF_HSQ4_PREFILL_LB

} // extern "C"
