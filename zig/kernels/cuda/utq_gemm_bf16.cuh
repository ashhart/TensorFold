// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/utq_mma.cuh"
#include "utq_common.cuh"

namespace utq {

// Swizzled 3-stage cp.async BF16 Tensor Core GEMM (FP32 accum, optional per-column scales and output stride).
template <uint32_t BM, uint32_t BN>
__device__ __forceinline__ void utq_bf16_gemm_swz_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t ldc,
    uint32_t col_off) {
    static_assert((BM == 64u || BM == 128u) && BN == 128u, "BM must be 64 or 128, BN must be 128");
    constexpr uint32_t STAGES = 3u;
    constexpr uint32_t WM_TILES = BM / 64u;
    constexpr uint32_t MT = WM_TILES * 2u;

    alignas(16) __shared__ uint16_t s_A[STAGES][BM][32];
    alignas(16) __shared__ uint16_t s_B[STAGES][BN][32];

    const int2 tile = qmm_frag::tile_of(static_cast<int>(blockIdx.x), static_cast<int>(M), static_cast<int>(N),
        static_cast<int>(BM), static_cast<int>(BN), 8);
    const size_t m0 = static_cast<size_t>(tile.x);
    const size_t n0 = static_cast<size_t>(tile.y);
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t tg = lane & 3u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;

    const uint32_t r0 = tid >> 2;
    const uint32_t c0 = tid & 3u;
    const uint32_t a_swz0 = (c0 ^ ((r0 >> 1) & 3u)) * 8u;
    const uint32_t a_swz1 = (c0 ^ (((r0 + 64u) >> 1) & 3u)) * 8u;
    const uint32_t b_swz0 = a_swz0;
    const uint32_t b_swz1 = a_swz1;

    auto load_stage = [&](uint32_t st, uint32_t k0) {
        const bool a0_ok = (m0 + r0) < M;
        const __nv_bfloat16* ap0 = a0_ok ? (A + (m0 + r0) * K + k0 + c0 * 8u) : A;
        qmm_frag::cp16z(&s_A[st][r0][a_swz0], ap0, a0_ok);
        if constexpr (BM == 128u) {
            const bool a1_ok = (m0 + r0 + 64u) < M;
            const __nv_bfloat16* ap1 = a1_ok ? (A + (m0 + r0 + 64u) * K + k0 + c0 * 8u) : A;
            qmm_frag::cp16z(&s_A[st][r0 + 64u][a_swz1], ap1, a1_ok);
        }
        const bool b0_ok = (n0 + r0) < N;
        const __nv_bfloat16* bp0 = b0_ok ? (B + (n0 + r0) * K + k0 + c0 * 8u) : B;
        qmm_frag::cp16z(&s_B[st][r0][b_swz0], bp0, b0_ok);
        const bool b1_ok = (n0 + r0 + 64u) < N;
        const __nv_bfloat16* bp1 = b1_ok ? (B + (n0 + r0 + 64u) * K + k0 + c0 * 8u) : B;
        qmm_frag::cp16z(&s_B[st][r0 + 64u][b_swz1], bp1, b1_ok);
        qmm_frag::commit();
    };

    float acc[MT][4][4] = {};
    const uint32_t n_kb = K >> 5;
    if (n_kb > 0u) load_stage(0u, 0u);
    if (n_kb > 1u) load_stage(1u, 32u);

    const uint32_t a_lr_base = wm * (BM / 2u) + (lane & 15u);
    const uint32_t a_c_hi = (lane >> 4) & 1u;
    const uint32_t b_c_hi = (lane >> 3) & 1u;

    for (uint32_t kb = 0u; kb < n_kb; ++kb) {
        const uint32_t cur = kb % STAGES;
        if (kb + 1u < n_kb) {
            qmm_frag::wait<1>();
        } else {
            qmm_frag::wait<0>();
        }
        __syncthreads();
        if (kb + 2u < n_kb) {
            load_stage((kb + 2u) % STAGES, (kb + 2u) * 32u);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t a[MT][4];
            #pragma unroll
            for (uint32_t mi = 0u; mi < MT; ++mi) {
                const uint32_t lr = a_lr_base + mi * 16u;
                const uint32_t lc = ((ks * 2u + a_c_hi) ^ ((lr >> 1) & 3u)) * 8u;
                qmm_frag::ldmatrix4(a[mi], &s_A[cur][lr][lc]);
            }
            #pragma unroll
            for (uint32_t nj = 0u; nj < 2u; ++nj) {
                const uint32_t br = wn * 32u + nj * 16u + (lane & 7u) + ((lane & 16u) >> 1);
                const uint32_t bc = ((ks * 2u + b_c_hi) ^ ((br >> 1) & 3u)) * 8u;
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, &s_B[cur][br][bc]);
                #pragma unroll
                for (uint32_t mi = 0u; mi < MT; ++mi) {
                    qmm_frag::mma(acc[mi][nj * 2u], a[mi], b[0], b[1]);
                    qmm_frag::mma(acc[mi][nj * 2u + 1u], a[mi], b[2], b[3]);
                }
            }
        }
    }

    const size_t stride = ldc ? static_cast<size_t>(ldc) : static_cast<size_t>(N);
    #pragma unroll
    for (uint32_t nj = 0u; nj < 4u; ++nj) {
        const size_t nc0 = n0 + wn * 32u + nj * 8u + tg * 2u;
        const bool n0_ok = nc0 < N;
        const bool n1_ok = (nc0 + 1u) < N;
        const float sc0 = (scales && n0_ok) ? __ldg(scales + nc0) : 1.0f;
        const float sc1 = (scales && n1_ok) ? __ldg(scales + nc0 + 1u) : 1.0f;
        const size_t dst_c0 = static_cast<size_t>(col_off) + nc0;
        #pragma unroll
        for (uint32_t mi = 0u; mi < MT; ++mi) {
            const size_t mr0 = m0 + wm * (BM / 2u) + mi * 16u + g;
            const size_t mr1 = mr0 + 8u;
            if (mr0 < M && n0_ok) {
                const float v0 = scales ? (acc[mi][nj][0] * sc0) : acc[mi][nj][0];
                const float v1 = scales ? (acc[mi][nj][1] * sc1) : acc[mi][nj][1];
                __nv_bfloat16* p0 = C + mr0 * stride + dst_c0;
                if (n1_ok && ((reinterpret_cast<uintptr_t>(p0) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(p0) = __floats2bfloat162_rn(v0, v1);
                } else {
                    p0[0] = __float2bfloat16_rn(v0);
                    if (n1_ok) p0[1] = __float2bfloat16_rn(v1);
                }
            }
            if (mr1 < M && n0_ok) {
                const float v2 = scales ? (acc[mi][nj][2] * sc0) : acc[mi][nj][2];
                const float v3 = scales ? (acc[mi][nj][3] * sc1) : acc[mi][nj][3];
                __nv_bfloat16* p1 = C + mr1 * stride + dst_c0;
                if (n1_ok && ((reinterpret_cast<uintptr_t>(p1) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(p1) = __floats2bfloat162_rn(v2, v3);
                } else {
                    p1[0] = __float2bfloat16_rn(v2);
                    if (n1_ok) p1[1] = __float2bfloat16_rn(v3);
                }
            }
        }
    }
}

} // namespace utq
