#pragma once
// Shared TFQ3 FP16 m16n8k16 Tensor Core tile primitives for dense and grouped MoE kernels.
#include "common/qmm_frag.cuh"
#include "tfq3_pdl.cuh"

__device__ __forceinline__ void tfq3_stage_b24(
    __half* dst, __half2 q0a, __half2 q0b, __half2 q1a, __half2 q1b, int2 home
) {
    __half2* p0 = reinterpret_cast<__half2*>(dst + home.y * 24 + home.x);
    __half2* p1 = reinterpret_cast<__half2*>(dst + (home.y + 8) * 24 + home.x);
    p0[0] = q0a; p0[1] = q0b; p1[0] = q1a; p1[1] = q1b;
}

__device__ __forceinline__ void tfq3_mma_f16_16x16x16(
    float (&b0)[8], const __half* __restrict__ tg_a, int kb, const __half* __restrict__ tg_b, uint32_t lane
) {
    uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = tg_a + g * 136u + kb * 16 + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a[4] = {
        *reinterpret_cast<const uint32_t*>(a0p),
        *reinterpret_cast<const uint32_t*>(a1p),
        *reinterpret_cast<const uint32_t*>(a0p + 8u),
        *reinterpret_cast<const uint32_t*>(a1p + 8u),
    };
    const __half* b0p = tg_b + g * 24u + t;
    const __half* b1p = b0p + 8u * 24u;
    const uint32_t b_lo[2] = {
        *reinterpret_cast<const uint32_t*>(b0p),
        *reinterpret_cast<const uint32_t*>(b0p + 8u),
    };
    const uint32_t b_hi[2] = {
        *reinterpret_cast<const uint32_t*>(b1p),
        *reinterpret_cast<const uint32_t*>(b1p + 8u),
    };
    float d0[4] = {b0[0], b0[1], b0[2], b0[3]};
    float d1[4] = {b0[4], b0[5], b0[6], b0[7]};
    qmm_frag::mma_f16_v(d0, a, b_lo);
    qmm_frag::mma_f16_v(d1, a, b_hi);
    b0[0] = d0[0]; b0[1] = d0[1]; b0[2] = d0[2]; b0[3] = d0[3];
    b0[4] = d1[0]; b0[5] = d1[1]; b0[6] = d1[2]; b0[7] = d1[3];
}

// One 128-K column block for a 16-row tile (1 warp = 16 output cols), scaled by sc0[bc].
template <uint32_t BITS>
__device__ __forceinline__ void tfq3_wmma_bc(
    const uint32_t* __restrict__ w_s, const __half* __restrict__ sc0, uint32_t bc,
    const Tfq3Tables* __restrict__ T, uint32_t& st, uint32_t lane, int2 home,
    const __half* __restrict__ tg_a, __half* __restrict__ tg_b_warp, float (&acc)[8], uint64_t w_pol = 0
) {
    float b0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    __half2 q0a, q0b, q1a, q1b;
    if constexpr (BITS == 4u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(bc) * 8ull * 32ull);
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint4 v = tfq3_ldg_u4_l2(&p[h * 32u + lane], w_pol);
            uint32_t uv[4] = {v.x, v.y, v.z, v.w};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_4b(st, uv[j], T, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(tg_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                tfq3_mma_f16_16x16x16(b0, tg_a, kb + j, tg_b_warp, lane);
            }
        }
    } else if constexpr (BITS == 3u) {
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(bc) * 6ull + h * 3ull) * 32ull + lane;
            uint32_t a0 = tfq3_ldg_u32_l2(&p[0], w_pol);
            uint32_t a1 = tfq3_ldg_u32_l2(&p[32], w_pol);
            uint32_t a2 = tfq3_ldg_u32_l2(&p[64], w_pol);
            uint32_t mv[4] = {a0 >> 8, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu, a2 & 0xFFFFFFu};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_3b(st, mv[j], T, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(tg_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                tfq3_mma_f16_16x16x16(b0, tg_a, kb + j, tg_b_warp, lane);
            }
        }
    } else {
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(bc) * 10ull + h * 5ull) * 32ull + lane;
            uint32_t w0 = tfq3_ldg_u32_l2(&p[0], w_pol);
            uint32_t w1 = tfq3_ldg_u32_l2(&p[32], w_pol);
            uint32_t w2 = tfq3_ldg_u32_l2(&p[64], w_pol);
            uint32_t w3 = tfq3_ldg_u32_l2(&p[96], w_pol);
            uint32_t w4 = tfq3_ldg_u32_l2(&p[128], w_pol);
            uint32_t hv[4] = {w0 >> 24, (w1 >> 16) & 255u, (w2 >> 8) & 255u, w3 & 255u};
            uint32_t lv[4] = {(w0 << 8) | (w1 >> 24), (w1 << 16) | (w2 >> 16), (w2 << 24) | (w3 >> 8), w4};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_5b(st, hv[j], lv[j], T, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(tg_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                tfq3_mma_f16_16x16x16(b0, tg_a, kb + j, tg_b_warp, lane);
            }
        }
    }
    float fsv = __half2float(__ldg(&sc0[bc]));
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(b0[i], fsv, acc[i]);
}

// One 128-K column block for a BM=64 tile (up to 4 x 16-row subtiles sharing decoded weights), scaled by sc0[bc].
template <uint32_t BITS>
__device__ __forceinline__ void tfq3_wmma_bc64(
    const uint32_t* __restrict__ w_s, const __half* __restrict__ sc0, uint32_t bc,
    const Tfq3Tables* __restrict__ T, uint32_t& st, uint32_t lane, int2 home, uint32_t nb,
    const __half* __restrict__ tg_a, __half* __restrict__ tg_b_warp, float (&acc)[4][8], uint64_t w_pol
) {
    float b0[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
    }
    __half2 q0a, q0b, q1a, q1b;
    if constexpr (BITS == 4u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(bc) * 8ull * 32ull);
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint4 v = tfq3_ldg_u4_l2(&p[h * 32u + lane], w_pol);
            uint32_t uv[4] = {v.x, v.y, v.z, v.w};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_4b(st, uv[j], T, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(tg_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) if (ms * 16u < nb) tfq3_mma_f16_16x16x16(b0[ms], tg_a + ms * 16u * 136u, kb + j, tg_b_warp, lane);
            }
        }
    } else if constexpr (BITS == 3u) {
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(bc) * 6ull + h * 3ull) * 32ull + lane;
            uint32_t a0 = tfq3_ldg_u32_l2(&p[0], w_pol);
            uint32_t a1 = tfq3_ldg_u32_l2(&p[32], w_pol);
            uint32_t a2 = tfq3_ldg_u32_l2(&p[64], w_pol);
            uint32_t mv[4] = {a0 >> 8, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu, a2 & 0xFFFFFFu};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_3b(st, mv[j], T, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(tg_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) if (ms * 16u < nb) tfq3_mma_f16_16x16x16(b0[ms], tg_a + ms * 16u * 136u, kb + j, tg_b_warp, lane);
            }
        }
    } else {
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(bc) * 10ull + h * 5ull) * 32ull + lane;
            uint32_t w0 = tfq3_ldg_u32_l2(&p[0], w_pol);
            uint32_t w1 = tfq3_ldg_u32_l2(&p[32], w_pol);
            uint32_t w2 = tfq3_ldg_u32_l2(&p[64], w_pol);
            uint32_t w3 = tfq3_ldg_u32_l2(&p[96], w_pol);
            uint32_t w4 = tfq3_ldg_u32_l2(&p[128], w_pol);
            uint32_t hv[4] = {w0 >> 24, (w1 >> 16) & 255u, (w2 >> 8) & 255u, w3 & 255u};
            uint32_t lv[4] = {(w0 << 8) | (w1 >> 24), (w1 << 16) | (w2 >> 16), (w2 << 24) | (w3 >> 8), w4};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_5b(st, hv[j], lv[j], T, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(tg_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) if (ms * 16u < nb) tfq3_mma_f16_16x16x16(b0[ms], tg_a + ms * 16u * 136u, kb + j, tg_b_warp, lane);
            }
        }
    }
    float fsv = __half2float(__ldg(&sc0[bc]));
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        if (ms * 16u < nb) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsv, acc[ms][i]);
        }
    }
}
