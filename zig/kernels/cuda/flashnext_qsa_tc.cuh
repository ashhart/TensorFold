// TF_FLASHNEXT_QSA_TC_INDEX's opt-in tiles: 32x32 a CTA, m16n8k16 MMA, FP32 sums; default path stays bit-exact.
#pragma once

#include "common/qmm_frag.cuh"

namespace qsa_tc {

constexpr int TC_BM = 32;            // rows a CTA covers (tile_plan's default_bm)
constexpr int TC_BN = 32;            // pooled blocks a CTA covers (default_bn)
constexpr int TC_DI = 128;           // indexer head_dim
constexpr int TC_HI = 4;             // the tile kernels' four indexer heads (default_heads)
constexpr int TC_KT = TC_DI / 16;    // m16n8k16 steps over a head
constexpr int TC_PAD = 8;            // padded stage columns: a key row's banks rotate off its neighbours'
constexpr int TC_KW = TC_DI + TC_PAD;

// One tile's scores: 32x32 a CTA, m16n8k16 in K-ascending MMA order; CONTROL 1..4 plant the contract's faults.
template <bool PAGED, int CONTROL = 0>
__device__ __forceinline__ void scores_tc_body(const __nv_bfloat16* IQ,
                                               const __nv_bfloat16* POOLED, const int* POS0,
                                               float* SC, int NB, int RATIO, int TOP, int rows,
                                               const Pg& pg, int repeat = 0) {
    __shared__ __nv_bfloat16 ks[TC_BN][TC_KW];
    const int r0 = blockIdx.x * TC_BM, b0 = blockIdx.y * TC_BN;
    const int pos0 = POS0[0];
    const int r_end = min(r0 + TC_BM, rows);
    const int tile_cmax = (pos0 + r_end) / RATIO; // the last row's complete, the tile's widest need
    if (tile_cmax <= TOP || b0 >= tile_cmax) return;
    const int b_end = min(b0 + TC_BN, tile_cmax);
    for (int e = threadIdx.x; e < TC_BN * TC_DI / 4; e += blockDim.x) {
        const int bl = e / (TC_DI / 4), off = e % (TC_DI / 4), b = b0 + bl;
        uint2 v = make_uint2(0, 0);
        if (b < b_end) {
            const __nv_bfloat16* kb = POOLED + (PAGED ? page_row(pg, b, pg.ptok / RATIO, TC_DI) : static_cast<long long>(b) * TC_DI);
            v = *reinterpret_cast<const uint2*>(kb + 4 * off);
        }
        *reinterpret_cast<uint2*>(&ks[bl][4 * off]) = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int m0 = (warp & 1) * 16, n0 = (warp >> 1) * 8; // this warp's m16 x n8 tile
    float d[TC_HI][4];
#pragma unroll
    for (int h = 0; h < TC_HI; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[h][i] = 0.0f;
#pragma unroll
    for (int kt = 0; kt < TC_KT; ++kt) {
        const int kc = kt * 16 + (lane % 4) * 2;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&ks[n0 + lane / 4][kc]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&ks[n0 + lane / 4][kc + 8]);
#pragma unroll
        for (int h = 0; h < TC_HI; ++h) {
            const long long ra = r0 + m0 + lane / 4, rb = ra + 8;
            const __nv_bfloat16* qa = IQ + (ra * TC_HI + h) * TC_DI + kc;
            const __nv_bfloat16* qb = IQ + (rb * TC_HI + h) * TC_DI + kc;
            const uint32_t a[4] = {
                ra < r_end ? *reinterpret_cast<const uint32_t*>(qa) : 0u,
                rb < r_end ? *reinterpret_cast<const uint32_t*>(qb) : 0u,
                ra < r_end ? *reinterpret_cast<const uint32_t*>(qa + 8) : 0u,
                rb < r_end ? *reinterpret_cast<const uint32_t*>(qb + 8) : 0u,
            };
            qmm_frag::mma(d[h], a, b0, b1);
            if (CONTROL == 4) {
#pragma unroll
                for (int i = 0; i < 4; ++i) d[h][i] = __bfloat162float(__float2bfloat16_rn(d[h][i]));
            }
        }
    }
    const float scale = __fsqrt_rn(static_cast<float>(TC_DI));
    const int rr[2] = { r0 + m0 + lane / 4, r0 + m0 + lane / 4 + 8 };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = rr[i >> 1], b = b0 + n0 + (lane % 4) * 2 + (i & 1);
        if (r >= r_end || (CONTROL == 3 && b == b_end - 1)) continue;
        const int complete = (pos0 + r + 1) / RATIO;
        if (complete <= TOP || b >= complete) continue;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < TC_HI; ++h) total = __fadd_rn(total, CONTROL == 1 ? d[h][i] : fmaxf(d[h][i], 0.0f));
        if (CONTROL == 2) total = __fadd_rn(total, static_cast<float>(repeat));
        SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}

} // namespace qsa_tc
