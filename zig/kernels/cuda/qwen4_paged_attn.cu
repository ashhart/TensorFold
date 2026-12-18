// Qwen4's opt-in paged KV (no default open loads it): indexer scores through a page table, fn_qsa_scores' sums.

#include <cuda_bf16.h>
#include "flashnext_pdl.cuh"
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"

using namespace tf_glue;

namespace q4_paged {
#include "flashnext_pages.cuh"
}  // namespace q4_paged

using q4_paged::Pg;
using q4_paged::page_row;

// fn_qsa_scores line for line; only a pooled row's address goes through the table (POOLED: its part in page 0).
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_paged_exact(const __nv_bfloat16* IQ, const __nv_bfloat16* POOLED, const int* POS0, float* SC,
                              int NB, int HI, int RATIO, int TOP, Pg pg) { flashnext_pdl::enter();
    constexpr int DI = 128;
    __shared__ float qs[8][DI];
    const int r = blockIdx.x, j = blockIdx.y;
    const int complete = (POS0[0] + r + 1) / RATIO;
    if (complete <= TOP || j * 64 >= complete) return;
    for (int e = threadIdx.x; e < HI * DI; e += blockDim.x) qs[e / DI][e % DI] = bf(IQ[static_cast<long long>(r) * HI * DI + e]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = __fsqrt_rn(static_cast<float>(DI));
    uint2 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        raw[i] = b < complete ? *reinterpret_cast<const uint2*>(POOLED + page_row(pg, b, pg.ptok / RATIO, DI) + 4 * lane) : make_uint2(0, 0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        if (b >= complete) break;
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw[i]);
        float total = 0.0f;
        for (int h = 0; h < HI; ++h) {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) part = __fmaf_rn(bf(kb[e]), qs[h][4 * lane + e], part);
            total = __fadd_rn(total, fmaxf(warp_sum(part), 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}
