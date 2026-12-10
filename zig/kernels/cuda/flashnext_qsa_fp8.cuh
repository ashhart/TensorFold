#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace qsa_tile {
__device__ __forceinline__ float fp8_value(__nv_fp8_storage_t x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3)));
}

// vLLM's QSA score is sum(ReLU(dot(keys, query))) over heads, without a 1/sqrt(D) factor.
template <int R, int HI, bool PAGED>
__device__ __forceinline__ void scores_body_fp8(const __nv_fp8_storage_t* __restrict__ IQ,
                                                const __nv_fp8_storage_t* __restrict__ POOLED,
                                                const int* __restrict__ POS0, float* __restrict__ SC, int NB,
                                                int RATIO, int TOP, int rows, const Pg& pg) {
    __shared__ float4 qs[R][HI][DI / 4];
    const int r0 = blockIdx.x * R, b = blockIdx.y * 256 + threadIdx.x;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || blockIdx.y * 256 >= cmax) return;
    for (int e = threadIdx.x; e < R * HI * DI / 4; e += blockDim.x) {
        const int ri = e / (HI * DI / 4), rem = e % (HI * DI / 4), r = min(r0 + ri, rows - 1);
        const __nv_fp8_storage_t* src = IQ + static_cast<long long>(r) * HI * DI + rem * 4;
        reinterpret_cast<float4*>(qs)[e] = make_float4(fp8_value(src[0]), fp8_value(src[1]), fp8_value(src[2]), fp8_value(src[3]));
    }
    __syncthreads();
    if (b >= cmax) return;
    Stack st[R][HI];
    const __nv_fp8_storage_t* kb = POOLED + (PAGED ? page_fp8_row(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float k[16][4];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int l = rev5(c + 16 * half);
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(kb + 4 * l);
            const __nv_fp8_storage_t* p = reinterpret_cast<const __nv_fp8_storage_t*>(&raw);
#pragma unroll
            for (int e = 0; e < 4; ++e) k[c][e] = fp8_value(p[e]);
        }
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int cc = c + 16 * half, l = rev5(cc);
#pragma unroll
            for (int ri = 0; ri < R; ++ri)
#pragma unroll
                for (int h = 0; h < HI; ++h) {
                    const float4 q4 = qs[ri][h][l];
                    float part = 0.0f;
                    part = __fmaf_rn(k[c][0], q4.x, part);
                    part = __fmaf_rn(k[c][1], q4.y, part);
                    part = __fmaf_rn(k[c][2], q4.z, part);
                    part = __fmaf_rn(k[c][3], q4.w, part);
                    st[ri][h].push(cc, part);
                }
        }
    }
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r = r0 + ri;
        if (r >= rows) break;
        const int complete = (pos0 + r + 1) / RATIO;
        if (complete <= TOP || b >= complete) continue;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(st[ri][h].v[0], 0.0f));
        SC[static_cast<long long>(r) * NB + b] = total;
    }
}
}  // namespace qsa_tile

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_qsa_fp8(const __nv_bfloat16* P, const int* POS0, const float* QW,
                     const float* KW, const float* IW, const float* INV,
                     __nv_bfloat16* Q, __nv_bfloat16* KC, __nv_bfloat16* VC,
                     __nv_fp8_storage_t* IQ, __nv_bfloat16* IKC, float eps, int PW, int NQ,
                     int NKV, int NI, int IHD, int HALF) { flashnext_pdl::enter();
    fn_attn_prep_body<false>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF,
                                   nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_media_qsa_fp8(const __nv_bfloat16* P, const int* POS0, const float* QW,
                           const float* KW, const float* IW, const float* INV,
                           __nv_bfloat16* Q, __nv_bfloat16* KC, __nv_bfloat16* VC,
                           __nv_fp8_storage_t* IQ, __nv_bfloat16* IKC, float eps, int PW,
                           int NQ, int NKV, int NI, int IHD, int HALF, const int* rope3, int n, int delta) { flashnext_pdl::enter();
    fn_attn_prep_body<false>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF,
                                   rope3, n, delta, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_paged_qsa_fp8(const __nv_bfloat16* P, const int* POS0, const float* QW,
                           const float* KW, const float* IW, const float* INV,
                           __nv_bfloat16* Q, __nv_bfloat16* KC, __nv_bfloat16* VC,
                           __nv_fp8_storage_t* IQ, __nv_bfloat16* IKC, float eps, int PW,
                           int NQ, int NKV, int NI, int IHD, int HALF, Pg pg) { flashnext_pdl::enter();
    fn_attn_prep_body<true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF,
                                  nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_media_paged_qsa_fp8(const __nv_bfloat16* P, const int* POS0,
                                 const float* QW, const float* KW,
                                 const float* IW, const float* INV, __nv_bfloat16* Q,
                                 __nv_bfloat16* KC, __nv_bfloat16* VC,
                                 __nv_fp8_storage_t* IQ, __nv_bfloat16* IKC, float eps, int PW,
                                 int NQ, int NKV, int NI, int IHD, int HALF, const int* rope3, int n, int delta, Pg pg) { flashnext_pdl::enter();
    fn_attn_prep_body<true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF,
                                  rope3, n, delta, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_fp8(const __nv_bfloat16* IKC, __nv_fp8_storage_t* POOLED,
                    const int* POS0, const float* W, const float* INV,
                    float eps, int R, int DI, int HALF, int RATIO) { flashnext_pdl::enter();
    fn_qsa_pool_body<false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_media_fp8(const __nv_bfloat16* IKC, __nv_fp8_storage_t* POOLED,
                          const int* POS0, const float* W, const float* INV,
                          float eps, int R, int DI, int HALF, int RATIO, const int* rope3, int n, int delta) { flashnext_pdl::enter();
    fn_qsa_pool_body<false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_paged_fp8(const __nv_bfloat16* IKC, __nv_fp8_storage_t* POOLED,
                          const int* POS0, const float* W, const float* INV,
                          float eps, int R, int DI, int HALF, int RATIO, Pg pg) { flashnext_pdl::enter();
    fn_qsa_pool_body<true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_media_paged_fp8(const __nv_bfloat16* IKC, __nv_fp8_storage_t* POOLED,
                                const int* POS0, const float* W, const float* INV,
                                float eps, int R, int DI, int HALF, int RATIO, const int* rope3, int n, int delta, Pg pg) { flashnext_pdl::enter();
    fn_qsa_pool_body<true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_tile_fp8(const __nv_fp8_storage_t* IQ, const __nv_fp8_storage_t* POOLED,
                           const int* POS0, float* SC, int NB, int RATIO, int TOP, int rows) { flashnext_pdl::enter();
    qsa_tile::scores_body_fp8<8, 4, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_paged_fp8(const __nv_fp8_storage_t* IQ, const __nv_fp8_storage_t* POOLED,
                            const int* POS0, float* SC, int NB, int RATIO, int TOP, int rows,
                            Pg pg) { flashnext_pdl::enter();
    qsa_tile::scores_body_fp8<8, 4, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_lanes_qsa_fp8(const __nv_bfloat16* P, const unsigned long long* LP,
                           const int* LI, const float* QW, const float* KW,
                           const float* IW, const float* INV, __nv_bfloat16* Q,
                           __nv_fp8_storage_t* IQ, float eps, int PW, int NQ, int NKV, int NI, int IHD,
                           int HALF) { flashnext_pdl::enter();
    const int l = fn_lanes::lane(LI, blockIdx.x);
    fn_attn_prep_body<false>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, fn_lanes::at(LP, l, 0),
                                   fn_lanes::at(LP, l, 1), IQ, fn_lanes::at(LP, l, 2), eps, PW, NQ, NKV, NI, IHD,
                                   HALF, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_lanes_fp8(const unsigned long long* LP, const int* LI,
                          const float* W, const float* INV, float eps, int DI, int HALF,
                          int RATIO) { flashnext_pdl::enter();
    const int l = blockIdx.y;
    fn_qsa_pool_body<false, __nv_fp8_storage_t>(fn_lanes::at(LP, l, 2),
                                                 fn_lanes::at_as<__nv_fp8_storage_t>(LP, l, 3),
                                                 fn_lanes::pos(LI, l), W, INV, eps, fn_lanes::rows(LI, l), DI, HALF,
                                                 RATIO, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_lanes_fp8(const __nv_fp8_storage_t* IQ, const unsigned long long* LP,
                            const int* LI, float* SC, int NB, int RATIO, int TOP) { flashnext_pdl::enter();
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 8 >= rows) return;
    qsa_tile::scores_body_fp8<8, 4, false>(IQ + static_cast<long long>(r0) * 4 * 128,
                                           reinterpret_cast<const __nv_fp8_storage_t*>(LP[4 * l + 3]),
                                           fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP,
                                           rows, Pg{});
}
