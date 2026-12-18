// Flash Next's BF16 prompt and small-M MXFP8 read-out tiles (flashnext_hcn.cuh and flashnext_hcn_dec_small.cuh).
#include "flashnext_hcn.cuh"
#include "flashnext_hcn_dec_small.cuh"

// The up tile's K in 64-column groups: the build's low-rank width (320 for Flash Next, 256 for Qwen4-35B-A3B).
#ifndef FLASHNEXT_LOWG
#define FLASHNEXT_LOWG 5
#endif

#define HCN_DOWN(NAME, MT)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) NAME(                                                   \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint2* __restrict__ W, float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS,        \
        float eps) {                                                                                                       \
        hcn::down_body<MT, 3>(H, PSS, SCALE, W, PART, M, N, K, SK, D, NC, SS, eps);                                       \
    }

HCN_DOWN(fn_hcn_down2, 2)
HCN_DOWN(fn_hcn_down3, 3)
HCN_DOWN(fn_hcn_down4, 4)

extern "C" __global__ void __launch_bounds__(256) fn_hcn_up3(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                                             const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                             const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                                             float* __restrict__ XSM, int M, int D, int NC, float eps) {
    hcn::upmix_body<3, FLASHNEXT_LOWG>(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
}

extern "C" __global__ void __launch_bounds__(64, 4) fn_hcn_mxfp8_down_act_2w_sk8(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    float* __restrict__ PART, int* __restrict__ CNT, __nv_bfloat16* __restrict__ ACT,
    __nv_bfloat16* __restrict__ INJ, int M, int N, int K, int LOW, int HAS_INJ) {
    hcn::down_act_2w_sk8_mxfp8_dec16_body(X, W, BS, PART, CNT, ACT, INJ, M, N, K, LOW, HAS_INJ);
}

extern "C" __global__ void __launch_bounds__(128, 4) fn_hcn_mxfp8_up_mix_dec16_k4(
    const __nv_bfloat16* __restrict__ ACT, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
    int M, int D) {
    hcn::up_mix_norm_mxfp8_dec16_body<4>(ACT, W, BS, NORMED, MIXED, XSM, M, D);
}

extern "C" __global__ void __launch_bounds__(128, 4) fn_hcn_mxfp8_up_mix_dec16_k4_n16(
    const __nv_bfloat16* __restrict__ ACT, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, int M, int D) {
    hcn::up_mix_norm_mxfp8_dec16_n16_body<4>(ACT, W, BS, NORMED, MIXED, M, D);
}
