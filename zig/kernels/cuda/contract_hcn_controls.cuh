// The fused read-out's planted controls: BF16 prompt tiles and small-M MXFP8 decode tiles.
#pragma once

#include "flashnext_hcn.cuh"
#include "flashnext_hcn_dec_small.cuh"

extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) tf_ctl_hcn_down3_rz(
    const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,
    const uint2* __restrict__ W, float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS, float eps) {
    hcn::down_body<3, 3, true>(H, PSS, SCALE, W, PART, M, N, K, SK, D, NC, SS, eps);
}

extern "C" __global__ void __launch_bounds__(256) tf_ctl_hcn_up3_raw(
    const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W, const __nv_bfloat16* __restrict__ H,
    const float* __restrict__ PSS, const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
    float* __restrict__ XSM, int M, int D, int NC, float eps) {
    hcn::upmix_body<3, 5, true>(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
}

extern "C" __global__ void __launch_bounds__(256) tf_ctl_hcn_up3_raw_low4(
    const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W, const __nv_bfloat16* __restrict__ H,
    const float* __restrict__ PSS, const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
    float* __restrict__ XSM, int M, int D, int NC, float eps) {
    hcn::upmix_body<3, 4, true>(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
}

extern "C" __global__ void __launch_bounds__(64, 4) tf_ctl_hcn_mxfp8_down_act_2w_sk8_rz(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    float* __restrict__ PART, int* __restrict__ CNT, __nv_bfloat16* __restrict__ ACT,
    __nv_bfloat16* __restrict__ INJ, int M, int N, int K, int LOW, int HAS_INJ) {
    hcn::down_act_2w_sk8_mxfp8_dec16_body<true>(X, W, BS, PART, CNT, ACT, INJ, M, N, K, LOW, HAS_INJ);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_ctl_hcn_mxfp8_up_mix_dec16_k4_raw(
    const __nv_bfloat16* __restrict__ ACT, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
    int M, int D) {
    hcn::up_mix_norm_mxfp8_dec16_body<4, true>(ACT, W, BS, NORMED, MIXED, XSM, M, D);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_ctl_hcn_mxfp8_up_mix_dec16_k4_n16_raw(
    const __nv_bfloat16* __restrict__ ACT, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, int M, int D) {
    hcn::up_mix_norm_mxfp8_dec16_n16_body<4, true>(ACT, W, BS, NORMED, MIXED, M, D);
}
