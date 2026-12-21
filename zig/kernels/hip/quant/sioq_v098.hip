// SiOQ v0.9.8 shared HIP kernels: HI6_LUT64, HSQ4_GAUSS_G16, FWHT-128 quant, and MoE.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "sioq_hi6_lut64.hpp"
#include "sioq_hsq4_g16.hpp"
#include "sioq_util.hpp"
#include "sioq_hsq4_moe.hpp"
#include "sioq_hsq4_moe_wmma.hpp"

extern "C" __global__ void __launch_bounds__(64) tf_hip_sioq_hi6_lut64_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_decode<1>(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_hi6_lut64_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_decode_4l<4>(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_hi6_lut64_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_decode_4l<8>(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hi6_lut64_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_prefill(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}
