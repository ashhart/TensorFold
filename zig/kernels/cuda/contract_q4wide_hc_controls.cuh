// tf_q4wide_hc_norm's gate 4 control: the same kernel with its sums of squares rounded to BF16 after every add.
#pragma once
#include <cuda_bf16.h>
#define TF_INLINE __device__ __forceinline__
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#define TF_DATA
#define TF_INDEX unsigned long long
#include "../metal/core/weight_only.h"
#include "common/reduce.cuh"
#include "q4wide_hc.cuh"

extern "C" __global__ void __launch_bounds__(256) tf_ctl_q4wide_hc_norm_bf16_sums(
    unsigned short* h, const unsigned short* branch, const unsigned short* injection,
    const float* scale, unsigned short* norm, float eps, int round_mid) {
    q4wide::hc_norm<true>(h, branch, injection, scale, norm, eps, round_mid);
}
