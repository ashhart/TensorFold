// The activation shared by the standalone and fused hyper-connection kernels.
#pragma once
#include "common/glue_math.cuh"
__device__ __forceinline__ float hc_sigmoid(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return x < 0 ? __fdiv_rn(e, __fadd_rn(1.0f,e)) : __fdiv_rn(1.0f, __fadd_rn(1.0f,e));
}
__device__ __forceinline__ float hc_silu(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return __fdiv_rn(x < 0 ? __fmul_rn(x,e) : x, __fadd_rn(1.0f,e));
}
#define TF_HC_EXP tf_glue::tf_exp
#define TF_HC_SIGMOID hc_sigmoid
#define TF_HC_SILU hc_silu
#include "../metal/core/hc_activation.h"
