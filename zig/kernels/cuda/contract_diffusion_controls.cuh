#pragma once
// Planted negative-control kernels for Qwen-Image-2.1 and Ideogram 4.6 contract verification.
#include <cuda_bf16.h>
#include <stdint.h>

// Planted defect (Gate 1): drops NaN velocity updates to zero instead of propagating non-finite values.
extern "C" __global__ void __launch_bounds__(256)
tf_ctl_qi_euler_drop_nan(__nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ Vc,
                         const __nv_bfloat16* __restrict__ Vu, int64_t count, float cfg_scale, float dt,
                         int has_uncond) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float x = __bfloat162float(X[i]);
    const float vc = __bfloat162float(Vc[i]);
    const float v = has_uncond ? (__bfloat162float(Vu[i]) + cfg_scale * (vc - __bfloat162float(Vu[i]))) : vc;
    const float out = x + dt * v;
    X[i] = __float2bfloat16_rn((out == out) ? out : 0.0f);
}

// Planted defect (Gate 3/4): truncates tail elements past multiples of 256 in Ideogram residual add.
extern "C" __global__ void __launch_bounds__(256)
tf_ctl_id46_residual_drop_tail(__nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ Y, int64_t count) {
    const int64_t limit = count & ~255LL;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= limit) return;
    X[i] = __float2bfloat16_rn(__bfloat162float(X[i]) + __bfloat162float(Y[i]));
}
