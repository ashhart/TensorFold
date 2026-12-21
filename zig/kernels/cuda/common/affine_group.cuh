// MLX affine factored group update shared by the lane matmuls (#6939): one IEEE fma for scale, one for bias.
#pragma once

namespace tf_common {

// acc + p * s + xs * b as fma(xs, b, fma(p, s, acc)): p is the codes' MMA sum of one group, xs its input sum.
__device__ __forceinline__ float affine_group(float acc, float p, float s, float b, float xs) {
    return __fmaf_rn(xs, b, __fmaf_rn(p, s, acc));
}

}  // namespace tf_common
