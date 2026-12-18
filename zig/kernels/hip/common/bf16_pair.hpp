#pragma once

// CDNA's pair baseline: widen BF16 exactly, then two FP32 FMAs, low pair before high pair.
// No narrowing, reassociation, RDNA dot2 instruction or cross-lane matrix operation is involved.
__host__ __device__ __attribute__((always_inline)) inline float tf_bf16_pair(
    float x0, float x1, float w0, float w1, float acc) {
    return __builtin_fmaf(x1, w1, __builtin_fmaf(x0, w0, acc));
}
