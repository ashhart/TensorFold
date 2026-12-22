// NaN-preserving clamps: fminf/fmaxf return the non-NaN operand and would hide a NaN input.
#pragma once

__device__ __forceinline__ float tf_clamp_hi(float v, float hi) { return v > hi ? hi : v; }
__device__ __forceinline__ float tf_clamp_lo_hi(float v, float lo, float hi) {
    return v > hi ? hi : (v < lo ? lo : v);
}
