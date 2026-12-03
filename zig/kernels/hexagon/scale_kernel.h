#ifndef TF_SCALE_KERNEL_H
#define TF_SCALE_KERNEL_H

#include <stdint.h>

// Set round-to-nearest, ties-to-even and disable floating-point traps before calling.

// Each result is one binary32 multiplication. NaN results are encoded as 0x7fc00000.

// The arrays can be disjoint or exactly equal.
void tf_scale_scalar(float *dst, const float *src, uint32_t count, float scale);
void tf_scale_optimized(float *dst, const float *src, uint32_t count, float scale);

#endif
