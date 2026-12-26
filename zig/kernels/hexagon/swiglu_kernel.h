#ifndef TF_SWIGLU_KERNEL_H
#define TF_SWIGLU_KERNEL_H

#include <stdint.h>

// Set round-to-nearest, ties-to-even and disable floating-point traps before calling.

// Each output is silu(gate) * up, where silu(x) = x / (1 + exp(-x)) with every step rounded to binary32.

// The exponent is the binary32 nearest to e^(-gate), so a gate that is not finite gives a NaN or infinite result.

// The arrays are disjoint, or dst is exactly gate or exactly up. Count is the number of elements.
void tf_swiglu_serial(float *dst, const float *gate, const float *up, int count);
void tf_swiglu_grouped(float *dst, const float *gate, const float *up, int count);

#endif
