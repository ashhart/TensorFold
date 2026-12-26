#ifndef TF_EXP32_KERNEL_H
#define TF_EXP32_KERNEL_H

// Set round-to-nearest, ties-to-even and disable floating-point traps before calling.

// Returns the binary32 nearest to e^x with ties to even, without a libm call, so no table is rounded twice.

// NaN results are encoded as 0x7fc00000. Infinite inputs return infinity or zero, as expf does.

float tf_exp32(float x);

// The canonical NaN every Hexagon kernel returns: any NaN becomes 0x7fc00000, other values pass unchanged.

float tf_canonical(float value);

#endif
