#include "swiglu_kernel.h"

#include <float.h>

#include "exp32_kernel.h"

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "SwiGLU requires binary32 floats");

// The Hexagon SDK reports -1 even when the generated arithmetic uses scalar binary32 instructions.
#if !defined(__hexagon__) || FLT_EVAL_METHOD != -1
_Static_assert(FLT_EVAL_METHOD == 0, "SwiGLU requires binary32 operations");
#endif

// silu(gate) * up, each of the three steps rounded separately to binary32.
static inline float swiglu_one(float gate, float up) {
    float exponent = tf_exp32(-gate);
    float shifted = 1.0f + exponent;
    float activation = gate / shifted;
    return tf_canonical(activation * up);
}

void tf_swiglu_serial(float *dst, const float *gate, const float *up, int count) {
#if defined(__clang__)
#pragma clang loop unroll(disable) pipeline(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (int i = 0; i < count; ++i) {
        dst[i] = swiglu_one(gate[i], up[i]);
    }
}

void tf_swiglu_grouped(float *dst, const float *gate, const float *up, int count) {
    int groups = count / 4;

    // Independent lanes let the Hexagon compiler schedule the four series in parallel.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int group = 0; group < groups; ++group) {
        float a = swiglu_one(gate[0], up[0]);
        float b = swiglu_one(gate[1], up[1]);
        float c = swiglu_one(gate[2], up[2]);
        float d = swiglu_one(gate[3], up[3]);
        dst[0] = a;
        dst[1] = b;
        dst[2] = c;
        dst[3] = d;
        gate += 4;
        up += 4;
        dst += 4;
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int i = 0; i < count % 4; ++i) {
        dst[i] = swiglu_one(gate[i], up[i]);
    }
}
