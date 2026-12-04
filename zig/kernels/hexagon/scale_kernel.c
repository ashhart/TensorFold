#include "scale_kernel.h"

#include <float.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "the scale kernel requires binary32 floats");

static inline float scale_one(float input, float scale) {
    float result = input * scale;
    uint32_t bits;
    __builtin_memcpy(&bits, &result, sizeof(bits));
    if ((bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000)) {
        bits = UINT32_C(0x7fc00000);
    }
    __builtin_memcpy(&result, &bits, sizeof(result));
    return result;
}

void tf_scale_scalar(float *dst, const float *src, uint32_t count, float scale) {
#if defined(__clang__)
#pragma clang loop unroll(disable) pipeline(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t i = 0; i < count; ++i) {
        dst[i] = scale_one(src[i], scale);
    }
}

void tf_scale_optimized(float *dst, const float *src, uint32_t count, float scale) {
    uint32_t groups = count / 4;

    // Independent multiplies let the Hexagon compiler schedule work in parallel.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t group = 0; group < groups; ++group) {
        float a = scale_one(src[0], scale);
        float b = scale_one(src[1], scale);
        float c = scale_one(src[2], scale);
        float d = scale_one(src[3], scale);
        dst[0] = a;
        dst[1] = b;
        dst[2] = c;
        dst[3] = d;
        src += 4;
        dst += 4;
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < count % 4; ++i) {
        dst[i] = scale_one(src[i], scale);
    }
}
