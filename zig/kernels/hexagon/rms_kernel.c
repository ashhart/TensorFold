#include "rms_kernel.h"

#include <float.h>
#include <math.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
                   FLT_MAX_EXP == 128,
               "RMSNorm requires binary32 floats");

// The Hexagon SDK reports -1 even when the generated arithmetic uses scalar binary32 instructions.
#if !defined(__hexagon__) || FLT_EVAL_METHOD != -1
_Static_assert(FLT_EVAL_METHOD == 0, "RMSNorm requires binary32 operations");
#endif

static inline float inverse_rms(float sum, float width, float epsilon) {
    float mean = sum / width;
    float root = sqrtf(mean + epsilon);
    return 1.0f / root;
}

void tf_rms_serial(float *dst, const float *src, const float *weight, int rows, int width, float epsilon) {
    if (width <= 0) return;
    for (int row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (int col = 0; col < width; ++col) {
            sum += src[col] * src[col];
        }
        float inv = inverse_rms(sum, (float)width, epsilon);
        for (int col = 0; col < width; ++col) {
            dst[col] = (src[col] * inv) * weight[col];
        }
        src += width;
        dst += width;
    }
}

void tf_rms_grouped(float *dst, const float *src, const float *weight, int rows, int width, float epsilon) {
    if (width <= 0) return;
    int grouped_width = width - width % 4;
    for (int row = 0; row < rows; ++row) {
        float sum = 0.0f;
        // The four squares are independent. Add them in input order.
        for (int col = 0; col < grouped_width; col += 4) {
            float square0 = src[col] * src[col];
            float square1 = src[col + 1] * src[col + 1];
            float square2 = src[col + 2] * src[col + 2];
            float square3 = src[col + 3] * src[col + 3];
            sum += square0;
            sum += square1;
            sum += square2;
            sum += square3;
        }
        for (int col = grouped_width; col < width; ++col) {
            sum += src[col] * src[col];
        }
        float inv = inverse_rms(sum, (float)width, epsilon);
        for (int col = 0; col < grouped_width; col += 4) {
            float scaled0 = (src[col] * inv) * weight[col];
            float scaled1 = (src[col + 1] * inv) * weight[col + 1];
            float scaled2 = (src[col + 2] * inv) * weight[col + 2];
            float scaled3 = (src[col + 3] * inv) * weight[col + 3];
            dst[col] = scaled0;
            dst[col + 1] = scaled1;
            dst[col + 2] = scaled2;
            dst[col + 3] = scaled3;
        }
        for (int col = grouped_width; col < width; ++col) {
            dst[col] = (src[col] * inv) * weight[col];
        }
        src += width;
        dst += width;
    }
}
