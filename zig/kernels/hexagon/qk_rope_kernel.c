#include "qk_rope_kernel.h"
#include "rms_kernel.h"

static void rotate(float *dst, const float *trig, int rows, int heads) {
    enum { half = TF_QK_ROPE_WIDTH / 2 };
    for (int row = 0; row < rows; ++row, trig += TF_QK_ROPE_WIDTH) {
        for (int head = 0; head < heads; ++head, dst += TF_QK_ROPE_WIDTH) {
            for (int i = 0; i < half; ++i) {
                float x = dst[i];
                float y = dst[half + i];
                float c = trig[i];
                float s = trig[half + i];
                dst[i] = x * c - y * s;
                dst[half + i] = y * c + x * s;
            }
        }
    }
}

void tf_qk_rope_serial(float *dst, const float *src, const float *weight, const float *trig, int rows, int heads) {
    tf_rms_serial(dst, src, weight, rows * heads, TF_QK_ROPE_WIDTH, 1e-6f);
    rotate(dst, trig, rows, heads);
}

void tf_qk_rope_grouped(float *dst, const float *src, const float *weight, const float *trig, int rows, int heads) {
    tf_rms_grouped(dst, src, weight, rows * heads, TF_QK_ROPE_WIDTH, 1e-6f);
    rotate(dst, trig, rows, heads);
}
