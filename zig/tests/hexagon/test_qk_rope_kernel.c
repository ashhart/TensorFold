#include "qk_rope_kernel.h"
#include "rms_kernel.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { width = TF_QK_ROPE_WIDTH, half = width / 2, capacity = 2 * TF_QK_ROPE_QUERY_HEADS * width };

static int reference_matches(const float *dst, const float *src, const float *weight,
                             const float *trig, int rows, int heads) {
    for (int row = 0; row < rows; ++row) {
        const float *angles = trig + row * width;
        for (int head = 0; head < heads; ++head, dst += width, src += width) {
            double sum = 0.0;
            for (int i = 0; i < width; ++i) sum += (double)src[i] * src[i];
            double inv = 1.0 / sqrt(sum / width + 1e-6);
            for (int i = 0; i < half; ++i) {
                int low = i;
                int high = half + i;
                double x = src[low] * inv * weight[low];
                double y = src[high] * inv * weight[high];
                double c = angles[i];
                double s = angles[half + i];
                double bound = 160.0 * FLT_EPSILON * (fabs(x) + fabs(y));
                if (!isfinite(dst[low]) || !isfinite(dst[high]) ||
                    fabs(dst[low] - (x * c - y * s)) > bound ||
                    fabs(dst[high] - (y * c + x * s)) > bound) return 0;
            }
        }
    }
    return 1;
}

static int check(int rows, int heads) {
    float src[capacity], saved[capacity], weight[width], trig[2 * width];
    float serial[capacity + 2], grouped[capacity + 2];
    const int count = rows * heads * width;
    const float guard = 12345.0f;
    for (int i = 0; i < count; ++i) {
        int head = i / width;
        src[i] = ((i * 7 + head * 11) % 97 - 48) * ((head % 5 + 1) / 64.0f);
    }
    for (int i = 0; i < width; ++i) weight[i] = 0.5f + (float)(i % 29) / 32.0f;
    for (int row = 0; row < rows; ++row) {
        int position = rows == 1 ? 2 : row;
        for (int i = 0; i < half; ++i) {
            double angle = position / pow(10000.0, 2.0 * i / width);
            trig[row * width + i] = (float)cos(angle);
            trig[row * width + half + i] = (float)sin(angle);
        }
    }
    memcpy(saved, src, (size_t)count * sizeof(float));
    serial[0] = serial[count + 1] = grouped[0] = grouped[count + 1] = guard;
    tf_qk_rope_serial(serial + 1, src, weight, trig, rows, heads);
    for (int repeat = 0; repeat < 5; ++repeat) {
        tf_qk_rope_grouped(grouped + 1, src, weight, trig, rows, heads);
        if (memcmp(serial + 1, grouped + 1, (size_t)count * sizeof(float))) return 0;
    }
    if (memcmp(saved, src, (size_t)count * sizeof(float)) ||
        serial[0] != guard || serial[count + 1] != guard ||
        grouped[0] != guard || grouped[count + 1] != guard) return 0;
    if (!reference_matches(serial + 1, src, weight, trig, rows, heads)) return 0;

    tf_rms_serial(grouped + 1, src, weight, rows * heads, width, 1e-6f);
    if (reference_matches(grouped + 1, src, weight, trig, rows, heads)) return 0;
    for (int row = 0; row < rows; ++row) {
        const float *angles = trig + row * width;
        for (int head = 0; head < heads; ++head) {
            float *dst = grouped + 1 + (row * heads + head) * width;
            for (int i = 0; i < half; ++i) {
                float x = dst[2 * i], y = dst[2 * i + 1];
                dst[2 * i] = x * angles[i] - y * angles[half + i];
                dst[2 * i + 1] = y * angles[i] + x * angles[half + i];
            }
        }
    }
    if (reference_matches(grouped + 1, src, weight, trig, rows, heads)) return 0;
    if (rows == 2) {
        float reused[2 * width];
        memcpy(reused, trig, width * sizeof(float));
        memcpy(reused + width, trig, width * sizeof(float));
        tf_qk_rope_serial(grouped + 1, src, weight, reused, rows, heads);
        if (reference_matches(grouped + 1, src, weight, trig, rows, heads)) return 0;
    }
    return 1;
}

int main(void) {
    if (!check(1, TF_QK_ROPE_QUERY_HEADS) || !check(2, TF_QK_ROPE_QUERY_HEADS) ||
        !check(1, TF_QK_ROPE_KEY_HEADS) || !check(2, TF_QK_ROPE_KEY_HEADS)) {
        fputs("Q/K RoPE contract failed\n", stderr);
        return 1;
    }
    puts("SUMMARY: Q/K RoPE 4/4 shapes passed; 3/3 planted controls caught");
    return 0;
}
