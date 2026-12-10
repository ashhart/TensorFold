#include "qk_rope_kernel.h"
#include "rms_kernel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { width = TF_QK_ROPE_WIDTH, half = width / 2, capacity = 2 * TF_QK_ROPE_QUERY_HEADS * width };

static float binary32(double value) {
    volatile float rounded = (float)value;
    return rounded;
}

static void reference(float *dst, const float *src, const float *weight,
                      const float *trig, int rows, int heads, int reverse) {
    for (int row = 0; row < rows; ++row) {
        const float *angles = trig + row * width;
        for (int head = 0; head < heads; ++head, dst += width, src += width) {
            double sum = 0.0;
            for (int i = 0; i < width; ++i) {
                double value = src[reverse ? width - i - 1 : i];
                sum = binary32(sum + binary32(value * value));
            }
            double mean = binary32(sum / width);
            double root = binary32(sqrt(binary32(mean + 1e-6f)));
            double inv = binary32(1.0 / root);
            for (int i = 0; i < half; ++i) {
                int low = i;
                int high = half + i;
                double x = binary32(binary32(src[low] * inv) * (double)weight[low]);
                double y = binary32(binary32(src[high] * inv) * (double)weight[high]);
                double c = angles[i];
                double s = angles[half + i];
                double xc = binary32(x * c), ys = binary32(y * s);
                double yc = binary32(y * c), xs = binary32(x * s);
                dst[low] = binary32(xc - ys);
                dst[high] = binary32(yc + xs);
            }
        }
    }
}

static int check(int rows, int heads) {
    float src[capacity], saved[capacity], weight[width], trig[2 * width];
    float serial[capacity + 2], grouped[capacity + 2], expected[capacity];
    const int count = rows * heads * width;
    const size_t bytes = (size_t)count * sizeof(float);
    const float guard = 12345.0f;
    for (int i = 0; i < count; ++i) {
        int head = i / width;
        src[i] = ((i * 7 + head * 11) % 97 - 48) * ((head % 5 + 1) / 64.0f);
    }
    for (int i = 1; i < width; ++i) src[i] = 1.0f;
    src[0] = 4096.0f;
    for (int i = 0; i < width; ++i) weight[i] = 0.5f + (float)(i % 29) / 32.0f;
    for (int row = 0; row < rows; ++row) {
        int position = rows == 1 ? 2 : row;
        for (int i = 0; i < half; ++i) {
            double angle = position / pow(10000.0, 2.0 * i / width);
            trig[row * width + i] = (float)cos(angle);
            trig[row * width + half + i] = (float)sin(angle);
        }
    }
    memcpy(saved, src, bytes);
    reference(expected, src, weight, trig, rows, heads, 0);
    serial[0] = serial[count + 1] = grouped[0] = grouped[count + 1] = guard;
    tf_qk_rope_serial(serial + 1, src, weight, trig, rows, heads);
    for (int repeat = 0; repeat < 5; ++repeat) {
        tf_qk_rope_grouped(grouped + 1, src, weight, trig, rows, heads);
        if (memcmp(serial + 1, grouped + 1, bytes)) return 0;
    }
    if (memcmp(saved, src, bytes) ||
        serial[0] != guard || serial[count + 1] != guard ||
        grouped[0] != guard || grouped[count + 1] != guard) return 0;
    if (memcmp(serial + 1, expected, bytes)) return 0;

    uint32_t word;
    memcpy(&word, grouped + count, sizeof(word));
    word ^= UINT32_C(1);
    memcpy(grouped + count, &word, sizeof(word));
    if (!memcmp(grouped + 1, expected, bytes)) return 0;

    reference(grouped + 1, src, weight, trig, rows, heads, 1);
    if (!memcmp(grouped + 1, expected, bytes)) return 0;

    tf_rms_serial(grouped + 1, src, weight, rows * heads, width, 1e-6f);
    if (!memcmp(grouped + 1, expected, bytes)) return 0;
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
    if (!memcmp(grouped + 1, expected, bytes)) return 0;
    if (rows == 2) {
        float reused[2 * width];
        memcpy(reused, trig, width * sizeof(float));
        memcpy(reused + width, trig, width * sizeof(float));
        tf_qk_rope_serial(grouped + 1, src, weight, reused, rows, heads);
        if (!memcmp(grouped + 1, expected, bytes)) return 0;
    }
    return 1;
}

int main(void) {
    if (!check(1, TF_QK_ROPE_QUERY_HEADS) || !check(2, TF_QK_ROPE_QUERY_HEADS) ||
        !check(1, TF_QK_ROPE_KEY_HEADS) || !check(2, TF_QK_ROPE_KEY_HEADS)) {
        fputs("Q/K RoPE contract failed\n", stderr);
        return 1;
    }
    puts("SUMMARY: Q/K RoPE 4/4 shapes passed; 5/5 planted controls caught");
    return 0;
}
