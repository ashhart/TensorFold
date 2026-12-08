#include "rms_kernel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void (*kernel_fn)(float *, const float *, const float *, int, int, float);

enum { MAX_WIDTH = 6144, MAX_ROWS = 3, MAX_ELEMENTS = MAX_ROWS * MAX_WIDTH };

static const kernel_fn kernels[] = {tf_rms_serial, tf_rms_grouped};
static float src[MAX_ELEMENTS];
static float weight[MAX_WIDTH];
static float expected[MAX_ELEMENTS];
static float guarded[MAX_ELEMENTS + 2];

static float binary32(double value) {
    volatile float rounded = (float)value;
    return rounded;
}

static void reference(float *dst, const float *input, const float *weights,
                      int rows, int width, float epsilon, int reverse) {
    for (int row = 0; row < rows; ++row) {
        double sum = 0.0;
        for (int i = 0; i < width; ++i) {
            int col = reverse ? width - i - 1 : i;
            double value = input[row * width + col];
            sum = binary32(sum + binary32(value * value));
        }
        double mean = binary32(sum / width);
        double root = binary32(sqrt(binary32(mean + epsilon)));
        double inv = binary32(1.0 / root);
        for (int col = 0; col < width; ++col) {
            int i = row * width + col;
            dst[i] = binary32(binary32(input[i] * inv) * weights[col]);
        }
    }
}

static int same(const float *a, const float *b, int count) {
    return memcmp(a, b, (size_t)count * sizeof(*a)) == 0;
}

static int check_case(int rows, int width, float epsilon) {
    static const float guard = -345.5f;
    int count = rows * width;
    reference(expected, src, weight, rows, width, epsilon, 0);
    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); ++k) {
        for (int i = 0; i < count + 2; ++i) guarded[i] = guard;
        kernels[k](guarded + 1, src, weight, rows, width, epsilon);
        if (!same(guarded + 1, expected, count) || guarded[0] != guard || guarded[count + 1] != guard) {
            fprintf(stderr, "kernel %zu mismatch or overwrite for %d rows of width %d\n", k, rows, width);
            return 1;
        }

        memcpy(guarded + 1, src, (size_t)count * sizeof(*src));
        kernels[k](guarded + 1, guarded + 1, weight, rows, width, epsilon);
        if (!same(guarded + 1, expected, count) || guarded[0] != guard || guarded[count + 1] != guard) {
            fprintf(stderr, "kernel %zu in-place mismatch for %d rows of width %d\n", k, rows, width);
            return 1;
        }
    }
    return 0;
}

static int planted_faults(void) {
    const float epsilon = 0x1p-20f;
    const int width = 9;
    src[0] = 4096.0f;
    for (int i = 1; i < width; ++i) src[i] = 1.0f;
    for (int i = 0; i < width; ++i) weight[i] = 1.0f;
    if (check_case(1, width, epsilon)) return 1;

    reference(guarded, src, weight, 1, width, epsilon, 1);
    if (same(guarded, expected, width)) {
        fputs("the check accepted a reversed reduction\n", stderr);
        return 1;
    }

    memcpy(guarded, expected, (size_t)width * sizeof(*expected));
    guarded[width - 1] = nextafterf(guarded[width - 1], INFINITY);
    if (same(guarded, expected, width)) {
        fputs("the check accepted a change in the last output\n", stderr);
        return 1;
    }

    src[0] = 2.0f;
    weight[0] = 1.0f;
    if (check_case(1, 1, 1.0f)) return 1;
    guarded[0] = binary32(2.0 * binary32(1.0 / (sqrt(4.0) + 1.0)));
    if (same(guarded, expected, 1)) {
        fputs("the check accepted epsilon outside the square root\n", stderr);
        return 1;
    }
    return 0;
}

int main(void) {
    static const int widths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 1536, 2560, 3840, 5376, 6144};
    uint32_t state = UINT32_C(0xb4adf110);
    for (int i = 0; i < MAX_ELEMENTS; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        src[i] = (float)((int)(state >> 16) - 32768) * 0x1p-13f;
    }
    for (int i = 0; i < MAX_WIDTH; ++i) weight[i] = (float)(i % 17 - 8) * 0x1.04p-2f;
    src[0] = -0.0f;
    src[2] = 0x1p-65f;
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); ++i) {
        if (check_case(1, widths[i], 1e-6f) || check_case(MAX_ROWS, widths[i], 1e-6f)) return 1;
    }
    memset(src, 0, sizeof(src));
    src[0] = -0.0f;
    if (check_case(MAX_ROWS, 9, 1e-6f) || check_case(0, 9, 1e-6f) || planted_faults()) return 1;

    puts("RMSNorm host fixtures and three planted faults passed");
    return 0;
}
