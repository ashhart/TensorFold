#include "swiglu_kernel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// silu(gate) * up in binary32 steps against an independent reference that rounds every step once.

typedef void (*kernel_fn)(float *, const float *, const float *, int);

enum { READINGS = 4, CAPACITY = 10240, GUARDED = CAPACITY + 2 };

static const kernel_fn kernels[] = {tf_swiglu_serial, tf_swiglu_grouped};
static float gate[CAPACITY];
static float up[CAPACITY];
static float expected[CAPACITY];
static float guarded[GUARDED];
static float other[GUARDED];

static float binary32(double value) {
    volatile float rounded = (float)value;
    return rounded;
}

static float oracle(float g, float u) {
    float exponent = binary32(exp((double)binary32(-(double)g)));
    float value = binary32((double)binary32((double)g / (double)binary32(1.0 + (double)exponent)) * (double)u);
    if (value != value) {
        uint32_t word = UINT32_C(0x7fc00000);
        memcpy(&value, &word, sizeof(value));
    }
    return value;
}

static void reference(float *dst, const float *g, const float *u, int count) {
    for (int i = 0; i < count; ++i) dst[i] = oracle(g[i], u[i]);
}

static int same(const float *a, const float *b, int count) {
    return memcmp(a, b, (size_t)count * sizeof(*a)) == 0;
}

static int check_case(int count) {
    static const float guard = -271.75f;
    const size_t bytes = (size_t)count * sizeof(float);
    reference(expected, gate, up, count);
    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); ++k) {
        for (int i = 0; i < count + 2; ++i) guarded[i] = guard;
        kernels[k](guarded + 1, gate, up, count);
        if (!same(guarded + 1, expected, count) || guarded[0] != guard || guarded[count + 1] != guard) {
            for (int i = 0; i < count; ++i) {
                uint32_t a, b; memcpy(&a, guarded + 1 + i, 4); memcpy(&b, expected + i, 4);
                if (a != b) {
                    fprintf(stderr, "kernel %zu count %d lane %d: got %08x want %08x gate %a up %a\n",
                            k, count, i, a, b, (double)gate[i], (double)up[i]);
                    break;
                }
            }
            return 1;
        }
        for (int repeat = 0; repeat < 3; ++repeat) {
            memset(other, 0, sizeof(other));
            kernels[k](other + 1, gate, up, count);
            if (!same(other + 1, guarded + 1, count)) {
                fprintf(stderr, "kernel %zu is not repeatable at count %d\n", k, count);
                return 1;
            }
        }
    }
    memcpy(guarded + 1, gate, bytes);
    tf_swiglu_grouped(guarded + 1, guarded + 1, up, count);
    if (!same(guarded + 1, expected, count)) {
        fputs("the grouped kernel differs when it writes over its gate\n", stderr);
        return 1;
    }
    memcpy(guarded + 1, up, bytes);
    tf_swiglu_serial(guarded + 1, gate, guarded + 1, count);
    if (!same(guarded + 1, expected, count)) {
        fputs("the serial kernel differs when it writes over its up\n", stderr);
        return 1;
    }
    return 0;
}

// A reference that used the wrong exponent sign, the tanh form or a dropped up factor must be refused.
static int planted_faults(void) {
    const int count = 37;
    reference(expected, gate, up, count);

    for (int i = 0; i < count; ++i) {
        float exponent = binary32(exp((double)gate[i]));
        guarded[i] = binary32((double)binary32((double)gate[i] / (double)binary32(1.0 + exponent)) * up[i]);
    }
    if (same(guarded, expected, count)) {
        fputs("the check accepted a positive exponent\n", stderr);
        return 1;
    }

    for (int i = 0; i < count; ++i) {
        double s = 1.0 / (1.0 + exp(-0.7978845608028654 * (gate[i] + 0.044715 * gate[i] * gate[i] * gate[i])));
        double half = 0.5 * gate[i] * (1.0 + tanh(0.7978845608028654 * (gate[i] + 0.044715 * gate[i] * gate[i] * gate[i])));
        (void)s;
        guarded[i] = binary32(binary32(half) * up[i]);
    }
    if (same(guarded, expected, count)) {
        fputs("the check accepted a tanh activation\n", stderr);
        return 1;
    }

    for (int i = 0; i < count; ++i) {
        guarded[i] = binary32(oracle(gate[i], up[i]) / (double)up[i]);
    }
    if (same(guarded, expected, count)) {
        fputs("the check accepted a dropped up factor\n", stderr);
        return 1;
    }

    memcpy(guarded, expected, (size_t)count * sizeof(float));
    uint32_t word;
    memcpy(&word, guarded + count - 1, sizeof(word));
    word ^= UINT32_C(1);
    memcpy(guarded + count - 1, &word, sizeof(word));
    if (same(guarded, expected, count)) {
        fputs("the check accepted a one-bit error in the last output\n", stderr);
        return 1;
    }
    return 0;
}

int main(void) {
    static const int counts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 4096, 10240};
    uint32_t state = UINT32_C(0x51ed270b);
    for (int i = 0; i < CAPACITY; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        gate[i] = (float)((int)(state >> 16) - 32768) * 0x1p-12f;
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        up[i] = (float)((int)(state >> 16) - 32768) * 0x1p-13f;
    }
    gate[0] = -0.0f;
    gate[1] = 0.0f;
    gate[2] = 1.0f;
    gate[3] = -1.0f;
    gate[4] = 88.0f;
    gate[5] = 300.0f;
    gate[6] = -300.0f;
    gate[7] = 0x1p-149f;
    up[2] = 0.0f;
    for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); ++i) {
        if (check_case(counts[i])) return 1;
    }
    if (planted_faults()) return 1;

    static const uint32_t specials[] = {
        UINT32_C(0x7f800000), UINT32_C(0xff800000), UINT32_C(0x7fc00000),
        UINT32_C(0xffc12345), UINT32_C(0x7f800001), UINT32_C(0x00000001),
    };
    for (size_t s = 0; s < sizeof(specials) / sizeof(specials[0]); ++s) {
        for (size_t t = 0; t < sizeof(specials) / sizeof(specials[0]); ++t) {
            memcpy(gate, &specials[s], sizeof(float));
            memcpy(up, &specials[t], sizeof(float));
            if (check_case(1)) return 1;
        }
    }
    puts("SUMMARY: SwiGLU 15 counts, 36 non-finite pairs and 4 planted faults passed");
    return 0;
}
