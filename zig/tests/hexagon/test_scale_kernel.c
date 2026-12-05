#include "scale_kernel.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

struct fixture {
    uint32_t input;
    uint32_t scale;
    uint32_t expected;
};

static const struct fixture cases[] = {
    {0x00000000, 0xc0000000, 0x80000000}, // +0 times -2
    {0x80000000, 0xc0000000, 0x00000000}, // -0 times -2
    {0x80000000, 0x40000000, 0x80000000}, // -0 times +2
    {0x80000001, 0x3f000000, 0x80000000}, // negative tie rounds to -0
    {0x00000003, 0x3f000000, 0x00000002}, // positive tie rounds to even
    {0x00800000, 0x3f000000, 0x00400000}, // gradual underflow
    {0x00000001, 0x7f000000, 0x34800000}, // subnormal input
    {0x3f800001, 0x3fc00000, 0x3fc00002}, // normal tie rounds to even
    {0x7f7fffff, 0x40000000, 0x7f800000}, // overflow
    {0xff800000, 0xc0000000, 0x7f800000}, // -infinity times -2
    {0x7f800000, 0x00000000, 0x7fc00000}, // infinity times zero
    {0xffc12345, 0x40000000, 0x7fc00000}, // quiet NaN input
    {0x7f800001, 0x40000000, 0x7fc00000}, // signaling NaN input
    {0x40000000, 0xffc12345, 0x7fc00000}, // quiet NaN scale
};

int main(void) {
    void (*const kernels[])(float *, const float *, uint32_t, float) = {
        tf_scale_scalar, tf_scale_optimized,
    };
    static const float ordered[] = {0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f, 2.25f};
    static const float doubled[] = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f};
    float input[9];
    float output[9];
    float scale;
    uint32_t bits;

    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); ++k) {
        for (uint32_t count = 0; count <= 9; ++count) {
            memset(output, 0, sizeof(output));
            kernels[k](output, ordered, count, 2.0f);
            for (size_t j = 0; j < 9; ++j) {
                float expected = j < count ? doubled[j] : 0.0f;
                if (memcmp(&output[j], &expected, sizeof(float))) {
                    fprintf(stderr, "kernel %zu count %" PRIu32 " gave a wrong result at lane %zu\n", k, count, j);
                    return 1;
                }
            }
        }
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            for (size_t j = 0; j < 9; ++j) {
                memcpy(&input[j], &cases[i].input, sizeof(float));
            }
            memcpy(&scale, &cases[i].scale, sizeof(float));
            kernels[k](output, input, 9, scale);
            kernels[k](input, input, 9, scale);
            for (size_t j = 0; j < 9; ++j) {
                memcpy(&bits, &output[j], sizeof(bits));
                if (bits != cases[i].expected || memcmp(&input[j], &output[j], sizeof(float))) {
                    fprintf(stderr, "kernel %zu case %zu lane %zu: got %08" PRIx32
                                    ", expected %08" PRIx32 "\n",
                            k, i, j, bits, cases[i].expected);
                    return 1;
                }
            }
        }
    }
    return 0;
}
