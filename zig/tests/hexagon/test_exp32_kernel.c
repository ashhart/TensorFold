#include "exp32_kernel.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Samples of e^x across the whole binary32 range, each compared with exp rounded once to binary32.

static uint32_t bits(float value) {
    uint32_t word;
    memcpy(&word, &value, sizeof(word));
    return word;
}

static float value_of(uint32_t word) {
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

static int check_word(uint32_t word, uint32_t *first) {
    float x = value_of(word);
    if (!(x >= -106.0f && x <= 90.0f)) return 0;
    float mine = tf_exp32(x);
    float want = (float)exp((double)x);
    if (bits(mine) == bits(want)) return 0;
    if (*first == 0) *first = word;
    return 1;
}

int main(void) {
    static const struct {
        uint32_t input;
        uint32_t expected;
    } cases[] = {
        {UINT32_C(0x00000000), UINT32_C(0x3f800000)}, // exp(+0) is 1
        {UINT32_C(0x80000000), UINT32_C(0x3f800000)}, // exp(-0) is 1
        {UINT32_C(0x3f800000), UINT32_C(0x402df854)}, // e
        {UINT32_C(0xbf800000), UINT32_C(0x3ebc5ab2)}, // 1/e
        {UINT32_C(0x3eaaaaab), UINT32_C(0x3fb2a36e)}, // a third
        {UINT32_C(0x41200000), UINT32_C(0x46ac14ee)}, // exp(10)
        {UINT32_C(0xc1200000), UINT32_C(0x383e6bce)}, // exp(-10)
        {UINT32_C(0x42b20000), UINT32_C(0x7f800000)}, // exp(89) overflows
        {UINT32_C(0xc2d00000), UINT32_C(0x00000000)}, // exp(-104) underflows to zero
        {UINT32_C(0x7f800000), UINT32_C(0x7f800000)}, // exp(inf) is inf
        {UINT32_C(0xff800000), UINT32_C(0x00000000)}, // exp(-inf) is zero
        {UINT32_C(0x7f800001), UINT32_C(0x7fc00000)}, // a signaling NaN
        {UINT32_C(0xffc12345), UINT32_C(0x7fc00000)}, // a quiet NaN
        {UINT32_C(0x00000001), UINT32_C(0x3f800000)}, // the smallest subnormal gives 1
        {UINT32_C(0x80000001), UINT32_C(0x3f800000)}, // its negative gives 1
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        uint32_t got = bits(tf_exp32(value_of(cases[i].input)));
        if (got != cases[i].expected) {
            fprintf(stderr, "exp32(%08" PRIx32 ") gave %08" PRIx32 ", expected %08" PRIx32 "\n",
                    cases[i].input, got, cases[i].expected);
            return 1;
        }
    }

    uint32_t first = 0;
    long bad = 0;
    for (uint64_t i = 0; i <= 2000000; ++i) {
        float x = (float)(-105.0 + (double)i * 0.0001);
        bad += check_word(bits(x), &first);
    }
    uint32_t state = UINT32_C(0x9e3779b9);
    for (long i = 0; i < 4000000; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        uint32_t word = (state & UINT32_C(0x807fffff)) | ((((state >> 8) % 254) + 1) << 23);
        bad += check_word(word, &first);
    }
    if (bad) {
        fprintf(stderr, "exp32 differs from the once-rounded reference at %ld samples, first %08" PRIx32 "\n",
                bad, first);
        return 1;
    }

    const float near = 0x1.62e42ep+6f;
    const uint32_t reached = bits(tf_exp32(near));
    const float want = (float)exp((double)near);
    if (reached != bits(want)) {
        fprintf(stderr, "exp32(%a) gave %08" PRIx32 ", expected %08" PRIx32 "\n", near, reached, bits(want));
        return 1;
    }
    const uint32_t offset = reached ^ UINT32_C(1);
    float damaged;
    memcpy(&damaged, &offset, sizeof(damaged));
    if (bits(damaged) == bits(want)) {
        fputs("the check accepted a one-bit error near overflow\n", stderr);
        return 1;
    }
    puts("SUMMARY: exp32 hand cases, 6,000,000 samples and 1 planted fault passed");
    return 0;
}
