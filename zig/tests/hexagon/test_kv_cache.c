#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kv_cache.h"

static void check(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

static uint32_t bits(float value) {
    uint32_t word;
    memcpy(&word, &value, sizeof(word));
    return word;
}

static uint32_t rounded_bits(float value) {
    uint32_t word = bits(value);
    uint32_t upper = word >> 16;
    uint32_t tail = word & 0xffff;
    if (tail > 0x8000 || (tail == 0x8000 && upper % 2)) {
        ++upper;
    }
    return upper << 16;
}

static float binary32(double value) {
    volatile float rounded = (float)value;
    return rounded;
}

static void normalize_reference(float *out, const float *values, int reverse) {
    for (int start = 0; start < TF_KV_INPUT; start += TF_KV_WIDTH) {
        double sum = 0.0;
        for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
            double value = values[start + (reverse ? TF_KV_WIDTH - 1 - dim : dim)];
            sum = binary32(sum + binary32(value * value));
        }
        double mean = binary32(sum / TF_KV_WIDTH);
        double root = binary32(sqrt(binary32(mean + 1e-6f)));
        double inv = binary32(1.0 / root);
        for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
            out[start + dim] = binary32(values[start + dim] * inv);
        }
    }
}

static void verify_snapshot(const float *snapshot, const float *input, int slots) {
    for (int head = 0; head < TF_KV_HEADS; ++head) {
        for (int slot = 0; slot < slots; ++slot) {
            for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
                int src = slot * TF_KV_ROW + head * TF_KV_WIDTH + dim;
                int dst = (head * slots + slot) * TF_KV_WIDTH + dim;
                check(bits(snapshot[dst]) == rounded_bits(input[src]), "Cache slot or BF16 rounding differs");
            }
        }
    }
}

int main(void) {
    float keys[TF_KV_INPUT];
    float values[TF_KV_INPUT];
    float expected[TF_KV_INPUT];
    float guarded_output[TF_KV_OUTPUT + 2];
    float *output = guarded_output + 1;
    const int prefill_words = TF_KV_PREFILL * TF_KV_ROW;
    const float *complete = output + 2 * prefill_words;
    float *norm = output + 2 * prefill_words + 2 * TF_KV_INPUT;
    for (int row = 0; row < TF_KV_INPUT / TF_KV_WIDTH; ++row) {
        for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
            int index = row * TF_KV_WIDTH + dim;
            keys[index] = (float)(index - 800) / 15;
            values[index] = (float)((dim % 13 - 6) * (row + 1) + row) / 19;
        }
    }
    keys[0] = 0x1.01p0f;
    keys[1] = 0x1.03p0f;
    keys[TF_KV_INPUT - 1] = -0.0f;
    values[0] = 4096.0f;
    for (int dim = 1; dim < TF_KV_WIDTH; ++dim) values[dim] = 1.0f;
    values[TF_KV_INPUT - 1] = -0.0f;
    normalize_reference(expected, values, 0);
    for (int variant = 0; variant < 2; ++variant) {
        guarded_output[0] = guarded_output[TF_KV_OUTPUT + 1] = -42.0f;
        for (int i = 0; i < TF_KV_OUTPUT; ++i) {
            output[i] = NAN;
        }
        tf_kv_cache_fixture(keys, values, output, variant);
        check(guarded_output[0] == -42.0f && guarded_output[TF_KV_OUTPUT + 1] == -42.0f, "Output guard changed");
        check(memcmp(norm, expected, sizeof(expected)) == 0, "Per-head V normalization differs");
        verify_snapshot(output, keys, TF_KV_PREFILL);
        verify_snapshot(output + prefill_words, expected, TF_KV_PREFILL);
        verify_snapshot(complete, keys, TF_KV_SLOTS);
        verify_snapshot(complete + TF_KV_INPUT, expected, TF_KV_SLOTS);
    }

    uint32_t word = bits(norm[TF_KV_INPUT - 1]) ^ UINT32_C(1);
    memcpy(norm + TF_KV_INPUT - 1, &word, sizeof(word));
    check(memcmp(norm, expected, sizeof(expected)) != 0, "The check accepted a one-bit normalization error");
    normalize_reference(norm, values, 1);
    check(memcmp(norm, expected, sizeof(expected)) != 0, "The check accepted reversed RMS accumulation");
    puts("SUMMARY: KV cache 2/2 variants passed; 2/2 planted controls caught");
    return 0;
}
