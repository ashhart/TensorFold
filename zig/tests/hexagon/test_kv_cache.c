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
    float guarded_output[TF_KV_OUTPUT + 2];
    float *output = guarded_output + 1;
    const int prefill_words = TF_KV_PREFILL * TF_KV_ROW;
    const float *complete = output + 2 * prefill_words;
    const float *norm = complete + 2 * TF_KV_INPUT;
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
    for (int variant = 0; variant < 2; ++variant) {
        guarded_output[0] = guarded_output[TF_KV_OUTPUT + 1] = -42.0f;
        for (int i = 0; i < TF_KV_OUTPUT; ++i) {
            output[i] = NAN;
        }
        tf_kv_cache_fixture(keys, values, output, variant);
        check(guarded_output[0] == -42.0f && guarded_output[TF_KV_OUTPUT + 1] == -42.0f, "Output guard changed");
        for (int head = 0; head < TF_KV_INPUT / TF_KV_WIDTH; ++head) {
            int start = head * TF_KV_WIDTH;
            double square_sum = 0.0;
            for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
                double value = values[start + dim];
                square_sum += value * value;
            }
            double denominator = sqrt(square_sum / TF_KV_WIDTH + 1e-6);
            for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
                int index = start + dim;
                check(fabs(norm[index] - values[index] / denominator) <= 3e-6, "Per-head V normalization differs");
            }
        }
        verify_snapshot(output, keys, TF_KV_PREFILL);
        verify_snapshot(output + prefill_words, norm, TF_KV_PREFILL);
        verify_snapshot(complete, keys, TF_KV_SLOTS);
        verify_snapshot(complete + TF_KV_INPUT, norm, TF_KV_SLOTS);
    }
    puts("Gemma layer 0 BF16 cache prefill and decode passed for both RMS variants");
    return 0;
}
