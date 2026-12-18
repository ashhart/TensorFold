#include "kv_cache.h"

#include <stdint.h>
#include <string.h>

#include "rms_kernel.h"

typedef uint16_t Cache[TF_KV_HEADS][TF_KV_SLOTS][TF_KV_WIDTH];

static uint16_t bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + UINT32_C(0x7fff) + ((bits >> 16) & 1)) >> 16);
}

static float expand_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static void write_rows(Cache cache, const float *rows, int start, int count) {
    for (int row = 0; row < count; ++row) {
        for (int head = 0; head < TF_KV_HEADS; ++head) {
            for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
                cache[head][start + row][dim] = bf16(*rows++);
            }
        }
    }
}

static void read_prefix(float *output, const Cache cache, int count) {
    for (int head = 0; head < TF_KV_HEADS; ++head) {
        for (int slot = 0; slot < count; ++slot) {
            for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
                *output++ = expand_bf16(cache[head][slot][dim]);
            }
        }
    }
}

void tf_kv_cache_fixture(const float *keys, const float *values, float *output, int variant) {
    Cache cache_keys;
    Cache cache_values;
    float unit_gain[TF_KV_WIDTH];
    for (int dim = 0; dim < TF_KV_WIDTH; ++dim) {
        unit_gain[dim] = 1.0f;
    }
    void (*normalize)(float *, const float *, const float *, int, int, float) =
        variant ? tf_rms_grouped : tf_rms_serial;
    const int prefill_words = TF_KV_PREFILL * TF_KV_ROW;
    float *complete = output + 2 * prefill_words;
    float *normalized = complete + 2 * TF_KV_INPUT;

    normalize(normalized, values, unit_gain, TF_KV_PREFILL * TF_KV_HEADS, TF_KV_WIDTH, 1e-6f);
    write_rows(cache_keys, keys, 0, TF_KV_PREFILL);
    write_rows(cache_values, normalized, 0, TF_KV_PREFILL);
    read_prefix(output, cache_keys, TF_KV_PREFILL);
    read_prefix(output + prefill_words, cache_values, TF_KV_PREFILL);

    normalize(normalized + prefill_words, values + prefill_words, unit_gain, TF_KV_HEADS, TF_KV_WIDTH, 1e-6f);
    write_rows(cache_keys, keys + prefill_words, TF_KV_PREFILL, 1);
    write_rows(cache_values, normalized + prefill_words, TF_KV_PREFILL, 1);
    read_prefix(complete, cache_keys, TF_KV_SLOTS);
    read_prefix(complete + TF_KV_INPUT, cache_values, TF_KV_SLOTS);
}
