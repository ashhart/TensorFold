#include "block_ops_request.h"
#include "gqa_attn_kernel.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Grouped-query causal attention in binary32 steps against an independent once-rounded reference.

typedef void (*kernel_fn)(float *, const float *, const float *, const float *, int, int);

enum {
    width = TF_GQA_WIDTH,
    heads = TF_GQA_HEADS,
    kv_heads = TF_GQA_KV_HEADS,
    max_rows = 2,
    max_keys = TF_GQA_WINDOW,
    query_words = max_rows * heads * width,
    kv_words = max_keys * kv_heads * width,
    out_words = max_rows * heads * width,
};

// Each fault is one plausible mistake: the mask, the weight order, the maximum, the head map or the last bit.
enum fault { none, uncausal, reversed_weights, no_maximum, head_zero, last_bit, faults };

static const kernel_fn kernels[] = {tf_gqa_attn_serial, tf_gqa_attn_grouped};
static float query[query_words];
static float key[kv_words];
static float value[kv_words];
static float expected[out_words];
static float guarded[out_words + 2];
static float scores[max_keys];

static float binary32(double word) {
    volatile float rounded = (float)word;
    return rounded;
}

// A NaN output is always the canonical 0x7fc00000, as both kernels return it.
static float canonical(float word) {
    if (word == word) return word;
    uint32_t bits = UINT32_C(0x7fc00000);
    memcpy(&word, &bits, sizeof(word));
    return word;
}

static float scaled_dot(const float *q, const float *k) {
    float sum = 0.0f;
    for (int d = 0; d < width; ++d) {
        sum = binary32((double)sum + binary32((double)q[d] * (double)k[d]));
    }
    return binary32((double)sum * 0.0625);
}

// The reference rounds each step once to binary32, adds keys in ascending order and applies the fault's deviation.
static void reference(int rows, int keys, enum fault deviation) {
    for (int row = 0; row < rows; ++row) {
        int visible = deviation == uncausal ? keys : keys - rows + row + 1;
        for (int head = 0; head < heads; ++head) {
            int group = deviation == head_zero ? 0 : head / TF_GQA_GROUP;
            const float *q = query + (row * heads + head) * width;
            const float *k = key + group * width;
            const float *v = value + group * width;
            float maximum = scaled_dot(q, k);
            scores[0] = maximum;
            for (int slot = 1; slot < visible; ++slot) {
                float score = scaled_dot(q, k + slot * TF_GQA_KEY_STRIDE);
                scores[slot] = score;
                if (score != score) maximum = score;
                else if (maximum == maximum && score > maximum) maximum = score;
            }
            float bias = deviation == no_maximum ? 0.0f : maximum;
            float total = 0.0f;
            for (int slot = 0; slot < visible; ++slot) {
                float weight = binary32(exp((double)binary32((double)scores[slot] - (double)bias)));
                scores[slot] = weight;
                total = binary32((double)total + (double)weight);
            }
            float *out = expected + (row * heads + head) * width;
            for (int d = 0; d < width; ++d) {
                float sum = 0.0f;
                for (int slot = 0; slot < visible; ++slot) {
                    int lane = deviation == reversed_weights ? visible - 1 - slot : slot;
                    float weight = binary32((double)scores[lane] / (double)total);
                    sum = binary32((double)sum + binary32((double)weight *
                                   (double)v[slot * TF_GQA_KEY_STRIDE + d]));
                }
                out[d] = canonical(sum);
            }
        }
    }
    if (deviation == last_bit) {
        uint32_t word;
        memcpy(&word, expected + heads * width - 1, sizeof(word));
        word ^= UINT32_C(1);
        memcpy(expected + heads * width - 1, &word, sizeof(word));
    }
}

static int same(const float *a, const float *b, int count) {
    return memcmp(a, b, (size_t)count * sizeof(*a)) == 0;
}

static void fill(int rows, int keys, uint32_t seed) {
    uint32_t state = seed;
    for (int i = 0; i < rows * heads * width; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        query[i] = (float)((int)(state >> 16) - 32768) * 0x1p-14f;
    }
    for (int i = 0; i < keys * kv_heads * width; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        key[i] = (float)((int)(state >> 16) - 32768) * 0x1p-14f;
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        value[i] = (float)((int)(state >> 16) - 32768) * 0x1p-13f;
    }
}

// A fault shows only where the shape can show it: a mask needs a hidden key, and order needs two keys.
static int visible_fault(int rows, int keys, int deviation) {
    if (deviation == uncausal) return rows > 1;
    if (deviation == reversed_weights || deviation == no_maximum) return keys > 1;
    return 1;
}

// A non-finite value reaches every output that the softmax weighs, and the row still matches the reference.
static int check_nonfinite(int rows, int keys) {
    const uint32_t specials[] = {
        UINT32_C(0x7f800000), UINT32_C(0xff800000), UINT32_C(0x7fc00000), UINT32_C(0x7f800001),
    };
    static const float guard = -812.25f;
    const int count = rows * heads * width;
    for (size_t s = 0; s < sizeof(specials) / sizeof(specials[0]); ++s) {
        fill(rows, keys, UINT32_C(0x7a11c0de) + (uint32_t)s);
        memcpy(value + (keys - 1) * TF_GQA_KEY_STRIDE + 3, &specials[s], sizeof(float));
        memcpy(key + (keys - 1) * TF_GQA_KEY_STRIDE + 7, &specials[s], sizeof(float));
        reference(rows, keys, none);
        for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); ++k) {
            for (int i = 0; i < count + 2; ++i) guarded[i] = guard;
            kernels[k](guarded + 1, query, key, value, rows, keys);
            if (!same(guarded + 1, expected, count) || guarded[0] != guard || guarded[count + 1] != guard) {
                fprintf(stderr, "kernel %zu differs on special %08" PRIx32 " at %d keys\n",
                        k, specials[s], keys);
                return 1;
            }
        }
    }
    return 0;
}

static int check_case(int rows, int keys) {
    static const float guard = 987.5f;
    const int count = rows * heads * width;
    reference(rows, keys, none);
    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); ++k) {
        for (int i = 0; i < count + 2; ++i) guarded[i] = guard;
        kernels[k](guarded + 1, query, key, value, rows, keys);
        if (!same(guarded + 1, expected, count) || guarded[0] != guard || guarded[count + 1] != guard) {
            fprintf(stderr, "kernel %zu differs or overruns at %d rows of %d keys\n", k, rows, keys);
            return 1;
        }
        static float again[out_words];
        memset(again, 0, sizeof(again));
        kernels[k](again, query, key, value, rows, keys);
        if (!same(again, guarded + 1, count)) {
            fprintf(stderr, "kernel %zu is not repeatable at %d rows of %d keys\n", k, rows, keys);
            return 1;
        }
    }
    static float clean[out_words];
    memcpy(clean, expected, (size_t)count * sizeof(float));
    for (int deviation = uncausal; deviation < faults; ++deviation) {
        reference(rows, keys, (enum fault)deviation);
        if (visible_fault(rows, keys, deviation) && same(clean, expected, count)) {
            fprintf(stderr, "the check accepted planted fault %d at %d rows of %d keys\n",
                    deviation, rows, keys);
            return 1;
        }
    }
    return 0;
}

// The provider's block for one call: each buffer filled as the RPC fills it, inside the block, no guard touched.
static int check_layout(int rows) {
    enum { tail = 4096, tail_byte = 0x5c };
    size_t query_bytes = (size_t)rows * heads * width * sizeof(float);
    size_t cache_bytes = TF_ATTN_CACHE * sizeof(float);
    struct tf_gqa_attn_layout layout = tf_gqa_attn_layout(query_bytes, cache_bytes);
    unsigned char *memory = malloc(layout.total + tail);
    if (!memory) return 1;
    memset(memory + layout.total, tail_byte, tail);
    const size_t offsets[] = {layout.queries, layout.keys, layout.values, layout.inputs};
    const size_t sizes[] = {query_bytes, cache_bytes, cache_bytes, query_bytes};
    void *data[4];
    for (int i = 0; i < 4; ++i) {
        data[i] = guarded_buffer(memory + offsets[i], sizes[i]);
        memset(data[i], 0x11 * (i + 1), sizes[i]);
    }
    int failed = 0;
    for (int i = 0; i < 4; ++i) failed |= !guards_intact(data[i], sizes[i]);
    for (int i = 0; i < tail; ++i) failed |= memory[layout.total + i] != tail_byte;
    free(memory);
    if (failed) fprintf(stderr, "the GQA provider block overlaps or overruns at %d rows\n", rows);
    return failed;
}

int main(void) {
    if (check_layout(1) || check_layout(TF_ATTN_ROWS)) return 1;
    static const int key_counts[] = {1, 2, 3, 4, 5, 7, 8, 17, 64, 512};
    int cases = 0;
    for (size_t i = 0; i < sizeof(key_counts) / sizeof(key_counts[0]); ++i) {
        int keys = key_counts[i];
        fill(1, keys, UINT32_C(0x1f123bb5) + (uint32_t)i);
        if (check_case(1, keys)) return 1;
        ++cases;
        if (keys >= 2) {
            fill(2, keys, UINT32_C(0x2f123bb5) + (uint32_t)i);
            if (check_case(2, keys)) return 1;
            ++cases;
        }
    }
    fill(1, 3, UINT32_C(0x3141592));
    if (check_nonfinite(1, 3) || check_nonfinite(2, 3)) return 1;
    printf("SUMMARY: GQA attention %d shapes, 8 non-finite rows, 5 planted faults refused, provider block in bounds\n",
           cases);
    return 0;
}
