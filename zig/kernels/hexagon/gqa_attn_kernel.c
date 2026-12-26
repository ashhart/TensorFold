#include "gqa_attn_kernel.h"

#include <float.h>
#include <stdint.h>

#include "exp32_kernel.h"

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "GQA attention requires binary32 floats");

// The Hexagon SDK reports -1 even when the generated arithmetic uses scalar binary32 instructions.
#if !defined(__hexagon__) || FLT_EVAL_METHOD != -1
_Static_assert(FLT_EVAL_METHOD == 0, "GQA attention requires binary32 operations");
#endif

// 1 / sqrt(256) exactly: the E4B head width makes the scale a power of two.
static const float gqa_scale = 0x1p-4f;

// A NaN score wins the row maximum, so one non-finite score reaches every weight in its row.
static inline float gqa_maximum(float best, float next) {
    if (next != next) return next;
    return next > best ? next : best;
}

// The scaled dot product: every product and every addition rounds separately to binary32.
static inline float gqa_dot_serial(const float *query, const float *key) {
    float sum = 0.0f;
    for (int d = 0; d < TF_GQA_WIDTH; ++d) {
        sum += query[d] * key[d];
    }
    return sum * gqa_scale;
}

// The four products are independent. Add them in input order, as the serial form does.
static inline float gqa_dot_grouped(const float *query, const float *key) {
    float sum = 0.0f;
    for (int d = 0; d < TF_GQA_WIDTH; d += 4) {
        float product0 = query[d] * key[d];
        float product1 = query[d + 1] * key[d + 1];
        float product2 = query[d + 2] * key[d + 2];
        float product3 = query[d + 3] * key[d + 3];
        sum += product0;
        sum += product1;
        sum += product2;
        sum += product3;
    }
    return sum * gqa_scale;
}

// Subtract the row maximum, exponentiate and divide by the sum, all in ascending key order.
static inline void gqa_softmax(float *scores, int visible, float maximum) {
    float total = 0.0f;
    for (int k = 0; k < visible; ++k) {
        float weight = tf_exp32(scores[k] - maximum);
        scores[k] = weight;
        total += weight;
    }
    for (int k = 0; k < visible; ++k) {
        scores[k] = scores[k] / total;
    }
}

static inline void gqa_values_serial(float *dst, const float *weights, const float *value, int visible) {
    for (int d = 0; d < TF_GQA_WIDTH; ++d) {
        float sum = 0.0f;
        for (int k = 0; k < visible; ++k) {
            sum += weights[k] * value[k * TF_GQA_KEY_STRIDE + d];
        }
        dst[d] = tf_canonical(sum);
    }
}

// The four output columns are independent. Each still adds its keys in ascending order.
static inline void gqa_values_grouped(float *dst, const float *weights, const float *value, int visible) {
    for (int d = 0; d < TF_GQA_WIDTH; d += 4) {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        for (int k = 0; k < visible; ++k) {
            float weight = weights[k];
            const float *row = value + k * TF_GQA_KEY_STRIDE + d;
            sum0 += weight * row[0];
            sum1 += weight * row[1];
            sum2 += weight * row[2];
            sum3 += weight * row[3];
        }
        dst[d] = tf_canonical(sum0);
        dst[d + 1] = tf_canonical(sum1);
        dst[d + 2] = tf_canonical(sum2);
        dst[d + 3] = tf_canonical(sum3);
    }
}

// One query row of one query head against its grouped key and value head over the visible keys.
static inline void gqa_head(float *dst, const float *query, const float *key, const float *value,
                            float *scores, int visible, int grouped) {
    float maximum = gqa_dot_serial(query, key);
    scores[0] = maximum;
    for (int k = 1; k < visible; ++k) {
        const float *row = key + k * TF_GQA_KEY_STRIDE;
        float score = grouped ? gqa_dot_grouped(query, row) : gqa_dot_serial(query, row);
        scores[k] = score;
        maximum = gqa_maximum(maximum, score);
    }
    gqa_softmax(scores, visible, maximum);
    if (grouped) {
        gqa_values_grouped(dst, scores, value, visible);
    } else {
        gqa_values_serial(dst, scores, value, visible);
    }
}

static inline void gqa_run(float *dst, const float *query, const float *key, const float *value,
                           int rows, int keys, int grouped) {
    float scores[TF_GQA_WINDOW];
    for (int row = 0; row < rows; ++row) {
        int visible = tf_gqa_visible_keys(rows, keys, row);
        for (int head = 0; head < TF_GQA_HEADS; ++head) {
            const float *q = query + (row * TF_GQA_HEADS + head) * TF_GQA_WIDTH;
            int kv = head / TF_GQA_GROUP;
            gqa_head(dst + (row * TF_GQA_HEADS + head) * TF_GQA_WIDTH, q, key + kv * TF_GQA_WIDTH,
                     value + kv * TF_GQA_WIDTH, scores, visible, grouped);
        }
    }
}

void tf_gqa_attn_serial(float *dst, const float *query, const float *key, const float *value, int rows, int keys) {
    gqa_run(dst, query, key, value, rows, keys, 0);
}

void tf_gqa_attn_grouped(float *dst, const float *query, const float *key, const float *value, int rows, int keys) {
    gqa_run(dst, query, key, value, rows, keys, 1);
}
