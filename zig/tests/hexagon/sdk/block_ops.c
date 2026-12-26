#include "block_ops.h"

#include "gqa_attn_kernel.h"
#include "swiglu_kernel.h"

void tf_swiglu_fixture(const float *gate, const float *up, float *output, int variant) {
    if (variant) {
        tf_swiglu_grouped(output, gate, up, TF_SWIGLU_INPUT);
    } else {
        tf_swiglu_serial(output, gate, up, TF_SWIGLU_INPUT);
    }
}

// Both row counts use the same cached keys: the query rows are the last causal positions.
void tf_gqa_attn_fixture(const float *query, const float *key, const float *value, int rows,
                         float *output, int variant) {
    if (variant) {
        tf_gqa_attn_grouped(output, query, key, value, rows, TF_ATTN_KEYS);
    } else {
        tf_gqa_attn_serial(output, query, key, value, rows, TF_ATTN_KEYS);
    }
}
