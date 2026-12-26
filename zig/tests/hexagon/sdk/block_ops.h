#ifndef TF_BLOCK_OPS_FIXTURE_H
#define TF_BLOCK_OPS_FIXTURE_H

// Gemma 4 E4B layer 0 GQA attention and SwiGLU feed-forward shapes, in little-endian FP32 words.

enum {
    TF_SWIGLU_WIDTH = 10240,
    TF_SWIGLU_INPUT = TF_SWIGLU_WIDTH,
    TF_SWIGLU_OUTPUT = TF_SWIGLU_WIDTH,
    TF_ATTN_ROWS = 2,
    TF_ATTN_KEYS = 3,
    TF_ATTN_QUERY = TF_ATTN_ROWS * 8 * 256,
    TF_ATTN_CACHE = TF_ATTN_KEYS * 2 * 256,
    TF_ATTN_OUTPUT = TF_ATTN_ROWS * 8 * 256,
    TF_ATTN_DECODE = 8 * 256,
};

// Both fixtures run the ordered kernel for variant 0 and the grouped kernel for variant 1.
void tf_swiglu_fixture(const float *gate, const float *up, float *output, int variant);

void tf_gqa_attn_fixture(const float *query, const float *key, const float *value, int rows,
                         float *output, int variant);

#endif
