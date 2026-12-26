#ifndef TF_GQA_ATTN_KERNEL_H
#define TF_GQA_ATTN_KERNEL_H

enum {
    TF_GQA_HEADS = 8,
    TF_GQA_KV_HEADS = 2,
    TF_GQA_WIDTH = 256,
    TF_GQA_GROUP = TF_GQA_HEADS / TF_GQA_KV_HEADS,
    TF_GQA_WINDOW = 512,
    TF_GQA_KEY_STRIDE = TF_GQA_KV_HEADS * TF_GQA_WIDTH,
};

// The number of keys a query row sees: the rows follow the cached keys as the last causal positions.

static inline int tf_gqa_visible_keys(int rows, int keys, int row) {
    return keys - rows + row + 1;
}

// Set round-to-nearest, ties-to-even and disable floating-point traps before calling.

// Queries are [rows][TF_GQA_HEADS][TF_GQA_WIDTH]; keys and values are [keys][TF_GQA_KV_HEADS][TF_GQA_WIDTH].

// Each query head reads the key and value head at head / TF_GQA_GROUP over the first visible keys.

// A score is the ordered dot product of two width-long rows times 0x1p-4f, one binary32 rounding each.

// The softmax subtracts the row maximum, exponentiates with tf_exp32 and sums in ascending key order.

// A NaN score wins the row maximum, so a non-finite score reaches every weight in its row.

// Each output starts at positive zero, adds weight * value in rising key order and returns tf_canonical.

// The output buffer is disjoint from both inputs. Rows must not exceed keys, nor keys TF_GQA_WINDOW.
void tf_gqa_attn_serial(float *dst, const float *query, const float *key, const float *value, int rows, int keys);
void tf_gqa_attn_grouped(float *dst, const float *query, const float *key, const float *value, int rows, int keys);

#endif
