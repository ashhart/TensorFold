#ifndef TF_BLOCK_OPS_REQUEST_H
#define TF_BLOCK_OPS_REQUEST_H

#include <stddef.h>

#include "block_ops.h"
#include "guarded_buffer.h"

static inline int valid_block_ops_variant(int variant, int repetitions) {
    return (variant == 0 || variant == 1) && repetitions >= 1 && repetitions <= 32;
}

static inline int valid_swiglu_request(int variant, int repetitions) {
    return valid_block_ops_variant(variant, repetitions);
}

static inline int valid_gqa_attn_request(int rows, int variant, int repetitions) {
    return (rows == 1 || rows == TF_ATTN_ROWS) && valid_block_ops_variant(variant, repetitions);
}

// One block holds four guarded buffers in order: queries, keys, values and a second copy of the queries.
struct tf_gqa_attn_layout {
    size_t queries, keys, values, inputs, total;
};

static inline struct tf_gqa_attn_layout tf_gqa_attn_layout(size_t query_bytes, size_t cache_bytes) {
    size_t query = query_bytes + 2 * GUARD_BYTES;
    size_t cache = cache_bytes + 2 * GUARD_BYTES;
    struct tf_gqa_attn_layout layout = {0, query, query + cache, query + 2 * cache, 2 * query + 2 * cache};
    return layout;
}

#endif
