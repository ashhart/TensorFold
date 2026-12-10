#ifndef TF_KV_CACHE_FIXTURE_H
#define TF_KV_CACHE_FIXTURE_H

enum {
    TF_KV_HEADS = 2,
    TF_KV_WIDTH = 256,
    TF_KV_PREFILL = 2,
    TF_KV_SLOTS = 3,
    TF_KV_ROW = TF_KV_HEADS * TF_KV_WIDTH,
    TF_KV_INPUT = TF_KV_SLOTS * TF_KV_ROW,
    TF_KV_OUTPUT = 2 * (TF_KV_PREFILL + TF_KV_SLOTS) * TF_KV_ROW + TF_KV_INPUT,
};

void tf_kv_cache_fixture(const float *keys, const float *values, float *output, int variant);

#endif
