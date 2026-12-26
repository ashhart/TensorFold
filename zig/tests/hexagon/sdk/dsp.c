#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "HAP_perf.h"
#include "block_ops_request.h"
#include "contract_call.h"
#include "guarded_buffer.h"
#include "kv_cache.h"
#include "qk_rope_kernel.h"
#include "qproj_request.h"
#include "rms_kernel.h"
#include "rms_request.h"
#include "tf_scale_contract_rpc.h"

int tf_scale_contract_rpc_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    *handle = 1;
    return 0;
}

int tf_scale_contract_rpc_close(remote_handle64 handle) {
    return handle == 1 ? 0 : TF_SCALE_BAD_ARGUMENT;
}

static int valid_fp_mode(void) {
    // Hexagon USR contains rounding mode in bits 23:22 and trap enables in bits 29:25.
    uint32_t user_status;
    __asm__ volatile("%0 = usr" : "=r"(user_status));
    return (user_status & UINT32_C(0x3ec00000)) == 0;
}

int tf_scale_contract_rpc_run(remote_handle64 handle, const float *input, int inputLen,
                              float *output, int outputLen, float scale, int variant, int fault) {
    if (handle != 1 || inputLen != outputLen) {
        return TF_SCALE_BAD_ARGUMENT;
    }

    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }
    return tf_scale_contract_call(input, output, inputLen, scale, variant, fault);
}

int tf_scale_contract_rpc_run_rms(remote_handle64 handle, const float *input, int inputLen,
                                  const float *weight, int weightLen, float *output, int outputLen,
                                  int rows, int width, float eps, int variant, int repetitions, uint64 *cycles) {
    if (handle != 1 || !input || !weight || !output || !cycles ||
        !valid_rms_request(rows, width, eps, variant, repetitions) ||
        inputLen != rows * width || weightLen != width || outputLen != inputLen) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }

    size_t row_bytes = (size_t)inputLen * sizeof(float);
    size_t weight_bytes = (size_t)width * sizeof(float);
    size_t row_allocation = row_bytes + 2 * GUARD_BYTES;
    unsigned char *memory = malloc(2 * row_allocation + weight_bytes + 2 * GUARD_BYTES);
    if (!memory) {
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    float *src = guarded_buffer(memory, row_bytes);
    float *dst = guarded_buffer(memory + row_allocation, row_bytes);
    float *coeff = guarded_buffer(memory + 2 * row_allocation, weight_bytes);
    memcpy(src, input, row_bytes);
    memcpy(coeff, weight, weight_bytes);
    memset(dst, 0x4d, row_bytes);

    void (*run)(float *, const float *, const float *, int, int, float) =
        variant ? tf_rms_grouped : tf_rms_serial;
    run(dst, src, coeff, rows, width, eps);
    uint64 start = HAP_perf_get_pcycles();
    __asm__ volatile("" ::: "memory");
    for (int pass = 0; pass < repetitions; ++pass) {
        run(dst, src, coeff, rows, width, eps);
    }
    __asm__ volatile("" ::: "memory");
    uint64 elapsed = HAP_perf_get_pcycles() - start;
    int status = TF_SCALE_INTEGRITY_FAILURE;
    if (guards_intact(src, row_bytes) && guards_intact(dst, row_bytes) && guards_intact(coeff, weight_bytes) &&
        memcmp(src, input, row_bytes) == 0 && memcmp(coeff, weight, weight_bytes) == 0) {
        memcpy(output, dst, row_bytes);
        *cycles = elapsed;
        status = 0;
    }
    free(memory);
    return status;
}

int tf_scale_contract_rpc_run_qproj(remote_handle64 handle, const float *input, int inputLen,
                                    const unsigned char *weight, int weightLen, float *output, int outputLen,
                                    int rows, int variant, int repetitions, uint64 *cycles) {
    const int columns = qproj_columns_for_weight(weightLen);
    if (handle != 1 || !input || !weight || !output || !cycles ||
        !valid_qproj_request(rows, variant, repetitions) || inputLen != rows * TF_QPROJ_WIDTH ||
        columns == 0 || outputLen != rows * columns) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }
    if (!tf_qproj_weights_finite(weight, weightLen)) {
        return TF_SCALE_BAD_ARGUMENT;
    }

    size_t input_bytes = (size_t)inputLen * sizeof(float);
    size_t output_bytes = (size_t)outputLen * sizeof(float);
    size_t input_allocation = input_bytes + 2 * GUARD_BYTES;
    size_t output_allocation = output_bytes + 2 * GUARD_BYTES;
    const size_t weight_bytes = (size_t)weightLen;
    unsigned char *memory = malloc(input_allocation + output_allocation + weight_bytes + 2 * GUARD_BYTES);
    if (!memory) {
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    float *src = guarded_buffer(memory, input_bytes);
    float *dst = guarded_buffer(memory + input_allocation, output_bytes);
    unsigned char *coeff = guarded_buffer(memory + input_allocation + output_allocation, weight_bytes);
    memcpy(src, input, input_bytes);
    memcpy(coeff, weight, weight_bytes);
    memset(dst, 0x4d, output_bytes);

    void (*run)(float *, const float *, const unsigned char *, int) =
        columns == TF_KVPROJ_COLUMNS
            ? (variant ? tf_kvproj_grouped : tf_kvproj_serial)
            : (variant ? tf_qproj_grouped : tf_qproj_serial);
    run(dst, src, coeff, rows);
    uint64 start = HAP_perf_get_pcycles();
    __asm__ volatile("" ::: "memory");
    for (int pass = 0; pass < repetitions; ++pass) {
        run(dst, src, coeff, rows);
    }
    __asm__ volatile("" ::: "memory");
    uint64 elapsed = HAP_perf_get_pcycles() - start;
    int status = TF_SCALE_INTEGRITY_FAILURE;
    if (guards_intact(src, input_bytes) && guards_intact(dst, output_bytes) &&
        guards_intact(coeff, weight_bytes) && memcmp(src, input, input_bytes) == 0 &&
        memcmp(coeff, weight, weight_bytes) == 0) {
        memcpy(output, dst, output_bytes);
        *cycles = elapsed;
        status = 0;
    }
    free(memory);
    return status;
}

int tf_scale_contract_rpc_run_qk_rope(remote_handle64 handle, const float *input, int inputLen,
                                      const float *weight, int weightLen, const float *trig, int trigLen,
                                      float *output, int outputLen, int rows, int heads, int variant,
                                      int repetitions, uint64 *cycles) {
    if (handle != 1 || !input || !weight || !trig || !output || !cycles ||
        !valid_qk_rope_request(rows, heads, variant, repetitions) || weightLen != TF_QK_ROPE_WIDTH ||
        trigLen != rows * TF_QK_ROPE_WIDTH || inputLen != rows * heads * TF_QK_ROPE_WIDTH || outputLen != inputLen) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }

    size_t bytes = (size_t)inputLen * sizeof(float);
    size_t weight_bytes = (size_t)weightLen * sizeof(float);
    size_t trig_bytes = (size_t)trigLen * sizeof(float);
    size_t row_allocation = bytes + 2 * GUARD_BYTES;
    unsigned char *memory = malloc(2 * row_allocation + weight_bytes + trig_bytes + 4 * GUARD_BYTES);
    if (!memory) {
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    float *src = guarded_buffer(memory, bytes);
    float *dst = guarded_buffer(memory + row_allocation, bytes);
    float *gain = guarded_buffer(memory + 2 * row_allocation, weight_bytes);
    float *angles = guarded_buffer(memory + 2 * row_allocation + weight_bytes + 2 * GUARD_BYTES, trig_bytes);
    memcpy(src, input, bytes);
    memcpy(gain, weight, weight_bytes);
    memcpy(angles, trig, trig_bytes);
    memset(dst, 0x4d, bytes);

    void (*run)(float *, const float *, const float *, const float *, int, int) =
        variant ? tf_qk_rope_grouped : tf_qk_rope_serial;
    run(dst, src, gain, angles, rows, heads);
    uint64 start = HAP_perf_get_pcycles();
    __asm__ volatile("" ::: "memory");
    for (int pass = 0; pass < repetitions; ++pass) {
        run(dst, src, gain, angles, rows, heads);
    }
    __asm__ volatile("" ::: "memory");
    uint64 elapsed = HAP_perf_get_pcycles() - start;
    int status = TF_SCALE_INTEGRITY_FAILURE;
    if (guards_intact(src, bytes) && guards_intact(dst, bytes) &&
        guards_intact(gain, weight_bytes) && guards_intact(angles, trig_bytes) &&
        memcmp(src, input, bytes) == 0 && memcmp(gain, weight, weight_bytes) == 0 &&
        memcmp(angles, trig, trig_bytes) == 0) {
        memcpy(output, dst, bytes);
        *cycles = elapsed;
        status = 0;
    }
    free(memory);
    return status;
}

int tf_scale_contract_rpc_run_kv_cache(remote_handle64 handle, const float *keys, int keysLen,
                                       const float *values, int valuesLen, float *output, int outputLen,
                                       int variant, uint64 *cycles) {
    if (handle != 1 || !keys || !values || !output || !cycles || variant < 0 || variant > 1 ||
        keysLen != TF_KV_INPUT || valuesLen != TF_KV_INPUT || outputLen != TF_KV_OUTPUT) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }

    size_t bytes = TF_KV_OUTPUT * sizeof(float);
    unsigned char *memory = malloc(bytes + 2 * GUARD_BYTES);
    if (!memory) {
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    float *dst = guarded_buffer(memory, bytes);
    memset(dst, 0x4d, bytes);
    uint64 start = HAP_perf_get_pcycles();
    tf_kv_cache_fixture(keys, values, dst, variant);
    uint64 elapsed = HAP_perf_get_pcycles() - start;
    int status = TF_SCALE_INTEGRITY_FAILURE;
    if (guards_intact(dst, bytes)) {
        memcpy(output, dst, bytes);
        *cycles = elapsed;
        status = 0;
    }
    free(memory);
    return status;
}

int tf_scale_contract_rpc_run_swiglu(remote_handle64 handle, const float *gate, int gateLen,
                                     const float *up, int upLen, float *output, int outputLen,
                                     int variant, int repetitions, uint64 *cycles) {
    if (handle != 1 || !gate || !up || !output || !cycles ||
        !valid_swiglu_request(variant, repetitions) ||
        gateLen != TF_SWIGLU_INPUT || upLen != TF_SWIGLU_INPUT || outputLen != TF_SWIGLU_OUTPUT) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }

    size_t bytes = TF_SWIGLU_OUTPUT * sizeof(float);
    size_t allocation = bytes + 2 * GUARD_BYTES;
    unsigned char *memory = malloc(2 * allocation);
    if (!memory) {
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    float *gates = guarded_buffer(memory, bytes);
    float *ups = guarded_buffer(memory + allocation, bytes);
    memcpy(gates, gate, bytes);
    memcpy(ups, up, bytes);
    float *dst = malloc(bytes);
    if (!dst) {
        free(memory);
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    tf_swiglu_fixture(gates, ups, dst, variant);
    uint64 start = HAP_perf_get_pcycles();
    __asm__ volatile("" ::: "memory");
    for (int pass = 0; pass < repetitions; ++pass) {
        tf_swiglu_fixture(gates, ups, dst, variant);
    }
    __asm__ volatile("" ::: "memory");
    uint64 elapsed = HAP_perf_get_pcycles() - start;
    int status = TF_SCALE_INTEGRITY_FAILURE;
    if (guards_intact(gates, bytes) && guards_intact(ups, bytes) &&
        memcmp(gates, gate, bytes) == 0 && memcmp(ups, up, bytes) == 0) {
        memcpy(output, dst, bytes);
        *cycles = elapsed;
        status = 0;
    }
    free(dst);
    free(memory);
    return status;
}

int tf_scale_contract_rpc_run_gqa_attn(remote_handle64 handle, const float *query, int queryLen,
                                       const float *key, int keyLen, const float *value, int valueLen,
                                       float *output, int outputLen, int rows, int variant,
                                       int repetitions, uint64 *cycles) {
    if (handle != 1 || !query || !key || !value || !output || !cycles ||
        !valid_gqa_attn_request(rows, variant, repetitions) ||
        queryLen != rows * 8 * 256 || keyLen != TF_ATTN_CACHE || valueLen != TF_ATTN_CACHE ||
        outputLen != rows * 8 * 256) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    if (!valid_fp_mode()) {
        return TF_SCALE_FP_MODE_FAILURE;
    }

    size_t query_bytes = (size_t)queryLen * sizeof(float);
    size_t cache_bytes = TF_ATTN_CACHE * sizeof(float);
    struct tf_gqa_attn_layout layout = tf_gqa_attn_layout(query_bytes, cache_bytes);
    unsigned char *memory = malloc(layout.total);
    if (!memory) {
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    float *queries = guarded_buffer(memory + layout.queries, query_bytes);
    float *keys = guarded_buffer(memory + layout.keys, cache_bytes);
    float *values = guarded_buffer(memory + layout.values, cache_bytes);
    float *inputs = guarded_buffer(memory + layout.inputs, query_bytes);
    memcpy(queries, query, query_bytes);
    memcpy(keys, key, cache_bytes);
    memcpy(values, value, cache_bytes);
    memcpy(inputs, query, query_bytes);
    float *dst = malloc(query_bytes);
    if (!dst) {
        free(memory);
        return TF_SCALE_ALLOCATION_FAILURE;
    }
    tf_gqa_attn_fixture(queries, keys, values, rows, dst, variant);
    uint64 start = HAP_perf_get_pcycles();
    __asm__ volatile("" ::: "memory");
    for (int pass = 0; pass < repetitions; ++pass) {
        tf_gqa_attn_fixture(queries, keys, values, rows, dst, variant);
    }
    __asm__ volatile("" ::: "memory");
    uint64 elapsed = HAP_perf_get_pcycles() - start;
    int status = TF_SCALE_INTEGRITY_FAILURE;
    if (guards_intact(queries, query_bytes) && guards_intact(keys, cache_bytes) &&
        guards_intact(values, cache_bytes) && guards_intact(inputs, query_bytes) &&
        memcmp(queries, query, query_bytes) == 0 && memcmp(inputs, query, query_bytes) == 0 &&
        memcmp(keys, key, cache_bytes) == 0 && memcmp(values, value, cache_bytes) == 0) {
        memcpy(output, dst, query_bytes);
        *cycles = elapsed;
        status = 0;
    }
    free(dst);
    free(memory);
    return status;
}
