#include <stdint.h>

#include "block_ops_request.h"
#include "contract_call.h"
#include "kv_cache.h"
#include "qk_rope_kernel.h"
#include "qproj_request.h"
#include "rms_request.h"
#include "tf_scale_contract_rpc.h"

int tf_scale_open(uint64_t *handle) {
    if (!handle) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    struct remote_rpc_control_unsigned_module request = {.domain = 3, .enable = 1};
    int status = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &request, sizeof(request));
    if (status) {
        return status;
    }

    remote_handle64 remote;
    status = tf_scale_contract_rpc_open(tf_scale_contract_rpc_URI "&_dom=cdsp", &remote);
    if (!status) {
        *handle = remote;
    }
    return status;
}

int tf_scale_contract_run(uint64_t handle, const float *src, float *dst, int count, float scale,
                          int variant, int fault) {
    if (!src || !dst || count < 1 || count > TF_SCALE_MAX_ELEMENTS ||
        variant < 0 || variant > 1 ||
        fault < 0 || fault > 3 || (fault && variant == 0)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    return tf_scale_contract_rpc_run(handle, src, count, dst, count, scale, variant, fault);
}

int tf_scale_close(uint64_t handle) {
    return tf_scale_contract_rpc_close(handle);
}

int tf_rms_contract_run(uint64_t handle, const float *src, const float *weight, float *dst,
                        int rows, int width, float eps, int variant, int repetitions, uint64_t *cycles) {
    if (!src || !weight || !dst || !cycles || !valid_rms_request(rows, width, eps, variant, repetitions)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    int count = rows * width;
    uint64 device_cycles;
    int status = tf_scale_contract_rpc_run_rms(handle, src, count, weight, width, dst, count,
                                               rows, width, eps, variant, repetitions, &device_cycles);
    if (!status) {
        *cycles = device_cycles;
    }
    return status;
}

static int run_projection(uint64_t handle, const float *src, const unsigned char *weight, float *dst,
                          int rows, int variant, int repetitions, uint64_t *cycles, int columns) {
    if (!src || !weight || !dst || !cycles || !valid_qproj_request(rows, variant, repetitions)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    uint64 device_cycles;
    int status = tf_scale_contract_rpc_run_qproj(handle, src, rows * TF_QPROJ_WIDTH, weight,
                                                columns * TF_QPROJ_COLUMN_BYTES, dst, rows * columns,
                                                rows, variant, repetitions, &device_cycles);
    if (!status) {
        *cycles = device_cycles;
    }
    return status;
}

int tf_qproj_contract_run(uint64_t handle, const float *src, const unsigned char *weight, float *dst,
                          int rows, int variant, int repetitions, uint64_t *cycles) {
    return run_projection(handle, src, weight, dst, rows, variant, repetitions, cycles, TF_QPROJ_COLUMNS);
}

int tf_kvproj_contract_run(uint64_t handle, const float *src, const unsigned char *weight, float *dst,
                           int rows, int variant, int repetitions, uint64_t *cycles) {
    return run_projection(handle, src, weight, dst, rows, variant, repetitions, cycles, TF_KVPROJ_COLUMNS);
}

int tf_qk_rope_contract_run(uint64_t handle, const float *src, const float *weight, const float *trig, float *dst,
                             int rows, int heads, int variant, int repetitions, uint64_t *cycles) {
    if (!src || !weight || !trig || !dst || !cycles || !valid_qk_rope_request(rows, heads, variant, repetitions)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    int count = rows * heads * TF_QK_ROPE_WIDTH;
    uint64 device_cycles;
    int status = tf_scale_contract_rpc_run_qk_rope(handle, src, count, weight, TF_QK_ROPE_WIDTH,
                                                   trig, rows * TF_QK_ROPE_WIDTH, dst, count,
                                                   rows, heads, variant, repetitions, &device_cycles);
    if (!status) {
        *cycles = device_cycles;
    }
    return status;
}

int tf_kv_cache_contract_run(uint64_t handle, const float *keys, const float *values, float *output,
                             int variant, uint64_t *cycles) {
    if (!keys || !values || !output || !cycles || variant < 0 || variant > 1) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    uint64 device_cycles;
    int status = tf_scale_contract_rpc_run_kv_cache(handle, keys, TF_KV_INPUT, values, TF_KV_INPUT,
                                                    output, TF_KV_OUTPUT, variant, &device_cycles);
    if (!status) {
        *cycles = device_cycles;
    }
    return status;
}

int tf_swiglu_contract_run(uint64_t handle, const float *gate, const float *up, float *dst,
                           int variant, int repetitions, uint64_t *cycles) {
    if (!gate || !up || !dst || !cycles || !valid_swiglu_request(variant, repetitions)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    uint64 device_cycles;
    int status = tf_scale_contract_rpc_run_swiglu(handle, gate, TF_SWIGLU_INPUT, up, TF_SWIGLU_INPUT,
                                                 dst, TF_SWIGLU_OUTPUT, variant, repetitions, &device_cycles);
    if (!status) {
        *cycles = device_cycles;
    }
    return status;
}

int tf_gqa_attn_contract_run(uint64_t handle, const float *query, const float *key, const float *value,
                             float *dst, int rows, int variant, int repetitions, uint64_t *cycles) {
    if (!query || !key || !value || !dst || !cycles ||
        !valid_gqa_attn_request(rows, variant, repetitions)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    int count = rows * 8 * 256;
    uint64 device_cycles;
    int status = tf_scale_contract_rpc_run_gqa_attn(handle, query, count, key, TF_ATTN_CACHE,
                                                    value, TF_ATTN_CACHE, dst, count, rows, variant,
                                                    repetitions, &device_cycles);
    if (!status) {
        *cycles = device_cycles;
    }
    return status;
}
