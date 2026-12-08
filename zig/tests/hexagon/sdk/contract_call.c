#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "contract_call.h"
#include "guarded_buffer.h"
#include "scale_kernel.h"

int tf_scale_contract_call(const float *src, float *dst, int count, float scale,
                           int variant, int fault) {
    if (!src || !dst || count < 1 || count > TF_SCALE_MAX_ELEMENTS ||
        variant < 0 || variant > 1 || fault < 0 || fault > 3 || (fault && variant == 0)) {
        return TF_SCALE_BAD_ARGUMENT;
    }
    size_t bytes = count * sizeof(float);
    size_t allocation = bytes + 2 * GUARD_BYTES;
    unsigned char *source = malloc(allocation);
    unsigned char *result = malloc(allocation);
    int status = TF_SCALE_ALLOCATION_FAILURE;

    if (!source || !result) {
        goto cleanup;
    }
    float *input = guarded_buffer(source, bytes);
    float *output = guarded_buffer(result, bytes);
    memcpy(input, src, bytes);
    memset(output, 0x4d, bytes);

    void (*run)(float *, const float *, uint32_t, float) =
        variant ? tf_scale_optimized : tf_scale_scalar;
    run(output, input, (uint32_t)count, scale);

    if (fault == 3) {
        ((unsigned char *)output)[bytes] ^= 1;
    }
    if (!guards_intact(input, bytes) || !guards_intact(output, bytes) || memcmp(input, src, bytes)) {
        status = TF_SCALE_INTEGRITY_FAILURE;
        goto cleanup;
    }
    if (fault == 1) {
        uint32_t tail;
        memcpy(&tail, &output[count - 1], sizeof(tail));
        tail ^= 1;
        memcpy(&output[count - 1], &tail, sizeof(tail));
    } else if (fault == 2) {
        for (int i = 0; i < count; ++i) {
            uint32_t bits;
            memcpy(&bits, &output[i], sizeof(bits));
            if (bits == UINT32_C(0x7fc00000)) {
                output[i] = 0.0f;
            }
        }
    }
    memcpy(dst, output, bytes);
    status = 0;

cleanup:
    free(result);
    free(source);
    return status;
}
