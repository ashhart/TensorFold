#include <stdint.h>

#include "contract_call.h"
#include "tf_scale_contract_rpc.h"

int tf_scale_contract_rpc_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    *handle = 1;
    return 0;
}

int tf_scale_contract_rpc_close(remote_handle64 handle) {
    return handle == 1 ? 0 : TF_SCALE_BAD_ARGUMENT;
}

int tf_scale_contract_rpc_run(remote_handle64 handle, const float *input, int inputLen,
                              float *output, int outputLen, float scale, int variant, int fault) {
    if (handle != 1 || inputLen != outputLen) {
        return TF_SCALE_BAD_ARGUMENT;
    }

    // Hexagon USR contains rounding mode in bits 23:22 and trap enables in bits 29:25.
    uint32_t user_status;
    __asm__ volatile("%0 = usr" : "=r"(user_status));
    if (user_status & UINT32_C(0x3ec00000)) {
        return TF_SCALE_FP_MODE_FAILURE;
    }
    return tf_scale_contract_call(input, output, inputLen, scale, variant, fault);
}
