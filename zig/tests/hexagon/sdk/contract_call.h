#ifndef TF_SCALE_CONTRACT_CALL_H
#define TF_SCALE_CONTRACT_CALL_H

#define TF_SCALE_MAX_ELEMENTS 8388608
#define TF_SCALE_BAD_ARGUMENT 0x54460001
#define TF_SCALE_ALLOCATION_FAILURE 0x54460002
#define TF_SCALE_INTEGRITY_FAILURE 0x54460003
#define TF_SCALE_FP_MODE_FAILURE 0x54460004

int tf_scale_contract_call(const float *src, float *dst, int count, float scale,
                           int variant, int fault);

#endif
