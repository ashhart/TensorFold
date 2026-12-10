#pragma once

/// QSA's unscaled E4M3FN cache conversion, shared by query and pooled-key producers.
__device__ __forceinline__ __nv_fp8_storage_t qsa_fp8_from_bf16(__nv_bfloat16 value) {
    // The pinned cast overflows to NaN and preserves the sign bit.
    const auto code = __nv_cvt_float_to_fp8(bf(value), __NV_NOSAT, __NV_E4M3);
    return code | ((__bfloat16_as_ushort(value) >> 8) & 0x80);
}

// Contract harness entrypoint: compare every BF16 encoding with the pinned GPU reference cast.
extern "C" __global__ void fn_qsa_fp8_convert_test(const __nv_bfloat16* input,
                                                    __nv_fp8_storage_t* output, int count) { flashnext_pdl::enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = qsa_fp8_from_bf16(input[i]);
}
