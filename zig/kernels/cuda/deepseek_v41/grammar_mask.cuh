// Mask a contiguous run of rank-local FP32 vocabulary rows, one block per row.
#pragma once
#include <cstdint>

extern "C" __global__ void __launch_bounds__(256) dsv41_grammar_mask_run(
    float* __restrict__ logits, const uint32_t* __restrict__ bits,
    uint32_t lo, uint32_t width, uint32_t words) {
    const size_t row = blockIdx.x;
    const uint32_t* mask = bits + row * words;
    float* out = logits + row * width;
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
        const uint32_t token = lo + static_cast<uint32_t>(col);
        const uint32_t word = token >> 5;
        if (word >= words || (mask[word] & (1u << (token & 31u))) == 0)
            out[col] = __int_as_float(0xff800000u);
    }
}
