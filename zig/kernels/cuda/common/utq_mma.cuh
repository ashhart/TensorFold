// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "qmm_frag.cuh"

namespace utq {

// Every signed codebook value times 2^-7 is exactly representable in BF16.
template <unsigned CB>
struct UtqLutBf16Smem {
    static constexpr unsigned entries = CB == 0 ? 128 : CB == 1 ? 512 : 1024;
    static constexpr unsigned shift = CB == 0 ? 25 : CB == 1 ? 23 : 22;
    uint16_t data[entries];

    __device__ void load(const int8_t* lut, unsigned tid) {
        for (unsigned i = tid; i < entries; i += blockDim.x)
            data[i] = __float_as_uint(float(lut[i]) * (1.0f / 128.0f)) >> 16;
    }

    __device__ uint16_t lookup_bf16(uint32_t state) const {
        return data[(state * 0x6B859E4Du) >> shift];
    }
};

} // namespace utq
