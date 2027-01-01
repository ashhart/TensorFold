// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "utq_decode.cuh"

namespace utq {
// Block-wide slot sharing: keep one independent four-warp group per output tile with ordered FP32 sums.
__device__ __forceinline__ void mixed_lookup(
    const uint32_t* words, const float* scales, const __nv_bfloat16* x,
    const uint32_t* ids, float* dst, const int8_t* small, const int8_t* large,
    int n, int k, int slots, int split, const uint8_t* pairs, const uint64_t* offsets) {
    alignas(16) __shared__ float scratch[1024 + 2 * 4 * 32];
    const uint32_t e = ids[blockIdx.y];
#define UTQ_CASE(CB, R, LUT) case utq_rate_code<CB, R>(): \
    return utq_decode_sk_impl<CB, R, 1, true>(words, scales, x, ids, dst, LUT, n, k, slots, 1, split, \
                                              pairs, offsets, e, scratch)
    switch (pairs[e]) {
        UTQ_CASE(0, 5, small);
        UTQ_CASE(0, 6, small);
        UTQ_CASE(0, 7, small);
        UTQ_CASE(2, 8, large);
        UTQ_CASE(2, 9, large);
    }
#undef UTQ_CASE
}
}  // namespace utq
