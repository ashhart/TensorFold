// TF_DSV41_PACK12: eight BF16 values in three words, every one unchanged (pack12.zig packs them).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace dsv41_p12 {

// a word's own two values: in each half the sign (bit 15), four exponent bits (10..7) and the mantissa (6..0)
constexpr uint32_t KEEP = 0x87ff87ffu;

// the last two values: bits 14..11 of the three words' halves, the lowest four first (unused bits hold what they may)
__device__ __forceinline__ uint32_t last_pair(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t low = ((a >> 11) & 0x000f000fu) | ((b >> 7) & ~0x000f000fu);
    const uint32_t high = ((c << 1) & 0x80008000u) | ((c >> 3) & ~0x80008000u);
    return (low & 0x00ff00ffu) | (high & ~0x00ff00ffu);
}

// as fp32: the fp32 with those fields times `scale`, a power of two; exact, subnormal codes and -0 included
__device__ __forceinline__ void widen8(uint32_t a, uint32_t b, uint32_t c, float scale, float (&f)[8]) {
    const uint32_t w[4] = {a, b, c, last_pair(a, b, c)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __fmul_rn(__uint_as_float((w[i] << 16) & 0x87ff0000u), scale);
        f[2 * i + 1] = __fmul_rn(__uint_as_float(w[i] & 0x87ff0000u), scale);
    }
}

// as BF16, two a word: `low` is the exponent the four bits count from, in both halves
__device__ __forceinline__ uint4 bf16x8(uint32_t a, uint32_t b, uint32_t c, uint32_t low) {
    return make_uint4((a & KEEP) + low, (b & KEEP) + low, (c & KEEP) + low, (last_pair(a, b, c) & KEEP) + low);
}

}  // namespace dsv41_p12
