#include "qproj_kernel.h"

#include <float.h>
#include <stdint.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "query projection requires binary32 floats");

// The Hexagon SDK reports -1 for scalar binary32 arithmetic.
#if !defined(__hexagon__) || FLT_EVAL_METHOD != -1
_Static_assert(FLT_EVAL_METHOD == 0, "query projection requires binary32 operations");
#endif

enum {
    BLOCKS = TF_QPROJ_WIDTH / TF_QPROJ_BLOCK,
    COLUMN_BYTES = TF_QPROJ_COLUMN_BYTES,
    PACKED_BYTES = TF_QPROJ_BLOCK / 2,
};

static inline uint32_t scale_bits(const unsigned char *block) {
    return (uint32_t)block[0] | ((uint32_t)block[1] << 8);
}

static inline float scale_f32(const unsigned char *block) {
    uint32_t half = scale_bits(block);
    uint32_t sign = (half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 31u;
    uint32_t fraction = half & 1023u;
    if (exponent != 0) {
        exponent = exponent == 31 ? 255 : exponent + 112;
    } else if (fraction != 0) {
        exponent = 113;
        while ((fraction & 1024u) == 0) {
            fraction <<= 1;
            --exponent;
        }
        fraction &= 1023u;
    }
    uint32_t bits = sign | (exponent << 23) | (fraction << 13);
    float scale;
    __builtin_memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

int tf_qproj_weights_finite(const unsigned char *weight, int bytes) {
    for (int offset = 0; offset < bytes; offset += TF_QPROJ_BLOCK_BYTES) {
        if ((scale_bits(weight + offset) & 0x7c00u) == 0x7c00u) return 0;
    }
    return 1;
}

static inline float unpack(unsigned char packed, int shift, float scale) {
    int quantized = ((packed >> shift) & 15) - 8;
    return scale * (float)quantized;
}

static inline void project_serial(float *dst, const float *src, const unsigned char *weight, int rows, int columns) {
    for (int row = 0; row < rows; ++row) {
        const unsigned char *block = weight;
        for (int col = 0; col < columns; ++col) {
            const float *input = src;
            float sum = 0.0f;
            for (int b = 0; b < BLOCKS; ++b, block += TF_QPROJ_BLOCK_BYTES) {
                float scale = scale_f32(block);
                for (int shift = 0; shift <= 4; shift += 4) {
                    for (int i = 0; i < PACKED_BYTES; ++i) {
                        float value = unpack(block[2 + i], shift, scale);
                        float product = value * *input++;
                        sum += product;
                    }
                }
            }
            *dst++ = sum;
        }
        src += TF_QPROJ_WIDTH;
    }
}

static inline void dot_pair(float *dst0, float *dst1, const float *src0, const float *src1,
                            const unsigned char *block0, const unsigned char *block1, int shared_weights) {
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int b = 0; b < BLOCKS; ++b) {
        float scale0 = scale_f32(block0);
        float scale1 = shared_weights ? scale0 : scale_f32(block1);
        for (int shift = 0; shift <= 4; shift += 4) {
            for (int i = 0; i < PACKED_BYTES; ++i) {
                float value0 = unpack(block0[2 + i], shift, scale0);
                float value1 = shared_weights ? value0 : unpack(block1[2 + i], shift, scale1);
                float product0 = value0 * *src0++;
                float product1 = value1 * *src1++;
                sum0 += product0;
                sum1 += product1;
            }
        }
        block0 += TF_QPROJ_BLOCK_BYTES;
        block1 += TF_QPROJ_BLOCK_BYTES;
    }
    *dst0 = sum0;
    *dst1 = sum1;
}

static inline void project_grouped(float *dst, const float *src, const unsigned char *weight, int rows, int columns) {
    const unsigned char *column = weight;
    // Each sum follows input order. A pair shares the weight or the input loads.
    if (rows == 2) {
        for (int col = 0; col < columns; ++col, column += COLUMN_BYTES) {
            dot_pair(dst + col, dst + columns + col, src, src + TF_QPROJ_WIDTH, column, column, 1);
        }
    } else if (rows == 1) {
        for (int col = 0; col < columns; col += 2, column += 2 * COLUMN_BYTES) {
            dot_pair(dst + col, dst + col + 1, src, src, column, column + COLUMN_BYTES, 0);
        }
    }
}

void tf_qproj_serial(float *dst, const float *src, const unsigned char *weight, int rows) {
    project_serial(dst, src, weight, rows, TF_QPROJ_COLUMNS);
}

void tf_qproj_grouped(float *dst, const float *src, const unsigned char *weight, int rows) {
    project_grouped(dst, src, weight, rows, TF_QPROJ_COLUMNS);
}

void tf_kvproj_serial(float *dst, const float *src, const unsigned char *weight, int rows) {
    project_serial(dst, src, weight, rows, TF_KVPROJ_COLUMNS);
}

void tf_kvproj_grouped(float *dst, const float *src, const unsigned char *weight, int rows) {
    project_grouped(dst, src, weight, rows, TF_KVPROJ_COLUMNS);
}
