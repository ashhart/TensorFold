#include "qproj_kernel.h"
#include "sdk/qproj_request.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void (*kernel_fn)(float *, const float *, const unsigned char *, int);

enum {
    BLOCKS = TF_QPROJ_WIDTH / TF_QPROJ_BLOCK,
    MAX_OUTPUTS = 2 * TF_QPROJ_COLUMNS,
};

struct projection_shape {
    int columns;
    int weight_bytes;
    kernel_fn kernels[2];
};

static const struct projection_shape shapes[] = {
    {TF_QPROJ_COLUMNS, TF_QPROJ_WEIGHT_BYTES, {tf_qproj_serial, tf_qproj_grouped}},
    {TF_KVPROJ_COLUMNS, TF_KVPROJ_WEIGHT_BYTES, {tf_kvproj_serial, tf_kvproj_grouped}},
};
static const float guard = -345.5f;
static unsigned char weight[TF_QPROJ_WEIGHT_BYTES];
static float src[2 * TF_QPROJ_WIDTH];
static float expected[MAX_OUTPUTS];
static float guarded[MAX_OUTPUTS + 2];

static unsigned char *block_at(int col, int block) {
    return weight + (col * BLOCKS + block) * TF_QPROJ_BLOCK_BYTES;
}

static void set_scale(unsigned char *block, uint32_t scale) {
    block[0] = (unsigned char)scale;
    block[1] = (unsigned char)(scale >> 8);
}

static double scale_reference(const unsigned char *block) {
    int exponent = (block[1] >> 2) & 31;
    int fraction = ((block[1] & 3) << 8) + block[0];
    double magnitude = exponent == 0 ? ldexp(fraction, -24) : ldexp(1024 + fraction, exponent - 25);
    return block[1] >= 128 ? -magnitude : magnitude;
}

static float binary32(double value) {
    volatile float rounded = (float)value;
    return rounded;
}

static float reference_dot(const float *input, int col, int reverse) {
    float sum = 0.0f;
    for (int n = 0; n < TF_QPROJ_WIDTH; ++n) {
        int i = reverse ? TF_QPROJ_WIDTH - 1 - n : n;
        const unsigned char *block = block_at(col, i / TF_QPROJ_BLOCK);
        int lane = i % TF_QPROJ_BLOCK;
        int packed = block[2 + lane % 16];
        int nibble = lane < 16 ? packed % 16 : packed / 16;
        float value = binary32(scale_reference(block) * (nibble - 8));
        float product = binary32((double)value * input[i]);
        sum = binary32((double)sum + product);
    }
    return sum;
}

static int matches(int count) {
    return guarded[0] == guard && guarded[count + 1] == guard &&
           memcmp(guarded + 1, expected, (size_t)count * sizeof(*expected)) == 0;
}

static int check_case(const struct projection_shape *shape, int rows) {
    int columns = shape->columns;
    int count = rows * columns;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
            expected[row * columns + col] = reference_dot(src + row * TF_QPROJ_WIDTH, col, 0);
        }
    }
    for (size_t k = 0; k < sizeof(shape->kernels) / sizeof(shape->kernels[0]); ++k) {
        for (int i = 0; i < count + 2; ++i) guarded[i] = guard;
        shape->kernels[k](guarded + 1, src, weight, rows);
        if (!matches(count)) {
            fprintf(stderr, "projection kernel %zu mismatch or overwrite for %d rows, %d columns\n", k, rows, columns);
            return 1;
        }
    }
    return 0;
}

static uint32_t next(uint32_t *state) {
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return *state;
}

static int check_dense(const struct projection_shape *shape) {
    uint32_t state = UINT32_C(0xb4adf110);
    for (int i = 0; i < 2 * TF_QPROJ_WIDTH; ++i) {
        src[i] = (float)((int)(next(&state) >> 16) - 32768) * 0x1.001p-13f;
    }
    for (int offset = 0; offset < shape->weight_bytes; offset += TF_QPROJ_BLOCK_BYTES) {
        unsigned char *block = weight + offset;
        uint32_t half = next(&state) >> 16;
        if ((half & 0x7c00u) == 0x7c00u) half ^= 0x0400u;
        set_scale(block, half);
        for (int i = 2; i < TF_QPROJ_BLOCK_BYTES; ++i) block[i] = (unsigned char)(next(&state) >> 24);
    }
    if (!tf_qproj_weights_finite(weight, shape->weight_bytes)) {
        fputs("scale validation rejected finite weights\n", stderr);
        return 1;
    }
    return check_case(shape, 1) || check_case(shape, 2);
}

static void init_block(int col, int index, uint32_t half) {
    unsigned char *block = block_at(col, index);
    set_scale(block, half);
    memset(block + 2, 0x88, TF_QPROJ_BLOCK_BYTES - 2);
}

static int check_layout_and_scales(const struct projection_shape *shape) {
    int last = shape->columns - 1;
    memset(src, 0, sizeof(src));
    memset(weight, 0, sizeof(weight));
    src[0] = 1.0f;
    src[15] = 2.0f;
    src[16] = 4.0f;
    src[31] = 8.0f;
    src[32] = 16.0f;
    src[TF_QPROJ_WIDTH - 1] = 32.0f;

    init_block(0, 0, 0x3c00);
    block_at(0, 0)[2] = 0xf9;
    block_at(0, 0)[17] = 0x70;
    init_block(0, 1, 0x3c00);
    block_at(0, 1)[2] = 0x8a;
    init_block(0, BLOCKS - 1, 0x3c00);
    block_at(0, BLOCKS - 1)[17] = 0x68;

    static const uint32_t finite[] = {0xc000, 0x8000, 0x0001, 0x83ff, 0x7bff, 0xfbff};
    static const float values[] = {-2.0f, 0.0f, 0x1p-24f, -0x1.ff8p-15f, 65504.0f, -65504.0f};
    for (size_t i = 0; i < sizeof(finite) / sizeof(finite[0]); ++i) {
        int col = last - (int)i;
        init_block(col, 0, finite[i]);
        block_at(col, 0)[2] = 0x89;
    }
    if (!tf_qproj_weights_finite(weight, shape->weight_bytes) || check_case(shape, 1)) return 1;
    if (expected[0] != -27.0f) {
        fputs("the layout fixture has an incorrect reference value\n", stderr);
        return 1;
    }
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) {
        if (expected[last - (int)i] != values[i]) {
            fputs("the scale fixture has an incorrect reference value\n", stderr);
            return 1;
        }
    }

    static const uint32_t specials[] = {0x7c00, 0xfc00, 0x7e00, 0xfc01};
    unsigned char *tail = block_at(last, BLOCKS - 1);
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
        set_scale(tail, specials[i]);
        if (tf_qproj_weights_finite(weight, shape->weight_bytes)) {
            fputs("scale validation accepted a nonfinite scale in the last block\n", stderr);
            return 1;
        }
    }
    return 0;
}

static int check_order_and_faults(const struct projection_shape *shape) {
    int columns = shape->columns;
    int outputs = 2 * columns;
    memset(src, 0, sizeof(src));
    memset(weight, 0, sizeof(weight));
    src[0] = 0x1p24f;
    src[1] = 1.0f;
    src[2] = 1.0f;
    src[3] = 1.0f;
    init_block(0, 0, 0x3c00);
    memset(block_at(0, 0) + 2, 0x89, 4);

    src[TF_QPROJ_WIDTH] = -0x1.800004p+0f;
    src[TF_QPROJ_WIDTH + TF_QPROJ_BLOCK] = 0x1.000002p+0f;
    init_block(1, 0, 0x3c00);
    init_block(1, 1, 0x3e00);
    block_at(1, 0)[2] = 0x89;
    block_at(1, 1)[2] = 0x89;
    if (check_case(shape, 2)) return 1;
    if (expected[0] != 0x1p24f || expected[columns + 1] != 0.0f) {
        fputs("the accumulation fixture has an incorrect reference value\n", stderr);
        return 1;
    }

    guarded[1] = reference_dot(src, 0, 1);
    if (matches(outputs)) {
        fputs("the check accepted a reversed reduction\n", stderr);
        return 1;
    }
    guarded[1] = expected[0];
    guarded[columns + 2] = fmaf(0x1.000002p+0f, 1.5f, -0x1.800004p+0f);
    if (matches(outputs)) {
        fputs("the check accepted a fused multiply and add\n", stderr);
        return 1;
    }
    guarded[columns + 2] = expected[columns + 1];
    guarded[outputs] = nextafterf(guarded[outputs], INFINITY);
    if (matches(outputs)) {
        fputs("the check accepted a change in the last output\n", stderr);
        return 1;
    }
    guarded[outputs] = expected[outputs - 1];
    guarded[outputs + 1] = 0.0f;
    if (matches(outputs)) {
        fputs("the check accepted an overwrite past the last output\n", stderr);
        return 1;
    }
    return 0;
}

int main(void) {
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        const struct projection_shape *shape = &shapes[i];
        if (qproj_columns_for_weight(shape->weight_bytes) != shape->columns ||
            qproj_columns_for_weight(shape->weight_bytes - 1) || qproj_columns_for_weight(shape->weight_bytes + 1)) {
            fputs("packed projection size check failed\n", stderr);
            return 1;
        }
        if (check_dense(shape) || check_layout_and_scales(shape) || check_order_and_faults(shape)) return 1;
    }
    puts("Q4_0 projection host fixtures and four planted faults per shape passed");
    return 0;
}
