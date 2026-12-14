// Run the scalar and wide weight-only bodies per lane on the CPU, each with its own shuffle tree and planted faults.
#include <stdint.h>
#include <math.h>
#include <string.h>
static float from_bits(unsigned x) { float out; memcpy(&out, &x, 4); return out; }
static unsigned to_bits(float x) { unsigned out; memcpy(&out, &x, 4); return out; }
static float half_value(unsigned short bits) {
    const unsigned sign = unsigned(bits & 0x8000) << 16, exp = (bits >> 10) & 31, mant = bits & 1023;
    if (exp == 31) return from_bits(sign | 0x7f800000u | (mant ? 0x400000u : 0));
    const float v = exp ? ldexpf(float(1024 + mant), int(exp) - 25) : ldexpf(float(mant), -24);
    return (bits & 0x8000) ? -v : v;
}
#define TF_INLINE inline
#define TF_DATA
#define TF_INDEX uint64_t
#define TF_FROM_BITS from_bits
#define TF_TO_BITS to_bits
#define TF_LDEXP ldexpf
#define TF_FMA fmaf
#define TF_HALF half_value
#define TF_WIDE_WORDS(ptr, out, count) memcpy(out, (const void*)(ptr), 4 * (count))
#include "../../kernels/metal/core/weight_only.h"
#include "../../kernels/metal/core/weight_only_wide.h"
// Planted faults, off at 0: 1 reverses each virtual lane's FMA order, 2 runs the in-register tree steps before the
// shuffles, 3 adds the group partials in reverse order. Each must change some output that the gate compares.
enum { plant_lanes = 1, plant_tree = 2, plant_groups = 3, plant_single = 4 };
static float epilogue(float total, int control, int repetition) {
    if (control == 1 && isnan(total)) total = 0;
    if (control == 2) total += float(repetition);
    return total;
}
static float scalar_column(const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b,
                           TfWeightOnly p, int row, int col, int control) {
    float total = 0;
    for (int first = 0; first < p.k; first += p.group) {
        float partial[32], next[32];
        for (int lane = 0; lane < 32; ++lane) partial[lane] = tf_wo_partial(x, w, s, b, p, row, col, first, lane, control);
        for (int offset = 16; offset; offset >>= 1) {
            for (int lane = 0; lane < 32; ++lane) next[lane] = tf_wo_wide_round(partial[lane] + partial[lane ^ offset], control);
            memcpy(partial, next, sizeof(partial));
        }
        total = tf_wo_wide_round(total + partial[0], control);
    }
    return total;
}
// Planted lane order: each virtual lane takes its k values from last to first.
static void reversed_sums(const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b,
                          TfWeightOnly p, int row, int col, int first, int t, int control, float sums[8]) {
    const int end = first + p.group < p.k ? first + p.group : p.k;
    for (int j = 0; j < 8; ++j) {
        sums[j] = 0;
        int last = first + 8 * t + j;
        if (last >= end) continue;
        while (last + 32 < end) last += 32;
        for (int k = last; k >= first; k -= 32) {
            if (control == 3 && k == p.k - 1) continue;
            sums[j] = tf_wo_wide_round(TF_FMA(tf_wo_bf(x[(uint64_t)row * p.k + k]), tf_wo_weight(w, s, b, p, col, k), sums[j]), control);
        }
    }
}
static void shuffle_xor(float q[4][8], int mask, int control) {
    float next[4][8];
    for (int t = 0; t < 4; ++t) for (int j = 0; j < 8; ++j) next[t][j] = tf_wo_wide_round(q[t][j] + q[t ^ mask][j], control);
    memcpy(q, next, sizeof(next));
}
static float wide_column(const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b,
                         TfWeightOnly p, int row, int col, int control, int plant) {
    const int groups = (p.k + p.group - 1) / p.group;
    float total = 0;
    if (tf_wo_wide_single(p) && (plant == 0 || plant == plant_single || plant == plant_groups)) {
        for (int base = 0; base < groups; base += 32) {
            float partial[32];
            for (int lane = 0; lane < 32; ++lane)
                partial[lane] = tf_wo_wide_group(x, w, s, b, p, col, (base + lane) * 64, control);
            for (int g = 0; g < 32; ++g) {
                if (plant == plant_single && g == 31) continue;
                total = tf_wo_wide_round(total + partial[plant == plant_groups ? 31 - g : g], control);
            }
        }
        return total;
    }
    for (int base = 0; base < groups; base += 8) {
        float partial[8];
        for (int quad = 0; quad < 8; ++quad) {
            float q[4][8];
            for (int t = 0; t < 4; ++t) {
                if (plant == plant_lanes) reversed_sums(x, w, s, b, p, row, col, (base + quad) * p.group, t, control, q[t]);
                else tf_wo_wide_sums(x, w, s, b, p, row, col, (base + quad) * p.group, t, control, q[t]);
            }
            if (plant == plant_tree) {
                float in_registers[8] = {tf_wo_wide_quad(q[0], control), tf_wo_wide_quad(q[1], control), tf_wo_wide_quad(q[2], control), tf_wo_wide_quad(q[3], control)};
                partial[quad] = tf_wo_wide_round(tf_wo_wide_round(in_registers[0] + in_registers[2], control) + tf_wo_wide_round(in_registers[1] + in_registers[3], control), control);
                continue;
            }
            shuffle_xor(q, 2, control);
            shuffle_xor(q, 1, control);
            partial[quad] = tf_wo_wide_quad(q[0], control);
        }
        const int count = groups - base < 8 ? groups - base : 8;
        for (int g = 0; g < count; ++g) total = tf_wo_wide_round(total + partial[plant == plant_groups ? count - 1 - g : g], control);
    }
    return total;
}
// Writes out[row * p.n + col] for the listed columns only; body 0 is today's kernel, 1 the wide kernel.
extern "C" void tf_weight_only_body_cpu(const unsigned short* x, const unsigned char* w, const unsigned char* s,
    const unsigned char* b, unsigned short* out, TfWeightOnly p, const int* cols, int count, int body, int control,
    int repetition, int plant) {
    for (int row = 0; row < p.rows; ++row) for (int i = 0; i < count; ++i) {
        const int col = cols[i];
        const float total = body ? wide_column(x, w, s, b, p, row, col, control, plant) : scalar_column(x, w, s, b, p, row, col, control);
        out[(uint64_t)row * p.n + col] = tf_wo_round(epilogue(total, control, repetition));
    }
}
// The recording Metal device's wide pipeline: every column of every row.
extern "C" void tf_weight_only_wide_cpu(const unsigned short* x, const unsigned char* w, const unsigned char* s,
    const unsigned char* b, unsigned short* out, TfWeightOnly p, int control, int repetition) {
    for (int col = 0; col < p.n; ++col) tf_weight_only_body_cpu(x, w, s, b, out, p, &col, 1, 1, control, repetition, 0);
}
