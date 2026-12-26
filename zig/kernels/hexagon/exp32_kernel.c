#include "exp32_kernel.h"

#include <float.h>
#include <stdint.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "exp32 requires binary32 floats");

// The Hexagon SDK reports -1 even when the generated arithmetic uses scalar binary32 instructions.
#if !defined(__hexagon__) || FLT_EVAL_METHOD != -1
_Static_assert(FLT_EVAL_METHOD == 0, "exp32 requires binary32 operations");
#endif

// The series and scaling run in double-double (about 106 bits); the reduced argument is one binary64 (53 bits).
typedef struct {
    double hi;
    double lo;
} tf_pair;

static inline uint32_t exp_bits(float value) {
    uint32_t word;
    __builtin_memcpy(&word, &value, sizeof(word));
    return word;
}

static inline float exp_float(uint32_t word) {
    float value;
    __builtin_memcpy(&value, &word, sizeof(value));
    return value;
}

// Two-sum: an exact double plus the rounding error of the addition.
static inline tf_pair pair_sum(double a, double b) {
    double sum = a + b;
    double lead = sum - a;
    tf_pair result = {sum, (a - (sum - lead)) + (b - lead)};
    return result;
}

// 2^27 + 1 splits a binary64 into two 26-bit halves whose products are exact.
static inline tf_pair pair_split(double a) {
    double scaled = 134217729.0 * a;
    double high = scaled - (scaled - a);
    tf_pair result = {high, a - high};
    return result;
}

static inline tf_pair pair_add(tf_pair a, tf_pair b) {
    tf_pair sum = pair_sum(a.hi, b.hi);
    tf_pair tail = pair_sum(a.lo, b.lo);
    sum.lo += tail.hi;
    sum = pair_sum(sum.hi, sum.lo);
    sum.lo += tail.lo;
    return pair_sum(sum.hi, sum.lo);
}

static inline tf_pair pair_mul(tf_pair a, tf_pair b) {
    double product = a.hi * b.hi;
    tf_pair x = pair_split(a.hi);
    tf_pair y = pair_split(b.hi);
    double error = ((x.hi * y.hi - product) + x.hi * y.lo + x.lo * y.hi) + x.lo * y.lo;
    error += a.hi * b.lo + a.lo * b.hi;
    tf_pair result = {product, error};
    return pair_sum(result.hi, result.lo);
}

// Divide a pair by a small integer: the quotient is exact to the pair's own precision.
static inline tf_pair pair_div(tf_pair a, double divisor) {
    double quotient = a.hi / divisor;
    double rest = (a.hi - quotient * divisor) + a.lo;
    double refined = quotient + rest / divisor;
    return pair_sum(refined, (quotient - refined) + rest / divisor);
}

static inline tf_pair pair_shift(tf_pair a, int exponent) {
    uint64_t word = (uint64_t)(exponent + 1023) << 52;
    double factor;
    __builtin_memcpy(&factor, &word, sizeof(factor));
    tf_pair result = {a.hi * factor, a.lo * factor};
    return result;
}

// exp(r) for |r| < 0.35: the Taylor series in double-double. Every term is positive, so nothing cancels.
static inline tf_pair exp_series(tf_pair r) {
    enum { terms = 26 };
    tf_pair term = {1.0, 0.0};
    tf_pair sum = {1.0, 0.0};
    for (int n = 1; n <= terms; ++n) {
        term = pair_div(pair_mul(term, r), (double)n);
        sum = pair_add(sum, term);
    }
    return sum;
}

// The binary32 nearest to a double-double value, decided against the exact midpoint of its neighbours.
static inline float pair_round(tf_pair value) {
    float low = (float)value.hi;
    uint32_t word = exp_bits(low);
    if (value.hi < (double)low) {
        low = exp_float(--word);
    }
    uint32_t high_word = word + 1u;
    double high = (double)exp_float(high_word);
    double middle = ((double)low + high) * 0.5;
    double side = (value.hi - middle) + value.lo;
    if (side > 0.0) return exp_float(high_word);
    if (side < 0.0) return low;
    return (word & 1u) ? exp_float(high_word) : low;
}

// ln 2 in three pieces: each product with an integer up to 210 is exact in binary64.
static const double exp_ln2_hi = 0x1.62e4300000000p-1;
static const double exp_ln2_mid = -0x1.05c6108000000p-29;
static const double exp_ln2_lo = -0x1.2a1b0e0000000p-55;
static const double exp_log2e = 0x1.71547652b82fep+0;

float tf_canonical(float value) {
    if (value != value) return exp_float(UINT32_C(0x7fc00000));
    return value;
}

float tf_exp32(float x) {
    uint32_t word = exp_bits(x);
    uint32_t magnitude = word & UINT32_C(0x7fffffff);
    if (magnitude > UINT32_C(0x7f800000)) return exp_float(UINT32_C(0x7fc00000));
    if (magnitude == UINT32_C(0x7f800000)) return word == magnitude ? x : 0.0f;
    if (x > 0x1.62e42ep+6f) return exp_float(UINT32_C(0x7f800000));
    if (x < -0x1.a0p+6f) return 0.0f;

    double value = (double)x;
    double scaled = value * exp_log2e;
    int step = (int)(scaled + (scaled >= 0.0 ? 0.5 : -0.5));
    double whole = (double)step;
    double r = (value - whole * exp_ln2_hi) - whole * exp_ln2_mid - whole * exp_ln2_lo;
    tf_pair head = pair_sum(r, 0.0);
    return pair_round(pair_shift(exp_series(head), step));
}
