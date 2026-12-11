// Exceptional P x V channels use the serial FP64 formula; finite channels keep the original dot2 words.
#pragma once
#include <math.h>

template <typename Key, typename Value>
__device__ __forceinline__ float fa_nonfinite_output(const float* q, int keys, int d, int col, float scale,
                                                    float original, Key key, Value value) {
    if (isfinite(original)) return original;
    bool special = false;
    for (int j = 0; j < keys; ++j) special |= !isfinite(static_cast<float>(value(j, col)));
    if (!special) return original;
    const auto score = [&](int j) {
        double sum = 0.0;
        for (int e = 0; e < d; ++e) {
            volatile double product = static_cast<double>(q[e]) * static_cast<double>(key(j, e));
            sum += product;
        }
        return sum * static_cast<double>(scale);
    };
    double maximum = -INFINITY;
    for (int j = 0; j < keys; ++j) {
        const double s = score(j);
        if (isnan(s)) return NAN;
        maximum = fmax(maximum, s);
    }
    double sum = 0.0, weight = 0.0;
    for (int j = 0; j < keys; ++j) {
        const double p = exp(score(j) - maximum);
        sum += p * static_cast<double>(value(j, col));
        weight += p;
    }
    return static_cast<float>(sum / weight);
}
