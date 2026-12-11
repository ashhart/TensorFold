// Compile the production exceptional-channel implementation without a HIP runtime or device.
#include <cmath>
#include <cstdint>
#include <cstring>
#define __device__
#define __forceinline__ inline
#include "attention/prefill_nonfinite.hpp"

extern "C" float tf_prefill_nonfinite(unsigned which) {
    float q[1] = {1.0f}, k[3] = {0.0f, -120.0f, -120.0f}, v[3] = {2.0f, INFINITY, -INFINITY};
    int keys = 2;
    if (which == 1) v[1] = -INFINITY;
    if (which == 2) k[1] = -800.0f;
    if (which == 3) v[1] = NAN;
    if (which == 4) keys = 3;
    if (which == 5) q[0] = NAN;
    if (which == 6) keys = 1;
    float original = 0.0f, weight = 0.0f;
    for (int j = 0; j < keys; ++j) {
        const float p = expf(q[0] * k[j]);
        original = fmaf(p, v[j], original);
        weight += p;
    }
    original /= weight;
#ifdef TF_PREFILL_OLD
    return original;
#else
    return fa_nonfinite_output(q, keys, 1, 0, 1.0f, original,
        [&](int j, int) { return k[j]; }, [&](int j, int) { return v[j]; });
#endif
}

extern "C" bool tf_prefill_finite_words() {
    float q[1] = {1.0f};
    for (unsigned i = 0; i < 10000; ++i) {
        uint32_t bits = i * 2654435761u;
        if ((bits & 0x7f800000u) == 0x7f800000u) continue;
        float before;
        memcpy(&before, &bits, sizeof(bits));
        const float after = fa_nonfinite_output(q, 1, 1, 0, 1.0f, before,
            [](int, int) { return 0.0f; }, [](int, int) { return INFINITY; });
        uint32_t actual;
        memcpy(&actual, &after, sizeof(actual));
        if (actual != bits) return false;
    }
    return true;
}
