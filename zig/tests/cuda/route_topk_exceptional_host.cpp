// The production exceptional selector under a scalar host ABI; the block rule is an independent full padded scan.
#include <math.h>
#include <stdint.h>
#include <string.h>
#define __device__
#define __forceinline__ inline
static unsigned __float_as_uint(float v) { unsigned u; memcpy(&u, &v, 4); return u; }
#include "route_topk_exceptional.cuh"

extern "C" int tf_route_nonfinite_host(float v) { return tf_route::topk_nonfinite(v); }

static void block_rule(const float* row, int ne, int topk, float* values, int* picks) {
    float v[1024];
    for (int i = 0; i < 1024; ++i) v[i] = i < ne ? row[i] : -INFINITY;
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = 0; i < 1024; ++i)
            if (v[i] > bv || (v[i] == bv && i < bi)) { bv = v[i]; bi = i; }
        picks[k] = bi;
        values[k] = bv;
        if (bi < 1024) v[bi] = -INFINITY;
    }
}

// A bounded negative control for the previous integer-key selection and selected-key removal.
static void original_keys(const float* row, int ne, int topk, float* values, int* picks) {
    unsigned keys[512];
    for (int i = 0; i < ne; ++i) {
        const unsigned u = __float_as_uint(row[i] + 0.0f);
        keys[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    for (int k = 0; k < topk; ++k) {
        unsigned most = 0;
        int bi = 0x7fffffff;
        for (int i = 0; i < ne; ++i)
            if (keys[i] > most || (keys[i] == most && keys[i] != 0 && i < bi)) { most = keys[i]; bi = i; }
        const unsigned u = (most & 0x80000000u) ? most & 0x7fffffffu : ~most;
        memcpy(&values[k], &u, 4);
        picks[k] = bi;
        if (bi < ne) keys[bi] = 0;
    }
}

extern "C" void tf_route_topk_exceptional_host(const float* row, int ne, int topk, int mode,
                                               int* picks, float* values, float* weights) {
    float tops[32];
    if (mode == 1) block_rule(row, ne, topk, values, picks);
    else if (mode == 2) original_keys(row, ne, topk, values, picks);
    else {
        for (int lane = 0; lane < topk; ++lane) {
            float top = 0, mv = 0;
            int pick = 0;
            tf_route::topk_exceptional(row, ne, topk, lane, top, mv, pick);
            picks[lane] = pick;
            values[lane] = mv;
            tops[lane] = top;
        }
    }
    if (mode != 0) for (int k = 0; k < topk; ++k) tops[k] = values[0];
    float exs[32], total = 0;
    for (int k = 0; k < topk; ++k) exs[k] = expf(values[k] - tops[k]);
    for (int k = 0; k < topk; ++k) total += exs[k];
    for (int k = 0; k < topk; ++k) {
        unsigned u = __float_as_uint(exs[k] / total);
        u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        memcpy(&weights[k], &u, 4);
    }
}
