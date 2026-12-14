#pragma once

#include "common/arch.hpp"
// HIP-SIGMOID-Z and HIP-ROUTE-ID (docs/kernel-contract.md): the router's scores, picks in ascending id and weights.

#include <hip/hip_runtime.h>
#include <cstdint>

#include "inkling2/zmath.hpp"
#include "ops/common.hpp"

namespace ink2r {

constexpr int kWave = 32;
constexpr int kThreads = 256;            // a route block: eight waves, a row each
constexpr int kRows = kThreads / kWave;
constexpr int kPer = 16;                 // experts a lane holds, expert lane + 32 j in register j: 512 a wave
constexpr int kTopk = 16;                // most picks a row
constexpr int kNone = 0x7fffffff;        // no pick yet
constexpr float kEps = 1e-20f;           // binary32(1e-20), the denominator's epsilon

// What a control plants in the router; kServed is HIP-SIGMOID-Z and HIP-ROUTE-ID (hip_conv.zig's RoutePlant order).
enum Plant { kServed, kHighId, kNanLast, kSelDen, kEpsFirst, kSelOrder, kExpf };

// HIP-SIGMOID-Z: 1 / (1 + zexp(-d)), the division correctly rounded; the expf control takes the device's expf.
template <int P>
__device__ __forceinline__ float sigmoid(float d) {
    return 1.0f / (1.0f + (P == kExpf ? expf(-d) : ink2z::zexp(-d)));
}

// HIP-ROUTE-ID: same total order as HIP-TOP1 (argmaxBetter in ops/common.hpp); controls flip ties or NaNs.
template <int P>
__device__ __forceinline__ bool before(float v, int i, float bv, int bi) {
    if constexpr (P != kNanLast && P != kHighId) return argmaxBetter(v, i, bv, bi);
    if (P != kNanLast) {
        const bool vn = v != v, bn = bv != bv;
        if (vn != bn) return vn;
        if (vn) return i < bi;
    }
    return v > bv || (v == bv && (P == kHighId ? i > bi : i < bi));
}

// Candidate (v, i) replaces the best so far (bv, bi); kNone on either side means no candidate.
template <int P>
__device__ __forceinline__ void keep(float& bv, int& bi, float v, int i) {
    if (i != kNone && (bi == kNone || before<P>(v, i, bv, bi))) bv = v, bi = i;
}

// Entry j of a register array, picked without indexing it by a runtime value.
template <class T>
__device__ __forceinline__ T pick(const T (&a)[kPer], int j) {
    T v = a[0];
#pragma unroll
    for (int q = 1; q < kPer; ++q)
        if (j == q) v = a[q];
    return v;
}

// One full wave (32 lanes, kThreads = 256, kRows = 8) per row; hip_conv.zig enforces topk <= experts at launch.
template <int P>
__device__ __forceinline__ void route(const float* dots, const float* bias, int* ids, float* weights, int rows, int experts,
                                      int topk, float scale) {
    const int lane = threadIdx.x % kWave, row = blockIdx.x * kRows + threadIdx.x / kWave;
    if (row >= rows) return;  // waves past the call's rows leave whole
    const float* d = dots + static_cast<size_t>(row) * experts;
    float score[kPer], key[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int e = lane + kWave * j;
        score[j] = 0.0f;
        key[j] = 0.0f;
        if (e < experts) {
            score[j] = sigmoid<P>(d[e]);
            key[j] = score[j] + bias[e];
        }
    }
    // k rounds, each the wave's best untaken key; under a total order every lane ends a round on the same pick
    unsigned taken = 0;
    int id = kNone;      // lane r: round r's pick (the sel_order control stores it there)
    float sc = 0.0f;
    float den_sel = 0.0f;  // the sel_den control's denominator, in selection order
    for (int r = 0; r < topk; ++r) {
        float bv = 0.0f;
        int bi = kNone;
#pragma unroll
        for (int j = 0; j < kPer; ++j)
            if (!((taken >> j) & 1u)) keep<P>(bv, bi, key[j], lane + kWave * j < experts ? lane + kWave * j : kNone);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) keep<P>(bv, bi, __shfl_xor(bv, o), __shfl_xor(bi, o));
        // hip_conv.zig enforces topk <= experts at launch, so every round picks an untaken expert (bi != kNone)
        const int owner = bi % kWave, slot = bi / kWave;
        if (owner == lane) taken |= 1u << slot;
        const float s = __shfl(pick(score, slot), owner, 32);
        den_sel = den_sel + s;
        if (lane == r) id = bi, sc = s;
    }
    // lane p takes the pick with p picks of a lower id: expert lane + 32 j, so slot by slot and lane by lane
    if (P != kSelOrder) {
        id = kNone;
        sc = 0.0f;
        int below = 0;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const unsigned long long m = tf::subwave_ballot((taken >> j) & 1u);
            const int n = __popcll(m), q = lane - below;
            int src = 0;  // route blocks run full 32-lane waves (kThreads = 256, kRows = 8); excess waves exit whole
            if (q >= 0 && q < n) {
                unsigned long long left = m;
                for (int i = 0; i < q; ++i) left &= left - 1;
                src = __ffsll(left) - 1;
            }
            const float v = __shfl(score[j], src, 32);
            if (q >= 0 && q < n) id = src + kWave * j, sc = v;
            below += n;
        }
    }
    // the denominator from +0 over the picks in ascending id, then + 1e-20 (or a control's order)
    float den = P == kEpsFirst ? kEps : 0.0f;
    if (P == kSelDen)
        den = den_sel;
    else
        for (int p = 0; p < topk; ++p) den = den + __shfl(sc, p, 32);
    if (P != kEpsFirst) den = den + kEps;
    if (lane >= topk) return;
    const size_t at = static_cast<size_t>(row) * topk + lane;
    ids[at] = id;
    weights[at] = sc / den * scale;
}

}  // namespace ink2r
