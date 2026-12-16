#pragma once

#include "cp_async.cuh"
#include "qmm_frag.cuh"

namespace tf_common {

// Prologue and weights stage one K panel each. Reduce owns the arithmetic, including every rounding point.
template <int Depth, class Storage, class Prologue, class Weight, class Reduce, class Epi>
__device__ __forceinline__ void tc_gemm(Storage (&ring)[Depth], int panels, const Prologue& input,
                                        const Weight& weights, Reduce& reduce, const Epi& output) {
    static_assert(Depth >= 2 && Depth <= 8);
    auto enqueue = [&](int p) {
        if (p < panels) {
            Storage& stage = ring[p % Depth];
            input.stage(stage.x, p);
            weights.stage(stage.w, p);
        }
        cp_commit();
    };
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Depth - 1; ++p) enqueue(p);
    for (int p = 0; p < panels; ++p) {
        cp_wait<Depth - 2>();
        // Also retires readers of the next slot before any warp overwrites it.
        __syncthreads();
        enqueue(p + Depth - 1);
        if (output.active()) reduce.step(ring[p % Depth], p, weights);
    }
    cp_wait<0>();
    if (output.active()) output.store(reduce.total);
}

struct Bf16Mma {
    __device__ __forceinline__ static void apply(float (&sum)[4], uint2 x, uint2 y, uint32_t lo, uint32_t hi) {
        qmm_frag::mma(sum, x.x, y.x, x.y, y.y, lo, hi);
    }
};

} // namespace tf_common
