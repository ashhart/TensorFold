// Row-dot weight streaming for decode: data movement and tiling only; the family's policy keeps all the arithmetic.
#pragma once

#include <stdint.h>
#include "common/cp_async.cuh"

namespace tf_common {

// A warp copies its kOuts weight rows 512 contiguous bytes at a time (cp.async, 16 a lane) into its own ring slots.
template <int kWarps, int kOuts, int kRows, int kStages>
struct RowStream {
    static_assert(kStages >= 2, "one chunk in use while the next one lands");
    static constexpr int kChunk = 512;
    static constexpr int kWords = kChunk / 16;
    // The block shares its kRows activation rows' slots. Bytes past a row, past J or past the live rows read as zeros.
    struct Smem {
        uint4 w[kStages][kWarps][kOuts][kWords];
        uint4 x[kStages][kRows][kWords];
    };

    // Rows blockIdx.x * kRows.., weight rows (blockIdx.y * kWarps + warp) * kOuts..; p.chunk(w, x, t, nr) per chunk t.
    template <class P>
    __device__ __forceinline__ static void run(Smem& sm, const uint8_t* __restrict__ W, const uint8_t* __restrict__ x,
                                               int row_bytes, int rows, int J, P& p) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int j0 = (blockIdx.y * kWarps + warp) * kOuts, r0 = blockIdx.x * kRows;
        const int nr = rows - r0 < kRows ? rows - r0 : kRows, chunks = (row_bytes + kChunk - 1) / kChunk;
        auto issue = [&](int t) {
            if (t < chunks) {
                const int off = t * kChunk + lane * 16, st = t % kStages;
                const bool in = off < row_bytes;
#pragma unroll
                for (int o = 0; o < kOuts; ++o) {
                    const bool ok = in && j0 + o < J;
                    cp16z(&sm.w[st][warp][o][lane], ok ? W + static_cast<size_t>(j0 + o) * row_bytes + off : W, ok);
                }
                for (int i = threadIdx.x; i < kRows * kWords; i += kWarps * 32) {
                    const int r = i / kWords, b = t * kChunk + (i % kWords) * 16;
                    const bool ok = r < nr && b < row_bytes;
                    cp16z(&sm.x[st][r][i % kWords], ok ? x + static_cast<size_t>(r0 + r) * row_bytes + b : x, ok);
                }
            }
            cp_commit();  // empty groups too, so the wait count below holds at the tail
        };
#pragma unroll
        for (int t = 0; t < kStages - 1; ++t) issue(t);
        for (int t = 0; t < chunks; ++t) {
            cp_wait<kStages - 2>();
            __syncthreads();  // chunk t landed for every thread; chunk t - 1's slot is free
            issue(t + kStages - 1);
            const int st = t % kStages;
            p.chunk(sm.w[st][warp], sm.x[st], t, nr);
        }
    }
};

}  // namespace tf_common
