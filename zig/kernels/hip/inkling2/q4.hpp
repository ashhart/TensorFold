#pragma once

// HIP-DOT-Q4, the HIP column's serial dot baseline (docs/kernel-contract.md): its chains, its join and its rows loop.

#include "inkling2/zmath.hpp"

namespace ink2q {

using ink2z::hi16;
using ink2z::lo16;
using ink2z::q4Join;

constexpr int kChains = 4;               // HIP-DOT-Q4's chains an output, one lane of a quad each
constexpr int kChunk = 32;               // inputs a chain takes a step: 64 contiguous bytes of bf16
constexpr int kVecs = kChunk / 8;        // uint4 a chunk
constexpr int kStep = kChains * kChunk;  // inputs a quad takes a step; every depth is a whole number of steps
constexpr int kGroupRows = 16;           // rows a weight read serves, one sum a row in each lane

// What a control plants in a dot; kQ4 is HIP-DOT-Q4's, and a kernel's own plants come after kRowLate.
enum Order { kQ4, kW32, kSerial, kQuarters, kSeqJoin, kUnfused, kRowLate };

// One chain step, fmaf(w, x, acc); the unfused control rounds the product before its add.
template <int P>
__device__ __forceinline__ float mac(float w, float x, float acc) {
    return P == kUnfused ? acc + w * x : fmaf(w, x, acc);
}

// Eight inputs of a chain in ascending order.
template <int P>
__device__ __forceinline__ float step8(float acc, uint4 w, uint4 x) {
    acc = mac<P>(lo16(w.x), lo16(x.x), acc);
    acc = mac<P>(hi16(w.x), hi16(x.x), acc);
    acc = mac<P>(lo16(w.y), lo16(x.y), acc);
    acc = mac<P>(hi16(w.y), hi16(x.y), acc);
    acc = mac<P>(lo16(w.z), lo16(x.z), acc);
    acc = mac<P>(hi16(w.z), hi16(x.z), acc);
    acc = mac<P>(lo16(w.w), lo16(x.w), acc);
    return mac<P>(hi16(w.w), hi16(x.w), acc);
}

// HIP-DOT-Q4's chain assignment, as chain j's first uint4 at step i: chunk 4 i + j (the quarters control: quarter j).
template <int P>
__device__ __forceinline__ int chunkAt(int i, int j, int k) {
    return P == kQuarters ? j * (k / kChains / 8) + kVecs * i : (kChains * i + j) * kVecs;
}

// HIP-DOT-Q4's join, lane j of a quad holding c_j: (c0 + c1) + (c2 + c3) on every lane (the control: in sequence).
template <int P>
__device__ __forceinline__ float join(float c, int lane) {
    if (P == kSeqJoin) {
        const int q = lane & ~(kChains - 1);
        const float c0 = __shfl(c, q, 32), c1 = __shfl(c, q + 1, 32), c2 = __shfl(c, q + 2, 32), c3 = __shfl(c, q + 3, 32);
        return ((c0 + c1) + c2) + c3;
    }
    return q4Join(c);
}

// x's row for output row t: its own, or the row before it (the row-late control).
template <int P>
__device__ __forceinline__ const uint4* xRow(const uint16_t* x, int t, int k) {
    if (P == kRowLate) t = max(t - 1, 0);
    return reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * k);
}

// A quad's R rows of one column: lane j runs chain j of every row, reading each weight chunk once; out(col, row, sum) stores.
template <int R, int P, class Out>
__device__ __forceinline__ void rowsOf(const uint16_t* xs, const uint16_t* ws, const Out& out, int col, int row0, int nr, int k, int lane) {
    const int j = lane & (kChains - 1);
    const uint4* w = reinterpret_cast<const uint4*>(ws + static_cast<size_t>(col) * k);
    const uint4* x[R];
#pragma unroll
    for (int r = 0; r < R; ++r) x[r] = xRow<P>(xs, row0 + min(r, nr - 1), k);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const int steps = k / kStep;
    if (R <= 4) {
        // a step's x is loaded before the next step's weights, so waiting on x leaves that weight load in flight
        uint4 next[kVecs];
#pragma unroll
        for (int v = 0; v < kVecs; ++v) next[v] = w[chunkAt<P>(0, j, k) + v];
        for (int i = 0; i < steps; ++i) {
            const int at = chunkAt<P>(i, j, k);
            uint4 xv[R][kVecs];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int v = 0; v < kVecs; ++v) xv[r][v] = x[r][at + v];
            uint4 wv[kVecs];
#pragma unroll
            for (int v = 0; v < kVecs; ++v) wv[v] = next[v];
            const int to = chunkAt<P>(min(i + 1, steps - 1), j, k);  // the last step reloads its own chunk
#pragma unroll
            for (int v = 0; v < kVecs; ++v) next[v] = w[to + v];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int v = 0; v < kVecs; ++v) acc[r] = step8<P>(acc[r], wv[v], xv[r][v]);
        }
    } else {
        for (int i = 0; i < steps; ++i) {
            const int at = chunkAt<P>(i, j, k);
            uint4 wv[kVecs];
#pragma unroll
            for (int v = 0; v < kVecs; ++v) wv[v] = w[at + v];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int v = 0; v < kVecs; ++v) acc[r] = step8<P>(acc[r], wv[v], x[r][at + v]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = join<P>(acc[r], lane);
        if (r < nr && (r & (kChains - 1)) == j) out(col, row0 + r, v);
    }
}

// The serial control's sum: one fmaf chain over every input in ascending order.
__device__ __forceinline__ float serial(const uint4* w, const uint4* x, int k) {
    float acc = 0.0f;
    for (int c = 0; c < k / 8; ++c) acc = step8<kQ4>(acc, w[c], x[c]);
    return acc;
}

// The W32 control's sum: input e to lane (e / 8) % 32 of 32 fmaf chains, then the xor butterfly 1, 2, 4, 8, 16.
__device__ __forceinline__ float w32(const uint4* w, const uint4* x, int k) {
    float v[32];
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        float s = 0.0f;
        for (int c = l; c < k / 8; c += 32) s = step8<kQ4>(s, w[c], x[c]);
        v[l] = s;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
#pragma unroll
        for (int l = 0; l < 32; ++l)
            if ((l & o) == 0) v[l] = v[l | o] = v[l] + v[l | o];
    return v[0];
}

}  // namespace ink2q
