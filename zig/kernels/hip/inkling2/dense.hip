// Inkling 2's dense bf16 projections on HIP under HIP-DOT-Q4, the serial dot baseline (docs/kernel-contract.md).
#include "inkling2/q4.hpp"
#include "inkling2/zmath.hpp"

namespace ink2d {

using ink2q::kChains;
using ink2q::kGroupRows;
using ink2z::tobf;

constexpr int kThreads = 256;  // a block: 64 quads, one output column each
constexpr int kColumns = kThreads / kChains;
constexpr int kSegs = 8;       // segments a launch: q, k, v, rel, gate, sink and two taps

// What a control plants in the arithmetic; kServed is HIP-DOT-Q4's, the dot's plants keep q4.hpp's values.
enum Plant {
    kServed = ink2q::kQ4,
    kW32 = ink2q::kW32,
    kSerial = ink2q::kSerial,
    kQuarters = ink2q::kQuarters,
    kSeqJoin = ink2q::kSeqJoin,
    kUnfused = ink2q::kUnfused,
    kRowLate = ink2q::kRowLate,
    kNeighbour,
};

// One segment: x bf16 [rows][k], w bf16 [n][k], out [rows][n] as f32 or bf16 (hip_dense.zig's Segment).
struct Seg {
    const uint16_t* x;
    const uint16_t* w;
    void* out;
    int n;
    int f32;
};
struct Segs {
    Seg s[kSegs];
};

// Segment s of the launch, picked without indexing the argument by a lane's value.
__device__ __forceinline__ Seg pick(const Segs& ss, int s) {
    Seg p = ss.s[0];
#pragma unroll
    for (int i = 1; i < kSegs; ++i)
        if (s == i) p = ss.s[i];
    return p;
}

// One output: rounded once to bf16, or the f32 sum; a column past the segment's (the neighbour control) is dropped.
__device__ __forceinline__ void put(const Seg& d, int col, int row, float v) {
    if (col >= d.n) return;
    const size_t at = static_cast<size_t>(row) * d.n + col;
    if (d.f32)
        static_cast<float*>(d.out)[at] = v;
    else
        static_cast<uint16_t*>(d.out)[at] = tobf(v);
}

// A segment's outputs as HIP-DOT-Q4's rows loop stores them.
struct Store {
    Seg d;
    __device__ __forceinline__ void operator()(int col, int row, float v) const { put(d, col, row, v); }
};

// Block (64 columns of the call's segments laid end to end, 16 rows): quad q takes column 64 x + q of every row.
template <int P>
__device__ void dense(const Segs& ss, int count, int rows, int k) {
    const int lane = threadIdx.x % 32;
    const int quad = blockIdx.x * kColumns + threadIdx.x / kChains;
    int seg = -1, col = 0, start = 0;
#pragma unroll
    for (int s = 0; s < kSegs; ++s) {
        const int n = s < count ? ss.s[s].n : 0;
        if (seg < 0 && quad < start + n) seg = s, col = quad - start;
        start += n;
    }
    if (seg < 0) return;
    const Seg src = pick(ss, seg);
    const Seg dst = pick(ss, P == kNeighbour && count >= 2 && seg < 2 ? seg ^ 1 : seg);
    const int row0 = blockIdx.y * kGroupRows, nr = min(kGroupRows, rows - row0);
    if (P == kSerial || P == kW32) {
        const uint4* w = reinterpret_cast<const uint4*>(src.w + static_cast<size_t>(col) * k);
        for (int r = 0; r < nr; ++r) {
            const uint4* x = ink2q::xRow<kServed>(src.x, row0 + r, k);
            const float v = P == kSerial ? ink2q::serial(w, x, k) : ink2q::w32(w, x, k);
            if ((r & (kChains - 1)) == (lane & (kChains - 1))) put(dst, col, row0 + r, v);
        }
        return;
    }
    if (nr <= 1)
        ink2q::rowsOf<1, P>(src.x, src.w, Store{dst}, col, row0, nr, k, lane);
    else if (nr <= 2)
        ink2q::rowsOf<2, P>(src.x, src.w, Store{dst}, col, row0, nr, k, lane);
    else if (nr <= 4)
        ink2q::rowsOf<4, P>(src.x, src.w, Store{dst}, col, row0, nr, k, lane);
    else if (nr <= 8)
        ink2q::rowsOf<8, P>(src.x, src.w, Store{dst}, col, row0, nr, k, lane);
    else
        ink2q::rowsOf<16, P>(src.x, src.w, Store{dst}, col, row0, nr, k, lane);
}

}  // namespace ink2d

// Grid (columns / 64, rows / 16), blocks of 256: count segments of n columns each over rows rows of depth k.
#define INK2_DENSE(name, plant)                                                                                  \
    extern "C" __global__ void __launch_bounds__(ink2d::kThreads) name(ink2d::Segs ss, int count, int rows, int k) { \
        ink2d::dense<plant>(ss, count, rows, k);                                                                 \
    }

// HIP-DOT-Q4's kernel, then the contract's controls (hip_dense.zig's Plant order).
INK2_DENSE(tf_ink2_dense, ink2d::kServed)
INK2_DENSE(tf_ink2_dense_ctl_w32, ink2d::kW32)
INK2_DENSE(tf_ink2_dense_ctl_serial, ink2d::kSerial)
INK2_DENSE(tf_ink2_dense_ctl_quarters, ink2d::kQuarters)
INK2_DENSE(tf_ink2_dense_ctl_seq_join, ink2d::kSeqJoin)
INK2_DENSE(tf_ink2_dense_ctl_unfused, ink2d::kUnfused)
INK2_DENSE(tf_ink2_dense_ctl_row_late, ink2d::kRowLate)
INK2_DENSE(tf_ink2_dense_ctl_neighbour, ink2d::kNeighbour)
