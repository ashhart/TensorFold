// Inkling 2's dense bf16 projections on HIP under HIP-DOT-Q4, the serial dot baseline (docs/kernel-contract.md).
#include "inkling2/zmath.hpp"

namespace ink2d {

using ink2z::tobf;

constexpr int kChains = 4;                  // HIP-DOT-Q4's chains an output, one lane of a quad each
constexpr int kChunk = 32;                  // inputs a chain takes a step: 64 contiguous bytes of bf16
constexpr int kVecs = kChunk / 8;           // uint4 a chunk
constexpr int kStep = kChains * kChunk;     // inputs a quad takes a step; every depth is a whole number of steps
constexpr int kThreads = 256;               // a block: 64 quads, one output column each
constexpr int kColumns = kThreads / kChains;
constexpr int kGroupRows = 16;              // rows a weight read serves, one sum a row in each lane
constexpr int kSegs = 8;                    // segments a launch: q, k, v, rel, gate, sink and two taps

// What a control plants in the arithmetic; kServed is HIP-DOT-Q4's.
enum Plant { kServed, kW32, kSerial, kQuarters, kSeqJoin, kUnfused, kRowLate, kNeighbour };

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

// The two bf16 values of a 32-bit word, the lower one first: each widened exactly.
__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// One chain step, fmaf(w, x, acc); the unfused control rounds the product before its add.
template <int P>
__device__ __forceinline__ float mac(float w, float x, float acc) {
    return P == kUnfused ? acc + w * x : fmaf(w, x, acc);
}

// Eight inputs of a chain in ascending order.
template <int P>
__device__ __forceinline__ float step8(float acc, uint4 w, uint4 x) {
    acc = mac<P>(lo(w.x), lo(x.x), acc);
    acc = mac<P>(hi(w.x), hi(x.x), acc);
    acc = mac<P>(lo(w.y), lo(x.y), acc);
    acc = mac<P>(hi(w.y), hi(x.y), acc);
    acc = mac<P>(lo(w.z), lo(x.z), acc);
    acc = mac<P>(hi(w.z), hi(x.z), acc);
    acc = mac<P>(lo(w.w), lo(x.w), acc);
    return mac<P>(hi(w.w), hi(x.w), acc);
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
        const float c0 = __shfl(c, q), c1 = __shfl(c, q + 1), c2 = __shfl(c, q + 2), c3 = __shfl(c, q + 3);
        return ((c0 + c1) + c2) + c3;
    }
    const float pair = c + __shfl_xor(c, 1);
    return pair + __shfl_xor(pair, 2);
}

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

// x's row for output row t: its own, or the row before it (the row-late control).
template <int P>
__device__ __forceinline__ const uint4* xRow(const uint16_t* x, int t, int k) {
    if (P == kRowLate) t = max(t - 1, 0);
    return reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * k);
}

// A quad's R rows of one column: lane j runs chain j of every row, reading each weight chunk once for them all.
template <int R, int P>
__device__ __forceinline__ void rowsOf(const Seg& src, const Seg& dst, int col, int row0, int nr, int k, int lane) {
    const int j = lane & (kChains - 1);
    const uint4* w = reinterpret_cast<const uint4*>(src.w + static_cast<size_t>(col) * k);
    const uint4* x[R];
#pragma unroll
    for (int r = 0; r < R; ++r) x[r] = xRow<P>(src.x, row0 + min(r, nr - 1), k);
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
        if (r < nr && (r & (kChains - 1)) == j) put(dst, col, row0 + r, v);
    }
}

// The serial control's sum: one fmaf chain over every input in ascending order.
__device__ __forceinline__ float serial(const uint4* w, const uint4* x, int k) {
    float acc = 0.0f;
    for (int c = 0; c < k / 8; ++c) acc = step8<kServed>(acc, w[c], x[c]);
    return acc;
}

// The W32 control's sum: input e to lane (e / 8) % 32 of 32 fmaf chains, then the xor butterfly 1, 2, 4, 8, 16.
__device__ __forceinline__ float w32(const uint4* w, const uint4* x, int k) {
    float v[32];
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        float s = 0.0f;
        for (int c = l; c < k / 8; c += 32) s = step8<kServed>(s, w[c], x[c]);
        v[l] = s;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
#pragma unroll
        for (int l = 0; l < 32; ++l)
            if ((l & o) == 0) v[l] = v[l | o] = v[l] + v[l | o];
    return v[0];
}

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
            const uint4* x = xRow<kServed>(src.x, row0 + r, k);
            const float v = P == kSerial ? serial(w, x, k) : w32(w, x, k);
            if ((r & (kChains - 1)) == (lane & (kChains - 1))) put(dst, col, row0 + r, v);
        }
        return;
    }
    if (nr <= 1)
        rowsOf<1, P>(src, dst, col, row0, nr, k, lane);
    else if (nr <= 2)
        rowsOf<2, P>(src, dst, col, row0, nr, k, lane);
    else if (nr <= 4)
        rowsOf<4, P>(src, dst, col, row0, nr, k, lane);
    else if (nr <= 8)
        rowsOf<8, P>(src, dst, col, row0, nr, k, lane);
    else
        rowsOf<16, P>(src, dst, col, row0, nr, k, lane);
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
