// Inkling 2's logits on HIP: the unembed under HIP-DOT-Q4 and HIP-SOFTCAP-Z, HIP-TOP1's pick, bf16 rows for the drawer.
#include "inkling2/q4.hpp"
#include "inkling2/zmath.hpp"
#include "ops/common.hpp"

namespace ink2l {

using ink2q::kChains;
using ink2q::kGroupRows;
using ink2z::roundbf;
using ink2z::ztanh;

constexpr int kThreads = 256;  // an unembed block: 64 quads, one logit column each
constexpr int kColumns = kThreads / kChains;
constexpr int kPickThreads = 1024;  // a greedy pick's block, one a row
constexpr int kWaves = kPickThreads / 32;
constexpr int kBatch = 16;  // a pick thread's loads in flight
constexpr int kRowThreads = 256;  // a bf16 rows block, one value a thread
constexpr int kNone = 0x7fffffff;  // a pick's id before it has seen a column

// What a control plants in the unembed; kServed is HIP-DOT-Q4, then HIP-SOFTCAP-Z.
enum Plant { kServed, kTanhf, kCapFirst, kRecip, kW32 };

// HIP-SOFTCAP-Z on a HIP-DOT-Q4 sum: ztanh(bf16(v) / cap) * cap in f32, the division correctly rounded.
template <int P>
__device__ __forceinline__ float softcap(float v, float cap) {
    if (P == kCapFirst) return roundbf(ztanh(v / cap) * cap);
    const float x = roundbf(v);
    if (P == kTanhf) return tanhf(x / cap) * cap;
    if (P == kRecip) return ztanh(x * (1.0f / cap)) * cap;
    return ztanh(x / cap) * cap;
}

// A logit column's rows as HIP-DOT-Q4's rows loop stores them: capped, in f32 [rows][n].
template <int P>
struct Store {
    float* out;
    int n;
    float cap;
    __device__ __forceinline__ void operator()(int col, int row, float v) const {
        out[static_cast<size_t>(row) * n + col] = softcap<P>(v, cap);
    }
};

// Block (64 columns, 16 rows): quad q takes logit column 64 x + q of every row, as inkling2_dense lays its quads.
template <int P>
__device__ __forceinline__ void logits(const uint16_t* x, const uint16_t* w, float* out, int n, int rows, int k,
                                       float cap) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * kColumns + threadIdx.x / kChains;
    if (col >= n) return;
    const int row0 = blockIdx.y * kGroupRows, nr = min(kGroupRows, rows - row0);
    const Store<P> st{out, n, cap};
    if (P == kW32) {
        const uint4* wc = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * k);
        for (int r = 0; r < nr; ++r)
            if ((r & (kChains - 1)) == (lane & (kChains - 1)))
                st(col, row0 + r, ink2q::w32(wc, ink2q::xRow<ink2q::kQ4>(x, row0 + r, k), k));
        return;
    }
    if (nr <= 1)
        ink2q::rowsOf<1, ink2q::kQ4>(x, w, st, col, row0, nr, k, lane);
    else if (nr <= 2)
        ink2q::rowsOf<2, ink2q::kQ4>(x, w, st, col, row0, nr, k, lane);
    else if (nr <= 4)
        ink2q::rowsOf<4, ink2q::kQ4>(x, w, st, col, row0, nr, k, lane);
    else if (nr <= 8)
        ink2q::rowsOf<8, ink2q::kQ4>(x, w, st, col, row0, nr, k, lane);
    else
        ink2q::rowsOf<16, ink2q::kQ4>(x, w, st, col, row0, nr, k, lane);
}

// What a control plants in the pick; kPick is HIP-TOP1's order.
enum PickPlant { kPick, kHighId, kNanLast };

// HIP-TOP1: v at id i beats bv at bi if only v is NaN, if both are and i is lower, if larger, or equal at a lower id.
template <int P>
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
    if constexpr (P == kPick) return argmaxBetter(v, i, bv, bi);
    const bool vn = v != v, bn = bv != bv;
    if (P != kNanLast && vn != bn) return vn;
    if (P != kNanLast && vn) return i < bi;
    return v > bv || (v == bv && (P == kHighId ? i > bi : i < bi));
}

template <int P>
__device__ __forceinline__ void keep(float& bv, int& bi, float v, int i) {
    if (better<P>(v, i, bv, bi)) bv = v, bi = i;
}

// The best of a wave's 32 candidates on every lane; HIP-TOP1 is a total order, so any tree gives its pick.
template <int P>
__device__ __forceinline__ void wavePick(float& bv, int& bi) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) keep<P>(bv, bi, __shfl_xor(bv, o), __shfl_xor(bi, o));
}

// One block a row: its first n columns of x [rows][stride]; id gets base plus the pick, val its logit.
template <int P>
__device__ __forceinline__ void top1(const float* x, int stride, int n, int base, float* val, int* id) {
    __shared__ float sv[kWaves];
    __shared__ int si[kWaves];
    const float* r = x + static_cast<size_t>(blockIdx.x) * stride;
    float bv = -INFINITY;
    int bi = kNone;
    int i = threadIdx.x;
    for (; i + (kBatch - 1) * kPickThreads < n; i += kBatch * kPickThreads) {
        float v[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) v[b] = r[i + b * kPickThreads];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) keep<P>(bv, bi, v[b], i + b * kPickThreads);
    }
    for (; i < n; i += kPickThreads) keep<P>(bv, bi, r[i], i);
    wavePick<P>(bv, bi);
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) sv[wave] = bv, si[wave] = bi;
    __syncthreads();
    if (wave != 0) return;
    bv = sv[lane];
    bi = si[lane];
    wavePick<P>(bv, bi);
    if (lane == 0) {
        val[blockIdx.x] = bv;
        id[blockIdx.x] = (bi == kNone ? 0 : bi) + base;
    }
}

// What a control plants in the bf16 rows; kRne rounds to nearest even as zmath.hpp's tobf.
enum RowsPlant { kRne, kTruncate };

// Grid (width / 256, rows): out[row][col0 + i] is x[row][i] in bf16 for i < n, -inf to the width.
template <int P>
__device__ __forceinline__ void rows16(const float* x, int stride, int n, uint16_t* out, int out_stride, int col0,
                                       int width) {
    const int i = blockIdx.x * kRowThreads + threadIdx.x;
    if (i >= width) return;
    const size_t row = blockIdx.y;
    uint16_t v = 0xff80u;
    if (i < n) {
        const float f = x[row * stride + i];
        v = P == kTruncate ? static_cast<uint16_t>(__float_as_uint(f) >> 16) : ink2z::tobf(f);
    }
    out[row * out_stride + col0 + i] = v;
}

}  // namespace ink2l

// Grid (n / 64, rows / 16), blocks of 256: rows rows of x bf16 [rows][k] against w bf16 [n][k], out f32 [rows][n].
#define INK2_LOGITS(name, plant)                                                                                   \
    extern "C" __global__ void __launch_bounds__(ink2l::kThreads)                                                  \
        name(const uint16_t* x, const uint16_t* w, float* out, int n, int rows, int k, float cap) {                \
        ink2l::logits<plant>(x, w, out, n, rows, k, cap);                                                          \
    }
#define INK2_TOP1(name, plant)                                                                                     \
    extern "C" __global__ void __launch_bounds__(ink2l::kPickThreads)                                              \
        name(const float* x, int stride, int n, int base, float* val, int* id) {                                   \
        ink2l::top1<plant>(x, stride, n, base, val, id);                                                           \
    }
#define INK2_TOBF(name, plant)                                                                                     \
    extern "C" __global__ void __launch_bounds__(ink2l::kRowThreads)                                               \
        name(const float* x, int stride, int n, uint16_t* out, int out_stride, int col0, int width) {              \
        ink2l::rows16<plant>(x, stride, n, out, out_stride, col0, width);                                          \
    }

// Each kernel, then the contract's controls (hip_logits.zig's Plant, PickPlant and RowsPlant order).
INK2_LOGITS(tf_ink2_logits, ink2l::kServed)
INK2_LOGITS(tf_ink2_logits_ctl_tanhf, ink2l::kTanhf)
INK2_LOGITS(tf_ink2_logits_ctl_cap_first, ink2l::kCapFirst)
INK2_LOGITS(tf_ink2_logits_ctl_recip, ink2l::kRecip)
INK2_LOGITS(tf_ink2_logits_ctl_w32, ink2l::kW32)
INK2_TOP1(tf_ink2_top1, ink2l::kPick)
INK2_TOP1(tf_ink2_top1_ctl_high_id, ink2l::kHighId)
INK2_TOP1(tf_ink2_top1_ctl_nan_last, ink2l::kNanLast)
INK2_TOBF(tf_ink2_tobf, ink2l::kRne)
INK2_TOBF(tf_ink2_tobf_ctl_truncate, ink2l::kTruncate)
