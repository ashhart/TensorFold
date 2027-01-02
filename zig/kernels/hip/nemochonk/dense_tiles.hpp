#pragma once

#include "mxfp4_tiles.hpp"

namespace tf::nc {

#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
// Each group covers 128 x 128. Eight lanes fetch a 64-element K stripe in eight 128-bit reads.
struct DensePanel {
    using Word = rocm::u32x4;
    Word x0, w0, x1, w1;

    __device__ void fetch(const Bf16* x, const Bf16* w, const Bf16* xnext, const Bf16* wnext) {
        x0 = load<Word>(x);
        w0 = load<Word>(w);
        x1 = load<Word>(xnext);
        w1 = load<Word>(wnext);
    }

    // Skew each row by one word. Eight consecutive rows address all eight 16-byte bank groups.
    struct Shared {
        Word rows[256][8];

        __device__ rocm::bf16x16 fragment(unsigned r, unsigned i) const {
            const unsigned col = (r & 7) ^ i;
            const Word lo = rows[r][col];
            const Word hi = rows[r][col ^ 1];
            return __builtin_bit_cast(rocm::bf16x16, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
        }
    };

    __device__ void publish(Shared& s, unsigned row, unsigned stripe) const {
        stripe ^= row & 7;
        s.rows[row][stripe] = x0;
        s.rows[row + 128][stripe] = w0;
        s.rows[row + 64][stripe] = x1;
        s.rows[row + 192][stripe] = w1;
    }
};

template <class Out>
__device__ __forceinline__ void dense_panel(const Bf16* x, const Bf16* w, Out* y, DenseArgs a) {
    __shared__ DensePanel::Shared s;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 15;
    const unsigned stripe = tid & 7;
    const unsigned row = tid >> 3;
    const unsigned wm = tid & 96;
    const unsigned wn = (tid / 128) * 32;
    const size_t xs = a.x_stride, k = a.K;
    const auto* x_high = x + (row + 64 < a.rows ? row + 64 : 0) * xs + stripe * 8;
    x += (row < a.rows ? row : 0) * xs + stripe * 8;
    w += row * k + stripe * 8;
    DensePanel next;
    next.fetch(x, w, x_high, w + 64 * k);
    rocm::f32x8 acc[2][2]{};
    for (size_t offset = 64;; offset += 64) {
        if (offset > 64) panel_sync();
        next.publish(s, row, stripe);
        panel_sync();
        if (offset < k) next.fetch(x + offset, w + offset, x_high + offset, w + 64 * k + offset);
        // Expose all four K16 steps for BF16 projections. Keep the narrow FP32 router's register footprint.
        constexpr unsigned steps = sizeof(Out) == sizeof(float) ? 1 : 4;
#pragma unroll steps
        for (unsigned i = 0; i < 8; i += 2) {
            const auto x0 = s.fragment(wm + lane, i);
            const auto x1 = s.fragment(wm + lane + 16, i);
            const auto w0 = s.fragment(128 + wn + lane, i);
            const auto w1 = s.fragment(144 + wn + lane, i);
            acc[0][0] = rocm::WmmaBF16::mma(x0, w0, acc[0][0]);
            acc[1][0] = rocm::WmmaBF16::mma(x1, w0, acc[1][0]);
            acc[0][1] = rocm::WmmaBF16::mma(x0, w1, acc[0][1]);
            acc[1][1] = rocm::WmmaBF16::mma(x1, w1, acc[1][1]);
        }
        if (offset >= k) break;
    }
#pragma unroll
    for (unsigned m = 0; m < 2; ++m) {
        if (wm + 16 * m >= a.rows) continue;
#pragma unroll
        for (unsigned n = 0; n < 2; ++n) {
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const size_t r = wm + 16 * m + 2 * j + ((tid >> 4) & 1);
                const size_t col = wn + 16 * n + lane;
                store(y + r * a.y_stride + col, acc[m][n][j], a.clamp_scale);
            }
        }
    }
}
#endif

// Use shorter row bands for deep projections to limit the working set of each weight slab.
template <class Out>
__device__ __forceinline__ void dense_prompt(const Bf16* x, const Bf16* w, Out* y, DenseArgs a) {
    // GDP decay and beta have only 24 and 72 columns. Expose one group per 16 rows for those edges.
    const unsigned height = a.N < 128 ? 16 : 128;
    const unsigned shift = a.K >= 4096 ? 2 : 3;
    const unsigned mask = (1u << shift) - 1;
    const unsigned band = blockIdx.y & ~mask;
    const unsigned local = (blockIdx.y & mask) * gridDim.x + blockIdx.x;
    const bool full = band + mask < gridDim.y;
    const size_t r = size_t(full ? band + (local & mask) : blockIdx.y) * height;
    const size_t n = size_t(full ? local >> shift : blockIdx.x) * 128;
    if (r >= a.rows || n >= a.N) return;
    x += r * a.x_stride;
    y += r * a.y_stride;
#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
    if ((a.rows & 15) == 0 && n + 128 <= a.N && a.K != 0 && (a.K & 63) == 0) {
        a.rows -= unsigned(r);
        dense_panel(x, w + n * a.K, y + n, a);
        return;
    }
#endif
    // Edge tiles keep the original WMMA eligibility and narrow GEMV tree.
    if (threadIdx.x >= 256 && a.N >= 128) return;
    for (size_t i = 0; i < height && r + i < a.rows; i += 16) {
        const size_t rows = a.rows - r - i < 16 ? a.rows - r - i : 16;
        project_tile<true>(x + i * a.x_stride, DenseMatrix{w}, y + i * a.y_stride, rows, a.K, a.N,
                           a.x_stride, a.y_stride, a.clamp_scale, a.K <= 768, n);
    }
}

}  // namespace tf::nc
