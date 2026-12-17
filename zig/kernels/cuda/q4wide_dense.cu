// Qwen4 prompt projection. Each thread evaluates the lane-zero dependency tree for independent outputs.
#ifndef TF_Q4WIDE_HOST_TEST
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#define TF_INLINE __device__ __forceinline__
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#endif
#define TF_DATA
#define TF_INDEX unsigned long long
#include "../metal/core/weight_only.h"

namespace q4wide {
struct DensePanel {
    unsigned x[128][32];
    float w[32][2][32];
};
static_assert(sizeof(DensePanel) == 24576);

struct Tile {
    const unsigned short* x;
    const unsigned char *w, *s, *b;
    TfWeightOnly p;
    int row, col;

    // Pair lane j with j+32. XOR swizzling keeps cooperative stores and later row/column broadcasts bank-friendly.
    TF_INLINE void stage(DensePanel& dst, int tid, int first, int count) const {
        const int lane = tid & 31;
        const int k = first + lane;
        const int warp = tid >> 5;
#pragma unroll 1
        for (int i = warp; i < 128; i += 8) {
            if (row + i >= p.rows) {
                dst.x[i][lane ^ (i & 31)] = 0;
                continue;
            }
            const auto* src = x + static_cast<TF_INDEX>(row + i) * p.k;
            const unsigned lo = lane < count ? src[k] : 0;
            const unsigned hi = lane + 32 < count ? src[k + 32] : 0;
            dst.x[i][lane ^ (i & 31)] = lo | (hi << 16);
        }
#pragma unroll 1
        for (int i = warp; i < 32; i += 8) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
                dst.w[i][h][lane ^ i] = col+i < p.n && lane + 32*h < count ?
                    tf_wo_weight(w, s, b, p, col+i, k+32*h) : 0.0f;
        }
    }
};

template<int R, int C>
struct Sums {
    float v[R][C];

    TF_INLINE void add(const Sums& rhs) {
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int j = 0; j < C; ++j)
                v[i][j] = __fadd_rn(v[i][j], rhs.v[i][j]);
    }

    TF_INLINE void pair(const DensePanel& panel, int lane, int row, int col, int count) {
        float a[R], d[R], b[C], e[C];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const unsigned bits = panel.x[row + i*32][lane ^ row];
            a[i] = tf_wo_bf_lo(bits);
            d[i] = tf_wo_bf_hi(bits);
        }
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const int c = col + j*8;
            b[j] = panel.w[c][0][lane ^ c];
            e[j] = panel.w[c][1][lane ^ c];
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int j = 0; j < C; ++j) {
                float t = TF_FMA(a[i], b[j], v[i][j]);
                if (lane + 32 < count) t = TF_FMA(d[i], e[j], t);
                v[i][j] = t;
            }
        }
    }

    // Visit leaves in bit-reversed order. At unwind the siblings differ by XOR 16, 8, 4, 2, then 1.
    template<int Bit>
    TF_INLINE void reduce(const DensePanel& panel, const DensePanel* second, int lane, int row, int col, int count) {
        if constexpr (Bit == 32) {
            pair(panel, lane, row, col, count);
            if (second) pair(*second, lane, row, col, 64);
        } else {
            reduce<Bit*2>(panel, second, lane, row, col, count);
            Sums other{};
            other.template reduce<Bit*2>(panel, second, lane+Bit, row, col, count);
            add(other);
        }
    }
};

template<int R, int C>
TF_INLINE void compute(const Tile& t, DensePanel* panels, unsigned short* out, int stride, int tid) {
    const int row = tid >> 3, col = tid & 7;
    const int rows = t.p.rows - t.row, cols = t.p.n - t.col;
    Sums<R,C> total{};
    const int group = t.p.group;
    // A 128-element MLX group occupies both panels until all four FMAs finish. Shorter groups ping-pong.
    const bool four = group == 128;
    int count = t.p.k < group ? t.p.k : group;
    t.stage(panels[0], tid, 0, count);
    int current = 0;
    for (int first = 0;;) {
        const int remaining = t.p.k - first - count;
        const int next = remaining < group ? remaining : group;
        if (four) t.stage(panels[1], tid, first + 64, 64);
        __syncthreads();
        if (!four && next) t.stage(panels[current ^ 1], tid, first + count, next);
        if (row < rows && col < cols) {
            Sums<R,C> partial{};
            if (count == 64)
                partial.template reduce<1>(panels[current], nullptr, 0, row, col, 64);
            else
                partial.template reduce<1>(panels[current], four ? panels+1 : nullptr, 0, row, col, count);
            total.add(partial);
        }
        if (!next) break;
        first += count;
        count = next;
        if (four) {
            __syncthreads();
            t.stage(panels[0], tid, first, 64);
        } else current ^= 1;
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const int r = row + i*32, c = col + j*8;
            if (r < rows && c < cols)
                out[static_cast<TF_INDEX>(t.row+r) * stride + t.col+c] = tf_wo_round(total.v[i][j]);
        }
    }
}

TF_INLINE void run(const Tile& tile, DensePanel* panels, unsigned short* out, int stride, int tid) {
    if (tile.p.rows - tile.row <= 32)
        compute<1,4>(tile, panels, out, stride, tid);
    else if (tile.p.n - tile.col <= 8)
        compute<4,1>(tile, panels, out, stride, tid);
    else
        compute<4,4>(tile, panels, out, stride, tid);
}
} // namespace q4wide

#ifndef TF_Q4WIDE_HOST_TEST
extern "C" __global__ void __launch_bounds__(256) tf_q4wide_dense(
    const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b,
    unsigned short* out, TfWeightOnly p, int out_stride) {
    __shared__ q4wide::DensePanel panels[2];
    const q4wide::Tile tile{x, w, s, b, p, int(blockIdx.y)*128, int(blockIdx.x)*32};
    q4wide::run(tile, panels, out, out_stride, threadIdx.x);
}
#endif
