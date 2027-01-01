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

// BF16-only prompt tiles: each thread owns 8 or 4 rows by 4 columns; the reduction is the lane-zero tree.
namespace q4wide {
struct alignas(16) Quad {
    float e[4];
};
struct alignas(16) Eight {
    // Keep pairs packed across the reduction to avoid spilling the next panel.
    unsigned e[4];

    TF_INLINE void load(const void* ptr) {
#ifdef TF_Q4WIDE_HOST_TEST
        __builtin_memcpy(this, ptr, sizeof(Eight));
#else
        *this = *reinterpret_cast<const Eight*>(ptr);
#endif
    }
};

// A warp stores 4 rows by 8 K chunks; the chunk permutes the 8 quad banks, so readers broadcast aligned quads.
template<int Rows>
struct Operand {
    Quad data[64][Rows/4];

    TF_INLINE void put(int row, int chunk, const Eight& v) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            data[chunk*8+j][(row >> 2) ^ chunk].e[row & 3] = (j & 1) ? tf_wo_bf_hi(v.e[j >> 1]) : tf_wo_bf_lo(v.e[j >> 1]);
    }

    TF_INLINE Quad get(int lane, int quad) const {
        return data[lane][quad ^ (lane >> 3)];
    }
};

template<int N>
struct BfPanel {
    Operand<2*N> x;
    Operand<N> w;
};

template<int N>
struct Fetch {
    // N=64 has 256 threads, N=32 has 128. Each reads two weight vectors.
    Eight a[4], b[2];

    TF_INLINE void load(const Tile& t, int tid, int first) {
        const int col = first + (tid & 7)*8;
        const int r = tid >> 3;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a[i].load(t.x + static_cast<TF_INDEX>(t.row+r+i*(N/2))*t.p.k + col);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            b[i].load(t.w + 2*(static_cast<TF_INDEX>(t.col+r+i*(N/2))*t.p.k + col));
    }

    TF_INLINE void publish(BfPanel<N>& dst, int tid) const {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst.x.put((tid >> 3)+i*(N/2), tid & 7, a[i]);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            dst.w.put((tid >> 3)+i*(N/2), tid & 7, b[i]);
    }
};

template<int Bit, int N>
TF_INLINE void tree(Sums<N/8,4>& sum, const BfPanel<N>& panel, int lane, int row, int col) {
    if constexpr (Bit == 32) {
        const Quad w = panel.w.get(lane, col);
        const Quad v = panel.w.get(lane+32, col);
#pragma unroll
        for (int i = 0; i < N/8; ++i) {
            const Quad x = panel.x.get(lane, (N/32)*row+i/4);
            const Quad y = panel.x.get(lane+32, (N/32)*row+i/4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float lo = TF_FMA(x.e[i%4], w.e[j], 0.0f);
                sum.v[i][j] = TF_FMA(y.e[i%4], v.e[j], lo);
            }
        }
    } else {
        tree<Bit*2>(sum, panel, lane, row, col);
        Sums<N/8,4> rhs;
        tree<Bit*2>(rhs, panel, lane+Bit, row, col);
        sum.add(rhs);
    }
}

template<int N>
TF_INLINE void project_bf16(Tile t, BfPanel<N>& panel, unsigned short* out, int stride, int tid) {
    // Each CTA covers 2N rows by N columns; W is reused across a 512-row stripe, bounding X even at K=8192.
    constexpr int height = 2*N, stripe = 512/height;
    if (t.p.rows % 512 == 0) {
        const int local = (t.row / height % stripe) * (t.p.n/N) + t.col/N;
        t.row = (t.row & ~511) + (local % stripe)*height;
        t.col = (local / stripe)*N;
    }
    const int row = tid / (N/4), col = tid % (N/4);
    Fetch<N> next;
    next.load(t, tid, 0);
    Sums<N/8,4> total{};
    for (int first = 0;;) {
        if (first) __syncthreads(); // Retire readers before reusing this slot.
        next.publish(panel, tid);
        __syncthreads();
        first += 64;
        if (first < t.p.k) next.load(t, tid, first);
        Sums<N/8,4> partial;
        tree<1>(partial, panel, 0, row, col);
        total.add(partial);
        if (first == t.p.k) break;
    }
#pragma unroll
    for (int i = 0; i < N/8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[static_cast<TF_INDEX>(t.row + row*(N/8)+i)*stride + t.col + col*4+j] = tf_wo_round(total.v[i][j]);
}

// HC injections and scalar gates share one input pair across all columns.
template<int N>
TF_INLINE void tiny_pair(const Tile& t, int first, int lane, float (&v)[N]) {
    const auto* x = t.x + static_cast<TF_INDEX>(t.row)*t.p.k + first + lane;
    const float a = tf_wo_bf(x[0]), b = tf_wo_bf(x[32]);
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const TF_INDEX off = static_cast<TF_INDEX>(c)*t.p.k + first + lane;
        const float lo = TF_FMA(a, tf_wo_bf(tf_wo_u16(t.w, off)), 0.0f);
        v[c] = TF_FMA(b, tf_wo_bf(tf_wo_u16(t.w, off+32)), lo);
    }
}

#ifndef TF_Q4WIDE_HOST_TEST
template<int N>
TF_INLINE void tiny(const Tile& t, unsigned short* out, int stride) {
    const int lane = threadIdx.x & 31;
    float total[N]{};
    for (int first = 0; first < t.p.k; first += 64) {
        float v[N];
        tiny_pair<N>(t, first, lane, v);
#pragma unroll
        for (int bit = 16; bit; bit >>= 1)
#pragma unroll
            for (int c = 0; c < N; ++c)
                v[c] = __fadd_rn(v[c], __shfl_xor_sync(0xffffffffu, v[c], bit));
#pragma unroll
        for (int c = 0; c < N; ++c) total[c] = __fadd_rn(total[c], v[c]);
    }
    if (lane == 0)
#pragma unroll
        for (int c = 0; c < N; ++c)
            out[static_cast<TF_INDEX>(t.row)*stride+c] = tf_wo_round(total[c]);
}
#endif
} // namespace q4wide

#ifndef TF_Q4WIDE_HOST_TEST
#define TF_Q4WIDE_ENTRY(name, threads) \
extern "C" __global__ void __launch_bounds__(threads) name( \
    const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b, \
    unsigned short* out, TfWeightOnly p, int stride)

TF_Q4WIDE_ENTRY(tf_q4wide_bf16_64, 256) {
    __shared__ q4wide::BfPanel<64> panel;
    q4wide::project_bf16<64>({x,w,s,b,p,int(blockIdx.y)*128,int(blockIdx.x)*64}, panel, out, stride, threadIdx.x);
}
TF_Q4WIDE_ENTRY(tf_q4wide_bf16_32, 128) {
    __shared__ q4wide::BfPanel<32> panel;
    q4wide::project_bf16<32>({x,w,s,b,p,int(blockIdx.y)*64,0}, panel, out, stride, threadIdx.x);
}
TF_Q4WIDE_ENTRY(tf_q4wide_bf16_tiny, 128) {
    const int row = int(blockIdx.y)*4 + int(threadIdx.x >> 5);
    if (row >= p.rows) return;
    const q4wide::Tile t{x,w,s,b,p,row,0};
    if (p.n == 1) q4wide::tiny<1>(t, out, stride);
    else q4wide::tiny<4>(t, out, stride);
}
#undef TF_Q4WIDE_ENTRY
#endif

#ifndef TF_Q4WIDE_HOST_TEST
#include "q4wide_hc.cuh"
extern "C" __global__ void __launch_bounds__(256) tf_q4wide_hc_norm(
    unsigned short* h, const unsigned short* branch, const unsigned short* injection,
    const float* scale, unsigned short* norm, float eps, int round_mid) {
    q4wide::hc_norm<false>(h, branch, injection, scale, norm, eps, round_mid);
}
#endif
