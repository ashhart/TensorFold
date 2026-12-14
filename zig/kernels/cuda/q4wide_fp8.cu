// Qwen4 native block-FP8. The pair plan partitions each expert's original slots into items of at most 64.
#include "experts.cuh"
#include "common/fp_pairs.cuh"
#include "common/tc_gemm.cuh"

namespace q4wide {

template<int P>
struct Panel {
    uint4 x[64][4];
    uint4 w[4 / P][P][64];
};
static_assert(sizeof(Panel<1>) == 8192 && sizeof(Panel<2>) == 8192);

struct Gather {
    const __nv_bfloat16* src[2];
    bool live[2];

    __device__ __forceinline__ Gather(const __nv_bfloat16* x, int stride, int slots, const int* ids, int count) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = threadIdx.x / 4 + i * 32;
            live[i] = row < count;
            const int id = live[i] ? ids[row] : 0;
            src[i] = x + size_t(slots ? id / slots : id) * stride + (threadIdx.x % 4) * 8;
        }
    }

    __device__ __forceinline__ void stage(uint4 (&x)[64][4], int p) const {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            tf_common::cp16z(&x[threadIdx.x / 4 + i * 32][threadIdx.x % 4], src[i] + 32 * p, live[i]);
    }
};

template<int P>
struct Fp8G {
    const uint4* base;
    const float* scale;
    int panels, scale_stride;

    __device__ __forceinline__ void stage(uint4 (&w)[4 / P][P][64], int p) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int index = threadIdx.x + i * 128;
            const int c = index / (P * 64), word = index % (P * 64);
            tf_common::cp16(&w[c][word / 64][word % 64], base + (size_t(c) * panels + p) * P * 64 + word);
        }
    }

    __device__ __forceinline__ static uint32_t decode(uint32_t bits) {
        return tf_common::fp8pair(bits);
    }

    __device__ __forceinline__ float factor(int m, int panel) const {
        return scale[m * scale_stride + panel / 4];
    }
};

template<int P, class Acc, bool Reverse>
struct Block128 {
    static constexpr int R = 4 / P;
    float total[P][R][4][4];
    float partial[P][R][4][4];

    template<class W>
    __device__ __forceinline__ void step(const Panel<P>& stage, int p, const W& weights) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const int row = (warp / R) * R * 16 + lane / 4;
        if (p % 4 == 0) {
#pragma unroll
            for (int m = 0; m < P; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int i = 0; i < 4; ++i) partial[m][r][j][i] = 0.f;
        }
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int h = Reverse ? 1 - step : step;
            const int off = 4 * h + lane % 4;
            uint2 a[R], b[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                a[r] = reinterpret_cast<const uint2*>(stage.x[row + 16 * r])[off];
                b[r] = reinterpret_cast<const uint2*>(stage.x[row + 16 * r + 8])[off];
            }
#pragma unroll
            for (int m = 0; m < P; ++m) {
                const uint4 codes = stage.w[warp % R][m][lane * 2 + h];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t word = comp(codes, j);
                    const uint32_t lo = W::decode(word), hi = W::decode(word >> 16);
#pragma unroll
                    for (int r = 0; r < R; ++r) Acc::apply(partial[m][r][j], a[r], b[r], lo, hi);
                }
            }
        }
        if (p % 4 != 3) return;
#pragma unroll
        for (int m = 0; m < P; ++m) {
            const float s = weights.factor(m, p);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        auto& v = total[m][r][j][i];
                        v = fmaf(partial[m][r][j][i], s, v);
                    }
        }
    }
};

template<int P>
struct Scatter {
    static constexpr int R = 4 / P;
    const int* ids;
    void* out;
    int n, column, count;
    float limit;

    __device__ __forceinline__ int first() const { return (threadIdx.x / 32 / R) * R * 16; }
    __device__ __forceinline__ bool active() const { return first() < count; }

    __device__ __forceinline__ void store(const float (&acc)[P][R][4][4]) const {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = first() + 16 * r + (threadIdx.x % 32) / 4;
            const int a = i < count ? ids[i] : 0;
            const int b = i + 8 < count ? ids[i + 8] : 0;
            epilogue<P == 2 ? 2 : 3, P, R>(acc, r, out, n, column + 2 * (threadIdx.x % 4),
                                           a, b, i < count, i + 8 < count, limit);
        }
    }
};

template<int P, bool Reverse = false>
__device__ __forceinline__ void grouped(const __nv_bfloat16* x, int stride, int slots, const uint4* w,
        const float* scale, int kg, int nb, const int* items, const int* counts, const int* members,
        void* out, int n, float limit, int skip) {
    constexpr int cols = 4 / P;
    __shared__ Panel<P> ring[4];
    const int groups = nb / cols, units = counts[0] * groups, sg = kg / 4;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int* item = items + (u / groups) * 3;
        const int e = item[0], count = item[2];
        if (e == skip || count == 0) continue;
        const int* ids = members + item[1];
        const int base = u % groups * cols, col = base + (threadIdx.x / 32) % cols;
        const Gather input(x, stride, slots, ids, count);
        const Fp8G<P> weights{
            w + (size_t(e) * nb + base) * kg * P * 64,
            scale + (size_t(e) * P * (n / 128) + col / 4) * sg,
            kg, (n / 128) * sg
        };
        Block128<P, tf_common::Bf16Mma, Reverse> reduce{};
        const Scatter<P> output{ids, out, n, 32 * col, count, limit};
        tf_common::tc_gemm(ring, kg, input, weights, reduce, output);
    }
}
} // namespace q4wide

#define Q4WIDE_KERNEL(NAME, P, REVERSE) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, int stride, int slots, const uint4* w, const float* scale, \
        int kg, int nb, const int* items, const int* counts, const int* members, \
        void* out, int n, float limit, int skip) { \
    q4wide::grouped<P, REVERSE>(x, stride, slots, w, scale, kg, nb, items, counts, members, out, n, limit, skip); \
}

Q4WIDE_KERNEL(tf_q4wide_up, 2, false)
Q4WIDE_KERNEL(tf_q4wide_down, 1, false)
#ifdef TF_Q4WIDE_CONTROLS
Q4WIDE_KERNEL(tf_q4wide_wrong_up, 2, true)
Q4WIDE_KERNEL(tf_q4wide_wrong_down, 1, true)
#endif
#undef Q4WIDE_KERNEL
