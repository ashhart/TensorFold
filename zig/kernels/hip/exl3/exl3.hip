// EXL3 projections for decode rows (CUDA's exl3_block/linear.cu): the input rotation, then the trellis linear (mul1).

#include "ops/common.hpp"
#include "exl3/exl3_core.hpp"

// xh = fp16((x * suh) H / sqrt(128)) a 128-wide block a wave, four a workgroup, a row a grid row (CUDA's rot_in).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in(const void* x, int x_kind, const __half* suh, __half* xh, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const long long k = blk * 128 + 4 * lane, at = (long long)blockIdx.y * K + k;
    rot_block(x, x_kind, at, suh, k, xh, at, lane);
}

// rot_in for a pair a grid row: input row p / x_div, its expert's suh (row e of [experts, K]); no expert: zeros.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in_routed(const void* x, int x_kind, int x_div, const __half* suh, const int* ids, int experts,
                      __half* xh, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int p = blockIdx.y, e = pair_expert(ids, experts, p);
    const long long k = blk * 128 + 4 * lane, to = (long long)p * K + k;
    if (e < 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) xh[to + j] = __float2half_rn(0.f);
        return;
    }
    rot_block(x, x_kind, (long long)(p / x_div) * K + k, suh + (long long)e * K, k, xh, to, lane);
}

// The linear for a pair a grid row, one row each: expert e's tiles, svh row and the pair's xh row; no expert: zeros.
template <int K2>
__device__ __forceinline__ void linear_routed_body(const __half* xh, const uint32_t* T, long long expert_words,
                                                   long long stride_k, long long stride_nb, const __half* svh,
                                                   const int* ids, int experts, void* y, int y_kind,
                                                   long long y_stride, int K, int N) {
    const int p = blockIdx.y, e = pair_expert(ids, experts, p);
    char* row = static_cast<char*>(y) + p * y_stride * (y_kind == 0 ? 4 : 2);
    if (e < 0) {
        for (int c = threadIdx.x; c < 128; c += blockDim.x) store(row, y_kind, blockIdx.x * 128 + c, 0.f);
        return;
    }
    linear_body<K2, 4>(xh + (long long)p * K, T + e * expert_words, stride_k, stride_nb, svh + (long long)e * N, row,
                       y_kind, 1, K, N);
}

#define TF_EXL3_LINEAR_ROUTED(K2_)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) tf_exl3_linear_routed_k##K2_(                                    \
        const __half* xh, const uint32_t* T, long long expert_words, long long stride_k, long long stride_nb,          \
        const __half* svh, const int* ids, int experts, void* y, int y_kind, long long y_stride, int K, int N) {      \
        linear_routed_body<K2_>(xh, T, expert_words, stride_k, stride_nb, svh, ids, experts, y, y_kind, y_stride, K,   \
                                N);                                                                                    \
    }
TF_EXL3_LINEAR_ROUTED(4)
TF_EXL3_LINEAR_ROUTED(6)
TF_EXL3_LINEAR_ROUTED(8)
TF_EXL3_LINEAR_ROUTED(10)
TF_EXL3_LINEAR_ROUTED(12)
TF_EXL3_LINEAR_ROUTED(14)
TF_EXL3_LINEAR_ROUTED(16)
#undef TF_EXL3_LINEAR_ROUTED

// y [rows, n] = x [rows, k] . w [n, k] over a checkpoint's unquantized fp16 linears: a wave a value, fp32 sums.
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, r = blockIdx.y;
    if (col >= n || r >= rows) return;
    const long long xr = (long long)r * k;
    const __half* wr = w + (long long)col * k;
    float acc = 0.f;
    for (int i = lane; i < k; i += 32) acc = fmaf(load(x, x_kind, xr + i), __half2float(wr[i]), acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) store(y, y_kind, (long long)r * n + col, acc);
}

#define TF_EXL3_LINEAR(K2_, WK_)                                                                                       \
    extern "C" __global__ void __launch_bounds__(WK_ * 32)                                                             \
    tf_exl3_linear_k##K2_##_w##WK_(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,       \
                                   const __half* svh, void* y, int y_kind, int M, int K, int N) {                      \
        linear_body<K2_, WK_>(xh, T, stride_k, stride_nb, svh, y, y_kind, M, K, N);                                    \
    }
TF_EXL3_LINEAR(4, 4)
TF_EXL3_LINEAR(4, 8)
TF_EXL3_LINEAR(6, 4)
TF_EXL3_LINEAR(6, 8)
TF_EXL3_LINEAR(8, 4)
TF_EXL3_LINEAR(8, 8)
TF_EXL3_LINEAR(10, 4)
TF_EXL3_LINEAR(10, 8)
TF_EXL3_LINEAR(12, 4)
TF_EXL3_LINEAR(12, 8)
TF_EXL3_LINEAR(14, 4)
TF_EXL3_LINEAR(14, 8)
TF_EXL3_LINEAR(16, 4)
TF_EXL3_LINEAR(16, 8)
#undef TF_EXL3_LINEAR
