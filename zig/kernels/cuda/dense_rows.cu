// bf16 rows times bf16 weight rows into fp32 for every CUDA family: routers and output heads (core/dense_ref.zig).

// A warp an output column, RT rows a launch tile; each row's sum runs in one order whatever RT and the row count.

#include <cuda_bf16.h>
#include <stdint.h>

namespace tf_dense {

constexpr int WARPS = 8;
constexpr int VEC = 8; // bf16 a 16-byte load

__device__ __forceinline__ void unpack(const uint4& u, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __bfloat1622float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// out[r, n] = x[r] . w[n] for a tile's rows: lane l sums k = 8 l + 256 j in order, then the fixed shuffle tree.
template <int RT, bool SCALED = false> // SCALED: out = float(bf16(x[r] . w[n])) * scale[n] (Dory's logits)
__device__ __forceinline__ void tile(const __nv_bfloat16* x, int64_t x_stride, const __nv_bfloat16* w, float* out,
                                     int64_t out_stride, int rows, int n, int k, const float* scale = nullptr) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * RT;
    if (col >= n) return;
    float acc[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = 0.f;
    const __nv_bfloat16* wr = w + static_cast<int64_t>(col) * k;
#pragma unroll 4 // several 16-byte weight loads in flight a lane (memory-level parallelism)
    for (int k0 = lane * VEC; k0 < k; k0 += 32 * VEC) {
        float wf[VEC];
        unpack(*reinterpret_cast<const uint4*>(wr + k0), wf);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (r0 + r >= rows) break;
            float xf[VEC];
            unpack(*reinterpret_cast<const uint4*>(x + (r0 + r) * x_stride + k0), xf);
#pragma unroll
            for (int i = 0; i < VEC; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        float v = acc[r];
        for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
        if constexpr (SCALED) v = __fmul_rn(__bfloat162float(__float2bfloat16_rn(v)), scale[col]);
        if (lane == 0 && r0 + r < rows) out[(r0 + r) * out_stride + col] = v;
    }
}

// tile's sums, RR rows x CC columns a warp: each sum's k order and shuffle tree, so tile<RT>'s bits
template <int RR, int CC>
__device__ __forceinline__ void block_tile(const __nv_bfloat16* x, int64_t x_stride, const __nv_bfloat16* w, float* out,
                                           int64_t out_stride, int rows, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int c0 = blockIdx.x * CC;
    const int r0 = (blockIdx.y * WARPS + (threadIdx.x >> 5)) * RR;
    if (r0 >= rows) return;
    float acc[RR][CC];
#pragma unroll
    for (int r = 0; r < RR; ++r)
#pragma unroll
        for (int c = 0; c < CC; ++c) acc[r][c] = 0.f;
    for (int k0 = lane * VEC; k0 < k; k0 += 32 * VEC) {
        float wf[CC][VEC];
#pragma unroll
        for (int c = 0; c < CC; ++c) {
            const int col = c0 + c < n ? c0 + c : n - 1; // a column past n: computed, never stored
            unpack(*reinterpret_cast<const uint4*>(w + static_cast<int64_t>(col) * k + k0), wf[c]);
        }
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (r0 + r >= rows) break;
            float xf[VEC];
            unpack(*reinterpret_cast<const uint4*>(x + (r0 + r) * x_stride + k0), xf);
#pragma unroll
            for (int c = 0; c < CC; ++c)
#pragma unroll
                for (int i = 0; i < VEC; ++i) acc[r][c] = __fmaf_rn(xf[i], wf[c][i], acc[r][c]);
        }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r)
#pragma unroll
        for (int c = 0; c < CC; ++c) {
            float v = acc[r][c];
            for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
            if (lane == 0 && r0 + r < rows && c0 + c < n) out[(r0 + r) * out_stride + c0 + c] = v;
        }
}

}  // namespace tf_dense

using namespace tf_dense;

// A prompt's rows: tf_dense_rows' sums, 8 rows x 8 columns a warp (grid: n / 8 column groups, rows / 64).
extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_dense_rows_tiled(const __nv_bfloat16* x, long long x_stride,
                                                                            const __nv_bfloat16* w, float* out,
                                                                            long long out_stride, int rows, int n, int k) {
    block_tile<8, 8>(x, x_stride, w, out, out_stride, rows, n, k);
}

#define TF_DENSE_ROWS(RT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_dense_rows_##RT(                                     \
        const __nv_bfloat16* x, long long x_stride, const __nv_bfloat16* w, float* out, long long out_stride,          \
        int rows, int n, int k) {                                                                                      \
        tile<RT>(x, x_stride, w, out, out_stride, rows, n, k);                                                         \
    }

TF_DENSE_ROWS(1)
TF_DENSE_ROWS(4)
TF_DENSE_ROWS(16)
TF_DENSE_ROWS(32)

// tf_dense_rows with the scaled epilogue: out = float(bf16(x[r] . w[n])) * scale[n], the same sums.
#define TF_DENSE_ROWS_SCALED(RT)                                                                                       \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_dense_rows_scaled_##RT(                              \
        const __nv_bfloat16* x, long long x_stride, const __nv_bfloat16* w, const float* scale, float* out,           \
        long long out_stride, int rows, int n, int k) {                                                                \
        tile<RT, true>(x, x_stride, w, out, out_stride, rows, n, k, scale);                                            \
    }

TF_DENSE_ROWS_SCALED(1)
TF_DENSE_ROWS_SCALED(4)
TF_DENSE_ROWS_SCALED(16)
TF_DENSE_ROWS_SCALED(32)
namespace tf_dense {
// column-batched tiles: a warp works COLS output columns a pass, so each x chunk is
// fetched once per COLS columns instead of once per column. The FMA order per
// (row, column) is unchanged, so outputs are bit-identical to tile<RT>.
template <int RT, int COLS, bool SCALED = false>
__device__ __forceinline__ void tile_c(const __nv_bfloat16* x, int64_t x_stride, const __nv_bfloat16* w, float* out,
                                       int64_t out_stride, int rows, int n, int k, const float* scale = nullptr) {
    const int lane = threadIdx.x & 31;
    const int col0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * COLS;
    const int r0 = blockIdx.y * RT;
    if (col0 >= n) return;
    const int ncol = min(COLS, n - col0);
    float acc[RT][COLS];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[r][c] = 0.f;
#pragma unroll 4
    for (int k0 = lane * VEC; k0 < k; k0 += 32 * VEC) {
        float wf[COLS][VEC];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            if (c >= ncol) break;
            unpack(*reinterpret_cast<const uint4*>(w + static_cast<int64_t>(col0 + c) * k + k0), wf[c]);
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (r0 + r >= rows) break;
            float xf[VEC];
            unpack(*reinterpret_cast<const uint4*>(x + (r0 + r) * x_stride + k0), xf);
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                if (c >= ncol) break;
#pragma unroll
                for (int i = 0; i < VEC; ++i) acc[r][c] = __fmaf_rn(xf[i], wf[c][i], acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            float v = acc[r][c];
            for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
            if constexpr (SCALED) v = __fmul_rn(__bfloat162float(__float2bfloat16_rn(v)), scale[col0 + c]);
            if (lane == 0 && r0 + r < rows && col0 + c < n) out[(r0 + r) * out_stride + col0 + c] = v;
        }
    }
}

}  // namespace tf_dense

using namespace tf_dense;

#define TF_DENSE_ROWS_C(RT, COLS)                                                                                      \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_dense_rows_c##COLS##_##RT(                            \
        const __nv_bfloat16* x, long long x_stride, const __nv_bfloat16* w, float* out, long long out_stride,          \
        int rows, int n, int k) {                                                                                      \
        tile_c<RT, COLS>(x, x_stride, w, out, out_stride, rows, n, k);                                                   \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_dense_rows_scaled_c##COLS##_##RT(                     \
        const __nv_bfloat16* x, long long x_stride, const __nv_bfloat16* w, const float* scale, float* out,           \
        long long out_stride, int rows, int n, int k) {                                                                  \
        tile_c<RT, COLS, true>(x, x_stride, w, out, out_stride, rows, n, k, scale);                                      \
    }

// acc registers stay <= 32 and the weight window stays <= 32: the launch
// tile names embed the column count so the host keeps the same m->tile table.
TF_DENSE_ROWS_C(1, 4)
TF_DENSE_ROWS_C(4, 4)
TF_DENSE_ROWS_C(16, 4)
TF_DENSE_ROWS_C(32, 2)
