// Inkling 2's prompt-row kernels: the router's row dots in tiles (tf_ink2_rowdot's bits), the dense GEMM's epilogue.
#include <cuda_bf16.h>

#include <cstdint>

#include "exl3_candidate.cuh"

namespace ink2r {

constexpr int kRows = 32, kOuts = 16, kCols = 128;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

}  // namespace ink2r

// sigmoid?(x[row] . W[j]) in fp32: lane l sums columns l, l + 32, ... then the xor tree, as tf_ink2_rowdot; C % 128 = 0
#define TF_INK2_ROWDOT_TILES(NAME, OUT, STORE)                                                                         \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, \
                                                      OUT* __restrict__ out, int rows, int J, int C, int act) {        \
    using namespace ink2r;                                                                                             \
    __shared__ float xs[kRows][kCols];                                                                                 \
    __shared__ float ws[kOuts][kCols];                                                                                 \
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;                                                        \
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;                                                        \
    float acc[4][kOuts];                                                                                               \
_Pragma("unroll")                                                                                                      \
    for (int i = 0; i < 4; ++i)                                                                                        \
_Pragma("unroll")                                                                                                      \
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;                                                              \
    for (int c0 = 0; c0 < C; c0 += kCols) {                                                                            \
        __syncthreads();                                                                                               \
        for (int e = threadIdx.x; e < (kRows + kOuts) * kCols / 8; e += 256) {                                         \
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;                                                  \
            const bool wrow = r >= kRows;                                                                              \
            const int src = wrow ? j0 + r - kRows : r0 + r;                                                            \
            uint4 v = make_uint4(0, 0, 0, 0);                                                                          \
            if (src < (wrow ? J : rows))                                                                               \
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);           \
            float* d = wrow ? &ws[r - kRows][c] : &xs[r][c];                                                           \
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};                                                                \
            for (int k = 0; k < 4; ++k) {                                                                              \
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));                                           \
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));                                           \
            }                                                                                                          \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        for (int m = 0; m < kCols / 32; ++m) {                                                                         \
            const int c = m * 32 + lane;                                                                               \
            float xv[4], wv[kOuts];                                                                                    \
_Pragma("unroll")                                                                                                      \
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];                                                   \
_Pragma("unroll")                                                                                                      \
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];                                                          \
_Pragma("unroll")                                                                                                      \
            for (int i = 0; i < 4; ++i)                                                                                \
_Pragma("unroll")                                                                                                      \
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];                                            \
        }                                                                                                              \
    }                                                                                                                  \
_Pragma("unroll")                                                                                                      \
    for (int i = 0; i < 4; ++i) {                                                                                      \
        const int row = r0 + warp * 4 + i;                                                                             \
_Pragma("unroll")                                                                                                      \
        for (int j = 0; j < kOuts; ++j) {                                                                              \
            float s = acc[i][j];                                                                                       \
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);                                  \
            if (lane != 0 || row >= rows || j0 + j >= J) continue;                                                     \
            out[static_cast<size_t>(row) * J + j0 + j] = STORE(act == 1 ? 1.0f / (1.0f + expf(-s)) : s);               \
        }                                                                                                              \
    }                                                                                                                  \
}

// fp32 out, or rounded once to bf16 at the store (tf_ink2_rowdot with out_bf16).
TF_INK2_ROWDOT_TILES(tf_ink2_rowdot_tiles, float, )
TF_INK2_ROWDOT_TILES(tf_ink2_rowdot_tiles_bf16, uint16_t, ink2r::tobf)

#include "rowdot_stage.cuh"
#include "common/cp_async.cuh"

// Decode's row dots (rows <= 16, c % 128 = 0): tf_ink2_rowdot's bits at a small row tile.
#define TF_INK2_ROWDOT_ROWS(NAME, KROWS, OUT, STORE)                                                                   \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, \
                                                      OUT* __restrict__ out, int rows, int J, int C, int act) {        \
    using namespace ink2r;                                                                                             \
    constexpr int kRpw = KROWS < 8 ? 1 : KROWS / 8;                                                                    \
    __shared__ float xs[KROWS][kCols];                                                                                 \
    __shared__ float ws[kOuts][kCols];                                                                                 \
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;                                                        \
    const int r0 = blockIdx.x * KROWS, j0 = blockIdx.y * kOuts;                                                        \
    float acc[kRpw][kOuts];                                                                                            \
_Pragma("unroll")                                                                                                      \
    for (int i = 0; i < kRpw; ++i)                                                                                     \
_Pragma("unroll")                                                                                                      \
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;                                                              \
    for (int c0 = 0; c0 < C; c0 += kCols) {                                                                            \
        __syncthreads();                                                                                               \
        for (int e = threadIdx.x; e < (KROWS + kOuts) * kCols / 8; e += 256) {                                         \
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;                                                  \
            const bool wrow = r >= KROWS;                                                                              \
            const int src = wrow ? j0 + r - KROWS : r0 + r;                                                            \
            uint4 v = make_uint4(0, 0, 0, 0);                                                                          \
            if (src < (wrow ? J : rows))                                                                               \
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);           \
            float* d = wrow ? &ws[r - KROWS][c] : &xs[r][c];                                                           \
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};                                                                \
            for (int k = 0; k < 4; ++k) {                                                                              \
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));                                           \
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));                                           \
            }                                                                                                          \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        if (warp * kRpw < KROWS)                                                                                       \
            for (int m = 0; m < kCols / 32; ++m) {                                                                     \
                const int c = m * 32 + lane;                                                                           \
                float xv[kRpw], wv[kOuts];                                                                             \
_Pragma("unroll")                                                                                                      \
                for (int i = 0; i < kRpw; ++i) xv[i] = xs[warp * kRpw + i][c];                                         \
_Pragma("unroll")                                                                                                      \
                for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];                                                      \
_Pragma("unroll")                                                                                                      \
                for (int i = 0; i < kRpw; ++i)                                                                         \
_Pragma("unroll")                                                                                                      \
                    for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];                                        \
            }                                                                                                          \
    }                                                                                                                  \
_Pragma("unroll")                                                                                                      \
    for (int i = 0; i < kRpw; ++i) {                                                                                   \
        const int row = r0 + warp * kRpw + i;                                                                          \
_Pragma("unroll")                                                                                                      \
        for (int j = 0; j < kOuts; ++j) {                                                                              \
            float s = acc[i][j];                                                                                       \
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);                                  \
            if (lane != 0 || row >= rows || row >= r0 + KROWS || j0 + j >= J) continue;                                \
            out[static_cast<size_t>(row) * J + j0 + j] = STORE(act == 1 ? 1.0f / (1.0f + expf(-s)) : s);               \
        }                                                                                                              \
    }                                                                                                                  \
}

// fp32 out or bf16 at the store (tf_ink2_rowdot with out_bf16); only the 16-row tile is dispatched.
TF_INK2_ROWDOT_ROWS(tf_ink2_rowdot_rows16, 16, float, )
TF_INK2_ROWDOT_ROWS(tf_ink2_rowdot_rows16_bf16, 16, uint16_t, ink2r::tobf)


// tf_ink2_rowdot_tiles_bf16's sums, a lane 8 rows x 8 outs; a smem word = bf16 columns c, c + 32: two links of a chain

// Overlap the next tile load; each lane adds rounded products 32 columns apart in native order, never fused.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_bf16_64x16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ weights,
    uint16_t* __restrict__ out, int rows, int outs, int cols, int act) {
    constexpr int R = 64, J = 16, K = 64, A = 8;
    __shared__ __align__(16) uint16_t tiles[2][R + J][K];
    const int rx = blockIdx.x * R, jx = blockIdx.y * J;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float sum[A][J] = {};
    auto stage = [&](int slot, int col) {
        for (int e = threadIdx.x; e < (R + J) * K / 8; e += 256) {
            const int r = e / (K / 8), off = e % (K / 8) * 8;
            const uint16_t* src = r < R ? x + size_t(rx + r) * cols + col + off
                                         : weights + size_t(jx + r - R) * cols + col + off;
#if __CUDA_ARCH__ >= 800
            tf_common::cp16(&tiles[slot][r][off], src);
#else
            *reinterpret_cast<uint4*>(&tiles[slot][r][off]) = *reinterpret_cast<const uint4*>(src);
#endif
        }
#if __CUDA_ARCH__ >= 800
        tf_common::cp_commit();
#endif
    };
    stage(0, 0);
    for (int col = 0; col < cols; col += K) {
        const int slot = (col / K) & 1;
#if __CUDA_ARCH__ >= 800
        tf_common::cp_wait<0>();
#endif
        __syncthreads();
        if (col + K < cols) stage(slot ^ 1, col + K);
#pragma unroll
        for (int off = 0; off < K; off += 32) {
            float av[A], bv[J];
#pragma unroll
            for (int r = 0; r < A; ++r) av[r] = ink2r::bf(tiles[slot][warp * A + r][off + lane]);
#pragma unroll
            for (int j = 0; j < J; ++j) bv[j] = ink2r::bf(tiles[slot][R + j][off + lane]);
#pragma unroll
            for (int r = 0; r < A; ++r)
#pragma unroll
                for (int j = 0; j < J; ++j) sum[r][j] = __fadd_rn(sum[r][j], __fmul_rn(av[r], bv[j]));
        }
    }
#pragma unroll
    for (int r = 0; r < A; ++r)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            float v = sum[r][j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) out[size_t(rx + warp * A + r) * outs + jx + j] = ink2r::tobf(v);
        }
}


// Fetch the next encoded K128 tile before computing the current tile; keep the baseline arithmetic.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles_bf16_staged(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
    uint16_t* __restrict__ out, int rows, int J, int C, int act) {
    using namespace ink2r;
    __shared__ __align__(16) uint32_t xs[kRows][kCols / 2];
    __shared__ __align__(16) uint32_t ws[kOuts][kCols / 2];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wr = warp >> 1, wo = warp & 1;
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    uint4 next[ink2_stage::pieces][2];
#pragma unroll
    for (int slot = 0; slot < ink2_stage::pieces; ++slot)
#pragma unroll
        for (int h = 0; h < 2; ++h)
            next[slot][h] = ink2_stage::load<uint4>(x, W, rows, J, C, r0, j0, 0, threadIdx.x, slot, h);
    for (int c0 = 0; c0 < C; c0 += kCols) {
        __syncthreads();
#pragma unroll
        for (int slot = 0; slot < ink2_stage::pieces; ++slot) {
            const ink2_stage::Piece p = ink2_stage::piece(threadIdx.x, slot);
            if (p.row >= ink2_stage::live / 8) break;
            const int pair = p.column >> 6;
            uint32_t* d = (p.row >= kRows ? ws[p.row - kRows] : xs[p.row]) + 32 * pair + (p.column & 31);
            const uint32_t a[4] = {next[slot][0].x, next[slot][0].y, next[slot][0].z, next[slot][0].w};
            const uint32_t b[4] = {next[slot][1].x, next[slot][1].y, next[slot][1].z, next[slot][1].w};
            uint32_t v[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[2 * k] = __byte_perm(a[k], b[k], 0x5410);
                v[2 * k + 1] = __byte_perm(a[k], b[k], 0x7632);
            }
            const uint4 h0 = make_uint4(v[0], v[1], v[2], v[3]), h1 = make_uint4(v[4], v[5], v[6], v[7]);
            // pair 1 stores its halves in the other order: each 8-lane phase of a 16-byte store hits 32 banks
            *reinterpret_cast<uint4*>(d + 4 * pair) = pair ? h1 : h0;
            *reinterpret_cast<uint4*>(d + 4 - 4 * pair) = pair ? h0 : h1;
        }
        __syncthreads();
#pragma unroll
        for (int slot = 0; slot < ink2_stage::pieces; ++slot)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                next[slot][h] = ink2_stage::load<uint4>(x, W, rows, J, C, r0, j0, c0 + kCols, threadIdx.x, slot, h);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            uint32_t xw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xw[i] = xs[wr * 8 + i][32 * pair + lane];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t ww = ws[wo * 8 + j][32 * pair + lane];
#pragma unroll
                for (int h = 0; h < 2; ++h) {  // column 64 * pair + lane, then the same + 32
                    const float wv = __uint_as_float(h ? ww & 0xffff0000u : ww << 16);
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[i][j] += __uint_as_float(h ? xw[i] & 0xffff0000u : xw[i] << 16) * wv;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + wr * 8 + i;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s = acc[i][j];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const int col = j0 + wo * 8 + j;
            if (lane != 0 || row >= rows || col >= J) continue;
            out[static_cast<size_t>(row) * J + col] = ink2r::tobf(act == 1 ? 1.0f / (1.0f + expf(-s)) : s);
        }
    }
}

// A warp a (row, 128-column block) of a prompt GEMM's fp32 sums: transform, svh, 2^-3 (tf_exl3_prompt_job's tail).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prompt_tail(const float* __restrict__ z, const __half* svh,
                                                                     unsigned n, uint8_t* y, unsigned y_f32) {
    const unsigned lane = threadIdx.x, row = blockIdx.y, ob = blockIdx.x;
    float v[4];
    for (int q = 0; q < 4; ++q) v[q] = z[static_cast<uint64_t>(row) * n + ob * 128 + lane + 32 * q];
    tf_exl3_fwht(v, lane);
    for (int q = 0; q < 4; ++q) {
        const unsigned c = ob * 128 + lane + 32 * q;
        tf_exl3_store(y, static_cast<uint64_t>(row) * n + c, __fmul_rn(v[q], __fmul_rn(__half2float(svh[c]), 0.125f)), y_f32);
    }
}
