// Rank-16/128 blocked LDLQ error propagation and tiled FP32 GEMM fallback for EXL3 quantization.
#pragma once

#include "common.cuh"

// Tiled 32x32 LDLQ rank-16 update: T[row_start..block_k] += U[:, block_k..block_k+16] @ (W_orig - W_hat).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_ldlq_update(
    float* __restrict__ t_mat,
    const float* __restrict__ u_mat,
    const float* __restrict__ w_orig,
    const float* __restrict__ w_hat,
    TfExl3qLdlqArgs a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sg = threadIdx.x >> 5;
    const uint32_t c_base = blockIdx.x * 32u;
    const uint32_t r_base = a.row_start + blockIdx.y * 32u;
    if (r_base >= a.block_k || c_base >= a.n) return;

    __shared__ float d_tile[16][32];
    __shared__ float u_tile[32][17];

    const uint32_t col = c_base + lane;
    const bool col_ok = col < a.n;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t m = sg + i * 8u;
        const float wv = col_ok ? w_orig[static_cast<uint64_t>(a.block_k + m) * a.n + col] : 0.0f;
        const float hv = col_ok ? w_hat[static_cast<uint64_t>(a.hat_row + m) * a.n + col] : 0.0f;
        d_tile[m][lane] = wv - hv;
    }

    const uint32_t u_m = lane & 15u;
    const uint32_t u_half = lane >> 4;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t r_loc = sg * 4u + i * 2u + u_half;
        const uint32_t r = r_base + r_loc;
        u_tile[r_loc][u_m] = (r < a.block_k) ? u_mat[static_cast<uint64_t>(r) * a.k + (a.block_k + u_m)] : 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint32_t r0 = sg * 4u;
#pragma unroll
    for (uint32_t m = 0u; m < 16u; ++m) {
        const float d = d_tile[m][lane];
        acc0 = fmaf(u_tile[r0 + 0u][m], d, acc0);
        acc1 = fmaf(u_tile[r0 + 1u][m], d, acc1);
        acc2 = fmaf(u_tile[r0 + 2u][m], d, acc2);
        acc3 = fmaf(u_tile[r0 + 3u][m], d, acc3);
    }

    if (col_ok) {
        if (r_base + r0 + 0u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 0u) * a.n + col] += acc0;
        if (r_base + r0 + 1u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 1u) * a.n + col] += acc1;
        if (r_base + r0 + 2u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 2u) * a.n + col] += acc2;
        if (r_base + r0 + 3u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 3u) * a.n + col] += acc3;
    }
}

// Blocked 64x64 rank-128 LDLQ update (256 threads, 4x4 register tile): T[0..block_k] += U @ (W_orig - W_hat).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_ldlq_update_128(
    float* __restrict__ t_mat,
    const float* __restrict__ u_mat,
    const float* __restrict__ w_orig,
    const float* __restrict__ w_hat,
    TfExl3qLdlqArgs a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t c_base = blockIdx.x * 64u;
    const uint32_t r_base = blockIdx.y * 64u;
    if (r_base >= a.block_k || c_base >= a.n) return;

    __shared__ float u_tile[64][17];
    __shared__ float d_tile[16][65];

    const uint32_t ty = tid >> 4;
    const uint32_t tx = tid & 15u;
    const uint32_t r0 = ty * 4u;
    const uint32_t c0 = tx * 4u;

    float acc[4][4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r = r_base + r0 + i;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = c_base + c0 + j;
            acc[i][j] = (r < a.block_k && c < a.n) ? t_mat[static_cast<uint64_t>(r) * a.n + c] : 0.0f;
        }
    }

    const uint32_t u_row0 = tid >> 4;
    const uint32_t u_col = tid & 15u;
    const uint32_t d_row0 = tid >> 6;
    const uint32_t d_col = tid & 63u;

    for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t rl = i * 16u + u_row0;
            const uint32_t r = r_base + rl;
            u_tile[rl][u_col] = (r < a.block_k) ? u_mat[static_cast<uint64_t>(r) * a.k + (a.block_k + kk + u_col)] : 0.0f;
        }
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t ml = i * 4u + d_row0;
            const uint32_t c = c_base + d_col;
            const uint64_t idx = static_cast<uint64_t>(a.block_k + kk + ml) * a.n + c;
            d_tile[ml][d_col] = (c < a.n) ? (w_orig[idx] - w_hat[idx]) : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) {
            float uf[4], df[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) uf[i] = u_tile[r0 + i][m];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) df[j] = d_tile[m][c0 + j];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = fmaf(uf[i], df[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r = r_base + r0 + i;
        if (r < a.block_k) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = c_base + c0 + j;
                if (c < a.n) t_mat[static_cast<uint64_t>(r) * a.n + c] = acc[i][j];
            }
        }
    }
}

// Tiled 64x64 FP32 GEMM fallback: C[K, N] = A[K, K] @ B[K, N] (used if cuBLAS unavailable).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_sgemm_nn(
    const float* __restrict__ a_mat,
    const float* __restrict__ b_mat,
    float* __restrict__ c_mat,
    TfExl3qLdlqArgs a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t c_base = blockIdx.x * 64u;
    const uint32_t r_base = blockIdx.y * 64u;
    if (r_base >= a.k || c_base >= a.n) return;

    __shared__ float a_tile[64][17];
    __shared__ float b_tile[16][65];

    const uint32_t ty = tid >> 4;
    const uint32_t tx = tid & 15u;
    const uint32_t r0 = ty * 4u;
    const uint32_t c0 = tx * 4u;

    float acc[4][4] = {{0.0f}};
    const uint32_t a_row0 = tid >> 4;
    const uint32_t a_col = tid & 15u;
    const uint32_t b_row0 = tid >> 6;
    const uint32_t b_col = tid & 63u;

    for (uint32_t kk = 0u; kk < a.k; kk += 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t rl = i * 16u + a_row0;
            const uint32_t r = r_base + rl;
            a_tile[rl][a_col] = (r < a.k) ? a_mat[static_cast<uint64_t>(r) * a.k + (kk + a_col)] : 0.0f;
        }
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t ml = i * 4u + b_row0;
            const uint32_t c = c_base + b_col;
            b_tile[ml][b_col] = (c < a.n) ? b_mat[static_cast<uint64_t>(kk + ml) * a.n + c] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) {
            float af[4], bf[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) af[i] = a_tile[r0 + i][m];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) bf[j] = b_tile[m][c0 + j];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r = r_base + r0 + i;
        if (r < a.k) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = c_base + c0 + j;
                if (c < a.n) c_mat[static_cast<uint64_t>(r) * a.n + c] = acc[i][j];
            }
        }
    }
}
