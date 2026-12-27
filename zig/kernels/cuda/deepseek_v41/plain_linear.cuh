// Unified 16x64x32 row-count-invariant CUDA linear kernel for TF_DSV41_FLOAT_LINEAR (BF16 WMMA + exact FP16 path).
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

extern "C" __global__ void __launch_bounds__(128)
dsv41_plain_linear_wmma(const uint16_t* __restrict__ X,
                        const uint16_t* __restrict__ W,
                        uint16_t* __restrict__ OUT,
                        int M, int N, int K,
                        long long x_rs, long long out_rs,
                        int w_is_f16) {
    const int tid = threadIdx.x;
    const int m_base = blockIdx.y * 16;
    const int n_base = blockIdx.x * 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (!w_is_f16) {
        using namespace nvcuda;
        const int wid = tid >> 5;

        __shared__ __align__(32) union {
            struct {
                __nv_bfloat16 A[16][40];
                __nv_bfloat16 B[64][40];
            } ab;
            float C[16][64];
        } smem;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int k0 = 0; k0 < K; k0 += 32) {
            #pragma unroll
            for (int idx = tid; idx < 16 * 32; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const int gm = m_base + r;
                const int gk = k0 + c;
                const uint16_t raw = (gm < M && gk < K) ? X[(long long)gm * x_rs + gk] : (uint16_t)0;
                smem.ab.A[r][c] = __ushort_as_bfloat16(raw);
            }
            #pragma unroll
            for (int idx = tid; idx < 64 * 32; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const int gn = n_base + r;
                const int gk = k0 + c;
                const uint16_t raw = (gn < N && gk < K) ? W[(long long)gn * K + gk] : (uint16_t)0;
                smem.ab.B[r][c] = __ushort_as_bfloat16(raw);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &smem.ab.A[0][kk], 40);
                wmma::load_matrix_sync(b_frag, &smem.ab.B[wid * 16][kk], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(&smem.C[0][wid * 16], c_frag, 64, wmma::mem_row_major);
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 16 * 64; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            const int gm = m_base + r;
            const int gn = n_base + c;
            if (gm < M && gn < N) {
                OUT[(long long)gm * out_rs + gn] = __bfloat16_as_ushort(__float2bfloat16(smem.C[r][c]));
            }
        }
        return;
    }
#endif

    // Exact FP16-weight path (and < sm_80 fallback): fixed ascending k order, row-count invariant.
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < M && gn < N) {
            float s = 0.0f;
            const uint16_t* __restrict__ xrow = X + (long long)gm * x_rs;
            const uint16_t* __restrict__ wrow = W + (long long)gn * K;
            for (int k = 0; k < K; ++k) {
                const float xv = __uint_as_float(static_cast<uint32_t>(xrow[k]) << 16);
                const float wv = w_is_f16
                    ? __half2float(__ushort_as_half(wrow[k]))
                    : __uint_as_float(static_cast<uint32_t>(wrow[k]) << 16);
                s = fmaf(xv, wv, s);
            }
            OUT[(long long)gm * out_rs + gn] = __bfloat16_as_ushort(__float2bfloat16(s));
        }
    }
}
