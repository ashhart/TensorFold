// Direct-global in-CTA K-split BF16 WMMA GEMM for narrow/small-M DFlash2 BF16 projections (0 LDS in K-loop).
#pragma once

namespace {

// C[M, N] = A[M, K] @ B[N, K]^T; WK waves split K in 64-element slices (deterministic, batch-invariant for any K % 64).
template <int TM, int TN, int WK, class Args, class Epi>
__device__ __forceinline__ void draft_bf16_direct_ksplit(const Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = TM * 16;
    constexpr int BN = TN * 16;
    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    if (m0 >= a.m || n0 >= a.n) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int c16 = lane & 15;
    const int hi = lane >> 4;
    const int K = a.k;

    const uint16_t* arow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = min(m0 + i * 16 + c16, a.m - 1);
        arow[i] = a.x + static_cast<long long>(r) * K + hi * 8;
    }
    const uint16_t* wbase = reinterpret_cast<const uint16_t*>(a.words);
    const uint16_t* brow[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int c = min(n0 + j * 16 + c16, a.n - 1);
        brow[j] = wbase + static_cast<long long>(c) * K + hi * 8;
    }

    tf::rocm::f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = tf::rocm::f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kSlice = 64;
    const int stride = WK * kSlice;
    for (int k0 = wave * kSlice; k0 < K; k0 += stride) {
        tf::rocm::bf16x8 bv[TN][4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j][kk] = *reinterpret_cast<const tf::rocm::bf16x8*>(brow[j] + k0 + kk * 16);
        tf::rocm::bf16x8 av[TM][4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < TM; ++i)
                av[i][kk] = *reinterpret_cast<const tf::rocm::bf16x8*>(arow[i] + k0 + kk * 16);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i][kk], bv[j][kk], acc[i][j]);
    }

    __shared__ float red[WK][TM * TN * 256];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int base = (i * TN + j) * 256 + (hi * 8) * 16 + c16;
#pragma unroll
            for (int e = 0; e < 8; ++e) red[wave][base + e * 16] = acc[i][j][e];
        }
    }
    __syncthreads();
    constexpr int total_out = TM * TN * 256;
    for (int idx = tid; idx < total_out; idx += WK * 32) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum += red[w][idx];
        const int tile = idx >> 8;
        const int rem = idx & 255;
        const int ti = tile / TN;
        const int tj = tile % TN;
        const int row = m0 + ti * 16 + (rem >> 4);
        const int col = n0 + tj * 16 + (rem & 15);
        if (row < a.m && col < a.n) Epi::store(a, row, col, sum);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace
