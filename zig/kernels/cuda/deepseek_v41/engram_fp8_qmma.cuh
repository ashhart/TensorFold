// Native sm_89+ / sm_121 FP8 Tensor Core (QMMA.16832) prefill GEMM (R > 16) for Engram wkv.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
#include "common/tfq5_mma.cuh"

namespace dsv41_engram_fp8 {

struct QmmaArgs {
    const uint8_t* __restrict__ x_fp8;
    const float* __restrict__ x_scale;
    const uint8_t* __restrict__ w_fp8;
    const float* __restrict__ w_scale;
    __nv_bfloat16* __restrict__ y;
    int M;
    int N;
    int K;
    long long y_rs;
};

template <int KB>
__device__ __forceinline__ uint32_t swz_chunk(int r, int c) {
    static_assert(KB == 64 || KB == 128, "stage rows of 64 or 128 bytes");
    const int x = (KB == 128) ? (r & 7) : ((r >> 1) & 3);
    return static_cast<uint32_t>(r * KB + ((c ^ x) << 4));
}

template <int KB, int ROWS, int NT>
__device__ __forceinline__ void stage_fp8_rows(uint8_t* dst_smem, const uint8_t* src, long long ld, int valid,
                                               int bytes, int tid) {
    constexpr int CH = KB / 16;
    const int chunks = bytes >> 4;
#pragma unroll
    for (int i = tid; i < ROWS * CH; i += NT) {
        const int r = i / CH;
        const int c = i % CH;
        const bool ok = (r < valid) && (c < chunks);
        tf_common::cp16z(dst_smem + swz_chunk<KB>(r, c), ok ? (src + static_cast<size_t>(r) * ld + c * 16) : src, ok);
    }
}

template <int KB>
__device__ __forceinline__ void ld_frag_a(const uint8_t* base_smem, int row0, int st, int lane, uint32_t (&a)[4]) {
    const int m = lane >> 3;
    const int r = row0 + (lane & 7) + ((m & 1) << 3);
    qmm_frag::ldmatrix4(a, base_smem + swz_chunk<KB>(r, 2 * st + (m >> 1)));
}

template <int KB>
__device__ __forceinline__ void ld_frag_b_pair(const uint8_t* base_smem, int col0, int st, int lane, uint32_t (&b0)[2],
                                               uint32_t (&b1)[2]) {
    const int m = lane >> 3;
    const int r = col0 + (lane & 7) + ((m >> 1) << 3);
    uint32_t f[4];
    qmm_frag::ldmatrix4(f, base_smem + swz_chunk<KB>(r, 2 * st + (m & 1)));
    b0[0] = f[0];
    b0[1] = f[1];
    b1[0] = f[2];
    b1[1] = f[3];
}

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
    tf_tfq5_mma::mma_e4m3_v(d, a, b);
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

template <int BM_, int BN_, int WM_, int WN_, int ST_, int KB_>
struct QmmaCfg {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, ST = ST_, KB = KB_;
    static constexpr int NT = 32 * WM * WN;
    static constexpr int RM = BM / WM / 16;
    static constexpr int NW = BN / WN / 8;
    static constexpr int SPS = KB / 32;
    static constexpr int STAGE = (BM + BN) * KB;
    static constexpr int SMEM = ST * STAGE;
};

using QmmaMid = QmmaCfg<64, 128, 2, 4, 3, 64>;   // 36 KiB SMEM, 256 threads (M = 17..128)
using QmmaBig = QmmaCfg<128, 128, 4, 2, 3, 64>;  // 48 KiB SMEM, 256 threads (M > 128)

template <class C>
__device__ __forceinline__ void qmma_body(const QmmaArgs p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int2 tile = qmm_frag::tile_of(static_cast<int>(blockIdx.x), p.M, p.N, C::BM, C::BN, 8);
    const int row0 = tile.x;
    const int col0 = tile.y;
    if (row0 >= p.M || col0 >= p.N) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wrow = (warp / C::WN) * C::RM * 16;
    const int wcol = (warp % C::WN) * C::NW * 8;

    const int valid = min(C::BM, p.M - row0);
    const int cvalid = min(C::BN, p.N - col0);
    const int stages = (p.K + C::KB - 1) / C::KB;
    const uint8_t* A = p.x_fp8 + static_cast<size_t>(row0) * static_cast<size_t>(p.K);
    const uint8_t* W = p.w_fp8 + static_cast<size_t>(col0) * static_cast<size_t>(p.K);

    float acc[C::RM][C::NW][4];
#pragma unroll
    for (int i = 0; i < C::RM; ++i)
#pragma unroll
        for (int j = 0; j < C::NW; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    auto load_stage = [&](int st) {
        uint8_t* sA = smem + static_cast<size_t>((st % C::ST) * C::STAGE);
        uint8_t* sW = sA + static_cast<size_t>(C::BM * C::KB);
        const int bytes = min(C::KB, p.K - st * C::KB);
        stage_fp8_rows<C::KB, C::BM, C::NT>(sA, A + st * C::KB, p.K, valid, bytes, tid);
        stage_fp8_rows<C::KB, C::BN, C::NT>(sW, W + st * C::KB, p.K, cvalid, bytes, tid);
    };

#pragma unroll
    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) load_stage(st);
        tf_common::cp_commit();
    }

    for (int st = 0; st < stages; ++st) {
        tf_common::cp_wait<C::ST - 2>();
        __syncthreads();
        const int nxt = st + C::ST - 1;
        if (nxt < stages) load_stage(nxt);
        tf_common::cp_commit();

        const uint8_t* sA = smem + static_cast<size_t>((st % C::ST) * C::STAGE);
        const uint8_t* sW = sA + static_cast<size_t>(C::BM * C::KB);
        const int steps = min(C::SPS, (p.K - st * C::KB) >> 5);
#pragma unroll
        for (int k = 0; k < C::SPS; ++k) {
            if (k >= steps) break;
            uint32_t af[C::RM][4];
            uint32_t bf[C::NW][2];
#pragma unroll
            for (int i = 0; i < C::RM; ++i) ld_frag_a<C::KB>(sA, wrow + 16 * i, k, lane, af[i]);
#pragma unroll
            for (int j = 0; j < C::NW / 2; ++j)
                ld_frag_b_pair<C::KB>(sW, wcol + 16 * j, k, lane, bf[2 * j], bf[2 * j + 1]);
#pragma unroll
            for (int i = 0; i < C::RM; ++i)
#pragma unroll
                for (int j = 0; j < C::NW; ++j) mma16832_e4m3(acc[i][j], af[i], bf[j]);
        }
    }
    tf_common::cp_wait<0>();

    float ws_pair[C::NW][2];
#pragma unroll
    for (int j = 0; j < C::NW; ++j) {
        const int col = col0 + wcol + j * 8 + t * 2;
        ws_pair[j][0] = (col < p.N) ? p.w_scale[col] : 0.0f;
        ws_pair[j][1] = (col + 1 < p.N) ? p.w_scale[col + 1] : 0.0f;
    }

#pragma unroll
    for (int i = 0; i < C::RM; ++i) {
#pragma unroll
        for (int c = 0; c < 4; c += 2) {
            const int row = row0 + wrow + i * 16 + g + 8 * (c >> 1);
            if (row >= p.M) continue;
            const float xs = p.x_scale[row];
            __nv_bfloat16* yrow = p.y + static_cast<size_t>(row) * static_cast<size_t>(p.y_rs);
#pragma unroll
            for (int j = 0; j < C::NW; ++j) {
                const int col = col0 + wcol + j * 8 + t * 2;
                if (col >= p.N) continue;
                const float v0 = acc[i][j][c] * (xs * ws_pair[j][0]);
                const float v1 = acc[i][j][c + 1] * (xs * ws_pair[j][1]);
                if (col + 1 < p.N && ((reinterpret_cast<uintptr_t>(yrow + col) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(yrow + col) = __floats2bfloat162_rn(v0, v1);
                } else {
                    yrow[col] = __float2bfloat16_rn(v0);
                    if (col + 1 < p.N) yrow[col + 1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
}

}  // namespace dsv41_engram_fp8

extern "C" __global__ void __launch_bounds__(256, 2)
tf_dsv41_engram_fp8_qmma_mid(const dsv41_engram_fp8::QmmaArgs p) {
    dsv41_engram_fp8::qmma_body<dsv41_engram_fp8::QmmaMid>(p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_dsv41_engram_fp8_qmma_big(const dsv41_engram_fp8::QmmaArgs p) {
    dsv41_engram_fp8::qmma_body<dsv41_engram_fp8::QmmaBig>(p);
}
