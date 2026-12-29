// gfx12 batch-invariant BF16 WMMA GEMM tiles for DFlash2 drafter BF16 projections.

#include "common/arch.hpp"
#include "ops/common.hpp"
#include "tiles/wmma12_gemm.hpp"
#include "draft/bf16_direct.hpp"

namespace {

template <int BM_, int BN_, int BK_, int WM_, int WN_>
struct DraftW12GeoSwiz {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_;
    static constexpr bool Padded = false;
    static constexpr int Ld = BK;
    static constexpr int Threads = 32 * WM * WN;
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0 && BK % 64 == 0);
    static_assert(2 * (BM + BN) * Ld * 2 <= 64 * 1024);
};

}  // namespace

extern "C" {

struct DraftBf16Args {
    const uint16_t* x;
    const uint32_t* words;
    uint16_t* out16;
    int m, n, k;
};
static_assert(sizeof(DraftBf16Args) == 40, "launches/draft.zig mirrors DraftBf16Args");

struct DraftBf16Act {
    static __device__ __forceinline__ const uint16_t* row(const DraftBf16Args& a, int r) {
        return a.x + static_cast<long long>(r) * a.k;
    }
};

struct DraftBf16Epi {
    static __device__ __forceinline__ void store(const DraftBf16Args& a, int r, int c, float v) {
        a.out16[static_cast<long long>(r) * a.n + c] = float_to_bf16(v);
    }
};

// Batch-invariant gfx12 BF16 WMMA GEMM tiles for DFlash2 BF16 projections (exact K-order across all shapes).
__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_16x64(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<16, 64, 64, 1, 4>, DraftBf16Act, DraftBf16Epi>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_32x32_k128(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<32, 32, 128, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_32x32_k256(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<32, 32, 256, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_64x64(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<64, 64, 64, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_64x64_k128(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<64, 64, 128, 2, 4>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // extern "C"

namespace {

// Decoupled W-in-LDS + direct-X BF16 WMMA tile: issues L1/L2 X loads before next-step W prefetch.
template <int BN_TILES, int BK, int WM, int WN, int TM>
__device__ __forceinline__ void draft_bf16_wlds_dec(const DraftBf16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BN = BN_TILES * 16;
    constexpr int BM = WM * TM * 16;
    constexpr int TN = BN_TILES / WN;
    constexpr int THR = WM * WN * 32;
    constexpr int PR = BK / 8;
    constexpr int WP = BN * PR;
    constexpr int WPT = (WP + THR - 1) / THR;
    constexpr int NK = BK / 16;
    static_assert(BN_TILES % WN == 0 && BK % 64 == 0);
    __shared__ alignas(16) uint16_t ws[2][BN * BK];

    int bx, by;
    tf::rocm::w12_band(bx, by);
    const int m0 = by * BM;
    const int n0 = bx * BN;
    if (m0 >= a.m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int K = a.k;

    const uint16_t* wbase = reinterpret_cast<const uint16_t*>(a.words);
    const tf::rocm::u32x4* wsrc[WPT];
#pragma unroll
    for (int q = 0; q < WPT; ++q) {
        const int p = min(tid + q * THR, WP - 1);
        const int c = n0 + p / PR;
        wsrc[q] = reinterpret_cast<const tf::rocm::u32x4*>(
                      wbase + static_cast<long long>(c < a.n ? c : a.n - 1) * K) +
                  (p % PR);
    }

    tf::rocm::u32x4 rw[WPT];
    auto fetch_w = [&](int s) {
#pragma unroll
        for (int q = 0; q < WPT; ++q) rw[q] = wsrc[q][s * PR];
    };
    auto stash_w = [&](int buf) {
#pragma unroll
        for (int q = 0; q < WPT; ++q) {
            const int p = tid + q * THR;
            if (WP % THR == 0 || p < WP) {
                const int r = p / PR;
                const int c = p % PR;
                *reinterpret_cast<tf::rocm::u32x4*>(&ws[buf][r * BK + 8 * (c ^ (r & 7))]) = rw[q];
            }
        }
    };

    const int wr = wave / WN;
    const int wc = wave % WN;
    const int wrow0 = m0 + wr * TM * 16;
    const bool live_row = (wrow0 < a.m);
    const uint16_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = wrow0 + i * 16 + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    }
    const int bcol0 = wc * TN * 16 + (lane & 15);
    const int k_half = lane >> 4;

    tf::rocm::f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = tf::rocm::f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / BK;
    if (steps > 0) {
        fetch_w(0);
        stash_w(0);
        tf::rocm::w12_sync<tf::rocm::W12Exact>();
        if (1 < steps) fetch_w(1);

        if (live_row) {
            for (int s = 0; s < steps; ++s) {
                const int buf = s & 1;
                tf::rocm::bf16x8 av[TM][NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        av[i][kk] = *reinterpret_cast<const tf::rocm::bf16x8*>(xrow[i] + s * BK + kk * 16);
                    }
                }
                if (s + 1 < steps) stash_w(buf ^ 1);
                if (s + 2 < steps) fetch_w(s + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int chunk_c = kk * 2 + k_half;
                    tf::rocm::bf16x8 bv[TN];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int bc = bcol0 + j * 16;
                        bv[j] = *reinterpret_cast<const tf::rocm::bf16x8*>(
                            &ws[buf][bc * BK + 8 * (chunk_c ^ (bc & 7))]);
                    }
#pragma unroll
                    for (int i = 0; i < TM; ++i)
#pragma unroll
                        for (int j = 0; j < TN; ++j)
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i][kk], bv[j], acc[i][j]);
                }
                if (s + 1 < steps) tf::rocm::w12_sync<tf::rocm::W12Exact>();
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                const int buf = s & 1;
                if (s + 1 < steps) stash_w(buf ^ 1);
                if (s + 2 < steps) fetch_w(s + 2);
                if (s + 1 < steps) tf::rocm::w12_sync<tf::rocm::W12Exact>();
            }
        }
    }

    if (live_row) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rbase = wrow0 + i * 16 + 8 * (lane >> 4);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wc * TN * 16 + j * 16 + (lane & 15);
                if (col >= a.n) continue;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + e;
                    if (row < a.m) DraftBf16Epi::store(a, row, col, acc[i][j][e]);
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_128x64(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<128, 64, 64, 4, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_128x64_k128(DraftBf16Args a) {
    draft_bf16_wlds_dec<4, 128, 4, 2, 2>(a);
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_128x128(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<128, 128, 64, 2, 4>, DraftBf16Act, DraftBf16Epi>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_16x16_wk8(DraftBf16Args a) {
    draft_bf16_direct_ksplit<1, 1, 8, DraftBf16Args, DraftBf16Epi>(a);
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_32x16_wk8(DraftBf16Args a) {
    draft_bf16_direct_ksplit<2, 1, 8, DraftBf16Args, DraftBf16Epi>(a);
}

}  // extern "C"
