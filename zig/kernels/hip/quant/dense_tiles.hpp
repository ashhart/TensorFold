#pragma once

// BF16 dense kernels: the shared prefill GEMM tile over the BF16 decoder, named as the launchers look up.

#include "quant/act.hpp"
#include "quant/bf16_decoder.hpp"
#include "tiles/epilogue.hpp"
#include "tiles/gemm.hpp"
#include "tiles/wmma12_gemm.hpp"

namespace tf {
namespace rocm {

// y = x . W^T for BF16 x and BF16 W at any row count; a target without a BF16 pair implementation keeps the symbol and traps.
template <typename T, int RT>
__global__ void __launch_bounds__(256) dense_gemm_block(Affine a) {
#if TF_DEVICE_BF16_DOT2 || defined(__gfx942__)
    gemm_tile<Bf16Decoder, IdentityAct<T>, T, GemmOut<T>, RT>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

// Global-space cast so weight/input loads emit global_load (vmcnt only, never coupled to lgkmcnt).
template <typename U>
__device__ __forceinline__ const __attribute__((address_space(1))) U* dense_gl(const U* p) {
    return (const __attribute__((address_space(1))) U*)p;
}

// Single-wave LDS fence: waits for prior ds_store ops without stalling in-flight global prefetches.
__device__ __forceinline__ void dense_lds_fence() {
    __builtin_amdgcn_wave_barrier();
#if TF_DEVICE_WMMA_GFX12
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

// Wave32 BF16 decode body for 1..R rows: bit-identical to dense_gemm_block<DotBF16, 8> when Fold64 is false.
// One 32-lane wave owns 1 output column, streaming K in tiles of 8 groups (1024 BF16s = 2048 B) via contiguous
// 512-byte global_load_b128 bursts and bank-conflict-free 16-byte LDS staging (stride 17 quads, 2176 B).
// Lanes 0..7 each evaluate one full 128-element group in exact dot2 order, then lane 0 folds groups 0..7 in order.
template <typename T, int R, bool Fold64 = false>
__device__ __forceinline__ void dense_decode_wave_impl(Affine a) {
#if TF_DEVICE_BF16_DOT2 || defined(__gfx942__)
    static_assert(R == 1 || R == 4, "dense_decode_wave specializes 1 or 4 rows");
    if (a.route.items != nullptr) return;
    if (a.group != 128 || a.k <= 0 || a.k % 128 != 0) __builtin_trap();
    constexpr int kTileGroups = 8;   // 8 groups of 128 BF16s = 1024 elements = 2048 bytes per tile
    constexpr int kGroupQuads = 16;  // 16 x u32x4 = 256 bytes = 128 BF16s per group
    constexpr int kLdQuads = 17;     // 17 x 4 = 68 words (4 mod 32): 8 lanes hit 8 disjoint 4-bank groups (0 conflicts)
    const int tid = threadIdx.x;
    const int col = blockIdx.x;
    const int m0 = blockIdx.y * R;
    if (col >= a.n || m0 >= a.m) return;
    const int rows_live = a.m - m0 < R ? a.m - m0 : R;

    __shared__ __attribute__((aligned(16))) u32x4 ws[kTileGroups][kLdQuads];

    const int groups = a.k / 128;  // k % 128 == 0 => positive group count
    const int sub = tid >> 4;      // 0..1 (2 groups per 512-byte coalesced wave load)
    const int lane16 = tid & 15;   // 0..15 (16 lanes x 16 B = 256 B = 1 group)
    const u32x4* wrow = reinterpret_cast<const u32x4*>(a.words + static_cast<long long>(col) * (a.k / 2));
    const typename T::elem* xbase = static_cast<const typename T::elem*>(a.x);
    const u32x4* xrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row_c = m0 + r < a.m ? m0 + r : 0;
        xrow[r] = reinterpret_cast<const u32x4*>(xbase + static_cast<long long>(row_c) * a.k);
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    u32x4 wbuf[4] = {};
    auto fetch_w = [&](int g0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int g = g0 + s * 2 + sub;
            if (g < groups) {
                wbuf[s] = __builtin_nontemporal_load(dense_gl(wrow + static_cast<long long>(g) * kGroupQuads + lane16));
            }
        }
    };
    auto stash_w = [&](int g0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (g0 + s * 2 + sub < groups) {
                ws[s * 2 + sub][lane16] = wbuf[s];
            }
        }
    };

    fetch_w(0);
    for (int g0 = 0; g0 < groups; g0 += kTileGroups) {
        stash_w(g0);
        if (g0 + kTileGroups < groups) fetch_w(g0 + kTileGroups);
        dense_lds_fence();

        const int live_g = groups - g0 < kTileGroups ? groups - g0 : kTileGroups;
        float dot[R];
        float half_dot[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            dot[r] = 0.f;
            half_dot[r] = 0.f;
        }
        if (tid < live_g) {
            const int g = g0 + tid;
            const long long xoff = static_cast<long long>(g) * kGroupQuads;
            const u32x4* wgrp = ws[tid];
#pragma unroll
            for (int q = 0; q < kGroupQuads; ++q) {
                const u32x4 wv = wgrp[q];
                const uint32_t ww[4] = {wv[0], wv[1], wv[2], wv[3]};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const u32x4 xv = *dense_gl(xrow[r] + xoff + q);
                    const uint32_t xx[4] = {xv[0], xv[1], xv[2], xv[3]};
                    float d = dot[r];
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        d = T::dot(__builtin_bit_cast(typename T::pair, xx[h]),
                                   __builtin_bit_cast(typename T::pair, ww[h]), d);
                    }
                    dot[r] = d;
                }
                if constexpr (Fold64) {
                    if (q == 7) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            half_dot[r] = dot[r];
                            dot[r] = 0.f;
                        }
                    }
                }
            }
        }
        if (live_g == kTileGroups) {
#pragma unroll
            for (int j = 0; j < kTileGroups; ++j) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if constexpr (Fold64) {
                        const float h = __shfl(half_dot[r], j, 32);
                        if (tid == 0) acc[r] = acc[r] + h;
                    }
                    const float d = __shfl(dot[r], j, 32);
                    if (tid == 0) acc[r] = acc[r] + d;
                }
            }
        } else {
            for (int j = 0; j < live_g; ++j) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if constexpr (Fold64) {
                        const float h = __shfl(half_dot[r], j, 32);
                        if (tid == 0) acc[r] = acc[r] + h;
                    }
                    const float d = __shfl(dot[r], j, 32);
                    if (tid == 0) acc[r] = acc[r] + d;
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }

    if (tid == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows_live) GemmOut<T>::store(a, m0 + r, col, acc[r]);
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// Wave32 BF16 decode kernel for 1..R rows: bit-identical to dense_gemm_block<DotBF16, 8> (same group-128 dot2 chain).
// A build without BF16 dot2 keeps the symbol and traps.
template <typename T, int R>
__global__ void __launch_bounds__(32) dense_decode_wave(Affine a) {
    dense_decode_wave_impl<T, R, false>(a);
}

// The same product on gfx12's WMMA tile: its own sum order (k order, 16 a step), so its own bound, not dot2's bytes.
// A build without gfx12 WMMA keeps the symbol and traps.
template <typename T, class G>
__global__ void __launch_bounds__(G::Threads) dense_wmma12_gemm(Affine a) {
    wmma12_gemm_tile<G, IdentityAct<T>, GemmOut<T>>(a);
}

// The same product over a packed gate/up weight, writing silu(gate) * up as tf_silu_mul would (act is n / 2 wide).
template <typename T, class G>
__global__ void __launch_bounds__(G::Threads) dense_wmma12_gemm_silu(Affine a) {
    wmma12_gemm_tile<G, IdentityAct<T>, SiluPairOut<T>>(a);
}

}  // namespace rocm
}  // namespace tf
