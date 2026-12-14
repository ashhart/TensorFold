#pragma once

// Routed ModelOpt NVFP4 experts: reuses nvfp4_tiles.hpp's group-16 E2M1 decode order over hip.moe (items, members).

#include "quant/nvfp4_tiles.hpp"

namespace tf {
namespace rocm {

__device__ __forceinline__ float nvfp4_routed_global(const Nvfp4Routed& a, int e, int col) {
    return a.split_globals ? a.globals[static_cast<long long>(e) * 2 + (col >= (a.n >> 1) ? 1 : 0)] : a.globals[e];
}

// One-column-per-thread decode path for routed NVFP4 items (k multiple of 64, 2-chunk software prefetch).
__device__ __forceinline__ void nvfp4_routed_col1(Nvfp4Routed a) {
    const int item = blockIdx.y;
    const int e = a.items[item * 3];
    const int first = a.items[item * 3 + 1];
    const int nrows = a.items[item * 3 + 2];
    if (e < 0 || e >= a.experts || nrows <= 0) return;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= a.n) return;
    const int words_row = a.k / 8;
    const int groups = a.k / a.group;
    const int chunks = a.k / kNvChunk;
    const hip_bfloat16* x = static_cast<const hip_bfloat16*>(a.x);
    const uint32_t* w = a.words + (static_cast<long long>(e) * a.n + col) * words_row;
    const long long sbase = (static_cast<long long>(e) * a.n + col) * groups;
    const float gscale = nvfp4_routed_global(a, e, col);

    for (int ri = 0; ri < nrows; ++ri) {
        const int pair = a.members[first + ri];
        const hip_bfloat16* xr = x + static_cast<long long>(pair / a.x_div) * a.k;
        uint32_t hold[kNvDepth][kNvWords];
#pragma unroll
        for (int d = 0; d < kNvDepth; ++d) {
#pragma unroll
            for (int wd = 0; wd < kNvWords; ++wd) hold[d][wd] = d < chunks ? w[d * kNvWords + wd] : 0u;
        }
        float acc = 0.f;
        for (int ci = 0; ci < chunks; ++ci) {
            const int kc = ci * kNvChunk;
            uint32_t cur[kNvWords];
#pragma unroll
            for (int wd = 0; wd < kNvWords; ++wd) cur[wd] = hold[0][wd];
#pragma unroll
            for (int d = 0; d + 1 < kNvDepth; ++d) {
#pragma unroll
                for (int wd = 0; wd < kNvWords; ++wd) hold[d][wd] = hold[d + 1][wd];
            }
            const int fetch = ci + kNvDepth;
            if (fetch < chunks) {
#pragma unroll
                for (int wd = 0; wd < kNvWords; ++wd) hold[kNvDepth - 1][wd] = w[fetch * kNvWords + wd];
            }
#pragma unroll
            for (int g = 0; g < kNvChunk / 16; ++g) {
                float q = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int code = g * 16 + j;
                    const float lvl = nvfp4_level(cur[code / 8] >> (4 * (code % 8)));
                    q = fmaf(lvl, static_cast<float>(xr[kc + code]), q);
                }
                const float scale = nvfp4_scale(a.scale, sbase + kc / 16 + g);
                acc = fmaf(q, scale, acc);
            }
        }
        a.out[static_cast<long long>(pair) * a.n + col] = acc * gscale;
    }
}

// 64x64 tiled path for routed NVFP4 items: matches nvfp4_routed_col1's group-16 FMA order bit-for-bit.
__device__ __forceinline__ void nvfp4_routed_block(Nvfp4Routed a) {
    const int item = blockIdx.y;
    const int e = a.items[item * 3];
    const int first = a.items[item * 3 + 1];
    const int nrows = a.items[item * 3 + 2];
    if (e < 0 || e >= a.experts || nrows <= 0) return;

    __shared__ uint32_t codes[kNvTileN][kNvWords];
    __shared__ float sc[kNvTileN][kNvChunk / 16];
    __shared__ hip_bfloat16 xs[kNvTileM][kNvChunk];
    __shared__ int xrows[kNvTileM];

    const int tid = threadIdx.x;
    const int ty = tid & (kNvTileM / 4 - 1);
    const int tx = tid / (kNvTileM / 4);
    const int n0 = blockIdx.x * kNvTileN;
    const int words_row = a.k / 8;
    const int groups = a.k / a.group;
    const long long ew_base = static_cast<long long>(e) * a.n * words_row;
    const long long es_base = static_cast<long long>(e) * a.n * groups;
    const hip_bfloat16* x = static_cast<const hip_bfloat16*>(a.x);

    for (int r0 = 0; r0 < nrows; r0 += kNvTileM) {
        const int tile_m = nrows - r0 < kNvTileM ? nrows - r0 : kNvTileM;
        if (tid < kNvTileM) xrows[tid] = tid < tile_m ? (a.members[first + r0 + tid] / a.x_div) : -1;
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = 0.f;
        }
        for (int kc = 0; kc < a.k; kc += kNvChunk) {
            for (int i = tid; i < kNvTileN * kNvWords; i += blockDim.x) {
                const int col = i / kNvWords, wd = i % kNvWords;
                const int c = n0 + col < a.n ? n0 + col : a.n - 1;
                const int at = kc / 8 + wd;
                codes[col][wd] = at < words_row ? a.words[ew_base + static_cast<long long>(c) * words_row + at] : 0u;
            }
            for (int i = tid; i < kNvTileN * (kNvChunk / 16); i += blockDim.x) {
                const int col = i / (kNvChunk / 16), g = i % (kNvChunk / 16);
                const int c = n0 + col < a.n ? n0 + col : a.n - 1;
                const int gi = kc / 16 + g;
                sc[col][g] = gi < groups ? nvfp4_scale(a.scale, es_base + static_cast<long long>(c) * groups + gi) : 0.f;
            }
            for (int i = tid; i < kNvTileM * kNvChunk; i += blockDim.x) {
                const int row = i / kNvChunk, j = i % kNvChunk;
                const int xr = xrows[row];
                xs[row][j] = (xr >= 0 && kc + j < a.k) ? x[static_cast<long long>(xr) * a.k + kc + j] : hip_bfloat16(0.f);
            }
            __syncthreads();
#pragma unroll
            for (int g = 0; g < kNvChunk / 16; ++g) {
                if (kc + g * 16 >= a.k) break;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = tx * 4 + c;
                    const float scale = sc[col][g];
                    float q[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) q[r] = 0.f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int code = g * 16 + j;
                        const float lvl = nvfp4_level(codes[col][code / 8] >> (4 * (code % 8)));
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            q[r] = fmaf(lvl, static_cast<float>(xs[ty * 4 + r][code]), q[r]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) acc[r][c] = fmaf(q[r], scale, acc[r][c]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = ty * 4 + r;
            if (row >= tile_m) continue;
            const int pair = a.members[first + r0 + row];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = n0 + tx * 4 + c;
                if (col >= a.n) continue;
                a.out[static_cast<long long>(pair) * a.n + col] = acc[r][c] * nvfp4_routed_global(a, e, col);
            }
        }
        __syncthreads();
    }
}

}  // namespace rocm
}  // namespace tf

extern "C" __global__ void __launch_bounds__(256) tf_nvfp4_routed_col1(tf::rocm::Nvfp4Routed a) {
    tf::rocm::nvfp4_routed_col1(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_nvfp4_routed_block(tf::rocm::Nvfp4Routed a) {
    tf::rocm::nvfp4_routed_block(a);
}
