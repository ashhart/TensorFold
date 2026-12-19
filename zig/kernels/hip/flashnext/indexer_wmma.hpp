#pragma once

// BF16 WMMA indexer block scores for Flash Next (dims=128, heads=4) on gfx11 and gfx12; gfx1030 falls back to fp32.

#include "../common/arch.hpp"
#include "../common/wmma.hpp"
#include "streams.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX11 || TF_DEVICE_WMMA_GFX12

using fn_f32x8 = tf::rocm::f32x8;
using fn_u32x4 = tf::rocm::u32x4;

#if TF_DEVICE_WMMA_GFX12
typedef __bf16 fn_wmma_frag __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fn_wmma_frag fn_wmma_load(const unsigned short* row_ptr, int k, int rh) {
    return __builtin_bit_cast(fn_wmma_frag, *reinterpret_cast<const fn_u32x4*>(row_ptr + k + 8 * rh));
}

__device__ __forceinline__ fn_f32x8 fn_wmma_mma(fn_wmma_frag a, fn_wmma_frag b, fn_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ int fn_wmma_row(int i, int rh) { return 8 * rh + i; }
#else
using fn_wmma_frag = tf::rocm::bf16x16;

__device__ __forceinline__ fn_wmma_frag fn_wmma_load(const unsigned short* row_ptr, int k, int) {
    const fn_u32x4 lo = *reinterpret_cast<const fn_u32x4*>(row_ptr + k);
    const fn_u32x4 hi = *reinterpret_cast<const fn_u32x4*>(row_ptr + k + 8);
    return __builtin_bit_cast(fn_wmma_frag, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
}

__device__ __forceinline__ fn_f32x8 fn_wmma_mma(fn_wmma_frag a, fn_wmma_frag b, fn_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ int fn_wmma_row(int i, int rh) { return 2 * i + rh; }
#endif

// Pack two BF16-rounded floats to packed bf16x2, preserving any NaN as quiet NaN (0x7fc0).
__device__ __forceinline__ unsigned fn_pack_bf16(unsigned lo, unsigned hi) {
    const unsigned a = ((lo & 0x7fffffffu) > 0x7f800000u) ? 0x7fc00000u : lo;
    const unsigned b = ((hi & 0x7fffffffu) > 0x7f800000u) ? 0x7fc00000u : hi;
    return (a >> 16) | (b & 0xffff0000u);
}

__device__ __forceinline__ fn_f32x8 fn_wmma_score_4heads(const unsigned short* qs, const fn_wmma_frag (&kf)[8],
                                                         int rl, int rh) {
    constexpr int kHeads = 4;
    constexpr int kDims = 128;
    const fn_f32x8 zero_f = {0, 0, 0, 0, 0, 0, 0, 0};
    fn_f32x8 total = zero_f;
    // Keep wave-wide WMMA outside lane-masked store branches and bound VGPR pressure across Clang versions.
    __builtin_amdgcn_wave_barrier();
#pragma nounroll
    for (int h = 0; h < kHeads; ++h) {
        fn_f32x8 dot = zero_f;
#pragma unroll
        for (int ks_i = 0; ks_i < 8; ++ks_i) {
            const fn_wmma_frag af = fn_wmma_load(qs + (rl * kHeads + h) * kDims, ks_i * 16, rh);
            dot = fn_wmma_mma(af, kf[ks_i], dot);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) total[i] += fmaxf(dot[i], 0.f);
    }
    __builtin_amdgcn_wave_barrier();
    return total;
}

#endif  // TF_DEVICE_WMMA_GFX11 || TF_DEVICE_WMMA_GFX12

// Prefill block scores (rows > 16, heads=4, dims=128, bf16): 64 x 64 tile across 8 waves (256 threads).
// Stages K[64][128] once across all 4 heads and Q[64][32] per K chunk in LDS (22,528 bytes, 0 scratch).
extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_scores_wmma_bf16(const float* q, const void* pooled_v, const int* complete, float* scores, int rows,
                           int blocks, long long stride, int top) {
#if TF_DEVICE_WMMA_GFX11 || TF_DEVICE_WMMA_GFX12
    constexpr int kHeads = 4;
    constexpr int kDims = 128;
    constexpr int kWidth = kHeads * kDims;
    constexpr int kKStride = 136;  // 128 + 8 bf16 pad (16-byte aligned, avoids LDS bank conflicts)
    constexpr int kQStride = 40;   // 32 + 8 bf16 pad
    __shared__ __attribute__((aligned(16))) unsigned short ks[64 * kKStride];
    __shared__ __attribute__((aligned(16))) unsigned short qs[64 * kQStride];

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wm = wave >> 1;  // 0..3: 16 rows each = 64 rows
    const int wn = wave & 1;   // 0..1: 32 blocks each = 64 blocks
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const int wg_r0 = blockIdx.y * 64;
    const int wg_b0 = blockIdx.x * 64;
    if (wg_r0 >= rows || wg_b0 >= blocks) return;

    const int nr_valid = min(64, rows - wg_r0);
    int wg_max = 0;
    for (int r = 0; r < nr_valid; ++r) {
        const int c = complete[wg_r0 + r];
        if (c > top && c > wg_max) wg_max = c;
    }
    if (wg_b0 >= wg_max) return;

    const auto* pooled = static_cast<const unsigned short*>(pooled_v);
    const int nb_valid = min(64, min(blocks, wg_max) - wg_b0);
#pragma unroll
    for (int idx = threadIdx.x; idx < 64 * 16; idx += 256) {
        const int lb = idx >> 4;
        const int lk = (idx & 15) << 3;
        if (lb < nb_valid) {
            *reinterpret_cast<uint4*>(ks + lb * kKStride + lk) =
                *reinterpret_cast<const uint4*>(pooled + static_cast<long long>(wg_b0 + lb) * kDims + lk);
        } else {
            *reinterpret_cast<uint4*>(ks + lb * kKStride + lk) = make_uint4(0, 0, 0, 0);
        }
    }

    const fn_f32x8 zero_f = {0, 0, 0, 0, 0, 0, 0, 0};
    fn_f32x8 total0 = zero_f;
    fn_f32x8 total1 = zero_f;

    for (int h = 0; h < kHeads; ++h) {
        fn_f32x8 dot0 = zero_f;
        fn_f32x8 dot1 = zero_f;
        for (int k0 = 0; k0 < kDims; k0 += 32) {
            __syncthreads();
#pragma unroll
            for (int idx = threadIdx.x; idx < 64 * 8; idx += 256) {
                const int lr = idx >> 3;
                const int lk = (idx & 7) << 2;
                uint2 packed = {0, 0};
                if (lr < nr_valid) {
                    const long long qoff = static_cast<long long>(wg_r0 + lr) * kWidth + h * kDims + k0 + lk;
                    const uint4 v = *reinterpret_cast<const uint4*>(q + qoff);
                    packed.x = fn_pack_bf16(v.x, v.y);
                    packed.y = fn_pack_bf16(v.z, v.w);
                }
                *reinterpret_cast<uint2*>(qs + lr * kQStride + lk) = packed;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                const fn_wmma_frag af = fn_wmma_load(qs + (wm * 16 + rl) * kQStride, kk, rh);
                const fn_wmma_frag b0f = fn_wmma_load(ks + (wn * 32 + rl) * kKStride, k0 + kk, rh);
                const fn_wmma_frag b1f = fn_wmma_load(ks + (wn * 32 + 16 + rl) * kKStride, k0 + kk, rh);
                dot0 = fn_wmma_mma(af, b0f, dot0);
                dot1 = fn_wmma_mma(af, b1f, dot1);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            total0[i] += fmaxf(dot0[i], 0.f);
            total1[i] += fmaxf(dot1[i], 0.f);
        }
    }

    const int r0 = wg_r0 + wm * 16;
    const int b0 = wg_b0 + wn * 32;
    const int b_0 = b0 + rl;
    const int b_1 = b0 + 16 + rl;
    const float inv_norm = 1.f / sqrtf(static_cast<float>(kDims));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + fn_wmma_row(i, rh);
        if (r >= rows) continue;
        const int c = complete[r];
        if (c <= top) continue;
        if (b_0 < blocks && b_0 < c) scores[static_cast<long long>(r) * stride + b_0] = total0[i] * inv_norm;
        if (b_1 < blocks && b_1 < c) scores[static_cast<long long>(r) * stride + b_1] = total1[i] * inv_norm;
    }
#else
    (void)q;
    (void)pooled_v;
    (void)complete;
    (void)scores;
    (void)rows;
    (void)blocks;
    (void)stride;
    (void)top;
    __builtin_trap();
#endif
}

// Small-row and tree decode block scores (rows <= 16, heads=4, dims=128, bf16): 4 waves (128 threads), 64 blocks/WG.
// Stages Q[rows][4][128] once in LDS (<=16 KiB) and streams each block's 128 bf16 keys once from DRAM across 4 heads.
// When row_pooled != nullptr, blocks >= pos0/ratio use each row's private tree block in the final wave.
extern "C" __global__ void __launch_bounds__(128)
tf_fn_idx_scores_small_wmma_bf16(const float* q, const void* pooled_v, const void* row_pooled_v, const int* pos0_ptr,
                                 const int* complete, float* scores, int rows, int blocks, long long stride, int top,
                                 int ratio, int extra_blocks) {
#if TF_DEVICE_WMMA_GFX11 || TF_DEVICE_WMMA_GFX12
    constexpr int kHeads = 4;
    constexpr int kDims = 128;
    __shared__ __attribute__((aligned(16))) unsigned short qs[16 * kHeads * kDims];

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const int wg_b0 = blockIdx.x * 64;
    const int b0 = wg_b0 + wave * 16;
    if (wg_b0 >= blocks) return;

    int max_comp = 0;
    for (int r = 0; r < rows; ++r) {
        const int c = complete[r];
        if (c > top && c > max_comp) max_comp = c;
    }
    if (wg_b0 >= max_comp) return;

    const int total_f4 = rows * kHeads * (kDims / 4);
    for (int i = threadIdx.x; i < 16 * kHeads * (kDims / 4); i += 128) {
        uint2 packed = {0, 0};
        if (i < total_f4) {
            const uint4 v = *reinterpret_cast<const uint4*>(q + i * 4);
            packed.x = fn_pack_bf16(v.x, v.y);
            packed.y = fn_pack_bf16(v.z, v.w);
        }
        *reinterpret_cast<uint2*>(qs + i * 4) = packed;
    }
    __syncthreads();
    if (b0 >= blocks || b0 >= max_comp) return;

    const auto* pooled = static_cast<const unsigned short*>(pooled_v);
    const bool has_tree = row_pooled_v != nullptr && pos0_ptr != nullptr && extra_blocks > 0;
    const int base_b = has_tree ? max(0, pos0_ptr[0] / ratio) : blocks;
    const float inv_norm = 1.f / sqrtf(static_cast<float>(kDims));
    const fn_wmma_frag zero_bf = {};

    // Score every shared `pooled` block (< base_b) in this wave with the exact same WMMA order in plain and tree mode.
    if (b0 < base_b) {
        const int b = b0 + rl;
        const bool is_shared = b < blocks && b < max_comp && b < base_b;
        fn_wmma_frag kf[8];
        if (is_shared) {
#pragma unroll
            for (int ks_i = 0; ks_i < 8; ++ks_i) {
                kf[ks_i] = fn_wmma_load(pooled + static_cast<long long>(b) * kDims, ks_i * 16, rh);
            }
        } else {
#pragma unroll
            for (int ks_i = 0; ks_i < 8; ++ks_i) kf[ks_i] = zero_bf;
        }
        const fn_f32x8 total = fn_wmma_score_4heads(qs, kf, rl, rh);
        if (is_shared) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = fn_wmma_row(i, rh);
                if (r < rows && complete[r] > top && b < complete[r]) {
                    scores[static_cast<long long>(r) * stride + b] = total[i] * inv_norm;
                }
            }
        }
    }
    if (!has_tree || b0 + 15 < base_b) return;

    // Tree tail: score each per-row `row_pooled` block (>= base_b) on the WMMA diagonal (row == col == rl) so every
    // block uses the exact same 8-step WMMA reduction order as plain decode.
    const auto* row_pooled = static_cast<const unsigned short*>(row_pooled_v);
    const int b_start = max(b0, base_b);
    const int b_end = min(b0 + 16, min(blocks, max_comp));
    for (int b = b_start; b < b_end; ++b) {
        const int eb = b - base_b;
        if (eb >= extra_blocks) break;
        const bool row_live = rl < rows && complete[rl] > top && b < complete[rl];
        fn_wmma_frag kf[8];
        if (row_live) {
            const long long rslot = static_cast<long long>(rl) * extra_blocks + eb;
#pragma unroll
            for (int ks_i = 0; ks_i < 8; ++ks_i) {
                kf[ks_i] = fn_wmma_load(row_pooled + rslot * kDims, ks_i * 16, rh);
            }
        } else {
#pragma unroll
            for (int ks_i = 0; ks_i < 8; ++ks_i) kf[ks_i] = zero_bf;
        }
        const fn_f32x8 total = fn_wmma_score_4heads(qs, kf, rl, rh);
        if (row_live) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (fn_wmma_row(i, rh) == rl) {
                    scores[static_cast<long long>(rl) * stride + b] = total[i] * inv_norm;
                }
            }
        }
    }
#else
    (void)q;
    (void)pooled_v;
    (void)row_pooled_v;
    (void)pos0_ptr;
    (void)complete;
    (void)scores;
    (void)rows;
    (void)blocks;
    (void)stride;
    (void)top;
    (void)ratio;
    (void)extra_blocks;
    __builtin_trap();
#endif
}

}  // namespace
