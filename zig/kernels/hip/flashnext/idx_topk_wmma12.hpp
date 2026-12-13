#pragma once

// gfx12 WMMA indexer prefill: fp16 u16 order-key GEMM (16 KiB LDS, 0 LDS atomics) + exact 16-block WMMA tie-breaker.

#include "idx_wmma12.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

// Monotonic fp16 order key for non-negative float: <=0/NaN -> 0, tiny >0 -> 1, finite -> [1..0x7bff], +Inf -> 0x7c00.
__device__ __forceinline__ uint16_t fn_idx_fp16_order(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return isinf(v) ? 0x7c00u : 0x7bffu;
    const uint16_t h = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v)));
    return h == 0u ? 1u : h;
}

// Grid: (ceil(rows / (32 * kNQ)), segs, 1), Block: 256 threads (16 KiB sK LDS, 0 spills, 10 w/SIMD).
template <int kKind, int kNQ>
__device__ void fn_idx_keys_wmma12_body(const void* __restrict__ q, const void* __restrict__ pooled,
                                         const int* __restrict__ complete, uint16_t* __restrict__ scores,
                                         long long stride, int rows, int top, int seg_blocks, int q_is_16) {
    using T = FnIdxWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    constexpr int kBQ = 32 * kNQ, kHeads = 4, kDims = 128, kBK = 64;
    __shared__ __attribute__((aligned(16))) tf_fn_u32x4 sK[kBK * 16];

    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * kBQ;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int l_id = lane & 15, l_hi = lane >> 4;
    auto live_nb = [&](int r) __attribute__((always_inline)) {
        const int nb = r < rows ? complete[r] : 0;
        return nb > top ? nb : 0;
    };

    int mx = 0;
    for (int i = lane; i < kBQ; i += 32) mx = max(mx, live_nb(r0 + i));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor(mx, o, 32));
    const int tile_nb = __builtin_amdgcn_readfirstlane(mx);
    const int seg_lo = static_cast<int>(blockIdx.y) * seg_blocks;
    const int hi = min(tile_nb, seg_lo + seg_blocks);
    if (seg_lo >= hi) return;

    frag_t qf[kNQ][8];
    uint16_t* out_a[kNQ];
    uint16_t* out_b[kNQ];
    int nb_a[kNQ], nb_b[kNQ];
#pragma unroll
    for (int t = 0; t < kNQ; ++t) {
        const int rt = r0 + 4 * (wave * kNQ + t);
        const int rq = rt + (l_id >> 2);
        const bool q_live = live_nb(rq) != 0;
        const long long q_base = (static_cast<long long>(q_live ? rq : 0) * kHeads + (l_id & 3)) * kDims + 8 * l_hi;
        if (q_is_16) {
            const uint16_t* q16 = static_cast<const uint16_t*>(q) + q_base;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks)
                qf[t][ks] =
                    __builtin_bit_cast(frag_t, q_live ? *fn_gl<tf_fn_u32x4>(q16 + 16 * ks) : tf_fn_u32x4{0, 0, 0, 0});
        } else {
            const float* qrow = static_cast<const float*>(q) + q_base;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (q_live) {
                    const float4 a = *fn_gl<float4>(qrow + 16 * ks), b = *fn_gl<float4>(qrow + 16 * ks + 4);
                    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
                }
                qf[t][ks] = T::pack8(v);
            }
        }
        const int ra = rt + 2 * l_hi;
        nb_a[t] = live_nb(ra);
        nb_b[t] = live_nb(ra + 1);
        out_a[t] = nb_a[t] != 0 ? scores + static_cast<long long>(ra) * stride : nullptr;
        out_b[t] = nb_b[t] != 0 ? scores + static_cast<long long>(ra + 1) * stride : nullptr;
    }

    const uint16_t* p16 = static_cast<const uint16_t*>(pooled);
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(kDims));
    const int ld_b = tid >> 4, ld_c = tid & 15;
    auto fetch_k = [&](int b0, tf_fn_u32x4 dst[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int b = b0 + 16 * it + ld_b;
            dst[it] = b < tile_nb ? *fn_gl<tf_fn_u32x4>(p16 + static_cast<long long>(b) * kDims + 8 * ld_c)
                                  : tf_fn_u32x4{0, 0, 0, 0};
        }
    };

    tf_fn_u32x4 kbuf[4];
    fetch_k(seg_lo, kbuf);
    for (int b0 = seg_lo; b0 < hi; b0 += kBK) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kk = 16 * it + ld_b;
            sK[kk * 16 + (ld_c ^ (kk & 7))] = kbuf[it];
        }
        fn_lds_sync();
        if (b0 + kBK < hi) fetch_k(b0 + kBK, kbuf);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            tf_fn_f32x8 acc[kNQ];
#pragma unroll
            for (int t = 0; t < kNQ; ++t) acc[t] = tf_fn_f32x8{};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int dc = 2 * ks + l_hi;
                const frag_t kf = __builtin_bit_cast(frag_t, sK[(16 * kt + l_id) * 16 + (dc ^ (l_id & 7))]);
#pragma unroll
                for (int t = 0; t < kNQ; ++t) acc[t] = T::mma(qf[t][ks], kf, acc[t]);
            }
            const int b = b0 + 16 * kt + l_id;
#pragma unroll
            for (int t = 0; t < kNQ; ++t) {
                const tf_fn_f32x8 a = acc[t];
                const float s0 = (fmaxf(a[0], 0.f) + fmaxf(a[1], 0.f)) + (fmaxf(a[2], 0.f) + fmaxf(a[3], 0.f));
                const float s1 = (fmaxf(a[4], 0.f) + fmaxf(a[5], 0.f)) + (fmaxf(a[6], 0.f) + fmaxf(a[7], 0.f));
                if (out_a[t] != nullptr && b < nb_a[t]) out_a[t][b] = fn_idx_fp16_order(s0 * inv_sqrt_d);
                if (out_b[t] != nullptr && b < nb_b[t]) out_b[t][b] = fn_idx_fp16_order(s1 * inv_sqrt_d);
            }
        }
        fn_lds_sync();
    }
}

// Recompute exact WMMA FP32 order keys for up to 16 boundary blocks of row `r` (bit-identical to keys kernel).
template <int kKind>
__device__ __forceinline__ void fn_idx_wmma_exact16(const void* __restrict__ q, const uint16_t* __restrict__ pooled,
                                                    int r, int q_is_16, const int* bids, int m, int lane,
                                                    uint32_t* out_keys) {
    using T = FnIdxWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    const int l_id = lane & 15, l_hi = lane >> 4;
    const float inv_sd = 1.0f / sqrtf(128.0f);
    const bool q_ok = l_id < 4;
    const long long q_base = (static_cast<long long>(r) * 4 + (q_ok ? l_id : 0)) * 128 + 8 * l_hi;
    const bool k_ok = l_id < m;
    const uint16_t* kp = pooled + static_cast<long long>(k_ok ? bids[l_id] : 0) * 128 + 8 * l_hi;
    tf_fn_f32x8 acc = tf_fn_f32x8{};
    if (q_is_16) {
        const uint16_t* q16 = static_cast<const uint16_t*>(q) + q_base;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const frag_t qf =
                __builtin_bit_cast(frag_t, q_ok ? *fn_gl<tf_fn_u32x4>(q16 + 16 * ks) : tf_fn_u32x4{0, 0, 0, 0});
            const frag_t kf =
                __builtin_bit_cast(frag_t, k_ok ? *fn_gl<tf_fn_u32x4>(kp + 16 * ks) : tf_fn_u32x4{0, 0, 0, 0});
            acc = T::mma(qf, kf, acc);
        }
    } else {
        const float* qrow = static_cast<const float*>(q) + q_base;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (q_ok) {
                const float4 a = *fn_gl<float4>(qrow + 16 * ks), b = *fn_gl<float4>(qrow + 16 * ks + 4);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            }
            const frag_t qf = T::pack8(v);
            const frag_t kf =
                __builtin_bit_cast(frag_t, k_ok ? *fn_gl<tf_fn_u32x4>(kp + 16 * ks) : tf_fn_u32x4{0, 0, 0, 0});
            acc = T::mma(qf, kf, acc);
        }
    }
    if (l_hi == 0 && k_ok) {
        const float s0 = (fmaxf(acc[0], 0.f) + fmaxf(acc[1], 0.f)) + (fmaxf(acc[2], 0.f) + fmaxf(acc[3], 0.f));
        out_keys[l_id] = fn_idx_order(s0 * inv_sd);
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_keys_wmma12_bf16(const void* __restrict__ q, const void* __restrict__ pooled,
                            const int* __restrict__ complete, uint16_t* __restrict__ scores, long long stride,
                            int rows, int top, int seg_blocks, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    fn_idx_keys_wmma12_body<2, 2>(q, pooled, complete, scores, stride, rows, top, seg_blocks, q_is_16);
#else
    (void)q; (void)pooled; (void)complete; (void)scores; (void)stride; (void)rows; (void)top; (void)seg_blocks;
    (void)q_is_16;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_keys_wmma12_f16(const void* __restrict__ q, const void* __restrict__ pooled,
                           const int* __restrict__ complete, uint16_t* __restrict__ scores, long long stride,
                           int rows, int top, int seg_blocks, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    fn_idx_keys_wmma12_body<1, 2>(q, pooled, complete, scores, stride, rows, top, seg_blocks, q_is_16);
#else
    (void)q; (void)pooled; (void)complete; (void)scores; (void)stride; (void)rows; (void)top; (void)seg_blocks;
    (void)q_is_16;
    __builtin_trap();
#endif
}

}  // namespace
