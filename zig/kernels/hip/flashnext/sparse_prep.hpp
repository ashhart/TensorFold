#pragma once

// Fuse Q/K/IQ normalization and RoPE with V writes and IK index updates for rotary=64, hd=256, di=128.

#include "indexer.hpp"

// One row's QSA caches in a launch over several streams: a stream's rows are consecutive and share its slot.
struct FnSparseSlot {
    void* kv_k;
    void* kv_v;
    void* raw;
    void* pooled;
    int cap;
    int raw_cap;
};

namespace {

__device__ __forceinline__ float sp_wave_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return __shfl(v, 0, 32);
}

// One wave (32 lanes) RMS-norms + rotates a head of width 256 (J=8) or 128 (J=4) with rotary=64 (half=32).
template <int kKind, int kJ>
__device__ __forceinline__ void sp_norm_rope(const void* src, long long at, const float* weight, float eps, int p,
                                             float theta, float* wide_out, void* cache_out, long long slot) {
    constexpr int kWidth = kJ * 32;
    const int lane = threadIdx.x & 31;
    float v[kJ];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
        const float x = (kKind == 2) ? bf16_to_float(static_cast<const uint16_t*>(src)[at + lane + 32 * j])
                                     : __half2float(static_cast<const __half*>(src)[at + lane + 32 * j]);
        v[j] = x;
        sum += x * x;
    }
    const float inv = rsqrtf(sp_wave_sum(sum) / static_cast<float>(kWidth) + eps);
    float nv[kJ];
#pragma unroll
    for (int j = 0; j < kJ; ++j) nv[j] = rounded(v[j] * inv * weight[lane + 32 * j], kKind);

    const float freq = 1.f / powf(theta, static_cast<float>(lane) / 32.f);
    const float ang = static_cast<float>(p) * freq;
    const float c = cosf(ang);
    const float sn = sinf(ang);
    const float y0 = rounded(nv[0] * c - nv[1] * sn, kKind);
    const float y1 = rounded(nv[0] * sn + nv[1] * c, kKind);

    if (wide_out != nullptr) {
        wide_out[lane] = y0;
        wide_out[32 + lane] = y1;
#pragma unroll
        for (int j = 2; j < kJ; ++j) wide_out[32 * j + lane] = rounded(nv[j], kKind);
    }
    if (cache_out != nullptr) {
        store(cache_out, kKind, slot + lane, y0);
        store(cache_out, kKind, slot + 32 + lane, y1);
#pragma unroll
        for (int j = 2; j < kJ; ++j) store(cache_out, kKind, slot + 32 * j + lane, rounded(nv[j], kKind));
    }
}

template <int kKind>
__device__ void sp_prep_impl(const void* __restrict__ qg, const void* __restrict__ keys,
                             const void* __restrict__ values, const void* __restrict__ idx,
                             const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                             const float* __restrict__ iq_norm, const float* __restrict__ ik_norm,
                             const int* __restrict__ pos, float* __restrict__ q32, float* __restrict__ iq,
                             void* __restrict__ kv_k, void* __restrict__ kv_v, void* __restrict__ raw,
                             void* __restrict__ pooled, int rows, int heads, int kv_heads, int iheads, int cap,
                             int raw_cap, int ratio, float theta, float eps) {
    constexpr int kHd = 256;
    constexpr int kDi = 128;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x;
    const int r = blockIdx.y;
    const int p = pos[r];

    if (w < heads) {
        const long long at = (static_cast<long long>(r) * heads + w) * (2 * kHd);
        float* out = q32 + (static_cast<long long>(r) * heads + w) * kHd;
        sp_norm_rope<kKind, 8>(qg, at, q_norm, eps, p, theta, out, nullptr, 0);
        return;
    }
    const int w1 = w - heads;
    if (w1 < kv_heads) {
        const long long at = (static_cast<long long>(r) * kv_heads + w1) * kHd;
        const long long slot = (static_cast<long long>(w1) * cap + p) * kHd;
        sp_norm_rope<kKind, 8>(keys, at, k_norm, eps, p, theta, nullptr, kv_k, slot);
        return;
    }
    const int w2 = w1 - kv_heads;
    if (w2 < kv_heads) {
        const uint16_t* src = static_cast<const uint16_t*>(values) + (static_cast<long long>(r) * kv_heads + w2) * kHd;
        uint16_t* dst = static_cast<uint16_t*>(kv_v) + (static_cast<long long>(w2) * cap + p) * kHd;
        *reinterpret_cast<uint4*>(dst + lane * 8) = *reinterpret_cast<const uint4*>(src + lane * 8);
        return;
    }
    const int w3 = w2 - kv_heads;
    const int idx_stride = (iheads + 1) * kDi;
    if (w3 < iheads) {
        const long long at = static_cast<long long>(r) * idx_stride + static_cast<long long>(w3) * kDi;
        float* out = iq + (static_cast<long long>(r) * iheads + w3) * kDi;
        sp_norm_rope<kKind, 4>(idx, at, iq_norm, eps, p, theta, out, nullptr, 0);
        return;
    }
    if (r != 0) return;
    const uint16_t* idx16 = static_cast<const uint16_t*>(idx);
    uint16_t* raw16 = static_cast<uint16_t*>(raw);
    for (int rr = 0; rr < rows; ++rr) {
        const int pr = pos[rr];
        const long long src_row = static_cast<long long>(rr) * idx_stride + static_cast<long long>(iheads) * kDi;
        const long long dst_row = static_cast<long long>(pr % raw_cap) * kDi;
        *reinterpret_cast<uint2*>(raw16 + dst_row + lane * 4) =
            *reinterpret_cast<const uint2*>(idx16 + src_row + lane * 4);
        const int end = pr + 1;
        if (end % ratio != 0) continue;
        const int b = end / ratio - 1;
        const long long ring0 = static_cast<long long>((b * ratio) % raw_cap);
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            float m = 0.f;
            for (int k = 0; k < ratio; ++k) m += load(raw, kKind, (ring0 + k) * kDi + d);
            x[j] = rounded(m / static_cast<float>(ratio), kKind);
        }
        const float s0 = sp_wave_sum(x[0] * x[0]);
        const float s1 = sp_wave_sum(x[1] * x[1]);
        const float s2 = sp_wave_sum(x[2] * x[2]);
        const float s3 = sp_wave_sum(x[3] * x[3]);
        const float rinv = rsqrtf((((s0 + s1) + s2) + s3) / static_cast<float>(kDi) + eps);
        float nv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) nv[j] = rounded(x[j] * rinv * ik_norm[lane + 32 * j], kKind);
        const float freq = 1.f / powf(theta, static_cast<float>(lane) / 32.f);
        const float ang = static_cast<float>(b * ratio) * freq;
        const float c = cosf(ang);
        const float sn = sinf(ang);
        const long long slot = static_cast<long long>(b) * kDi;
        store(pooled, kKind, slot + lane, rounded(nv[0] * c - nv[1] * sn, kKind));
        store(pooled, kKind, slot + 32 + lane, rounded(nv[0] * sn + nv[1] * c, kKind));
        store(pooled, kKind, slot + 64 + lane, rounded(nv[2], kKind));
        store(pooled, kKind, slot + 96 + lane, rounded(nv[3], kKind));
    }
}

// Grid (heads + 2 * kv_heads + iheads + 1, rows, 1), block (32, 1, 1); hd=256, di=128, rotary=64.
extern "C" __global__ void __launch_bounds__(32)
tf_fn_sparse_prep_at(const void* __restrict__ qg, const void* __restrict__ keys, const void* __restrict__ values,
                     const void* __restrict__ idx, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                     const float* __restrict__ iq_norm, const float* __restrict__ ik_norm, const int* __restrict__ pos,
                     float* __restrict__ q32, float* __restrict__ iq, void* __restrict__ kv_k, void* __restrict__ kv_v,
                     void* __restrict__ raw, void* __restrict__ pooled, int kind, int rows, int heads, int kv_heads,
                     int iheads, int cap, int raw_cap, int ratio, float theta, float eps) {
    if (kind == 2) {
        sp_prep_impl<2>(qg, keys, values, idx, q_norm, k_norm, iq_norm, ik_norm, pos, q32, iq, kv_k, kv_v, raw, pooled,
                        rows, heads, kv_heads, iheads, cap, raw_cap, ratio, theta, eps);
    } else {
        sp_prep_impl<1>(qg, keys, values, idx, q_norm, k_norm, iq_norm, ik_norm, pos, q32, iq, kv_k, kv_v, raw, pooled,
                        rows, heads, kv_heads, iheads, cap, raw_cap, ratio, theta, eps);
    }
}

}  // namespace
