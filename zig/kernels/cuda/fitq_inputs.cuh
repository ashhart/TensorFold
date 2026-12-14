// Shared norm_row and mlp_act4 helpers for FITQ fused activation producers (fitq_fuse, fitq_moe, fitq_mix).
#pragma once
#include "qwen35.cuh"

namespace tf_q35 {

// One 64-entry group's sum, its entries added in order (x 16-byte aligned).
__device__ __forceinline__ float group_sum(const __nv_bfloat16* x) {
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 64; j += 8) {
        const uint4 w = *reinterpret_cast<const uint4*>(x + j);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
        for (int k = 0; k < 8; k++) s += bf(b[k]);
    }
    return s;
}

// A norm weight as stored, or (SHIFT) HF's raw w as 1 + w in FP32.
template <bool SHIFT>
__device__ __forceinline__ float norm_weight(__nv_bfloat16 w) {
    return SHIFT ? 1.0f + bf(w) : bf(w);
}

// Row `row` by 256 threads: h = bf16(h + r) (r optional), x = bf16(w * (h * inv)), XS (optional) group sums.
template <bool SHIFT = false>
__device__ __forceinline__ void norm_row(__nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ R,
                                         const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ X, float eps, int D,
                                         float* __restrict__ XS, size_t row) {
    constexpr int MAXE = 32;
    __shared__ float red[8];
    __shared__ __align__(16) __nv_bfloat16 xrow[8192];
    const int t = threadIdx.x;
    const int E = D / 256;
    if ((E & 3) == 0) {
        uint4 wv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = (t + 256 * j) * 8;
            if (d < D) wv[j] = *reinterpret_cast<const uint4*>(W + d);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = (t + 256 * j) * 8;
            if (d >= D) break;
            const size_t at = row * D + d;
            uint4 hw = *reinterpret_cast<const uint4*>(H + at);
            if (R != nullptr) {
                const uint4 rw = *reinterpret_cast<const uint4*>(R + at);
                __nv_bfloat16* hb = reinterpret_cast<__nv_bfloat16*>(&hw);
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rw);
#pragma unroll
                for (int k = 0; k < 8; k++) hb[k] = __float2bfloat16_rn(bf(hb[k]) + bf(rb[k]));
                *reinterpret_cast<uint4*>(H + at) = hw;
            }
            *reinterpret_cast<uint4*>(xrow + d) = hw;
        }
        __syncthreads();
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < MAXE; i++) {
            if (i >= E) break;
            const float h = bf(xrow[t * E + i]);
            sq = fmaf(h, h, sq);
        }
        sq = warp_sum(sq);
        if ((t & 31) == 0) red[t >> 5] = sq;
        __syncthreads();
        float sum = 0.0f;
        for (int i = 0; i < 8; i++) sum += red[i];
        const float scale = rsqrtf(sum / (float)D + eps);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = (t + 256 * j) * 8;
            if (d >= D) break;
            const uint4 hw = *reinterpret_cast<const uint4*>(xrow + d);
            const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hw);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv[j]);
            uint4 xw;
            __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xw);
#pragma unroll
            for (int k = 0; k < 8; k++) xb[k] = __float2bfloat16_rn(norm_weight<SHIFT>(wb[k]) * (bf(hb[k]) * scale));
            *reinterpret_cast<uint4*>(X + row * D + d) = xw;
            *reinterpret_cast<uint4*>(xrow + d) = xw;
        }
        if (XS == nullptr) return;
        __syncthreads();
        for (int g = t; g < D / 64; g += blockDim.x) XS[row * (D / 64) + g] = group_sum(xrow + g * 64);
        return;
    }
    float hv[MAXE];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXE; i++) {
        if (i >= E) break;
        const size_t at = row * D + t * E + i;
        float h = bf(H[at]);
        if (R != nullptr) {
            const __nv_bfloat16 hb = __float2bfloat16_rn(h + bf(R[at]));
            H[at] = hb;
            h = bf(hb);
        }
        hv[i] = h;
        ss = fmaf(h, h, ss);
    }
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < 8; i++) total += red[i];
    const float inv = rsqrtf(total / (float)D + eps);
#pragma unroll
    for (int i = 0; i < MAXE; i++) {
        if (i >= E) break;
        const int d = t * E + i;
        const __nv_bfloat16 x = __float2bfloat16_rn(norm_weight<SHIFT>(W[d]) * (hv[i] * inv));
        X[row * D + d] = x;
        xrow[d] = x;
    }
    if (XS == nullptr) return;
    __syncthreads();
    for (int g = t; g < D / 64; g += blockDim.x) XS[row * (D / 64) + g] = group_sum(xrow + g * 64);
}

// bf16(silu(gate) * up) of four values at i (8-byte aligned).
__device__ __forceinline__ uint2 mlp_act4(const __nv_bfloat16* __restrict__ GATE, const __nv_bfloat16* __restrict__ UP, long long i) {
    const uint2 gw = *reinterpret_cast<const uint2*>(GATE + i), uw = *reinterpret_cast<const uint2*>(UP + i);
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gw);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uw);
    uint2 ow;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float gf = bf(gb[j]);
        ob[j] = __float2bfloat16_rn(gf / (1.0f + expf(-gf)) * bf(ub[j]));
    }
    return ow;
}

}  // namespace tf_q35
