// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 13 FP16 WMMA batch decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;
typedef uint32_t w13_u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 w13_f16x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 w13_nt_u4(const void* p) {
    const w13_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w13_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
struct W13Stage {
    uint32_t tw[2][8][48];
    _Float16 sa[2][16][24];
};
union __align__(16) W13Smem {
    W13Stage main;
    float epi[16 * 128];
    uint32_t prev;
};
__device__ __forceinline__ void w13_wmma_body(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb, int bi, int Np, int rows, int K, int split_k, W13Smem* smem) {
    constexpr int K2 = 12, TW = 48;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15;
    const int ks = blockIdx.y, nkt = K >> 4;
    const int kt0 = (nkt * ks) / split_k, kt1 = (nkt * (ks + 1)) / split_k;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    const ml5_mul24::Mul24Win<K2> win(lane);
    auto load_stage = [&](int buf, int kt) {
        if (lane < 12) {
            const uint32_t* tp = tiles + static_cast<long long>(kt) * stride_k + wave * TW;
            reinterpret_cast<uint4*>(smem->main.tw[buf][wave])[lane] = w13_nt_u4(tp + lane * 4);
        }
        if (tid < 32) {
            const int lr = tid >> 1, lkh = tid & 1;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (lr < rows)
                v = *reinterpret_cast<const uint4*>(
                    xh + static_cast<size_t>(lr) * K + kt * 16 + 8 * lkh);
            *reinterpret_cast<uint4*>(smem->main.sa[buf][lr] + 8 * lkh) = v;
        }
    };
    f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if (kt0 < kt1) {
        load_stage(0, kt0);
        __syncthreads();
    }
    for (int kt = kt0; kt < kt1; ++kt) {
        const int cur = (kt - kt0) & 1, nxt = cur ^ 1;
        if (kt + 1 < kt1) load_stage(nxt, kt + 1);
        uint32_t own[4];
        ml5_mul24::decode_own_x4<K2>(smem->main.tw[cur][wave], win, own);
        const uint4 bv = make_uint4(own[0], own[1], own[2], own[3]);
        const w13_f16x8 b = __builtin_bit_cast(w13_f16x8, bv);
        const uint4 av = *reinterpret_cast<const uint4*>(smem->main.sa[cur][mr] + 8 * h);
        const w13_f16x8 a = __builtin_bit_cast(w13_f16x8, av);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        __syncthreads();
    }
    const int c_in = wave * 16 + mr;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int row = 8 * h + rr;
        if (row < rows) smem->epi[row * 128 + c_in] = acc[rr];
    }
    __syncthreads();
    const float sc = kMul24Scale * kHadScale * 0.25f;
    const int col = nb * 128 + 4 * lane;
    if (split_k == 1) {
        for (int r = wave; r < rows; r += 8) {
            const float4 u = *reinterpret_cast<const float4*>(smem->epi + r * 128 + 4 * lane);
            float v[4] = {u.x, u.y, u.z, u.w};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, y_dtype, static_cast<long long>(r) * Np + col, v);
        }
        return;
    }
    for (int r = wave; r < rows; r += 8) {
        const float4 u = *reinterpret_cast<const float4*>(smem->epi + r * 128 + 4 * lane);
        *reinterpret_cast<float4*>(partials +
            ((static_cast<long long>(bi) * split_k + ks) * rows + r) * 128 + 4 * lane) = u;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        smem->prev = __hip_atomic_fetch_add(&done_cnt[bi], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (smem->prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[bi], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (int r = wave; r < rows; r += 8) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < split_k; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(partials +
                ((static_cast<long long>(bi) * split_k + s) * rows + r) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, static_cast<long long>(r) * Np + col, v);
    }
}
}  // namespace

extern "C" {
__global__ void __launch_bounds__(256, 2) tf_ml5_w13_dense_r16_fp16_wmma_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    if (rows <= 0 || rows > 16) return;
    __shared__ __align__(16) W13Smem smem;
    const int nb = blockIdx.x;
    w13_wmma_body(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, nb, nb, N, rows, K, split_k, &smem);
}
__global__ void __launch_bounds__(256, 2) tf_ml5_w13_dense_multi4_r16_fp16_wmma_k12_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0,
    const __half* __restrict__ svh0, void* __restrict__ y0,
    const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1,
    const __half* __restrict__ xh2, const uint32_t* __restrict__ T2,
    const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3,
    const __half* __restrict__ svh3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = blockIdx.x, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total || rows <= 0 || rows > 16) return;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { xh = xh2; T = T2; svh = svh2; y = y2; nb = bi - nb0 - nb1; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    __shared__ __align__(16) W13Smem smem;
    w13_wmma_body(xh, T, static_cast<long long>(nbp) * 384, 384, svh, y, partials, done_cnt, 1,
                  nb, bi, nbp * 128, rows, K, split_k, &smem);
}
}  // extern "C"
