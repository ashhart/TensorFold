// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 14 roofline decode HIP kernels (gfx1201, 0 spills).
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;
typedef uint32_t w14_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t w14_u32x2 __attribute__((ext_vector_type(2)));
typedef _Float16 w14_f16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 w14_bf16x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int32_t w14_wave_excl_scan(int32_t v, int lane) {
    int32_t x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up(x, d);
        if (lane >= d) x += up;
    }
    return x - v;
}

__device__ __forceinline__ uint4 w14_nt_u4(const void* p) {
    const w14_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w14_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint2 w14_nt_u2(const void* p) {
    const w14_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const w14_u32x2*>(p));
    return make_uint2(v[0], v[1]);
}

// Wave 14 bucketed MoE sort (E <= 512): 16-wave parallel histogram + exclusive scan + scatter.
__device__ __forceinline__ void w14_bucket_sort_512(
    const int32_t* __restrict__ top_ids, const uint64_t* __restrict__ trellis_ptrs,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ active_experts,
    int32_t* __restrict__ n_active, int32_t total_pairs, int32_t E,
    int32_t* sh_cnt, int32_t* sh_off, int32_t* w_ctot, int32_t* w_atot) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    sh_cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 512) {
        const int32_t e = top_ids[p];
        if (e >= 0 && e < E && trellis_ptrs[e] != 0) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();
    const int32_t c = (tid < E) ? sh_cnt[tid] : 0;
    const int32_t act = (c > 0) ? 1 : 0;
    const int32_t c_w = w14_wave_excl_scan(c, lane);
    const int32_t a_w = w14_wave_excl_scan(act, lane);
    if (lane == 31) {
        w_ctot[w] = c_w + c;
        w_atot[w] = a_w + act;
    }
    __syncthreads();
    int32_t c_base = 0, a_base = 0;
    for (int k = 0; k < w; ++k) {
        c_base += w_ctot[k];
        a_base += w_atot[k];
    }
    const int32_t off = c_base + c_w;
    const int32_t aidx = a_base + a_w;
    if (tid < E) {
        expert_counts[tid] = c;
        expert_offsets[tid] = off;
        sh_off[tid] = off;
        if (c > 0) active_experts[aidx] = tid;
    }
    if (tid == 0) {
        int32_t na = 0;
        for (int k = 0; k < 16; ++k) na += w_atot[k];
        *n_active = na;
    }
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 512) {
        const int32_t e = top_ids[p];
        if (e >= 0 && e < E && trellis_ptrs[e] != 0) {
            const int32_t dst = atomicAdd(&sh_off[e], 1);
            sorted_pairs[dst] = p;
        }
    }
}

__device__ __forceinline__ void w14_zero_region(uint64_t ptr, int64_t bytes, int64_t max16,
                                                int64_t idx, int64_t stride) {
    if (ptr == 0 || bytes <= 0) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(ptr);
    const int64_t n16 = (bytes + 15) >> 4;
    for (int64_t i = idx; i < max16; i += stride) {
        if (i >= n16) return;
        const int64_t off = i << 4;
        if (off + 16 <= bytes) {
            *reinterpret_cast<uint4*>(dst + off) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            for (int64_t k = off; k < bytes; ++k) dst[k] = 0;
        }
    }
}

struct W14Stage {
    uint32_t tw[2][8][48];
    _Float16 sa[2][4][16][24];
};
union __align__(16) W14Smem {
    W14Stage main;
    float epi[16 * 128];
    uint32_t prev;
};

__device__ __forceinline__ void w14_wmma_body(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb, int bi, int Np, int rows, int K, int split_k, W14Smem* smem) {
    constexpr int K2 = 12, TW = 48, S = 4;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15;
    const int ks = blockIdx.y, nkt = K >> 4;
    const int kt0 = (nkt * ks) / split_k, kt1 = (nkt * (ks + 1)) / split_k;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int lr = tid >> 3, lsub = (tid >> 1) & 3, lkh = tid & 1;
    auto load_group = [&](int buf, int kg) {
        if (tid < 128) {
            const int kt = kg + lsub;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (lr < rows && kt < kt1)
                v = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(lr) * K + kt * 16 + 8 * lkh);
            *reinterpret_cast<uint4*>(smem->main.sa[buf][lsub][lr] + 8 * lkh) = v;
        }
    };
    f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if (kt0 < kt1) {
        load_group(0, kt0);
        __syncthreads();
        uint4 pw = make_uint4(0u, 0u, 0u, 0u);
        if (lane < 12) pw = w14_nt_u4(tiles + static_cast<long long>(kt0) * stride_k + wave * TW + lane * 4);
        const int ngroups = (kt1 - kt0 + S - 1) / S;
        for (int g = 0; g < ngroups; ++g) {
            const int cur = g & 1, nxt = cur ^ 1;
            const int kg = kt0 + g * S;
            const int gcount = min(S, kt1 - kg);
            if (g + 1 < ngroups) load_group(nxt, kg + S);
            for (int s = 0; s < gcount; ++s) {
                const int kt = kg + s, tb = s & 1;
                if (lane < 12) reinterpret_cast<uint4*>(smem->main.tw[tb][wave])[lane] = pw;
                if (lane < 12 && kt + 1 < kt1)
                    pw = w14_nt_u4(tiles + static_cast<long long>(kt + 1) * stride_k + wave * TW + lane * 4);
                lds_fence();
                uint32_t own[4];
                ml5_mul24::decode_own_x4<K2>(smem->main.tw[tb][wave], win, own);
                const uint4 av = *reinterpret_cast<const uint4*>(smem->main.sa[cur][s][mr] + 8 * h);
                const w14_f16x8 a = __builtin_bit_cast(w14_f16x8, av);
                const w14_f16x8 b = __builtin_bit_cast(w14_f16x8, make_uint4(own[0], own[1], own[2], own[3]));
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
            }
            __syncthreads();
        }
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

__device__ __forceinline__ void w14_r1_body(
    const __half* xh0, const uint32_t* T0, const __half* svh0, void* y0,
    const __half* xh1, const uint32_t* T1, const __half* svh1, void* y1,
    const __half* xh2, const uint32_t* T2, const __half* svh2, void* y2,
    const __half* xh3, const uint32_t* T3, const __half* svh3, void* y3,
    float* partials, uint32_t* done_cnt, int nb0, int nb1, int nb2, int nb3, int K, int split_k,
    uint32_t* sh_stage, uint32_t* s_prev) {
    constexpr int TW = 48;
    const int bi = blockIdx.x, sk = blockIdx.y, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * 384;
    const long long stride_k = static_cast<long long>(nbp) * 384;
    uint32_t* st = sh_stage + wave * (8 * TW);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    ml5_mul24::strip_1row_x4<12>(tiles, stride_k, kt0, ktn, reinterpret_cast<const _Float16*>(xh), st, lane, acc);
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w && lane < 16) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int idx = t * 16 + lane;
                if (w == 0) red[idx] = acc[t][0]; else red[idx] += acc[t][0];
            }
        }
        __syncthreads();
    }
    const float sc = kMul24Scale * kHadScale * 0.25f;
    if (split_k == 1) {
        if (wave == 0) {
            const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
            float v[4] = {u.x, u.y, u.z, u.w};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, 1, col, v);
        }
        return;
    }
    if (wave == 0) {
        const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
        const long long poff = (static_cast<long long>(bi) * split_k + sk) * 128 + 4 * lane;
        *reinterpret_cast<float4*>(partials + poff) = u;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[bi], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[bi], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (wave == 0) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < split_k; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(partials +
                (static_cast<long long>(bi) * split_k + s) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, 1, col, v);
    }
}

__device__ __forceinline__ uint32_t w14_bf16_pair_i8(uint32_t b0, uint32_t b1) {
    const uint32_t h0 = __float_as_uint(static_cast<float>(static_cast<int8_t>(b0))) >> 16;
    const uint32_t h1 = __float_as_uint(static_cast<float>(static_cast<int8_t>(b1))) >> 16;
    return h0 | (h1 << 16);
}

__device__ __forceinline__ void w14_i8w32_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ x,
    float* __restrict__ y, int rows, int N, int K, uint32_t* sh_w, float* sh_part) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15;
    const int tile = static_cast<int>(blockIdx.x) * 4 + (wave >> 1);
    const int ks = wave & 1;
    const int nbase = tile * 16;
    const int n = nbase + mr;
    const int ngroups = K >> 5, ghalf = ngroups >> 1;
    const int g0 = ks * ghalf, g1 = (ks == 0) ? ghalf : ngroups;
    const bool n_ok = n < N;
    const bool m_ok = mr < rows;
    const int r_ld = lane >> 2, c_ld = lane & 3;
    uint32_t* sw = sh_w + wave * (16 * 17);
    f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = g0; g < g1; g += 2) {
        const bool has_g1 = (g + 1) < g1;
        const int64_t koff = static_cast<int64_t>(g) * 32 + c_ld * 16;
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int lr = rb * 8 + r_ld;
            const int gn = nbase + lr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gn < N && (c_ld < 2 || has_g1)) v = w14_nt_u4(w + static_cast<int64_t>(gn) * K + koff);
            uint32_t* dst = sw + lr * 17 + c_ld * 4;
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        lds_fence();
#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int cg = g + sg;
            if (cg >= g1) break;
            const uint16_t scb = n_ok ? scales[static_cast<int64_t>(n) * ngroups + cg] : 0;
            const float sc = __half2float(__builtin_bit_cast(__half, scb));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = 2 * cg + sub;
                uint4 av = make_uint4(0u, 0u, 0u, 0u);
                if (m_ok) av = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(mr) * K + kt * 16 + 8 * h);
                const uint32_t* src = sw + mr * 17 + sg * 8 + sub * 4 + h * 2;
                const uint32_t w0 = src[0], w1 = src[1];
                const uint32_t p0 = w14_bf16_pair_i8(w0 & 0xffu, (w0 >> 8) & 0xffu);
                const uint32_t p1 = w14_bf16_pair_i8((w0 >> 16) & 0xffu, w0 >> 24);
                const uint32_t p2 = w14_bf16_pair_i8(w1 & 0xffu, (w1 >> 8) & 0xffu);
                const uint32_t p3 = w14_bf16_pair_i8((w1 >> 16) & 0xffu, w1 >> 24);
                const w14_bf16x8 a = __builtin_bit_cast(w14_bf16x8, av);
                const w14_bf16x8 b = __builtin_bit_cast(w14_bf16x8, make_uint4(p0, p1, p2, p3));
                const f32x8 tmp = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a, b, f32x8{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = fmaf(tmp[e], sc, acc[e]);
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
    __syncthreads();
    if (ks == 1) {
        float* dst = sh_part + (wave >> 1) * 256 + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = acc[e];
    }
    __syncthreads();
    if (ks == 0) {
        const int col = nbase + mr;
        if (col < N) {
            const float* src = sh_part + (wave >> 1) * 256 + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 8 * h + e;
                if (row < rows) y[static_cast<int64_t>(row) * N + col] = acc[e] + src[e];
            }
        }
    }
}
}  // namespace

extern "C" {
__global__ void __launch_bounds__(512) tf_ml5_w14_moe_bucket_sort_512(
    const int32_t* __restrict__ top_ids, const uint64_t* __restrict__ trellis_ptrs,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ active_experts,
    int32_t* __restrict__ n_active, int32_t total_pairs, int32_t E) {
    if (E <= 0 || E > 512) return;
    __shared__ int32_t sh_cnt[512], sh_off[512], w_ctot[16], w_atot[16];
    w14_bucket_sort_512(top_ids, trellis_ptrs, expert_counts, expert_offsets, sorted_pairs, active_experts,
                        n_active, total_pairs, E, sh_cnt, sh_off, w_ctot, w_atot);
}

__global__ void __launch_bounds__(256) tf_ml5_w14_reset_gdp_slot(
    const uint64_t* __restrict__ ptr_tbl, int32_t n_gdp, int32_t s_elems, int32_t q_elems,
    int32_t k_elems, int32_t v_elems) {
    const int gi = static_cast<int>(blockIdx.y);
    if (gi >= n_gdp) return;
    const uint64_t* p = ptr_tbl + static_cast<long long>(gi) * 4;
    const int64_t bytes[4] = {static_cast<int64_t>(s_elems) * 4, static_cast<int64_t>(q_elems) * 2,
                              static_cast<int64_t>(k_elems) * 2, static_cast<int64_t>(v_elems) * 2};
    int64_t max16 = 0;
    for (int b = 0; b < 4; ++b) {
        const int64_t n16 = (bytes[b] + 15) >> 4;
        if (n16 > max16) max16 = n16;
    }
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int b = 0; b < 4; ++b)
        w14_zero_region(p[b], bytes[b], max16, idx, stride);
}

__global__ void __launch_bounds__(256, 2) tf_ml5_w14_dense_r16_fp16_wmma_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    if (rows <= 0 || rows > 16) return;
    __shared__ __align__(16) W14Smem smem;
    const int nb = blockIdx.x;
    w14_wmma_body(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, nb, nb, N, rows, K,
                  split_k, &smem);
}

__global__ void __launch_bounds__(256, 2) tf_ml5_w14_dense_multi4_r16_fp16_wmma_k12_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = blockIdx.x, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total || rows <= 0 || rows > 16) return;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    __shared__ __align__(16) W14Smem smem;
    w14_wmma_body(xh, T, static_cast<long long>(nbp) * 384, 384, svh, y, partials, done_cnt, 1,
                  nb, bi, nbp * 128, rows, K, split_k, &smem);
}

__global__ void __launch_bounds__(128) tf_ml5_w14_dense_multi4_r1_k12_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    if (rows != 1) return;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ uint32_t s_prev;
    w14_r1_body(xh0, T0, svh0, y0, xh1, T1, svh1, y1, xh2, T2, svh2, y2, xh3, T3, svh3, y3,
                partials, done_cnt, nb0, nb1, nb2, nb3, K, split_k, &sh_stage[0][0], &s_prev);
}

__global__ void __launch_bounds__(256, 2) tf_ml5_w14_i8w32_lmhead_wmma(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ x_bf16, float* __restrict__ y_f32,
    int32_t rows, int32_t N, int32_t K) {
    if (rows <= 0 || rows > 16 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    __shared__ __align__(16) union {
        uint32_t w[8 * 16 * 17];
        float part[4 * 256];
    } sh;
    w14_i8w32_body(w, scales_f16, x_bf16, y_f32, rows, N, K, sh.w, sh.part);
}

__global__ void __launch_bounds__(256, 2) tf_ml5_w14_bf16_gemm_wmma_r16(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, void* __restrict__ y,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    if (rows <= 0 || rows > 16 || N <= 0 || K <= 0 || (K & 15) != 0) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, nbase = static_cast<int>(blockIdx.x) * 16;
    const int nkt = K >> 4, kt0 = (nkt * wave) / 8, kt1 = (nkt * (wave + 1)) / 8;
    const int r_ld = lane >> 1, c_ld = lane & 1;
    __shared__ __align__(16) union {
        uint16_t w[8 * 16 * 24];
        float part[8 * 256];
    } sh;
    uint16_t* sw = sh.w + wave * (16 * 24);
    f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int kt = kt0; kt < kt1; ++kt) {
        const int gn = nbase + r_ld;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (gn < N) wv = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(gn) * K + kt * 16 + c_ld * 8);
        *reinterpret_cast<uint4*>(sw + r_ld * 24 + c_ld * 8) = wv;
        lds_fence();
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (mr < rows) av = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(mr) * K + kt * 16 + h * 8);
        const uint4 bv = *reinterpret_cast<const uint4*>(sw + mr * 24 + h * 8);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            __builtin_bit_cast(w14_bf16x8, av), __builtin_bit_cast(w14_bf16x8, bv), acc);
        __builtin_amdgcn_wave_barrier();
    }
    __syncthreads();
    float* dst = sh.part + wave * 256 + lane * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) dst[e] = acc[e];
    __syncthreads();
    if (wave == 0) {
        const int col = nbase + mr;
        if (col < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 8 * h + e;
                if (row < rows) {
                    float s = acc[e];
#pragma unroll
                    for (int ww = 1; ww < 8; ++ww) s += sh.part[ww * 256 + lane * 8 + e];
                    const int64_t idx = static_cast<int64_t>(row) * N + col;
                    if (y_dtype == 2) reinterpret_cast<float*>(y)[idx] = s;
                    else reinterpret_cast<uint16_t*>(y)[idx] = f32_to_bf16_rn(s);
                }
            }
        }
    }
}
}  // extern "C"
