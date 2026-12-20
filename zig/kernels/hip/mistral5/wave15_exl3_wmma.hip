// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 15A EXL3 dense & small-M WMMA kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef uint32_t w15_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t w15_u32x2 __attribute__((ext_vector_type(2)));
typedef _Float16 w15_f16x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 w15_nt_u4(const void* p) {
    const w15_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w15_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ f32x8 w15_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w15_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }

__device__ __forceinline__ f32x8 w15_wmma_fp8(i32x2 a, i32x2 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float w15_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint32_t w15_pack_fp8_4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
}

__device__ __forceinline__ int w15_opaque_i32(int x) {
    asm volatile("" : "+v"(x));
    return x;
}

// 128-bit NT load strip for M=1 EXL3 MUL24 K2=12 with optional fused BF16->suh->fwht128 rotation per 128-block.
__device__ __forceinline__ void w15_strip_1row_k12_nt4(
    const uint32_t* __restrict__ tiles, long long stride_k, int kb0, int kb1,
    const uint16_t* __restrict__ x_bf16, const __half* __restrict__ suh, const __half* __restrict__ xh_pre,
    uint32_t* st, _Float16* sh_x, int lane, float (&s)[8]) {
    constexpr int K2 = 12, TW = 48;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    uint4* st4 = reinterpret_cast<uint4*>(st);
    const bool fuse_rot = (xh_pre == nullptr);
    for (int kb = kb0; kb < kb1; ++kb) {
        if (fuse_rot) {
            const int col = kb * 128 + 4 * lane;
            float v[4];
            load_bf16_4(x_bf16 + col, v);
            if (suh != nullptr) {
                float sv[4];
                load_f16_4(suh + col, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sv[j];
            }
            fwht128(v, lane);
            uint16_t* xd = reinterpret_cast<uint16_t*>(sh_x) + 4 * lane;
            const __half2 h0 = __float22half2_rn(make_float2(v[0] * kHadScale, v[1] * kHadScale));
            const __half2 h1 = __float22half2_rn(make_float2(v[2] * kHadScale, v[3] * kHadScale));
            *reinterpret_cast<uint2*>(xd) = make_uint2(__builtin_bit_cast(uint32_t, h0),
                                                       __builtin_bit_cast(uint32_t, h1));
            lds_fence();
        }
        const int kt_base = kb * 8;
        const uint32_t* p0 = tiles + static_cast<long long>(kt_base) * stride_k;
        uint4 pf0 = w15_nt_u4(p0 + lane * 4);
        uint4 pf1 = w15_nt_u4(p0 + (32 + lane) * 4);
        uint4 pf2 = w15_nt_u4(p0 + (64 + lane) * 4);
#pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            st4[lane] = pf0;
            st4[32 + lane] = pf1;
            st4[64 + lane] = pf2;
            const uint4 xv = fuse_rot
                ? *reinterpret_cast<const uint4*>(sh_x + sub * 16 + 8 * h)
                : *reinterpret_cast<const uint4*>(xh_pre + (kt_base + sub) * 16 + 8 * h);
            if (sub + 1 < 8) {
                const uint32_t* pn = tiles + static_cast<long long>(kt_base + sub + 1) * stride_k;
                pf0 = w15_nt_u4(pn + lane * 4);
                pf1 = w15_nt_u4(pn + (32 + lane) * 4);
                pf2 = w15_nt_u4(pn + (64 + lane) * 4);
            }
            lds_fence();
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t own[4];
                ml5_mul24::decode_own_x4<K2>(st + t * TW, win, own);
                float a = dot2(own[0], xv.x, s[t]);
                a = dot2(own[1], xv.y, a);
                a = dot2(own[2], xv.z, a);
                s[t] = dot2(own[3], xv.w, a);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}

struct W15StageR32 {
    uint32_t tw[2][8][48];
    _Float16 sa[2][2][32][24];
};
union __align__(16) W15SmemR32 {
    W15StageR32 main;
    float epi[16 * 128];
    uint32_t prev;
};

// Native gfx1201 FP16 WMMA for EXL3 MUL24 K2=12 across rows=2..32 (1 tile for <=16, 2 tiles for 17..32).
__device__ __forceinline__ void w15_wmma_r32_body(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb, int bi, int Np, int rows, int K, int split_k, W15SmemR32* smem) {
    constexpr int K2 = 12, TW = 48, S = 2;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15;
    const int ks = blockIdx.y, nkt = K >> 4;
    const int kt0 = (nkt * ks) / split_k, kt1 = (nkt * (ks + 1)) / split_k;
    const bool two_tiles = (rows > 16);
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int lr = tid >> 2, lsub = (tid >> 1) & 1, lkh = tid & 1;
    auto load_group = [&](int buf, int kg) {
        if (tid < 128) {
            const int kt = kg + lsub;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (lr < rows && kt < kt1)
                v = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(lr) * K + kt * 16 + 8 * lkh);
            *reinterpret_cast<uint4*>(smem->main.sa[buf][lsub][lr] + 8 * lkh) = v;
        }
    };
    f32x8 acc0 = w15_zf(), acc1 = w15_zf();
    if (kt0 < kt1) {
        load_group(0, kt0);
        __syncthreads();
        uint4 pw = make_uint4(0u, 0u, 0u, 0u);
        if (lane < 12) pw = w15_nt_u4(tiles + static_cast<long long>(kt0) * stride_k + wave * TW + lane * 4);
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
                    pw = w15_nt_u4(tiles + static_cast<long long>(kt + 1) * stride_k + wave * TW + lane * 4);
                lds_fence();
                uint32_t own[4];
                ml5_mul24::decode_own_x4<K2>(smem->main.tw[tb][wave], win, own);
                const w15_f16x8 b = __builtin_bit_cast(w15_f16x8, make_uint4(own[0], own[1], own[2], own[3]));
                const uint4 av0 = *reinterpret_cast<const uint4*>(smem->main.sa[cur][s][mr] + 8 * h);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(w15_f16x8, av0), b, acc0);
                if (two_tiles) {
                    const uint4 av1 = *reinterpret_cast<const uint4*>(smem->main.sa[cur][s][16 + mr] + 8 * h);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(w15_f16x8, av1), b, acc1);
                }
            }
            __syncthreads();
        }
    }
    const int c_in = wave * 16 + mr;
    const float sc = kMul24Scale * kHadScale * 0.25f;
    const int col = nb * 128 + 4 * lane;
    const int nmt = two_tiles ? 2 : 1;
    for (int mt = 0; mt < nmt; ++mt) {
        const int rbase = mt * 16;
        const int rlim = min(16, rows - rbase);
        const f32x8& ac = (mt == 0) ? acc0 : acc1;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int rl = 8 * h + rr;
            if (rl < rlim) smem->epi[rl * 128 + c_in] = ac[rr];
        }
        __syncthreads();
        if (split_k == 1) {
            for (int r = wave; r < rlim; r += 8) {
                const float4 u = *reinterpret_cast<const float4*>(smem->epi + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, y_dtype, static_cast<long long>(rbase + r) * Np + col, v);
            }
        } else {
            for (int r = wave; r < rlim; r += 8) {
                const float4 u = *reinterpret_cast<const float4*>(smem->epi + r * 128 + 4 * lane);
                *reinterpret_cast<float4*>(partials +
                    ((static_cast<long long>(bi) * split_k + ks) * rows + (rbase + r)) * 128 + 4 * lane) = u;
            }
        }
        __syncthreads();
    }
    if (split_k == 1) return;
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

// M=1 EXL3 MUL24 K2=12 GEMV with uint4 NT loads and optional fused BF16->suh->fwht128 rotation.
__global__ void __launch_bounds__(128) tf_ml5_w15_exl3_dense_r1_k12_sk(
    const uint16_t* __restrict__ x_bf16, const __half* __restrict__ suh, const __half* __restrict__ xh_pre,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t y_dtype, int32_t N, int32_t K, int32_t split_k) {
    constexpr int TW = 48;
    const int nb = blockIdx.x, sk = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nkb = K >> 7;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kb0 = (nkb * gw) / tw, kb1 = (nkb * (gw + 1)) / tw;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ __align__(16) _Float16 sh_x[4][128];
    __shared__ uint32_t s_prev;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (kb0 < kb1) {
        w15_strip_1row_k12_nt4(tiles, static_cast<long long>(stride_k), kb0, kb1,
                               x_bf16, suh, xh_pre, sh_stage[wave], sh_x[wave], lane, s);
    }
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = s[t] + partner(s[t]);
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w && lane < 16) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int idx = t * 16 + lane;
                if (w == 0) red[idx] = acc[t]; else red[idx] += acc[t];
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
            store_out4(y, y_dtype, col, v);
        }
        return;
    }
    if (wave == 0) {
        const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
        *reinterpret_cast<float4*>(partials + (static_cast<long long>(nb) * split_k + sk) * 128 + 4 * lane) = u;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        s_prev = __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (wave == 0) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < split_k; ++i) {
            const float4 q = *reinterpret_cast<const float4*>(partials + (static_cast<long long>(nb) * split_k + i) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, col, v);
    }
}

// Rotates 1..32 BF16 rows into up to 4 separate suh-rotated FP16 buffers for fused QKV/QKVG WMMA.
__global__ void __launch_bounds__(128) tf_ml5_w15_exl3_rot_in_multi4_r32(
    const uint16_t* __restrict__ x, const __half* __restrict__ s0, const __half* __restrict__ s1,
    const __half* __restrict__ s2, const __half* __restrict__ s3, __half* __restrict__ h0,
    __half* __restrict__ h1, __half* __restrict__ h2, __half* __restrict__ h3,
    int32_t rows, int32_t K, int32_t cnt) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = static_cast<int>(blockIdx.x) * 4 + wave;
    const int r = static_cast<int>(blockIdx.y);
    if (kb >= (K >> 7) || r >= rows) return;
    const int col = kb * 128 + 4 * lane;
    const size_t off = static_cast<size_t>(r) * K + col;
    float xb[4];
    load_bf16_4(x + off, xb);
    const __half* suhs[4] = {s0, s1, s2, s3};
    __half* dsts[4] = {h0, h1, h2, h3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= cnt) break;
        float v[4] = {xb[0], xb[1], xb[2], xb[3]};
        if (suhs[i] != nullptr) {
            float sv[4];
            load_f16_4(suhs[i] + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
        const __half2 p0 = __float22half2_rn(make_float2(v[0] * kHadScale, v[1] * kHadScale));
        const __half2 p1 = __float22half2_rn(make_float2(v[2] * kHadScale, v[3] * kHadScale));
        *reinterpret_cast<uint2*>(dsts[i] + off) = make_uint2(__builtin_bit_cast(uint32_t, p0),
                                                              __builtin_bit_cast(uint32_t, p1));
    }
}

__global__ void __launch_bounds__(256, 2) tf_ml5_w15_exl3_dense_wmma_r32_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    if (rows <= 0 || rows > 32) return;
    __shared__ __align__(16) W15SmemR32 smem;
    const int nb = blockIdx.x;
    w15_wmma_r32_body(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, nb, nb, N, rows, K, split_k, &smem);
}

__global__ void __launch_bounds__(256, 2) tf_ml5_w15_exl3_multi4_wmma_r32_k12_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0, void* __restrict__ y0,
    const __half* __restrict__ xh1, const uint32_t* __restrict__ T1, const __half* __restrict__ svh1, void* __restrict__ y1,
    const __half* __restrict__ xh2, const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = blockIdx.x, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total || rows <= 0 || rows > 32) return;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    __shared__ __align__(16) W15SmemR32 smem;
    w15_wmma_r32_body(xh, T, static_cast<long long>(nbp) * 384, 384, svh, y, partials, done_cnt, 1,
                      nb, bi, nbp * 128, rows, K, split_k, &smem);
}

// Bucketed EXL3 MUL24 K2=6 W1 FP16 WMMA for M=2..32 (reads trellis ONCE per 16 tokens, fuses relu2+w2_suh+fwht128).
__global__ void __launch_bounds__(256, 2) tf_ml5_w15_exl3_moe_w1_wmma_k6_m32(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const __half* __restrict__ w1_svh, const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, __half* __restrict__ inter_rot_out,
    int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, nkt = K >> 4;
    const int na = *n_active;
    const long long stride_k = static_cast<long long>(N >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    __shared__ __align__(16) union {
        struct { uint32_t tw[2][8][TW]; _Float16 sa[2][16][24]; } main;
        float epi[16 * 128];
    } smem;
    __shared__ int32_t sh_pairs[16];
    const int col = nb * 128 + 4 * lane;
    const float sc = kMul24Scale * 0.25f * kHadScale;
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        const long long ecol = static_cast<long long>(e) * N + col;
        for (int m0 = 0; m0 < cnt; m0 += 16) {
            const int rem = min(16, cnt - m0);
            if (tid < 16) sh_pairs[tid] = (tid < rem) ? sorted_pairs[off + m0 + tid] : -1;
            __syncthreads();
            auto load_a = [&](int buf, int kt) {
                if (tid < 32) {
                    const int lr = tid >> 1, lkh = tid & 1, p = sh_pairs[lr];
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (p >= 0 && kt < nkt)
                        v = *reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(p) * K + kt * 16 + 8 * lkh);
                    *reinterpret_cast<uint4*>(smem.main.sa[buf][lr] + 8 * lkh) = v;
                }
            };
            f32x8 acc = w15_zf();
            if (nkt > 0) {
                load_a(0, 0);
                if (lane < K2) reinterpret_cast<uint4*>(smem.main.tw[0][wave])[lane] = w15_nt_u4(Tb + wave * TW + lane * 4);
                __syncthreads();
                for (int kt = 0; kt < nkt; ++kt) {
                    const int cur = kt & 1, nxt = cur ^ 1;
                    if (kt + 1 < nkt) {
                        load_a(nxt, kt + 1);
                        if (lane < K2)
                            reinterpret_cast<uint4*>(smem.main.tw[nxt][wave])[lane] =
                                w15_nt_u4(Tb + static_cast<long long>(kt + 1) * stride_k + wave * TW + lane * 4);
                    }
                    uint32_t own[4];
                    ml5_mul24::decode_own_x4<K2>(smem.main.tw[cur][wave], win, own);
                    const w15_f16x8 b = __builtin_bit_cast(w15_f16x8, make_uint4(own[0], own[1], own[2], own[3]));
                    const uint4 av = *reinterpret_cast<const uint4*>(smem.main.sa[cur][mr] + 8 * h);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(w15_f16x8, av), b, acc);
                    __syncthreads();
                }
            }
            const int c_in = wave * 16 + mr;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int rl = 8 * h + rr;
                if (rl < rem) smem.epi[rl * 128 + c_in] = acc[rr];
            }
            __syncthreads();
            for (int r = wave; r < rem; r += 8) {
                const float4 u = *reinterpret_cast<const float4*>(smem.epi + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
                float rv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
                    const uint16_t bits = f32_to_bf16_rn(clamped_relu2(v[j] * sc * sv, clamp_scale, inv_clamp_scale));
                    float xv = bf16_to_f32(bits);
                    if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]);
                    rv[j] = xv;
                }
                fwht128(rv, lane);
                const long long oidx = static_cast<long long>(sh_pairs[r]) * N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) inter_rot_out[oidx + j] = __float2half_rn(opaque(rv[j] * kHadScale));
            }
            __syncthreads();
        }
    }
}

// Bucketed EXL3 MUL24 K2=7 W2 FP16 WMMA for M=2..32 with split-K.
__global__ void __launch_bounds__(256, 2) tf_ml5_w15_exl3_moe_w2_wmma_k7_m32(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const float* __restrict__ top_weights, const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    int32_t N, int32_t K, int32_t split_k) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int nb = blockIdx.x, ks = blockIdx.z, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, na = *n_active;
    const int nkt = K >> 4;
    const int kt0 = (nkt * ks) / split_k, kt1 = (nkt * (ks + 1)) / split_k;
    const long long stride_k = static_cast<long long>(N >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    __shared__ __align__(16) union {
        struct { uint32_t tw[2][8][TW]; _Float16 sa[2][16][24]; } main;
        float epi[16 * 128];
    } smem;
    __shared__ int32_t sh_pairs[16];
    const int col = nb * 128 + 4 * lane;
    const float sc = kMul24Scale * 0.25f * kHadScale;
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        const long long ecol = static_cast<long long>(e) * N + col;
        for (int m0 = 0; m0 < cnt; m0 += 16) {
            const int rem = min(16, cnt - m0);
            if (tid < 16) sh_pairs[tid] = (tid < rem) ? sorted_pairs[off + m0 + tid] : -1;
            __syncthreads();
            auto load_a = [&](int buf, int kt) {
                if (tid < 32) {
                    const int lr = tid >> 1, lkh = tid & 1, p = sh_pairs[lr];
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (p >= 0 && kt < kt1)
                        v = *reinterpret_cast<const uint4*>(inter_rot + static_cast<size_t>(p) * K + kt * 16 + 8 * lkh);
                    *reinterpret_cast<uint4*>(smem.main.sa[buf][lr] + 8 * lkh) = v;
                }
            };
            f32x8 acc = w15_zf();
            if (kt0 < kt1) {
                load_a(0, kt0);
                if (lane < K2)
                    reinterpret_cast<uint4*>(smem.main.tw[0][wave])[lane] =
                        w15_nt_u4(Tb + static_cast<long long>(kt0) * stride_k + wave * TW + lane * 4);
                __syncthreads();
                for (int kt = kt0; kt < kt1; ++kt) {
                    const int cur = (kt - kt0) & 1, nxt = cur ^ 1;
                    if (kt + 1 < kt1) {
                        load_a(nxt, kt + 1);
                        if (lane < K2)
                            reinterpret_cast<uint4*>(smem.main.tw[nxt][wave])[lane] =
                                w15_nt_u4(Tb + static_cast<long long>(kt + 1) * stride_k + wave * TW + lane * 4);
                    }
                    uint32_t own[4];
                    ml5_mul24::decode_own_x4<K2>(smem.main.tw[cur][wave], win, own);
                    const w15_f16x8 b = __builtin_bit_cast(w15_f16x8, make_uint4(own[0], own[1], own[2], own[3]));
                    const uint4 av = *reinterpret_cast<const uint4*>(smem.main.sa[cur][mr] + 8 * h);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(w15_f16x8, av), b, acc);
                    __syncthreads();
                }
            }
            const int c_in = wave * 16 + mr;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int rl = 8 * h + rr;
                if (rl < rem) smem.epi[rl * 128 + c_in] = acc[rr];
            }
            __syncthreads();
            for (int r = wave; r < rem; r += 8) {
                const float4 u = *reinterpret_cast<const float4*>(smem.epi + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
                const int pair = sh_pairs[r];
                const float wt = top_weights[pair];
                float a4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[ecol + j]) : 1.0f;
                    a4[j] = wt * (v[j] * sc * sv);
                }
                const long long out_off = (static_cast<long long>(pair) * split_k + ks) * N + col;
                *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{a4[0], a4[1], a4[2], a4[3]};
            }
            __syncthreads();
        }
    }
}

}  // extern "C"
