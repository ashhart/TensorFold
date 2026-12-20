// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 11 decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;
typedef uint32_t w11_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 w11_nt_u4(const void* p) {
    const w11_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w11_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint16_t w11_nt_u16(const uint16_t* p) {
    return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ float w11_dot_i8_bf16_4(uint32_t wv, uint32_t x0, uint32_t x1) {
    float d = static_cast<float>(static_cast<int8_t>(wv & 0xffu)) * bf16_to_f32(static_cast<uint16_t>(x0 & 0xffffu));
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(x0 >> 16)), d);
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(x1 & 0xffffu)), d);
    return fmaf(static_cast<float>(static_cast<int8_t>(wv >> 24)), bf16_to_f32(static_cast<uint16_t>(x1 >> 16)), d);
}
__device__ __forceinline__ float w11_dot_i8_bf16_16(uint4 wv, uint4 xa, uint4 xb) {
    float d = w11_dot_i8_bf16_4(wv.x, xa.x, xa.y);
    d += w11_dot_i8_bf16_4(wv.y, xa.z, xa.w);
    d += w11_dot_i8_bf16_4(wv.z, xb.x, xb.y);
    d += w11_dot_i8_bf16_4(wv.w, xb.z, xb.w);
    return d;
}
template <int K2>
__device__ __forceinline__ void w11_group_dot_k(const uint32_t* st, const ml5_mul24::Mul24Win<K2>& win,
                                                const uint4 (&xv)[4], int amask, float (&s)[8][4]) {
    constexpr int TW = 4 * K2;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t own[4];
        ml5_mul24::decode_own_x4<K2>(st + t * TW, win, own);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (amask & (1 << m)) {
                float a = dot2(own[0], xv[m].x, s[t][m]);
                a = dot2(own[1], xv[m].y, a);
                a = dot2(own[2], xv[m].z, a);
                s[t][m] = dot2(own[3], xv[m].w, a);
            }
        }
    }
}
template <bool R4>
__device__ __forceinline__ void w11_dense12_body(
    const __half* xh, const uint32_t* T, int64_t stride_k, int64_t stride_nb, const __half* svh,
    void* y, float* partials, uint32_t* done_cnt, int y_dtype, int rows, int N, int K, int split_k,
    uint32_t* sh_stage, uint4* sh_x, uint32_t* s_prev) {
    constexpr int TW = 48;
    const _Float16* xh16 = reinterpret_cast<const _Float16*>(xh);
    const int nb = blockIdx.x, sk = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    uint32_t* st = sh_stage + wave * (8 * TW);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (!R4) {
        ml5_mul24::strip_1row_x4<12>(tiles, static_cast<long long>(stride_k), kt0, ktn, xh16, st, lane, acc);
    } else {
        const int ar = min(lane >> 1, rows - 1);
        ml5_mul24::strip_rows_part_x4<12, 4, 8, 0>(tiles, static_cast<long long>(stride_k), kt0, ktn,
            xh16 + static_cast<size_t>(ar) * K, rows, st, sh_x + wave * 32, lane, acc);
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w) {
            if constexpr (!R4) {
                if (lane < 16) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int idx = t * 16 + lane;
                        if (w == 0) red[idx] = acc[t][0]; else red[idx] += acc[t][0];
                    }
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int rr = 2 * i + (lane >> 4);
                        if (rr < rows) {
                            const int idx = rr * 128 + t * 16 + (lane & 15);
                            if (w == 0) red[idx] = acc[t][i]; else red[idx] += acc[t][i];
                        }
                    }
            }
        }
        __syncthreads();
    }
    const float sc = kMul24Scale * kHadScale * 0.25f;
    if (split_k == 1) {
        if constexpr (!R4) {
            if (wave == 0) {
                const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, y_dtype, col, v);
            }
        } else {
            for (int r = wave; r < rows; r += 4) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, y_dtype, static_cast<long long>(r) * N + col, v);
            }
        }
        return;
    }
    if constexpr (!R4) {
        if (wave == 0) {
            const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
            const long long poff = (static_cast<long long>(nb) * split_k + sk) * rows * 128 + 4 * lane;
            *reinterpret_cast<float4*>(partials + poff) = u;
        }
    } else {
        for (int r = wave; r < rows; r += 4) {
            const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
            *reinterpret_cast<float4*>(partials +
                ((static_cast<long long>(nb) * split_k + sk) * rows + r) * 128 + 4 * lane) = u;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if constexpr (!R4) {
        if (wave == 0) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}; for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    (static_cast<long long>(nb) * split_k + s) * rows * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, y_dtype, col, v);
        }
    } else {
        for (int r = wave; r < rows; r += 4) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}; for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    ((static_cast<long long>(nb) * split_k + s) * rows + r) * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, y_dtype, static_cast<long long>(r) * N + col, v);
        }
    }
}
__device__ __forceinline__ void w11_multi4_r4_body(
    const __half* xh0, const uint32_t* T0, const __half* svh0, void* y0, const __half* xh1, const uint32_t* T1,
    const __half* svh1, void* y1, const __half* xh2, const uint32_t* T2, const __half* svh2, void* y2,
    const __half* xh3, const uint32_t* T3, const __half* svh3, void* y3, float* partials, uint32_t* done_cnt,
    int nb0, int nb1, int nb2, int nb3, int rows, int K, int split_k,
    uint32_t* sh_stage, uint4* sh_x, uint32_t* s_prev) {
    constexpr int TW = 48;
    const int bi = blockIdx.x, sk = blockIdx.y, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total || rows <= 0 || rows > 4) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    const int Np = nbp * 128;
    const long long stride_k = static_cast<long long>(nbp) * 384;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * 384;
    uint32_t* st = sh_stage + wave * (8 * TW);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    const int ar = min(lane >> 1, rows - 1);
    ml5_mul24::strip_rows_part_x4<12, 4, 8, 0>(tiles, stride_k, kt0, ktn,
        reinterpret_cast<const _Float16*>(xh) + static_cast<size_t>(ar) * K, rows, st, sh_x + wave * 32, lane, acc);
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w) {
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = 2 * i + (lane >> 4);
                    if (rr < rows) {
                        const int idx = rr * 128 + t * 16 + (lane & 15);
                        if (w == 0) red[idx] = acc[t][i]; else red[idx] += acc[t][i];
                    }
                }
        }
        __syncthreads();
    }
    const float sc = kMul24Scale * kHadScale * 0.25f;
    if (split_k == 1) {
        for (int r = wave; r < rows; r += 4) {
            const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
            float v[4] = {u.x, u.y, u.z, u.w};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, 1, static_cast<long long>(r) * Np + col, v);
        }
        return;
    }
    for (int r = wave; r < rows; r += 4) {
        const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
        *reinterpret_cast<float4*>(partials +
            ((static_cast<long long>(bi) * split_k + sk) * rows + r) * 128 + 4 * lane) = u;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[bi], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[bi], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (int r = wave; r < rows; r += 4) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}; for (int s = 0; s < split_k; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(partials +
                ((static_cast<long long>(bi) * split_k + s) * rows + r) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, 1, static_cast<long long>(r) * Np + col, v);
    }
}
template <int RM>
__device__ __forceinline__ void w11_i8_rows(
    const uint4* w4, const uint16_t* srow, const uint4* x4, float* y, int n, int N, int kh, int lane) {
    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;
    int i = lane;
    if (i < kh) {
        uint4 wc = w11_nt_u4(w4 + i);
        uint16_t scb = w11_nt_u16(srow + (i >> 1));
        for (; i < kh; i += 32) {
            uint4 wn = make_uint4(0u, 0u, 0u, 0u); uint16_t sn = 0;
            if (i + 32 < kh) { wn = w11_nt_u4(w4 + i + 32); sn = w11_nt_u16(srow + ((i + 32) >> 1)); }
            const float sc = __half2float(__builtin_bit_cast(__half, scb));
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                const int64_t xo = static_cast<int64_t>(r) * (kh * 2) + 2 * i;
                acc[r] = fmaf(sc, w11_dot_i8_bf16_16(wc, x4[xo], x4[xo + 1]), acc[r]);
            }
            wc = wn; scb = sn;
        }
    }
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const float v = wave_reduce_sum(acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r) * N + n] = v;
    }
}
__device__ __forceinline__ void w11_i8_rows_many(
    const uint4* w4, const uint16_t* srow, const uint4* x4, float* y, int n, int rows, int N, int kh, int lane) {
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    int i = lane;
    if (i < kh) {
        uint4 wc = w11_nt_u4(w4 + i);
        uint16_t scb = w11_nt_u16(srow + (i >> 1));
        for (; i < kh; i += 32) {
            uint4 wn = make_uint4(0u, 0u, 0u, 0u); uint16_t sn = 0;
            if (i + 32 < kh) { wn = w11_nt_u4(w4 + i + 32); sn = w11_nt_u16(srow + ((i + 32) >> 1)); }
            const float sc = __half2float(__builtin_bit_cast(__half, scb));
#pragma unroll
            for (int r = 0; r < 16; ++r) if (r < rows) {
                const int64_t xo = static_cast<int64_t>(r) * (kh * 2) + 2 * i;
                acc[r] = fmaf(sc, w11_dot_i8_bf16_16(wc, x4[xo], x4[xo + 1]), acc[r]);
            }
            wc = wn; scb = sn;
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) if (r < rows) {
        const float v = wave_reduce_sum(acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r) * N + n] = v;
    }
}
}  // namespace

extern "C" {
__global__ void __launch_bounds__(128) tf_ml5_w11_moe_w1_rot_k6_grp_nt(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const __half* __restrict__ w1_svh, const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, __half* __restrict__ inter_rot_out,
    int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = wave >> 1, sub = wave & 1;
    const int nblk = N >> 7, nb = static_cast<int>(blockIdx.x) * 2 + slot;
    const bool nbok = nb < nblk;
    const int na = *n_active;
    const long long stride_k = static_cast<long long>(N >> 4) * TW;
    const int nkt = K >> 4, kt0 = (nkt * sub) / 2, ktn = (nkt * (sub + 1)) / 2 - kt0;
    const int col = nb * 128 + 4 * lane;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][4][128];
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        const bool go = nbok && T != nullptr;
        const uint32_t* Tb = go ? (T + static_cast<long long>(nb * 8) * TW) : nullptr;
        for (int m0 = 0; m0 < cnt; m0 += 4) {
            const int rem = min(4, cnt - m0);
            int32_t pairs[4]; int amask = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                pairs[m] = (m < rem) ? sorted_pairs[off + m0 + m] : 0;
                if (m < rem) amask |= (1 << m);
            }
            float s[8][4];
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int m = 0; m < 4; ++m) s[t][m] = 0.0f;
            if (go && ktn > 0) {
                const ml5_mul24::Mul24Win<K2> win2(lane); const int h2 = lane >> 4;
                constexpr int N4 = 8 * TW / 4, H2 = N4 - 32;
                uint4* st4 = reinterpret_cast<uint4*>(sh_stage[wave]);
                const uint32_t* baseT = Tb + static_cast<long long>(kt0) * stride_k;
                uint4 pa = w11_nt_u4(baseT + lane * 4);
                uint4 pb = (lane < H2) ? w11_nt_u4(baseT + (32 + lane) * 4) : make_uint4(0u, 0u, 0u, 0u);
                for (int j = 0; j < ktn; ++j) {
                    st4[lane] = pa; if (lane < H2) st4[32 + lane] = pb;
                    if (j + 1 < ktn) {
                        const uint32_t* pn = baseT + static_cast<long long>(j + 1) * stride_k;
                        pa = w11_nt_u4(pn + lane * 4);
                        if (lane < H2) pb = w11_nt_u4(pn + (32 + lane) * 4);
                    }
                    lds_fence(); uint4 xv[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        xv[m] = make_uint4(0u, 0u, 0u, 0u);
                        if (amask & (1 << m))
                            xv[m] = *gl(reinterpret_cast<const uint4*>(
                                x_rot + static_cast<size_t>(pairs[m]) * K + (kt0 + j) * 16 + 8 * h2));
                    }
                    w11_group_dot_k<K2>(sh_stage[wave], win2, xv, amask, s);
                    __builtin_amdgcn_wave_barrier();
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) if (amask & (1 << m)) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float tot = s[t][m] + partner(s[t][m]);
                    if (lane < 16) sh_red[wave][m][t * 16 + lane] = tot;
                }
            }
            __syncthreads();
            if (go && sub == 0) {
                const int ecol = e * N + col;
#pragma unroll
                for (int m = 0; m < 4; ++m) if (amask & (1 << m)) {
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ci = 4 * lane + j;
                        v[j] = sh_red[wave][m][ci] + sh_red[wave + 1][m][ci];
                    }
                    fwht128(v, lane);
                    float rv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
                        const uint16_t bits = f32_to_bf16_rn(clamped_relu2(
                            v[j] * kMul24Scale * 0.25f * kHadScale * sv, clamp_scale, inv_clamp_scale));
                        float xv = bf16_to_f32(bits);
                        if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]);
                        rv[j] = xv;
                    }
                    fwht128(rv, lane);
                    const int oidx = pairs[m] * N + col;
#pragma unroll
                    for (int j = 0; j < 4; ++j) inter_rot_out[oidx + j] = __float2half_rn(opaque(rv[j] * kHadScale));
                }
            }
            __syncthreads();
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_w11_moe_w2_k7_grp_nt(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const float* __restrict__ top_weights, const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    int32_t N, int32_t K, int32_t split_k) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = blockIdx.x, ks = blockIdx.z, nblk = N >> 7;
    if (nb >= nblk) return;
    const int na = *n_active; const long long stride_k = static_cast<long long>(N >> 4) * TW;
    const int kb_begin = ((K >> 7) * ks) / split_k, kb_end = ((K >> 7) * (ks + 1)) / split_k;
    const int base0 = kb_begin * 8, total = (kb_end - kb_begin) * 8;
    const int wkt0 = (total * wave) / 4, wktn = (total * (wave + 1)) / 4 - wkt0;
    const int kt0 = base0 + wkt0, col = nb * 128 + 4 * lane;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][4][128];
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        const int ecol = e * N + col;
        for (int m0 = 0; m0 < cnt; m0 += 4) {
            const int rem = min(4, cnt - m0);
            int32_t pairs[4]; int amask = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                pairs[m] = (m < rem) ? sorted_pairs[off + m0 + m] : 0;
                if (m < rem) amask |= (1 << m);
            }
            float s[8][4];
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int m = 0; m < 4; ++m) s[t][m] = 0.0f;
            if (wktn > 0) {
                const ml5_mul24::Mul24Win<K2> win2(lane); const int h2 = lane >> 4;
                constexpr int N4 = 8 * TW / 4, H2 = N4 - 32;
                uint4* st4 = reinterpret_cast<uint4*>(sh_stage[wave]);
                const uint32_t* baseT = Tb + static_cast<long long>(kt0) * stride_k;
                uint4 pa = w11_nt_u4(baseT + lane * 4);
                uint4 pb = (lane < H2) ? w11_nt_u4(baseT + (32 + lane) * 4) : make_uint4(0u, 0u, 0u, 0u);
                for (int j = 0; j < wktn; ++j) {
                    st4[lane] = pa; if (lane < H2) st4[32 + lane] = pb;
                    if (j + 1 < wktn) {
                        const uint32_t* pn = baseT + static_cast<long long>(j + 1) * stride_k;
                        pa = w11_nt_u4(pn + lane * 4);
                        if (lane < H2) pb = w11_nt_u4(pn + (32 + lane) * 4);
                    }
                    lds_fence(); uint4 xv[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        xv[m] = make_uint4(0u, 0u, 0u, 0u);
                        if (amask & (1 << m))
                            xv[m] = *gl(reinterpret_cast<const uint4*>(
                                inter_rot + static_cast<size_t>(pairs[m]) * K + (kt0 + j) * 16 + 8 * h2));
                    }
                    w11_group_dot_k<K2>(sh_stage[wave], win2, xv, amask, s);
                    __builtin_amdgcn_wave_barrier();
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) if (amask & (1 << m)) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float tot = s[t][m] + partner(s[t][m]);
                    if (lane < 16) sh_red[wave][m][t * 16 + lane] = tot;
                }
            }
            __syncthreads();
            const int m = wave;
            if (m < rem && (amask & (1 << m))) {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ci = 4 * lane + j;
                    v[j] = (sh_red[0][m][ci] + sh_red[1][m][ci]) + (sh_red[2][m][ci] + sh_red[3][m][ci]);
                }
                fwht128(v, lane);
                const float sc = kMul24Scale * kHadScale * 0.25f, wt = top_weights[pairs[m]];
                float a4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[ecol + j]) : 1.0f;
                    a4[j] = fmaf(wt, v[j] * sc * sv, 0.0f);
                }
                const long long out_off = (static_cast<long long>(pairs[m]) * split_k + ks) * N + col;
                *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{a4[0], a4[1], a4[2], a4[3]};
            }
            __syncthreads();
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_w11_dense_r1_k12_sk_nt(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ uint32_t s_prev;
    w11_dense12_body<false>(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, rows, N, K,
                            split_k, &sh_stage[0][0], nullptr, &s_prev);
}
__global__ void __launch_bounds__(128) tf_ml5_w11_dense_r4_k12_sk_nt(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ __align__(16) uint4 sh_x[4][32];
    __shared__ uint32_t s_prev;
    w11_dense12_body<true>(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, rows, N, K,
                           split_k, &sh_stage[0][0], &sh_x[0][0], &s_prev);
}
__global__ void __launch_bounds__(128) tf_ml5_w11_dense_multi4_r4_sk_nt(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ __align__(16) uint4 sh_x[4][32];
    __shared__ uint32_t s_prev;
    w11_multi4_r4_body(xh0, T0, svh0, y0, xh1, T1, svh1, y1, xh2, T2, svh2, y2, xh3, T3, svh3, y3,
                       partials, done_cnt, nb0, nb1, nb2, nb3, rows, K, split_k,
                       &sh_stage[0][0], &sh_x[0][0], &s_prev);
}
__global__ void __launch_bounds__(128) tf_ml5_w11_i8w32_gemv_mr_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ x,
    float* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;
    const int ngroups = K >> 5, kh = K >> 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
    const uint16_t* srow = scales + static_cast<int64_t>(n) * ngroups;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    switch (rows) {
        case 1: w11_i8_rows<1>(w4, srow, x4, y, n, N, kh, lane); break;
        case 2: w11_i8_rows<2>(w4, srow, x4, y, n, N, kh, lane); break;
        case 3: w11_i8_rows<3>(w4, srow, x4, y, n, N, kh, lane); break;
        case 4: w11_i8_rows<4>(w4, srow, x4, y, n, N, kh, lane); break;
        case 5: w11_i8_rows<5>(w4, srow, x4, y, n, N, kh, lane); break;
        default: if (rows > 5 && rows <= 16) w11_i8_rows_many(w4, srow, x4, y, n, rows, N, kh, lane); break;
    }
}
}  // extern "C"
