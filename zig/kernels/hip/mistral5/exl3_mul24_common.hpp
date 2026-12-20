// SPDX-License-Identifier: Apache-2.0 | Mistral 5 EXL3 MUL24 multi-row and pre-rotated W2 helpers.
#pragma once

#include "exl3_common.hpp"

namespace ml5_mul24 {

constexpr float kMul24Scale = 4.0f * 887.0f / 131072.0f;
constexpr float kMul24Bias = -128.0f * kMul24Scale;

template <int K2>
struct Mul24Win {
    static constexpr int TW = 4 * K2;
    static constexpr int RING = 128 * K2;
    static constexpr int D = (K2 + 1) / 2;
    int hi[4], lo[4], sh[4];
    __device__ __forceinline__ explicit Mul24Win(int lane) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = 8 * lane + 2 * q;
            int s = (((p + 1) * K2) >> 1) - 16;
            if (s < 0) s += RING;
            const int h = s >> 5;
            const int o = s & 31;
            hi[q] = h;
            lo[q] = o ? (h + 1 == TW ? 0 : h + 1) : h;
            sh[q] = (32 - o) & 31;
        }
    }
};

template <int D>
__device__ __forceinline__ uint32_t mul24_pair_h2(uint32_t u) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const int q0 = (static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 0u)) - 509) >> 2;
    const int q1 = (static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 0u)) - 509) >> 2;
    const __half2 h = __float22half2_rn(make_float2(static_cast<float>(q0), static_cast<float>(q1)));
    return __builtin_bit_cast(uint32_t, h);
}

template <int K2>
__device__ __forceinline__ void mul24_dot2_8tiles(const uint32_t* st, const Mul24Win<K2>& win,
                                                  const uint32_t (&xarr)[4], float (&s)[8]) {
    constexpr int TW = 4 * K2;
    constexpr int D = Mul24Win<K2>::D;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t* tw = st + t * TW;
        float a = s[t];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t u = __builtin_amdgcn_alignbit(tw[win.hi[q]], tw[win.lo[q]], win.sh[q]);
            a = dot2(mul24_pair_h2<D>(u), xarr[q], a);
        }
        s[t] = a;
    }
}

template <int K2>
__device__ __forceinline__ void dense_dot2_mul24_mr_k2(const __half* xh, const uint32_t* T, long long stride_k,
                                                       long long stride_nb, const __half* svh, float* partial,
                                                       int rows, int N, int K, int split_k, int item, int lane,
                                                       uint32_t* st, float* red) {
    constexpr int TW = 4 * K2;
    constexpr int D = Mul24Win<K2>::D;
    const int nb_count = N >> 7;
    const int ks = item % split_k;
    const int nb = item / split_k;
    const int nkt = K >> 4;
    const int kt_begin = (nkt * ks) / split_k;
    const int kt_end = (nkt * (ks + 1)) / split_k;
    const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) s[t][r] = 0.0f;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        stage8<K2>(st, Tb, stride_k, kt, lane);
        lds_fence();
        uint32_t xarr[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r) * K + kt * 16 + 8 * h);
                xarr[r][0] = xv.x;
                xarr[r][1] = xv.y;
                xarr[r][2] = xv.z;
                xarr[r][3] = xv.w;
            } else {
                xarr[r][0] = 0;
                xarr[r][1] = 0;
                xarr[r][2] = 0;
                xarr[r][3] = 0;
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t* tw = st + t * TW;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u = __builtin_amdgcn_alignbit(tw[win.hi[q]], tw[win.lo[q]], win.sh[q]);
                const uint32_t own = mul24_pair_h2<D>(u);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r < rows) s[t][r] = dot2(own, xarr[r][q], s[t][r]);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
    const int c4 = 4 * lane;
    const int col = nb * 128 + c4;
    const float sc = kMul24Scale * kHadScale;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= rows) continue;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float tot = s[t][r] + partner(s[t][r]);
            if (lane < 16) red[t * 16 + lane] = tot;
        }
        lds_fence();
        float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * (svh != nullptr ? __half2float(svh[col + j]) : 1.0f);
        const long long off = (static_cast<long long>(r) * split_k + ks) * N + col;
        *reinterpret_cast<f32x4*>(partial + off) = f32x4{v[0], v[1], v[2], v[3]};
        __builtin_amdgcn_wave_barrier();
    }
}

template <int K2>
__device__ __forceinline__ void w2_prerot_mul24_k2(const __half* inter_rot_p, const __half* svh_row,
                                                   const uint32_t* T, int nb, int K_latent, float wt,
                                                   int kb_begin, int kb_end, int lane, uint32_t* st, float* red,
                                                   float (&acc4)[4]) {
    constexpr int TW = 4 * K2;
    const int NTILES = K_latent >> 4;
    const long long stride_k = static_cast<long long>(NTILES) * TW;
    const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const __half* xr = inter_rot_p + kb * 128;
#pragma unroll 1
        for (int t = 0; t < 8; ++t) {
            const int kt = kb * 8 + t;
            stage8<K2>(st, Tb, stride_k, kt, lane);
            lds_fence();
            const uint4 xv = *reinterpret_cast<const uint4*>(xr + t * 16 + 8 * h);
            const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
            mul24_dot2_8tiles<K2>(st, win, xarr, s);
            __builtin_amdgcn_wave_barrier();
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
    fwht128(v, lane);
    const int col = nb * 128 + c4;
    const float sc = kMul24Scale * kHadScale;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sv = (svh_row != nullptr) ? __half2float(svh_row[col + j]) : 1.0f;
        acc4[j] = fmaf(wt, v[j] * sc * sv, acc4[j]);
    }
    __builtin_amdgcn_wave_barrier();
}

template <int K2>
__device__ __forceinline__ void dense_dot2_mul24_single_k2(const __half* xh, const uint32_t* T, long long stride_k,
                                                           long long stride_nb, const __half* svh, float* partial,
                                                           int N, int K, int split_k, int item, int lane,
                                                           uint32_t* st, float* red) {
    const int nb_count = N >> 7;
    const int ks = item % split_k;
    const int nb = item / split_k;
    const int nkt = K >> 4;
    const int kt_begin = (nkt * ks) / split_k;
    const int kt_end = (nkt * (ks + 1)) / split_k;
    const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        stage8<K2>(st, Tb, stride_k, kt, lane);
        lds_fence();
        const uint4 xv = *reinterpret_cast<const uint4*>(xh + kt * 16 + 8 * h);
        const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        mul24_dot2_8tiles<K2>(st, win, xarr, s);
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
    fwht128(v, lane);
    const int col = nb * 128 + c4;
    const float sc = kMul24Scale * kHadScale;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * (svh != nullptr ? __half2float(svh[col + j]) : 1.0f);
    const long long off = static_cast<long long>(ks) * N + col;
    *reinterpret_cast<f32x4*>(partial + off) = f32x4{v[0], v[1], v[2], v[3]};
    __builtin_amdgcn_wave_barrier();
}

template <int K2>
__device__ __forceinline__ void w1_mul24_relu2_k2(const __half* x_rot, const uint32_t* T, const __half* svh,
                                                  int32_t e, int32_t p, int32_t nb, int32_t N_inter,
                                                  int32_t K_latent, float clamp_scale, float inv_clamp_scale,
                                                  uint16_t* out, int lane, uint32_t* st, float* red) {
    constexpr int TW = 4 * K2;
    const int NTILES = N_inter >> 4;
    const int nkt = K_latent >> 4;
    const long long stride_k = static_cast<long long>(NTILES) * TW;
    const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
    const __half* xrow = x_rot + static_cast<size_t>(p) * K_latent;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    for (int kt = 0; kt < nkt; ++kt) {
        stage8<K2>(st, Tb, stride_k, kt, lane);
        lds_fence();
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow + kt * 16 + 8 * h);
        const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        mul24_dot2_8tiles<K2>(st, win, xarr, s);
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
    fwht128(v, lane);
    const int col = nb * 128 + c4;
    const long long oidx = static_cast<long long>(p) * N_inter + col;
    const long long ecol = static_cast<long long>(e) * N_inter + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sv = (svh != nullptr) ? __half2float(svh[ecol + j]) : 1.0f;
        const float xv = v[j] * kMul24Scale * kHadScale * sv;
        out[oidx + j] = f32_to_bf16_rn(clamped_relu2(xv, clamp_scale, inv_clamp_scale));
    }
    __builtin_amdgcn_wave_barrier();
}

template <int D>
__device__ __forceinline__ uint32_t mul24_pair_h2_x4(uint32_t u) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t r0 = (__builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 3u) & 0x3FCu) | 0x6400u;
    const uint32_t r1 = (__builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 3u) & 0x3FCu) | 0x6400u;
    const uint32_t pk = __builtin_amdgcn_perm(r1, r0, 0x05040100u);
    const h2 hv = __builtin_bit_cast(h2, pk) + __builtin_bit_cast(h2, 0xe600e600u);
    return __builtin_bit_cast(uint32_t, hv);
}

template <int K2>
__device__ __forceinline__ void decode_own_x4(const uint32_t* tw, const Mul24Win<K2>& w, uint32_t (&own)[4]) {
    constexpr int D = Mul24Win<K2>::D;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t u = __builtin_amdgcn_alignbit(tw[w.hi[q]], tw[w.lo[q]], w.sh[q]);
        own[q] = mul24_pair_h2_x4<D>(u);
    }
}

template <int D>
__device__ __forceinline__ uint32_t mul24_pair_u8(uint32_t u) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t q0 = __builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 3u) >> 2;
    const uint32_t q1 = __builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 3u) >> 2;
    return q0 | (q1 << 8);
}

template <int K2>
__device__ __forceinline__ i32x2 mul24_tile_b_u8(const uint32_t* tw, const Mul24Win<K2>& win) {
    constexpr int D = Mul24Win<K2>::D;
    uint32_t p[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t u = __builtin_amdgcn_alignbit(tw[win.hi[q]], tw[win.lo[q]], win.sh[q]);
        p[q] = mul24_pair_u8<D>(u);
    }
    return i32x2{static_cast<int>(p[0] | (p[1] << 16)), static_cast<int>(p[2] | (p[3] << 16))};
}

template <int K2>
__device__ __forceinline__ void strip_1row_x4(const uint32_t* tiles, long long step, int kt0, int n,
                                              const _Float16* xrow, uint32_t* st, int lane, f32x8 (&acc)[8]) {
    constexpr int TW = 4 * K2, LW = 8 * TW / 32;
    if (n <= 0) return;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    uint32_t pf[LW];
    uint4 xa;
    {
        const uint32_t* p = tiles + static_cast<long long>(kt0) * step;
#pragma unroll
        for (int i = 0; i < LW; ++i) pf[i] = __builtin_nontemporal_load(gl(p) + i * 32 + lane);
        xa = *gl(reinterpret_cast<const uint4*>(xrow + 16 * kt0 + 8 * h));
    }
    for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int i = 0; i < LW; ++i) st[i * 32 + lane] = pf[i];
        const uint4 x = xa;
        if (j + 1 < n) {
            const uint32_t* p = tiles + static_cast<long long>(kt0 + j + 1) * step;
#pragma unroll
            for (int i = 0; i < LW; ++i) pf[i] = __builtin_nontemporal_load(gl(p) + i * 32 + lane);
            xa = *gl(reinterpret_cast<const uint4*>(xrow + 16 * (kt0 + j + 1) + 8 * h));
        }
        lds_fence();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t own[4];
            decode_own_x4<K2>(st + t * TW, win, own);
            float a = dot2(own[0], x.x, s[t]);
            a = dot2(own[1], x.y, a);
            a = dot2(own[2], x.z, a);
            s[t] = dot2(own[3], x.w, a);
        }
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t][0] += s[t] + partner(s[t]);
}

template <int K2, int RM, int TT, int t0>
__device__ __forceinline__ void strip_rows_part_x4(const uint32_t* tiles, long long step, int kt0, int n,
                                                   const _Float16* xlane, int R, uint32_t* st, uint4* xst,
                                                   int lane, f32x8 (&acc)[8]) {
    constexpr int TW = 4 * K2, PW = TT * TW, RL = (PW + 31) / 32;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    const bool xlive = (lane >> 1) < R;
    const uint4* xl = reinterpret_cast<const uint4*>(xlane + 8 * (lane & 1));
    const uint32_t* tp = tiles + t0 * TW;
    float s[RM][TT];
#pragma unroll
    for (int r = 0; r < RM; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;
    uint32_t pf[RL];
    uint4 xp = make_uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](int kt) {
        const uint32_t* p = tp + static_cast<long long>(kt) * step;
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            const int wi = i * 32 + lane;
            pf[i] = wi < PW ? __builtin_nontemporal_load(gl(p) + wi) : 0u;
        }
        if (xlive) xp = *gl(xl + 2 * kt);
    };
    fetch(kt0);
    for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            const int wi = i * 32 + lane;
            if (wi < PW) st[wi] = pf[i];
        }
        xst[lane] = xp;
        if (j + 1 < n) fetch(kt0 + j + 1);
        lds_fence();
        uint32_t own[TT][4];
#pragma unroll
        for (int t = 0; t < TT; ++t) decode_own_x4<K2>(st + t * TW, win, own[t]);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r < R) {
                const uint4 x = xst[2 * r + h];
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float a = dot2(own[t][0], x.x, s[r][t]);
                    a = dot2(own[t][1], x.y, a);
                    a = dot2(own[t][2], x.z, a);
                    s[r][t] = dot2(own[t][3], x.w, a);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (2 * i + 1 < RM) {
                const float s0 = s[2 * i][t], s1 = s[2 * i + 1][t];
                const float o0 = partner(s0), o1 = partner(s1);
                v[i] = h ? s1 + o1 : s0 + o0;
            } else {
                v[i] = 0.0f;
            }
        }
        acc[t0 + t] += (f32x8){v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
    }
}

template <int K2>
__device__ __forceinline__ void strip_rows_x4(const uint32_t* tiles, long long step, int kt0, int n,
                                              const _Float16* xlane, int R, uint32_t* st, uint4* xst,
                                              int lane, f32x8 (&acc)[8]) {
    if (n <= 0) return;
    if (R <= 4) {
        strip_rows_part_x4<K2, 4, 8, 0>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
    } else if (R <= 8) {
        strip_rows_part_x4<K2, 8, 8, 0>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
    } else {
        strip_rows_part_x4<K2, 16, 4, 0>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
        __builtin_amdgcn_wave_barrier();
        strip_rows_part_x4<K2, 16, 4, 4>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
    }
}

template <int K2, int WK>
__device__ __forceinline__ void dense_fast_linear_x4(const __half* xh_, const uint32_t* T, long long stride_k,
                                                     long long stride_nb, const __half* svh, void* y, int y_kind,
                                                     int M, int K, int N) {
    constexpr int TW = 4 * K2;
    extern __shared__ __attribute__((aligned(16))) float red[];
    __shared__ __attribute__((aligned(16))) uint32_t stage[WK][8 * TW];
    const _Float16* xh = reinterpret_cast<const _Float16*>(xh_);
    const int RH = M < 8 ? M : 8;
    const int nb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nkt = K >> 4;
    const int kt0 = (nkt * wave) / WK;
    const int ktn = (nkt * (wave + 1)) / WK - kt0;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    const int col = nb * 128 + 4 * lane;
    const float sc = kMul24Scale * kHadScale * 0.25f;
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int R = min(16, M - m0);
        f32x8 acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = (f32x8){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (R == 1) {
            strip_1row_x4<K2>(tiles, stride_k, kt0, ktn, xh + static_cast<size_t>(m0) * K, stage[wave], lane, acc);
        } else {
            const int ar = m0 + min(lane >> 1, R - 1);
            strip_rows_x4<K2>(tiles, stride_k, kt0, ktn, xh + static_cast<size_t>(ar) * K, R, stage[wave],
                              reinterpret_cast<uint4*>(red + wave * 128), lane, acc);
        }
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int rlo = 8 * hp;
            if (rlo >= R) break;
            const int rn = min(R - rlo, 8);
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = 2 * i + (lane >> 4);
                    if (rr < RH) red[(wave * RH + rr) * 128 + t * 16 + (lane & 15)] = acc[t][4 * hp + i];
                }
            __syncthreads();
            for (int r = wave; r < rn; r += WK) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                    v[0] += q.x;
                    v[1] += q.y;
                    v[2] += q.z;
                    v[3] += q.w;
                }
                fwht128(v, lane);
                const long long row = static_cast<long long>(m0 + rlo + r) * N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (svh != nullptr) ? __half2float(svh[col + j]) : 1.0f;
                    v[j] = v[j] * sc * sv;
                }
                store_out4(y, y_kind, row, v);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void dense_i8_wmma_k12_body(const int8_t* __restrict__ xq, const float* __restrict__ x_scale,
                                                       const float* __restrict__ x_sum, const uint32_t* __restrict__ T,
                                                       long long stride_k, long long stride_nb,
                                                       const __half* __restrict__ svh, void* __restrict__ y,
                                                       int y_dtype, int rows, int N, int K) {
    constexpr int K2 = 12, TW = 4 * K2;
    const int nb = blockIdx.x, mbase = blockIdx.y * 64;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ float sh_epi[16 * 128];
    const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb;
    const int nkt = K >> 4;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    i32x8 acc[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = 0;
    for (int kt = 0; kt < nkt; ++kt) {
        const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k + static_cast<long long>(wave) * TW;
        for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
        lds_fence();
        const i32x2 b = mul24_tile_b_u8<K2>(sh_tw[wave], win);
        const int kh = lane >> 4, mr = lane & 15;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int row = mbase + m * 16 + mr;
            i32x2 a = i32x2{0, 0};
            if (row < rows) {
                const uint2 raw = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(row) * K + kt * 16 + 8 * kh);
                a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
            }
            acc[m] = wmma_i8(a, b, acc[m]);
        }
        __builtin_amdgcn_wave_barrier();
    }
    for (int m = 0; m < 4; ++m) {
        const int m0 = mbase + m * 16;
        if (m0 >= rows) break;
        const int col = wave * 16 + (lane & 15);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            float val = 0.0f;
            if (row < rows) {
                val = fmaf(kMul24Scale * x_scale[row], static_cast<float>(acc[m][rr]), kMul24Bias * x_sum[row]);
            }
            sh_epi[(8 * h + rr) * 128 + col] = val;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += nwaves) {
            const int row = m0 + rr;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                          sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv = (svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f;
                v[j] = v[j] * kHadScale * sv;
            }
            store_out4(y, y_dtype, static_cast<long long>(row) * N + colb, v);
        }
        __syncthreads();
    }
}

}  // namespace ml5_mul24
