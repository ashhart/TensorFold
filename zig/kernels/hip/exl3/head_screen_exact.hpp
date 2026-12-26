#pragma once
#include "exl3/head_screen_bound.hpp"
// Bound each residual plane and rescore the surviving blocks with exact mm16_list before selecting top-k.
namespace tf_exl3 {
struct HeadScreenPackArgs {
    const float* w;     // [128, N] fp32 unscaled rotated head columns (svh=1) for K-group g
    const __half* svh;  // [N] fp16 output channel scales applied after FWHT
    u32x4* codes4;      // [K / 32, N] 4-bit symmetric uniform codes
    __half* scales4;    // [K / 128, N] fp16 step for 4-bit codes
    u32x4* codes2;      // [N, K / 32] 4-bit symmetric uniform column-major residual codes
    __half* scales2;    // [N, K / 128] fp16 step for 4-bit residual codes
    float* enorm4;      // [N] fp32 accumulated err4_sq -> certified L2 error bound after 4-bit
    float* enorm6;      // [N] fp32 accumulated err8_sq -> certified L2 error bound after 4+4-bit
    float* wsq;         // [3 * N] fp32 transient accumulators: ||u_j||_2^2, ||s4_j||_2^2, ||s2_j||_2^2
    int g, n_groups, N;
};
struct HeadScreenArgs {
    const __half* xh;      // [M, K] rotated fp16 rows (rot_in's bits)
    const u32x4* codes;    // [K / 32, N] 4-bit codes
    const __half* scales;  // [K / 128, N] 4-bit steps
    const float* enorm;    // [N] L2 error bound after 4-bit (+ fp32 margin)
    void* y;               // [M, N] screened scores (y_kind)
    float* y_f32;          // [M, N] optional exact fp32 yhat4 for Stage 2 refinement
    float* bmax;           // [M, N / 128] each block's best screened score (for pick)
    float* bub;            // [M, (N / 128) * 4] each 32-col wave's provable BF16-safe upper bound
    float* xstats;         // [M + M * (K / 32)] optional xnorm[M] + gsum32[M][K/32] for Stage 2
    int y_kind, M, K, N;
};
struct HeadScreenMarkArgs {
    const void* y;        // [M, N] scores after mm16_list on list0
    const int* list0;     // [M, hot] top-hot block indices per row
    const float* bub4;    // [M, nb * 4] Stage 1 per-wave upper bounds
    float* best_val;      // [M] output: exact k_req[r]-th largest score over list0 per row
    uint8_t* need_s2;     // [nb] output: 4-bit wave mask of waves needing Stage 2 refinement
    const int* k_req;     // [M] optional per-row top-k threshold count (null or <=1: greedy argmax)
    unsigned int* flags;  // optional 2-word device sync for multi-WG mark (null: 1-WG path)
    int y_kind, M, N, hot;
};
struct HeadScreenRefineArgs {
    const __half* xh;       // [M, K] rotated fp16 rows
    const u32x4* codes2;    // [N, K / 32] 4-bit column-major residual codes
    const __half* scales2;  // [N, K / 128] 4-bit residual steps
    const float* enorm6;    // [N] L2 error bound after 4+4-bit (+ fp32 margin)
    const float* enorm4;    // [N] L2 error bound after 4-bit (for per-column pruning)
    const float* xstats;    // [M + M * (K / 32)] xnorm[M] + gsum32[M][K/32] from Stage 1
    const float* y_f32;     // [M, N] exact fp32 yhat4 from Stage 1
    const uint8_t* need_s2; // [nb] 4-bit wave mask from mark
    const float* best_val;  // [M] exact best_val per row from mark
    void* y;                // [M, N] overwritten with refined yhat8 (y_kind)
    int* surv_list;         // [nb] output: blockIdx.x if exact mm16 needed, else -1
    int y_kind, M, K, N;
};
#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ float screen_load_y(const void* y, int y_kind, long long idx) {
    if (y_kind == 2) return __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(y)[idx]) << 16);
    if (y_kind == 0) return static_cast<const float*>(y)[idx];
    return __half2float(static_cast<const __half*>(y)[idx]);
}
__device__ __forceinline__ float screen_store_y(void* y, int y_kind, long long idx, float v) {
    if (y_kind == 2) {
        const uint16_t b = float_to_bf16(v);
        if (y != nullptr) static_cast<uint16_t*>(y)[idx] = b;
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    }
    if (y_kind == 0) {
        if (y != nullptr) static_cast<float*>(y)[idx] = v;
        return v;
    }
    const __half h = __float2half_rn(v);
    if (y != nullptr) static_cast<__half*>(y)[idx] = h;
    return __half2float(h);
}
__device__ __forceinline__ float screen_q4(float v, float inv) {
    return fminf(fmaxf(rintf(v * inv + 7.5f), 0.f), 15.f);
}
// Pack K-group g (128 rows of K) into 4-bit Plane 1 + 4-bit column-major residual Plane 2 and certified bounds.
__device__ __forceinline__ void screen_pack_body(const HeadScreenPackArgs& a) {
    __shared__ float sh_u[4];
    const int j = blockIdx.x * 128 + threadIdx.x;
    if (j >= a.N) return;
    const int N = a.N, g = a.g;
    const float sv = __half2float(a.svh[j]);
    float ss = 0.f, u_ss = 0.f;
    for (int i = 0; i < 128; ++i) {
        const float u = a.w[(long long)i * N + j];
        const float v = u * sv;
        u_ss += u * u;
        ss += v * v;
    }
    float s4 = 0.3352f * sqrtf(ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s4 > 0.f; ++it) {
        const float inv = 1.0f / s4;
        float num = 0.f, den = 0.f;
        for (int i = 0; i < 128; ++i) {
            const float v = a.w[(long long)i * N + j] * sv, l = screen_q4(v, inv) - 7.5f;
            num += v * l;
            den += l * l;
        }
        if (!(num > 0.f) || !(den > 0.f)) break;
        s4 = num / den;
    }
    const __half s4h = __float2half_rn(s4);
    const float s4q = __half2float(s4h), inv4 = s4q > 0.f ? 1.0f / s4q : 0.f;
    a.scales4[(long long)g * N + j] = s4h;
    float err4_ss = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        uint32_t word[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 32; ++i) {
            const float v = a.w[(long long)(h * 32 + i) * N + j] * sv, cf = screen_q4(v, inv4);
            const int r = i & 7;
            word[i >> 3] |= static_cast<uint32_t>(cf) << (4 * (r >> 1) + 16 * (r & 1));
            const float e4 = v - (cf - 7.5f) * s4q;
            err4_ss += e4 * e4;
        }
        a.codes4[(long long)(4 * g + h) * N + j] = u32x4{word[0], word[1], word[2], word[3]};
    }
    float s2 = 0.3352f * sqrtf(err4_ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s2 > 0.f; ++it) {
        const float inv = 1.0f / s2;
        float num = 0.f, den = 0.f;
        for (int i = 0; i < 128; ++i) {
            const float v = a.w[(long long)i * N + j] * sv;
            const float r4 = v - (screen_q4(v, inv4) - 7.5f) * s4q, l = screen_q4(r4, inv) - 7.5f;
            num += r4 * l;
            den += l * l;
        }
        if (!(num > 0.f) || !(den > 0.f)) break;
        s2 = num / den;
    }
    const __half s2h = __float2half_rn(s2);
    const float s2q = __half2float(s2h), inv2 = s2q > 0.f ? 1.0f / s2q : 0.f;
    a.scales2[(long long)j * a.n_groups + g] = s2h;
    float err8_ss = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        uint32_t word[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 32; ++i) {
            const float v = a.w[(long long)(h * 32 + i) * N + j] * sv;
            const float r4 = v - (screen_q4(v, inv4) - 7.5f) * s4q, cf = screen_q4(r4, inv2);
            const int r = i & 7;
            word[i >> 3] |= static_cast<uint32_t>(cf) << (4 * (r >> 1) + 16 * (r & 1));
            const float e8 = r4 - (cf - 7.5f) * s2q;
            err8_ss += e8 * e8;
        }
        a.codes2[(long long)j * (4 * a.n_groups) + 4 * g + h] = u32x4{word[0], word[1], word[2], word[3]};
    }
    const float tot_u = (g == 0 ? 0.f : a.wsq[j]) + u_ss;
    const float tot_s4 = (g == 0 ? 0.f : a.wsq[(long long)N + j]) + s4q * s4q;
    const float tot_s2 = (g == 0 ? 0.f : a.wsq[(long long)2 * N + j]) + s2q * s2q;
    const float tot_e4 = (g == 0 ? 0.f : a.enorm4[j]) + err4_ss;
    const float tot_e8 = (g == 0 ? 0.f : a.enorm6[j]) + err8_ss;
    a.wsq[j] = tot_u;
    a.wsq[(long long)N + j] = tot_s4;
    a.wsq[(long long)2 * N + j] = tot_s2;
    if (g + 1 == a.n_groups) {
        float blk_u = tot_u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) blk_u += __shfl_xor(blk_u, o, 32);
        if ((threadIdx.x & 31) == 0) sh_u[threadIdx.x >> 5] = blk_u;
        lds_barrier();
        const float blk_usq = (sh_u[0] + sh_u[1]) + (sh_u[2] + sh_u[3]);
        float e4_b = 0.f, e6_b = 0.f;
        screen_enorm_bounds(tot_e4, tot_e8, blk_usq, tot_s4, tot_s2, sv, a.n_groups, e4_b, e6_b);
        a.enorm4[j] = e4_b;
        a.enorm6[j] = e6_b;
    } else {
        a.enorm4[j] = tot_e4;
        a.enorm6[j] = tot_e8;
    }
}

__device__ __forceinline__ float screen_dot4_q32_1(const u32x4& cur, const __half* xr_base) {
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w = cur[q];
        const cu32p xr = (cu32p)(xr_base + q * 8);
        const uint32_t hb[4] = {
            ((w & 0x000F000Fu) << 6) | 0x4C004C00u,
            ((w & 0x00F000F0u) << 2) | 0x4C004C00u,
            ((w & 0x0F000F00u) >> 2) | 0x4C004C00u,
            ((w & 0xF000F000u) >> 6) | 0x4C004C00u,
        };
#pragma unroll
        for (int p = 0; p < 4; ++p)
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, hb[p]), __builtin_bit_cast(h2_t, xr[p]), acc, false);
    }
    return acc;
}

template <int MR>
__device__ __forceinline__ void screen_dot4_q32(const u32x4& cur, const __half* xh, int M, int K, int k_base,
                                                float (&acc)[MR]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int k0 = k_base + q * 8;
        const uint32_t w = cur[q];
        const uint32_t hb[4] = {
            ((w & 0x000F000Fu) << 6) | 0x4C004C00u,
            ((w & 0x00F000F0u) << 2) | 0x4C004C00u,
            ((w & 0x0F000F00u) >> 2) | 0x4C004C00u,
            ((w & 0xF000F000u) >> 6) | 0x4C004C00u,
        };
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < M) {
                const cu32p xr = (cu32p)(xh + (long long)r * K + k0);
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    acc[r] = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, hb[p]),
                                                    __builtin_bit_cast(h2_t, xr[p]), acc[r], false);
            }
        }
    }
}

// Stage 1: 4-bit screened scores + exact Cauchy-Schwarz upper bounds per 32-col wave + xstats for Stage 2.
template <int MR>
__device__ __forceinline__ void screen4_body(const HeadScreenArgs& a) {
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float gnorm2[MR][kScreenMaxK / 128];
    __shared__ float xnorm[MR];
    __shared__ float wmax[MR][4];
    __shared__ float wub[MR][4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j = blockIdx.x * 128 + tid;
    const bool save_stats = (blockIdx.x == 0 && a.xstats != nullptr);

    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f, ss = 0.f;
        for (int k = 0; k < 128; ++k) {
            const float xv = static_cast<float>(xr[k]);
            s += xv;
            ss = screen_accum_xnorm2(ss, xv, __builtin_bit_cast(uint16_t, xr[k]));
        }
        gsum[r][g] = s;
        gnorm2[r][g] = ss;
    }
    if (save_stats) {
        const int n_q = 4 * G;
        for (int i = tid; i < M * n_q; i += 128) {
            const int r = i / n_q, gh = i - r * n_q;
            const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + gh * 32;
            float sh = 0.f;
            for (int k = 0; k < 32; ++k) sh += static_cast<float>(xr[k]);
            a.xstats[M + i] = sh;
        }
    }
    lds_barrier();
    if (tid < M) {
        float tot = 0.f;
        for (int g = 0; g < G; ++g) tot += gnorm2[tid][g];
        const float xn = screen_xnorm_ub(tot, G);
        xnorm[tid] = xn;
        if (save_stats) a.xstats[tid] = xn;
    }
    lds_barrier();

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.f;
    const u32x4* col = a.codes + j;
    u32x4 nxt = __builtin_nontemporal_load(gl(col));
    for (int g = 0; g < G; ++g) {
        const float s = __half2float(a.scales[(long long)g * N + j]);
        float acc[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) acc[r] = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const u32x4 cur = nxt;
            const int idx_n = 4 * g + h + 1;
            if (idx_n < 4 * G) nxt = __builtin_nontemporal_load(gl(col + (long long)idx_n * N));
            screen_dot4_q32<MR>(cur, a.xh, M, K, g * 128 + h * 32, acc);
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) out[r] += s * (acc[r] - 23.5f * (r < M ? gsum[r][g] : 0.f));
    }

    const float e4 = a.enorm[j];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (r < M) {
            const float v = out[r];
            const long long at = (long long)r * N + j;
            if (a.y_f32 != nullptr) a.y_f32[at] = v;
            float m = screen_store_y(a.y, a.y_kind, at, v);
            float u = screen_ub_safe(v, xnorm[r], e4, a.y_kind);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                m = fmaxf(m, __shfl_xor(m, o, 32));
                u = fmaxf(u, __shfl_xor(u, o, 32));
            }
            if (lane == 0) {
                wmax[r][wave] = m;
                wub[r][wave] = u;
            }
        }
    }
    lds_barrier();
    if (tid < M) {
        const long long at = (long long)tid * (N >> 7) + blockIdx.x;
        a.bmax[at] = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const long long uat = at * 4;
        a.bub[uat + 0] = wub[tid][0];
        a.bub[uat + 1] = wub[tid][1];
        a.bub[uat + 2] = wub[tid][2];
        a.bub[uat + 3] = wub[tid][3];
    }
}

#include "exl3/head_screen_w12.hpp"

// Find each row's exact k_req[r]-th largest logit over list0 blocks (scored by mm16) and emit 4-bit wave mask need_s2.
__device__ __forceinline__ void screen_mark_body(const HeadScreenMarkArgs& a) {
    __shared__ uint8_t done[kScreenMaxBlocks];
    __shared__ uint8_t row_dup[4][kScreenMaxHot];
    __shared__ float wmax[16];
    __shared__ float best_s[kScreenMaxRows];
    __shared__ int sm_cnt[16][16];
    __shared__ uint32_t sh_step[4][3];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x);
    const int nb = a.N >> 7, M = a.M, hot = a.hot;
    const bool par = (gx > 1 && a.flags != nullptr);
    for (int b = tid; b < nb; b += 512) done[b] = 0u;
    lds_barrier();
    for (int i = tid; i < M * hot; i += 512) {
        const int blk = a.list0[i];
        if (blk >= 0 && blk < nb) done[blk] = 1u;
    }
    lds_barrier();
    const int n_cols = hot * 128;
    const int ng = par ? 1 : ((M <= 1) ? 1 : (M == 2 && n_cols <= 4096) ? 2 : (n_cols <= 2048 ? 4 : (n_cols <= 4096 ? 2 : 1)));
    const int gw = 16 / ng, g = wave / gw, lwave = wave - g * gw, gtid = lwave * 32 + lane, gthr = gw * 32;
    const int n_per = (n_cols + gthr - 1) / gthr, end_shift = (a.y_kind == 2) ? 16 : 0;
    const int r_beg = par ? bx : 0, r_end = par ? min(bx + 1, M) : M;
    for (int r0 = r_beg; r0 < r_end; r0 += ng) {
        const int r = r0 + g;
        const bool active = (r < M);
        const int k_req = (active && a.k_req != nullptr) ? a.k_req[r] : 1;
        if (active && gtid < hot) {
            const int blk = a.list0[r * hot + gtid];
            uint8_t dup = (blk < 0 || blk >= nb) ? 1u : 0u;
            for (int p = 0; p < gtid && !dup; ++p)
                if (a.list0[r * hot + p] == blk) dup = 1u;
            row_dup[g][gtid] = dup;
        }
        if (gtid == 0) { sh_step[g][0] = 0u; sh_step[g][1] = 0u; sh_step[g][2] = 0u; }
        lds_barrier();

        uint32_t kv[16];
        uint16_t vmask = 0u;
        float lmax = __int_as_float(0xff800000);
        int lnan = 0;
        if (active) {
            if (k_req <= 1) {
                for (int idx = gtid; idx < n_cols; idx += gthr) {
                    const int blk = a.list0[r * hot + (idx >> 7)];
                    if (blk >= 0 && blk < nb) {
                        const float v = screen_load_y(a.y, a.y_kind, (long long)r * a.N + blk * 128 + (idx & 127));
                        if (!(v == v)) lnan = 1;
                        lmax = fmaxf(lmax, v);
                    }
                }
            } else {
                for (int j = 0; j < n_per; ++j) {
                    const int idx = gtid + j * gthr;
                    if (idx < n_cols && !row_dup[g][idx >> 7]) {
                        const int blk = a.list0[r * hot + (idx >> 7)];
                        const float v = screen_load_y(a.y, a.y_kind, (long long)r * a.N + blk * 128 + (idx & 127));
                        if (!(v == v)) lnan = 1;
                        else { kv[j] = screen_ord(v); vmask |= static_cast<uint16_t>(1u << j); }
                    }
                }
            }
            if (__ballot(lnan != 0) && lane == 0) atomicOr(&sh_step[g][2], 1u);
            if (k_req <= 1) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, o, 32));
                if (lane == 0) wmax[wave] = lmax;
            }
        }
        lds_barrier();

        bool any_radix = false;
        for (int gg = 0; gg < ng && r0 + gg < M; ++gg)
            if (((a.k_req != nullptr) ? a.k_req[r0 + gg] : 1) > 1) any_radix = true;
        if (active && k_req <= 1 && lwave == 0) {
            float gm = (lane < gw) ? wmax[g * gw + lane] : __int_as_float(0xff800000);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor(gm, o, 32));
            if (lane == 0) {
                const float thr = (sh_step[g][2] != 0u) ? __int_as_float(0xff800000) : gm;
                best_s[r] = thr;
                a.best_val[r] = thr;
            }
        }
        if (any_radix) {
            uint32_t prefix = 0u, mask = 0u;
            int rem = k_req;
            const bool do_r = (active && k_req > 1);
            for (int shift = 28; shift >= end_shift; shift -= 4) {
                if (lane < 16) sm_cnt[wave][lane] = 0;
                lds_barrier();
                if (do_r && sh_step[g][2] == 0u) {
                    for (int j = 0; j < n_per; ++j)
                        if (((vmask >> j) & 1u) != 0u && (kv[j] & mask) == prefix)
                            atomicAdd(&sm_cnt[wave][(kv[j] >> shift) & 15u], 1);
                }
                lds_barrier();
                if (do_r && sh_step[g][2] == 0u && lwave == 0) {
                    int tot = 0;
                    if (lane < 16) for (int w = 0; w < gw; ++w) tot += sm_cnt[g * gw + w][15 - lane];
                    int inc = tot;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const int p = __shfl_up(inc, o, 32);
                        if (lane >= o) inc += p;
                    }
                    const unsigned int ge = __ballot(lane < 16 && inc >= rem);
                    if (ge == 0u) {
                        if (lane == 0) sh_step[g][2] = 1u;
                    } else if (lane == __ffs(ge) - 1) {
                        sh_step[g][0] = static_cast<uint32_t>(15 - lane);
                        sh_step[g][1] = static_cast<uint32_t>(rem - (inc - tot));
                    }
                }
                lds_barrier();
                if (do_r && sh_step[g][2] == 0u) {
                    prefix |= sh_step[g][0] << shift;
                    mask |= 15u << shift;
                    rem = static_cast<int>(sh_step[g][1]);
                }
            }
            if (do_r && gtid == 0) {
                if (end_shift == 16 && (prefix & 0x80000000u) == 0u) prefix |= 0xffffu;
                const float thr = (sh_step[g][2] != 0u) ? __int_as_float(0xff800000) : screen_unord(prefix);
                best_s[r] = thr;
                a.best_val[r] = thr;
            }
        }
        lds_barrier();
    }

    if (par) {
        if (bx < M) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
            if (tid == 0) __scoped_atomic_fetch_add(&a.flags[0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        if (tid == 0) {
            while (__scoped_atomic_load_n(&a.flags[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < static_cast<unsigned>(M))
                __builtin_amdgcn_s_sleep(1);
            if (__scoped_atomic_fetch_add(&a.flags[1], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == static_cast<unsigned>(gx)) {
                __scoped_atomic_store_n(&a.flags[0], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&a.flags[1], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        if (tid < M) best_s[tid] = a.best_val[tid];
        lds_barrier();
    }
    const int b_lo = par ? (nb * bx) / gx : 0;
    const int b_hi = par ? (nb * (bx + 1)) / gx : nb;
    for (int b = b_lo + tid; b < b_hi; b += 512) {
        uint8_t mask4 = 0u;
        if (!done[b]) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                for (int r = 0; r < M; ++r) {
                    if (!(a.bub4[((long long)r * nb + b) * 4 + w] < best_s[r])) { mask4 |= static_cast<uint8_t>(1u << w); break; }
                }
            }
        }
        a.need_s2[b] = mask4;
    }
}

// Stage 2: cooperative-wave sparse column refinement using column-major 4-bit residual Plane 2.
template <int MR>
__device__ __forceinline__ void screen_refine_body(const HeadScreenRefineArgs& a) {
    const int tid = threadIdx.x;
    const uint8_t wmask = a.need_s2[blockIdx.x];
    if (wmask == 0u) {
        if (tid == 0) a.surv_list[blockIdx.x] = -1;
        return;
    }
    __shared__ float gsum32[MR][kScreenMaxK / 32];
    __shared__ float xnorm[MR];
    __shared__ float best[MR];
    __shared__ uint8_t surv_cols[128];
    __shared__ uint32_t surv_rmask[128];
    __shared__ int wcnt[4];
    __shared__ int woff[4];
    __shared__ uint32_t sh_need;
    const int lane = tid & 31, wave = tid >> 5;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7, n_q = K >> 5;

    if (tid < M) {
        xnorm[tid] = a.xstats[tid];
        best[tid] = a.best_val[tid];
    }
    for (int i = tid; i < M * n_q; i += 128) {
        const int r = i / n_q, gh = i - r * n_q;
        gsum32[r][gh] = a.xstats[M + i];
    }
    if (tid == 0) sh_need = 0u;
    lds_barrier();

    uint32_t rmask = 0u;
    if (((wmask >> wave) & 1u) != 0u) {
        const int j = blockIdx.x * 128 + tid;
        const float e4 = a.enorm4[j];
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < M) {
                const float v4 = a.y_f32[(long long)r * N + j];
                if (!(screen_ub_safe(v4, xnorm[r], e4, a.y_kind) < best[r])) rmask |= (1u << r);
            }
        }
    }
    const uint32_t bm = __ballot(rmask != 0u);
    if (lane == 0) wcnt[wave] = __popc(bm);
    lds_barrier();
    if (tid == 0) {
        int acc = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            woff[w] = acc;
            acc += wcnt[w];
        }
    }
    lds_barrier();
    const int n_surv = woff[3] + wcnt[3];
    if (n_surv == 0) {
        if (tid == 0) a.surv_list[blockIdx.x] = -1;
        return;
    }
    if (rmask != 0u) {
        const int pos = woff[wave] + __popc(bm & ((1u << lane) - 1u));
        surv_cols[pos] = static_cast<uint8_t>(tid);
        surv_rmask[pos] = rmask;
    }
    lds_barrier();

    uint32_t wave_need = 0u;
    for (int si = wave; si < n_surv; si += 4) {
        const int j = blockIdx.x * 128 + static_cast<int>(surv_cols[si]);
        const u32x4* cptr = a.codes2 + (long long)j * n_q;
        const __half* sptr = a.scales2 + (long long)j * G;
        const float e6 = a.enorm6[j];
        uint32_t rm = static_cast<uint32_t>(surv_rmask[si]);
        u32x4 c[2] = {{}, {}};
        float sc[2] = {0.f, 0.f};
        if (n_q <= 64) {
            if (lane < n_q) { c[0] = __builtin_nontemporal_load(gl(cptr + lane)); sc[0] = __half2float(sptr[lane >> 2]); }
            if (lane + 32 < n_q) { c[1] = __builtin_nontemporal_load(gl(cptr + lane + 32)); sc[1] = __half2float(sptr[(lane + 32) >> 2]); }
        }
        while (rm != 0u) {
            const int r = __ffs(rm) - 1;
            rm &= rm - 1u;
            const __half* xr = a.xh + (long long)r * K;
            float d = 0.f;
            if (n_q <= 64) {
#pragma clang loop unroll(disable)
                for (int st = 0; st < 2; ++st) {
                    const int gh = lane + st * 32;
                    if (gh < n_q) d += sc[st] * (screen_dot4_q32_1(c[st], xr + gh * 32) - 23.5f * gsum32[r][gh]);
                }
            } else {
                for (int gh = lane; gh < n_q; gh += 32) {
                    const u32x4 cur = __builtin_nontemporal_load(gl(cptr + gh));
                    d += __half2float(sptr[gh >> 2]) * (screen_dot4_q32_1(cur, xr + gh * 32) - 23.5f * gsum32[r][gh]);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor(d, o, 32);
            if (lane == 0) {
                const long long at = (long long)r * N + j;
                const float v8 = a.y_f32[at] + d;
                (void)screen_store_y(a.y, a.y_kind, at, v8);
                if (!(screen_ub_safe(v8, xnorm[r], e6, a.y_kind) < best[r])) wave_need = 1u;
            }
        }
    }
    if (lane == 0 && wave_need != 0u) atomicOr(&sh_need, 1u);
    lds_barrier();
    if (tid == 0) a.surv_list[blockIdx.x] = (sh_need != 0u) ? static_cast<int>(blockIdx.x) : -1;
}

#endif

}  // namespace tf_exl3
