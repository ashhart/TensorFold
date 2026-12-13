// Barrier-free software-pipelined gfx1201 small-M mul24 decode K-loops (raw [K/16,N/16,TW] and N-block-major [N/128,K/16,8,TW], <=64 VGPRs).

#pragma once

#if TF_DEVICE_WMMA_GFX12

template <int K2>
__device__ __forceinline__ void m24_prefetch_w0(const uint32_t* wp0, int lane,
                                                uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    constexpr int TW = 4 * K2;
    p0 = __builtin_nontemporal_load(gl(wp0 + lane));
    if constexpr (K2 == 8) {
        p1 = __builtin_nontemporal_load(gl(wp0 + 32 + lane));
    } else {
        const int lhi = 32 + (lane & 15);
        p1 = __builtin_nontemporal_load(gl(wp0 + lhi));
        p2 = __builtin_nontemporal_load(gl(wp0 + TW + lane));
        p3 = __builtin_nontemporal_load(gl(wp0 + TW + lhi));
    }
}

// Continuous i8a8 WMMA K-loop over `n_kb` pre-staged 128-K blocks in `xs_all` (KWK=2 or 1, 0 barriers; optional PREFETCHED first-step weights).
template <int K2, int KWK, bool PREFETCHED = false>
__device__ __forceinline__ void m24_dec_kloop_i8(
    const uint32_t* t_nb, long long stride_k, int kb_start, int wn,
    const int8_t* xs_all, const float* xsc_all,
    int n_kb, int stride_m, int valid_m, int mr, int wk, int h, int lane, f32x8 (&acc)[2],
    uint32_t pre0 = 0u, uint32_t pre1 = 0u, uint32_t pre2 = 0u, uint32_t pre3 = 0u) {
    constexpr int TW = 4 * K2;
    constexpr int kSteps = 8 / KWK;
    const long long step_stride = static_cast<long long>(KWK) * stride_k;
    const int total_steps = n_kb * kSteps;
    const uint32_t* wp = t_nb + static_cast<long long>((kb_start << 3) + wk) * stride_k + wn * 2 * TW;

    if constexpr (K2 == 8) {
        uint32_t c0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t c1 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + 32 + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t n1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + 32 + lane)) : 0u;
        wp += step_stride;
        uint32_t p0 = (total_steps > 2) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t p1 = (total_steps > 2) ? __builtin_nontemporal_load(gl(wp + 32 + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 3;
        const bool m1_fast = (uniform_i32(valid_m) == 1);

        for (int kb = 0; kb < n_kb; ++kb) {
            i32x8 g0 = i32x8{}, g1 = i32x8{};
            const int8_t* x_row = xs_all + (kb * stride_m + mr) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(x_row + s * (KWK * 16));
                uint32_t f0 = 0u, f1 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    f1 = __builtin_nontemporal_load(gl(wp + 32 + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0_0 = __shfl(c0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(c1, (lane - 1) & 31, 32);
                g0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, xa, true, decode_mul24_i8_k8_words(w0_0, c0), g0, false);
                g1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, xa, true, decode_mul24_i8_k8_words(w0_1, c1), g1, false);
                c0 = n0; c1 = n1;
                n0 = p0; n1 = p1;
                p0 = f0; p1 = f1;
                __builtin_amdgcn_sched_barrier(0);
            }
            const float* sc_kb = xsc_all + kb * stride_m;
            if (m1_fast) {
                const float sc = (h == 0) ? sc_kb[0] : 0.f;
                acc[0][0] = __builtin_fmaf(sc, static_cast<float>(g0[0]), acc[0][0]);
                acc[1][0] = __builtin_fmaf(sc, static_cast<float>(g1[0]), acc[1][0]);
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = 8 * h + r;
                    const float sc = (rr < valid_m) ? sc_kb[rr] : 0.f;
                    acc[0][r] = __builtin_fmaf(sc, static_cast<float>(g0[r]), acc[0][r]);
                    acc[1][r] = __builtin_fmaf(sc, static_cast<float>(g1[r]), acc[1][r]);
                }
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + lhi));
        uint32_t lo1 = PREFETCHED ? pre2 : __builtin_nontemporal_load(gl(wp + TW + lane));
        uint32_t hi1 = PREFETCHED ? pre3 : __builtin_nontemporal_load(gl(wp + TW + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        uint32_t nlo1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lane)) : 0u;
        uint32_t nhi1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;
        const bool m1_fast = (uniform_i32(valid_m) == 1);

        for (int kb = 0; kb < n_kb; ++kb) {
            i32x8 g0 = i32x8{}, g1 = i32x8{};
            const int8_t* x_row = xs_all + (kb * stride_m + mr) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(x_row + s * (KWK * 16));
                uint32_t flo0 = 0u, fhi0 = 0u, flo1 = 0u, fhi1 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    flo1 = __builtin_nontemporal_load(gl(wp + TW + lane));
                    fhi1 = __builtin_nontemporal_load(gl(wp + TW + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                g0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, xa, true, decode_mul24_i8_k12_words(lo0, hi0, lane), g0, false);
                g1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, xa, true, decode_mul24_i8_k12_words(lo1, hi1, lane), g1, false);
                lo0 = nlo0; hi0 = nhi0; lo1 = nlo1; hi1 = nhi1;
                nlo0 = flo0; nhi0 = fhi0; nlo1 = flo1; nhi1 = fhi1;
            }
            const float* sc_kb = xsc_all + kb * stride_m;
            if (m1_fast) {
                const float sc = (h == 0) ? sc_kb[0] : 0.f;
                acc[0][0] = __builtin_fmaf(sc, static_cast<float>(g0[0]), acc[0][0]);
                acc[1][0] = __builtin_fmaf(sc, static_cast<float>(g1[0]), acc[1][0]);
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = 8 * h + r;
                    const float sc = (rr < valid_m) ? sc_kb[rr] : 0.f;
                    acc[0][r] = __builtin_fmaf(sc, static_cast<float>(g0[r]), acc[0][r]);
                    acc[1][r] = __builtin_fmaf(sc, static_cast<float>(g1[r]), acc[1][r]);
                }
            }
        }
    }
}

// Continuous exact FP16 WMMA K-loop over `n_kb` pre-staged 128-K blocks in `xs_all[n_kb * stride_m * 128]`.
template <int K2, bool PREFETCHED = false>
__device__ __forceinline__ void m24_dec_kloop_f16(
    const uint32_t* t_nb, long long stride_k, int kb_start, int wn,
    const _Float16* xs_all, int n_kb, int stride_m, int mr, int wk, int h, int lane, f32x8 (&acc)[2],
    uint32_t pre0 = 0u, uint32_t pre1 = 0u, uint32_t pre2 = 0u, uint32_t pre3 = 0u) {
    constexpr int TW = 4 * K2;
    const long long step_stride = 2LL * stride_k;
    const int total_steps = n_kb * 4;
    const uint32_t* wp = t_nb + static_cast<long long>((kb_start << 3) + wk) * stride_k + wn * 2 * TW;

    if constexpr (K2 == 8) {
        uint32_t c0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t c1 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + 32 + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t n1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + 32 + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row = xs_all + (kb * stride_m + mr) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const f16x8 xa = *reinterpret_cast<const f16x8*>(x_row + s * 32);
                uint32_t f0 = 0u, f1 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    f1 = __builtin_nontemporal_load(gl(wp + 32 + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0_0 = __shfl(c0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(c1, (lane - 1) & 31, 32);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    xa, i8_frag_to_f16(decode_mul24_i8_k8_words(w0_0, c0)), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    xa, i8_frag_to_f16(decode_mul24_i8_k8_words(w0_1, c1)), acc[1]);
                c0 = n0; c1 = n1;
                n0 = f0; n1 = f1;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + lhi));
        uint32_t lo1 = PREFETCHED ? pre2 : __builtin_nontemporal_load(gl(wp + TW + lane));
        uint32_t hi1 = PREFETCHED ? pre3 : __builtin_nontemporal_load(gl(wp + TW + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        uint32_t nlo1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lane)) : 0u;
        uint32_t nhi1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row = xs_all + (kb * stride_m + mr) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const f16x8 xa = *reinterpret_cast<const f16x8*>(x_row + s * 32);
                uint32_t flo0 = 0u, fhi0 = 0u, flo1 = 0u, fhi1 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    flo1 = __builtin_nontemporal_load(gl(wp + TW + lane));
                    fhi1 = __builtin_nontemporal_load(gl(wp + TW + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    xa, i8_frag_to_f16(decode_mul24_i8_k12_words(lo0, hi0, lane)), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    xa, i8_frag_to_f16(decode_mul24_i8_k12_words(lo1, hi1, lane)), acc[1]);
                lo0 = nlo0; hi0 = nhi0; lo1 = nlo1; hi1 = nhi1;
                nlo0 = flo0; nhi0 = fhi0; nlo1 = flo1; nhi1 = fhi1;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}


// 2x16-row (M=17..32) i8a8 WMMA K-loop: decodes each weight tile ONCE and applies to both 16-row tiles.
template <int K2, int KWK, bool PREFETCHED = false>
__device__ __forceinline__ void m24_dec_kloop_i8_m32(
    const uint32_t* t_nb, long long stride_k, int kb_start, int wn,
    const int8_t* xs_all, const float* xsc_all,
    int n_kb, int stride_m, int m1_valid, int mr0, int mr1, int wk, int h, int lane,
    f32x8 (&acc0)[2], f32x8 (&acc1)[2],
    uint32_t pre0 = 0u, uint32_t pre1 = 0u, uint32_t pre2 = 0u, uint32_t pre3 = 0u) {
    constexpr int TW = 4 * K2;
    constexpr int kSteps = 8 / KWK;
    const long long step_stride = static_cast<long long>(KWK) * stride_k;
    const int total_steps = n_kb * kSteps;
    const uint32_t* wp = t_nb + static_cast<long long>((kb_start << 3) + wk) * stride_k + wn * 2 * TW;

    if constexpr (K2 == 8) {
        uint32_t c0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t c1 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + 32 + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t n1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + 32 + lane)) : 0u;
        wp += step_stride;
        uint32_t p0 = (total_steps > 2) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t p1 = (total_steps > 2) ? __builtin_nontemporal_load(gl(wp + 32 + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 3;

        for (int kb = 0; kb < n_kb; ++kb) {
            i32x8 g00 = i32x8{}, g01 = i32x8{}, g10 = i32x8{}, g11 = i32x8{};
            const int8_t* x_row0 = xs_all + (kb * stride_m + mr0) * 128 + wk * 16 + 8 * h;
            const int8_t* x_row1 = xs_all + (kb * stride_m + mr1) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const i32x2 xa0 = *reinterpret_cast<const i32x2*>(x_row0 + s * (KWK * 16));
                const i32x2 xa1 = *reinterpret_cast<const i32x2*>(x_row1 + s * (KWK * 16));
                uint32_t f0 = 0u, f1 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    f1 = __builtin_nontemporal_load(gl(wp + 32 + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0_0 = __shfl(c0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(c1, (lane - 1) & 31, 32);
                const i32x2 b0 = decode_mul24_i8_k8_words(w0_0, c0);
                const i32x2 b1 = decode_mul24_i8_k8_words(w0_1, c1);
                g00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, b0, g00, false);
                g01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, b1, g01, false);
                g10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, b0, g10, false);
                g11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, b1, g11, false);
                c0 = n0; c1 = n1;
                n0 = p0; n1 = p1;
                p0 = f0; p1 = f1;
                __builtin_amdgcn_sched_barrier(0);
            }
            const float* sc_kb = xsc_all + kb * stride_m;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 8 * h + r;
                const float sc0 = sc_kb[rr];
                const float sc1 = (rr < m1_valid) ? sc_kb[16 + rr] : 0.f;
                acc0[0][r] = __builtin_fmaf(sc0, static_cast<float>(g00[r]), acc0[0][r]);
                acc0[1][r] = __builtin_fmaf(sc0, static_cast<float>(g01[r]), acc0[1][r]);
                acc1[0][r] = __builtin_fmaf(sc1, static_cast<float>(g10[r]), acc1[0][r]);
                acc1[1][r] = __builtin_fmaf(sc1, static_cast<float>(g11[r]), acc1[1][r]);
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + lhi));
        uint32_t lo1 = PREFETCHED ? pre2 : __builtin_nontemporal_load(gl(wp + TW + lane));
        uint32_t hi1 = PREFETCHED ? pre3 : __builtin_nontemporal_load(gl(wp + TW + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        uint32_t nlo1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lane)) : 0u;
        uint32_t nhi1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            i32x8 g00 = i32x8{}, g01 = i32x8{}, g10 = i32x8{}, g11 = i32x8{};
            const int8_t* x_row0 = xs_all + (kb * stride_m + mr0) * 128 + wk * 16 + 8 * h;
            const int8_t* x_row1 = xs_all + (kb * stride_m + mr1) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const i32x2 xa0 = *reinterpret_cast<const i32x2*>(x_row0 + s * (KWK * 16));
                const i32x2 xa1 = *reinterpret_cast<const i32x2*>(x_row1 + s * (KWK * 16));
                uint32_t flo0 = 0u, fhi0 = 0u, flo1 = 0u, fhi1 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    flo1 = __builtin_nontemporal_load(gl(wp + TW + lane));
                    fhi1 = __builtin_nontemporal_load(gl(wp + TW + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                const i32x2 b0 = decode_mul24_i8_k12_words(lo0, hi0, lane);
                const i32x2 b1 = decode_mul24_i8_k12_words(lo1, hi1, lane);
                g00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, b0, g00, false);
                g01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, b1, g01, false);
                g10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, b0, g10, false);
                g11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, b1, g11, false);
                lo0 = nlo0; hi0 = nhi0; lo1 = nlo1; hi1 = nhi1;
                nlo0 = flo0; nhi0 = fhi0; nlo1 = flo1; nhi1 = fhi1;
            }
            const float* sc_kb = xsc_all + kb * stride_m;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 8 * h + r;
                const float sc0 = sc_kb[rr];
                const float sc1 = (rr < m1_valid) ? sc_kb[16 + rr] : 0.f;
                acc0[0][r] = __builtin_fmaf(sc0, static_cast<float>(g00[r]), acc0[0][r]);
                acc0[1][r] = __builtin_fmaf(sc0, static_cast<float>(g01[r]), acc0[1][r]);
                acc1[0][r] = __builtin_fmaf(sc1, static_cast<float>(g10[r]), acc1[0][r]);
                acc1[1][r] = __builtin_fmaf(sc1, static_cast<float>(g11[r]), acc1[1][r]);
            }
        }
    }
}

// 2x16-row (M=17..32) exact FP16 WMMA K-loop: decodes each weight tile ONCE for both 16-row tiles.
template <int K2, bool PREFETCHED = false>
__device__ __forceinline__ void m24_dec_kloop_f16_m32(
    const uint32_t* t_nb, long long stride_k, int kb_start, int wn,
    const _Float16* xs_all, int n_kb, int stride_m, int mr0, int mr1, int wk, int h, int lane,
    f32x8 (&acc0)[2], f32x8 (&acc1)[2],
    uint32_t pre0 = 0u, uint32_t pre1 = 0u, uint32_t pre2 = 0u, uint32_t pre3 = 0u) {
    constexpr int TW = 4 * K2;
    const long long step_stride = 2LL * stride_k;
    const int total_steps = n_kb * 4;
    const uint32_t* wp = t_nb + static_cast<long long>((kb_start << 3) + wk) * stride_k + wn * 2 * TW;

    if constexpr (K2 == 8) {
        uint32_t c0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t c1 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + 32 + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t n1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + 32 + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row0 = xs_all + (kb * stride_m + mr0) * 128 + wk * 16 + 8 * h;
            const _Float16* x_row1 = xs_all + (kb * stride_m + mr1) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const f16x8 xa0 = *reinterpret_cast<const f16x8*>(x_row0 + s * 32);
                const f16x8 xa1 = *reinterpret_cast<const f16x8*>(x_row1 + s * 32);
                uint32_t f0 = 0u, f1 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    f1 = __builtin_nontemporal_load(gl(wp + 32 + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0_0 = __shfl(c0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(c1, (lane - 1) & 31, 32);
                const f16x8 b0 = i8_frag_to_f16(decode_mul24_i8_k8_words(w0_0, c0));
                const f16x8 b1 = i8_frag_to_f16(decode_mul24_i8_k8_words(w0_1, c1));
                acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b0, acc0[0]);
                acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b1, acc0[1]);
                acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b0, acc1[0]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b1, acc1[1]);
                c0 = n0; c1 = n1;
                n0 = f0; n1 = f1;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + lhi));
        uint32_t lo1 = PREFETCHED ? pre2 : __builtin_nontemporal_load(gl(wp + TW + lane));
        uint32_t hi1 = PREFETCHED ? pre3 : __builtin_nontemporal_load(gl(wp + TW + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        uint32_t nlo1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lane)) : 0u;
        uint32_t nhi1 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + TW + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row0 = xs_all + (kb * stride_m + mr0) * 128 + wk * 16 + 8 * h;
            const _Float16* x_row1 = xs_all + (kb * stride_m + mr1) * 128 + wk * 16 + 8 * h;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const f16x8 xa0 = *reinterpret_cast<const f16x8*>(x_row0 + s * 32);
                const f16x8 xa1 = *reinterpret_cast<const f16x8*>(x_row1 + s * 32);
                uint32_t flo0 = 0u, fhi0 = 0u, flo1 = 0u, fhi1 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    flo1 = __builtin_nontemporal_load(gl(wp + TW + lane));
                    fhi1 = __builtin_nontemporal_load(gl(wp + TW + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                const f16x8 b0 = i8_frag_to_f16(decode_mul24_i8_k12_words(lo0, hi0, lane));
                const f16x8 b1 = i8_frag_to_f16(decode_mul24_i8_k12_words(lo1, hi1, lane));
                acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b0, acc0[0]);
                acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b1, acc0[1]);
                acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b0, acc1[0]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b1, acc1[1]);
                lo0 = nlo0; hi0 = nhi0; lo1 = nlo1; hi1 = nhi1;
                nlo0 = flo0; nhi0 = fhi0; nlo1 = flo1; nhi1 = fhi1;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12
