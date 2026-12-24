// Barrier-free pipelined gfx1201 small-M mul24 decode K-loops (kWN=8, kWK=1, kNT=1, sequential K=16 order).

#pragma once

#if TF_DEVICE_WMMA_GFX12

template <int K2>
__device__ __forceinline__ void m24_prefetch_w0(const uint32_t* wp0, int lane, uint32_t& p0, uint32_t& p1) {
    p0 = __builtin_nontemporal_load(gl(wp0 + lane));
    if constexpr (K2 != 8) {
        const int lhi = 32 + (lane & 15);
        p1 = __builtin_nontemporal_load(gl(wp0 + lhi));
    }
}

// Continuous exact FP16 WMMA K-loop over `n_kb` pre-staged 128-K blocks in `xs_all[n_kb * stride_m * 128]`.
template <int K2, bool PREFETCHED = false>
__device__ __forceinline__ void m24_dec_kloop_f16(
    const uint32_t* t_nb, long long stride_k, int kb_start, int wn,
    const _Float16* xs_all, int n_kb, int stride_m, int mr, int h, int lane, f32x8& acc,
    uint32_t pre0 = 0u, uint32_t pre1 = 0u) {
    constexpr int TW = 4 * K2;
    const long long step_stride = stride_k;
    const int total_steps = n_kb * 8;
    const uint32_t* wp = t_nb + static_cast<long long>(kb_start << 3) * stride_k + wn * TW;

    if constexpr (K2 == 8) {
        uint32_t c0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row = xs_all + (kb * stride_m + mr) * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const f16x8 xa = *reinterpret_cast<const f16x8*>(x_row + s * 16);
                uint32_t f0 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0 = __shfl(c0, (lane - 1) & 31, 32);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    xa, i8_frag_to_f16(decode_mul24_i8_k8_words(w0, c0)), acc);
                c0 = n0;
                n0 = f0;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row = xs_all + (kb * stride_m + mr) * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const f16x8 xa = *reinterpret_cast<const f16x8*>(x_row + s * 16);
                uint32_t flo0 = 0u, fhi0 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    xa, i8_frag_to_f16(decode_mul24_i8_k12_words(lo0, hi0, lane)), acc);
                lo0 = nlo0; hi0 = nhi0;
                nlo0 = flo0; nhi0 = fhi0;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

// 2x16-row (M=17..32) exact FP16 WMMA K-loop: decodes each weight tile ONCE for both 16-row tiles.
template <int K2, bool PREFETCHED = false>
__device__ __forceinline__ void m24_dec_kloop_f16_m32(
    const uint32_t* t_nb, long long stride_k, int kb_start, int wn,
    const _Float16* xs_all, int n_kb, int stride_m, int mr0, int mr1, int h, int lane,
    f32x8& acc0, f32x8& acc1, uint32_t pre0 = 0u, uint32_t pre1 = 0u) {
    constexpr int TW = 4 * K2;
    const long long step_stride = stride_k;
    const int total_steps = n_kb * 8;
    const uint32_t* wp = t_nb + static_cast<long long>(kb_start << 3) * stride_k + wn * TW;

    if constexpr (K2 == 8) {
        uint32_t c0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row0 = xs_all + (kb * stride_m + mr0) * 128 + 8 * h;
            const _Float16* x_row1 = xs_all + (kb * stride_m + mr1) * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const f16x8 xa0 = *reinterpret_cast<const f16x8*>(x_row0 + s * 16);
                const f16x8 xa1 = *reinterpret_cast<const f16x8*>(x_row1 + s * 16);
                uint32_t f0 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0 = __shfl(c0, (lane - 1) & 31, 32);
                const f16x8 b0 = i8_frag_to_f16(decode_mul24_i8_k8_words(w0, c0));
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b0, acc1);
                c0 = n0;
                n0 = f0;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = PREFETCHED ? pre0 : __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = PREFETCHED ? pre1 : __builtin_nontemporal_load(gl(wp + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const _Float16* x_row0 = xs_all + (kb * stride_m + mr0) * 128 + 8 * h;
            const _Float16* x_row1 = xs_all + (kb * stride_m + mr1) * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const f16x8 xa0 = *reinterpret_cast<const f16x8*>(x_row0 + s * 16);
                const f16x8 xa1 = *reinterpret_cast<const f16x8*>(x_row1 + s * 16);
                uint32_t flo0 = 0u, fhi0 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                const f16x8 b0 = i8_frag_to_f16(decode_mul24_i8_k12_words(lo0, hi0, lane));
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b0, acc1);
                lo0 = nlo0; hi0 = nhi0;
                nlo0 = flo0; nhi0 = fhi0;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12
