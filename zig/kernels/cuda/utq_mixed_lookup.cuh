// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "utq_decode.cuh"

namespace utq {
// Block-wide slot sharing: keep one independent four-warp group per output tile with ordered FP32 sums.
__device__ __forceinline__ void mixed_lookup(
    const uint32_t* words, const float* scales, const __nv_bfloat16* x,
    const uint32_t* ids, float* dst, const int8_t* small, const int8_t* large,
    int n, int k, int slots, int split, const uint8_t* pairs, const uint64_t* offsets) {
    alignas(16) __shared__ float scratch[1024 + 2 * 4 * 32];
    const uint32_t e = ids[blockIdx.y];
#define UTQ_CASE(CB, R, LUT) case utq_rate_code<CB, R>(): \
    return utq_decode_sk_impl<CB, R, 1, true>(words, scales, x, ids, dst, LUT, n, k, slots, 1, split, \
                                              pairs, offsets, e, scratch)
    switch (pairs[e]) {
        UTQ_CASE(0, 3, small);
        UTQ_CASE(0, 4, small);
        UTQ_CASE(0, 5, small);
        UTQ_CASE(0, 6, small);
        UTQ_CASE(0, 7, small);
        UTQ_CASE(2, 8, large);
        UTQ_CASE(2, 9, large);
        UTQ_CASE(2, 10, large);
    }
#undef UTQ_CASE
}

// One CTA owns two 32-row tiles for 1..16 grouped rows and reuses unpacked weights across four rows.
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_mixed_grouped_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const UtqExpertTile& et,
    const uint32_t* __restrict__ src_tok,
    float* __restrict__ dst,
    const int8_t* __restrict__ lut,
    int N,
    int K,
    int slots,
    int split_k,
    const uint64_t* __restrict__ e_word_off,
    float* scratch) {
    constexpr uint32_t LUT_SZ = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 512u : 1024u);
    constexpr uint32_t SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint32_t nwords = 4u * BPW_X2;

    const int tile = threadIdx.x >> 7;
    const int rt = blockIdx.x * 2 + tile;
    const int sk = blockIdx.z;
    const int n_rt = N >> 5;
    if ((n_rt & 1) != 0 || blockIdx.x >= (n_rt >> 1)) return;

    const uint32_t e = et.expert;
    float* const s_lut = scratch;
    auto s_warp_acc = reinterpret_cast<float (*)[4][32]>(scratch + 1024 + tile * 4 * 4 * 32);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = (tid >> 5) & 3u;
    const uint32_t lane = tid & 31u;

    #pragma unroll
    for (uint32_t i = tid; i < LUT_SZ; i += 256u) {
        s_lut[i] = float(lut[i]) * LUT_UNIT_SCALE;
    }
    __syncthreads();

    const int n_cb = K >> 3;
    const int sk_tot = (split_k > 1) ? split_k : 1;
    const int cb_per = (n_cb + sk_tot - 1) / sk_tot;
    const int cb0 = sk * cb_per;
    const int cb1 = (cb0 + cb_per < n_cb) ? (cb0 + cb_per) : n_cb;
    const int cb_cnt = (cb1 > cb0) ? (cb1 - cb0) : 0;
    const int cb_per_w = (cb_cnt + 3) >> 2;
    const int w_cb0 = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    const UtqLaneRingPlan<BPW_X2> plan(lane);
    const uint32_t* w_base = words_all + e_word_off[e] + static_cast<size_t>(rt) * n_cb * nwords;
    const bool load_lo = (lane < nwords);
    const bool load_hi = (nwords > 32u) && (lane + 32u < nwords);

    for (uint32_t r0 = 0u; r0 < et.m_cnt; r0 += 4u) {
        const uint32_t b_cnt = (et.m_cnt - r0 < 4u) ? (et.m_cnt - r0) : 4u;
        const __nv_bfloat16* x_row[4];
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t g = et.m_start + r0 + ((b < b_cnt) ? b : 0u);
            const uint32_t ridx = src_tok ? src_tok[g] : g;
            x_row[b] = X_rot_bf16 + static_cast<size_t>(ridx) * K;
        }

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (w_cb0 < w_cb1) {
            auto prefetch_tile = [&](int cb_idx, uint32_t& r_lo, uint32_t& r_hi) {
                if (cb_idx < w_cb1) {
                    const uint32_t* tw = w_base + static_cast<size_t>(cb_idx) * nwords;
                    r_lo = load_lo ? __ldg(tw + lane) : 0u;
                    if constexpr (nwords > 32u) {
                        r_hi = load_hi ? __ldg(tw + lane + 32u) : 0u;
                    } else {
                        (void)load_hi;
                        r_hi = 0u;
                    }
                }
            };

            auto accum_tile = [&](int cb_idx, uint32_t r_lo, uint32_t r_hi) {
                uint32_t st[8];
                plan.unpack(r_lo, r_hi, st);
                float w[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint32_t idx = (st[q] * MUL_CONST) >> SHIFT;
                    w[q] = s_lut[idx];
                }
                const int k0 = cb_idx << 3;
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (b < b_cnt) {
                        const uint4 xpack = __ldg(reinterpret_cast<const uint4*>(x_row[b] + k0));
                        const float x0 = __uint_as_float(xpack.x << 16);
                        const float x1 = __uint_as_float(xpack.x & 0xFFFF0000u);
                        const float x2 = __uint_as_float(xpack.y << 16);
                        const float x3 = __uint_as_float(xpack.y & 0xFFFF0000u);
                        const float x4 = __uint_as_float(xpack.z << 16);
                        const float x5 = __uint_as_float(xpack.z & 0xFFFF0000u);
                        const float x6 = __uint_as_float(xpack.w << 16);
                        const float x7 = __uint_as_float(xpack.w & 0xFFFF0000u);
                        const float d0 = fmaf(w[0], x0, w[4] * x4);
                        const float d1 = fmaf(w[1], x1, w[5] * x5);
                        const float d2 = fmaf(w[2], x2, w[6] * x6);
                        const float d3 = fmaf(w[3], x3, w[7] * x7);
                        acc[b] += (d0 + d1) + (d2 + d3);
                    }
                }
            };

            // A single in-flight tile keeps the SM80 register allocation spill-free without changing CB order.
#if __CUDA_ARCH__ == 800
            constexpr int PIPE = 1;
#else
            constexpr int PIPE = (nwords <= 32u) ? 4 : 2;
#endif
            uint32_t p_lo[PIPE];
            uint32_t p_hi[PIPE];
            #pragma unroll
            for (int p = 0; p < PIPE; ++p) {
                p_lo[p] = 0u;
                p_hi[p] = 0u;
                prefetch_tile(w_cb0 + p, p_lo[p], p_hi[p]);
            }
            int cb = w_cb0;
            for (; cb + PIPE < w_cb1; cb += PIPE) {
                #pragma unroll
                for (int p = 0; p < PIPE; ++p) {
                    const uint32_t cur_lo = p_lo[p];
                    const uint32_t cur_hi = p_hi[p];
                    prefetch_tile(cb + p + PIPE, p_lo[p], p_hi[p]);
                    accum_tile(cb + p, cur_lo, cur_hi);
                }
            }
            #pragma unroll
            for (int p = 0; p < PIPE; ++p) {
                if (cb + p < w_cb1) accum_tile(cb + p, p_lo[p], p_hi[p]);
            }
        }

        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b < b_cnt) s_warp_acc[warp][b][lane] = acc[b];
        }
        __syncthreads();

        if (warp == 0u) {
            const int row = rt * 32 + static_cast<int>(lane);
            const size_t plane_stride = static_cast<size_t>(slots) * N;
            const float sc = (sk_tot == 1) ? __ldg(scales_all + static_cast<size_t>(e) * N + row) : 1.0f;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                if (b < b_cnt) {
                    const uint32_t g = et.m_start + r0 + b;
                    const float sum = ((s_warp_acc[0][b][lane] + s_warp_acc[1][b][lane]) +
                        s_warp_acc[2][b][lane]) + s_warp_acc[3][b][lane];
                    if (sk_tot == 1) {
                        dst[static_cast<size_t>(g) * N + row] = sum * sc;
                    } else {
                        dst[static_cast<size_t>(sk) * plane_stride + static_cast<size_t>(g) * N + row] = sum;
                    }
                }
            }
        }
        if (r0 + 4u < et.m_cnt) __syncthreads();
    }
}

__device__ __forceinline__ void mixed_grouped(
    const uint32_t* words, const float* scales, const __nv_bfloat16* x,
    const UtqExpertTile* tiles, const uint32_t* src_tok, float* dst,
    const int8_t* small, const int8_t* large,
    int n, int k, int slots, int split, const uint8_t* pairs, const uint64_t* offsets) {
    alignas(16) __shared__ float scratch[1024 + 2 * 4 * 4 * 32];
    const UtqExpertTile et = tiles[blockIdx.y];
    if (et.m_cnt == 0u) return;
#define UTQ_GCASE(CB, R, LUT) case utq_rate_code<CB, R>(): \
    return utq_mixed_grouped_impl<CB, R>(words, scales, x, et, src_tok, dst, LUT, n, k, slots, split, offsets, scratch)
    switch (pairs[et.expert]) {
        UTQ_GCASE(0, 3, small);
        UTQ_GCASE(0, 4, small);
        UTQ_GCASE(0, 5, small);
        UTQ_GCASE(0, 6, small);
        UTQ_GCASE(0, 7, small);
        UTQ_GCASE(2, 8, large);
        UTQ_GCASE(2, 9, large);
        UTQ_GCASE(2, 10, large);
    }
#undef UTQ_GCASE
}
}  // namespace utq
