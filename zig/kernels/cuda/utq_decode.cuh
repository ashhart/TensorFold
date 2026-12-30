// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/utq_mma.cuh"
#include "utq_common.cuh"

namespace utq {

// Deterministic 4-warp pipelined Split-K decode GEMV for MoE and dense projections (zero atomicAdd).
template <uint32_t CB_ID, uint32_t BPW_X2, int B_TOK, bool Mixed = false>
__device__ __forceinline__ void utq_decode_sk_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const uint32_t* __restrict__ expert_ids,
    float* __restrict__ Y_out_or_partial,
    const int8_t* __restrict__ lut,
    int N,
    int K,
    int n_groups,
    int B_actual,
    int split_k,
    const uint8_t* __restrict__ e_rate_cb,
    const uint64_t* __restrict__ e_word_off,
    uint32_t selected = 0, float* scratch = nullptr) {
    // In a mixed grid two independent four-warp tiles use the same staged codebook.
    constexpr int TILES = Mixed ? 2 : 1;
    static_assert(!Mixed || B_TOK == 1);
    constexpr uint32_t LUT_SZ = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 512u : 1024u);
    constexpr uint32_t SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint32_t nwords = 4u * BPW_X2;

    const int tile = Mixed ? threadIdx.x >> 7 : 0;
    const int rt = blockIdx.x * TILES + tile;
    const int g = blockIdx.y;
    const int sk = blockIdx.z;
    const int n_rt = N >> 5;
    // A partial group must never leave a block-wide barrier early.
    if (n_rt % TILES != 0 || blockIdx.x >= n_rt / TILES || g >= n_groups) return;
    const uint32_t e = Mixed ? selected : (expert_ids ? expert_ids[g] : static_cast<uint32_t>(g));
    constexpr uint8_t expected = utq_rate_code<CB_ID, BPW_X2>();
    if (!Mixed && e_rate_cb && e_rate_cb[e] != expected) return;

    alignas(16) __shared__ float local_lut[Mixed ? 1 : LUT_SZ];
    alignas(16) __shared__ float partials[Mixed ? 1 : 4 * TILES * B_TOK * 32];
    float* const s_lut = Mixed ? scratch : local_lut;
    float* const sums = Mixed ? scratch + 1024 : partials;
    auto s_warp_acc = reinterpret_cast<float (*)[B_TOK][32]>(sums + tile * 4 * B_TOK * 32);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = Mixed ? (tid >> 5) & 3u : tid >> 5;
    const uint32_t lane = tid & 31u;

    #pragma unroll
    for (uint32_t i = tid; i < LUT_SZ; i += 128u * TILES) {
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

    float acc[B_TOK];
    #pragma unroll
    for (int b = 0; b < B_TOK; ++b) acc[b] = 0.0f;

    if (w_cb0 < w_cb1) {
        const UtqLaneRingPlan<BPW_X2> plan(lane);
        const uint32_t* w_base = (Mixed || e_rate_cb)
            ? words_all + e_word_off[e] + static_cast<size_t>(rt) * n_cb * nwords
            : words_all + (static_cast<size_t>(e) * n_rt + rt) * static_cast<size_t>(n_cb) * nwords;
        const __nv_bfloat16* x_g = X_rot_bf16 + static_cast<size_t>(g) * B_actual * K;
        const bool load_lo = (lane < nwords);
        const bool load_hi = (nwords > 32u) && (lane + 32u < nwords);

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
            for (int b = 0; b < B_TOK; ++b) {
                if (b < B_actual) {
                    const uint4 xpack = __ldg(reinterpret_cast<const uint4*>(x_g + static_cast<size_t>(b) * K + k0));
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

        constexpr int PIPE = (nwords <= 32u) ? 4 : 2;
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
    for (int b = 0; b < B_TOK; ++b) {
        if (b < B_actual) s_warp_acc[warp][b][lane] = acc[b];
    }
    __syncthreads();

    if (warp == 0u) {
        const int row = rt * 32 + static_cast<int>(lane);
        const size_t plane_stride = static_cast<size_t>(n_groups) * B_actual * N;
        if (sk_tot == 1) {
            const float sc = scales_all[static_cast<size_t>(e) * N + row];
            #pragma unroll
            for (int b = 0; b < B_TOK; ++b) {
                if (b < B_actual) {
                    const float sum = ((s_warp_acc[0][b][lane] + s_warp_acc[1][b][lane]) +
                        s_warp_acc[2][b][lane]) + s_warp_acc[3][b][lane];
                    Y_out_or_partial[(static_cast<size_t>(g) * B_actual + b) * N + row] = sum * sc;
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < B_TOK; ++b) {
                if (b < B_actual) {
                    const float sum = ((s_warp_acc[0][b][lane] + s_warp_acc[1][b][lane]) +
                        s_warp_acc[2][b][lane]) + s_warp_acc[3][b][lane];
                    const size_t idx = static_cast<size_t>(sk) * plane_stride +
                        (static_cast<size_t>(g) * B_actual + b) * N + row;
                    Y_out_or_partial[idx] = sum;
                }
            }
        }
    }
}

// Fused 8-warp dense decode kernel (B_TOK in {1, 2}, 64 rows per CTA).
template <uint32_t CB_ID, uint32_t BPW_X2, int B_TOK>
__device__ __forceinline__ void utq_dense_decode_bf16_impl(
    UtqFusedDenseDesc desc,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    float* __restrict__ d_part,
    uint16_t* __restrict__ Y_bf16,
    const int8_t* __restrict__ d_lut_i8,
    int B_actual,
    int split_k) {
    static_assert(B_TOK == 1 || B_TOK == 2, "utq_dense_decode_bf16_impl targets B_TOK in {1, 2}");
    constexpr uint32_t nwords = 4u * BPW_X2;
    constexpr int NWARPS = 8;

    const uint32_t g_rt0 = static_cast<uint32_t>(blockIdx.x) * 2u;
    const uint32_t tok_y = (B_TOK == 1) ? static_cast<uint32_t>(blockIdx.y) : 0u;
    const uint32_t sk = static_cast<uint32_t>(blockIdx.z);
    if (g_rt0 >= desc.total_n_rt || (B_TOK == 1 && tok_y >= static_cast<uint32_t>(B_actual))) return;
    const uint32_t g_rt1 = g_rt0 + 1u;
    const bool has_r1 = (g_rt1 < desc.total_n_rt);

    __shared__ UtqLutSmem<CB_ID> s_lut;
    alignas(16) __shared__ float s_warp_acc[NWARPS][2][B_TOK][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_lut.load(d_lut_i8, tid);
    __syncthreads();

    const uint32_t* proj_words0 = nullptr;
    const uint32_t* proj_words1 = nullptr;
    uint32_t local_rt0 = 0u;
    uint32_t local_rt1 = 0u;
    utq_resolve_fused_words(desc, g_rt0, proj_words0, local_rt0);
    utq_resolve_fused_words(desc, has_r1 ? g_rt1 : g_rt0, proj_words1, local_rt1);

    const uint32_t K = desc.K;
    const int n_cb = static_cast<int>(K >> 3);
    const int sk_tot = (split_k > 1) ? split_k : 1;
    const int cb_per = (n_cb + sk_tot - 1) / sk_tot;
    const int cb0 = static_cast<int>(sk) * cb_per;
    const int cb1 = (cb0 + cb_per < n_cb) ? (cb0 + cb_per) : n_cb;

    const int cb_cnt = (cb1 > cb0) ? (cb1 - cb0) : 0;
    const int cb_per_w = (cb_cnt + NWARPS - 1) / NWARPS;
    const int w_cb0 = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float acc0[2][B_TOK];
    float acc1[2][B_TOK];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int b = 0; b < B_TOK; ++b) {
            acc0[r][b] = 0.0f;
            acc1[r][b] = 0.0f;
        }
    }

    if (w_cb0 < w_cb1) {
        const UtqTileLoader<BPW_X2> loader(lane);
        const uint32_t* w_base0 = proj_words0 + static_cast<size_t>(local_rt0) * static_cast<size_t>(n_cb) * nwords;
        const uint32_t* w_base1 = proj_words1 + static_cast<size_t>(local_rt1) * static_cast<size_t>(n_cb) * nwords;

        auto accum_pair = [&](int cb_idx,
            const typename UtqTileLoader<BPW_X2>::Raw& raw0,
            const typename UtqTileLoader<BPW_X2>::Raw& raw1) {
            const size_t k0 = static_cast<size_t>(cb_idx) << 3;
            uint32_t st0[8];
            uint32_t st1[8];
            loader.unpack(raw0, st0);
            loader.unpack(raw1, st1);

            if constexpr (B_TOK == 1) {
                const uint4 xp = __ldg(reinterpret_cast<const uint4*>(X_rot_bf16 + static_cast<size_t>(tok_y) * K + k0));
                const float x0 = __uint_as_float(xp.x << 16);
                const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
                const float x2 = __uint_as_float(xp.y << 16);
                const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
                const float x4 = __uint_as_float(xp.z << 16);
                const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
                const float x6 = __uint_as_float(xp.w << 16);
                const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);

                acc0[0][0] = fmaf(s_lut.lookup_i8_f32(st0[0]), x0, acc0[0][0]);
                acc1[0][0] = fmaf(s_lut.lookup_i8_f32(st0[1]), x1, acc1[0][0]);
                acc0[0][0] = fmaf(s_lut.lookup_i8_f32(st0[2]), x2, acc0[0][0]);
                acc1[0][0] = fmaf(s_lut.lookup_i8_f32(st0[3]), x3, acc1[0][0]);
                acc0[0][0] = fmaf(s_lut.lookup_i8_f32(st0[4]), x4, acc0[0][0]);
                acc1[0][0] = fmaf(s_lut.lookup_i8_f32(st0[5]), x5, acc1[0][0]);
                acc0[0][0] = fmaf(s_lut.lookup_i8_f32(st0[6]), x6, acc0[0][0]);
                acc1[0][0] = fmaf(s_lut.lookup_i8_f32(st0[7]), x7, acc1[0][0]);

                acc0[1][0] = fmaf(s_lut.lookup_i8_f32(st1[0]), x0, acc0[1][0]);
                acc1[1][0] = fmaf(s_lut.lookup_i8_f32(st1[1]), x1, acc1[1][0]);
                acc0[1][0] = fmaf(s_lut.lookup_i8_f32(st1[2]), x2, acc0[1][0]);
                acc1[1][0] = fmaf(s_lut.lookup_i8_f32(st1[3]), x3, acc1[1][0]);
                acc0[1][0] = fmaf(s_lut.lookup_i8_f32(st1[4]), x4, acc0[1][0]);
                acc1[1][0] = fmaf(s_lut.lookup_i8_f32(st1[5]), x5, acc1[1][0]);
                acc0[1][0] = fmaf(s_lut.lookup_i8_f32(st1[6]), x6, acc0[1][0]);
                acc1[1][0] = fmaf(s_lut.lookup_i8_f32(st1[7]), x7, acc1[1][0]);
            } else {
                const uint4 xp0 = __ldg(reinterpret_cast<const uint4*>(X_rot_bf16 + k0));
                const uint4 xp1 = (B_actual > 1)
                    ? __ldg(reinterpret_cast<const uint4*>(X_rot_bf16 + static_cast<size_t>(K) + k0))
                    : make_uint4(0u, 0u, 0u, 0u);
                auto dot_one = [&](const uint32_t (&st)[8], int r) {
                    float w[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) w[q] = s_lut.lookup_i8_f32(st[q]);
                    acc0[r][0] = fmaf(w[0], __uint_as_float(xp0.x << 16), acc0[r][0]);
                    acc1[r][0] = fmaf(w[1], __uint_as_float(xp0.x & 0xFFFF0000u), acc1[r][0]);
                    acc0[r][0] = fmaf(w[2], __uint_as_float(xp0.y << 16), acc0[r][0]);
                    acc1[r][0] = fmaf(w[3], __uint_as_float(xp0.y & 0xFFFF0000u), acc1[r][0]);
                    acc0[r][0] = fmaf(w[4], __uint_as_float(xp0.z << 16), acc0[r][0]);
                    acc1[r][0] = fmaf(w[5], __uint_as_float(xp0.z & 0xFFFF0000u), acc1[r][0]);
                    acc0[r][0] = fmaf(w[6], __uint_as_float(xp0.w << 16), acc0[r][0]);
                    acc1[r][0] = fmaf(w[7], __uint_as_float(xp0.w & 0xFFFF0000u), acc1[r][0]);
                    acc0[r][1] = fmaf(w[0], __uint_as_float(xp1.x << 16), acc0[r][1]);
                    acc1[r][1] = fmaf(w[1], __uint_as_float(xp1.x & 0xFFFF0000u), acc1[r][1]);
                    acc0[r][1] = fmaf(w[2], __uint_as_float(xp1.y << 16), acc0[r][1]);
                    acc1[r][1] = fmaf(w[3], __uint_as_float(xp1.y & 0xFFFF0000u), acc1[r][1]);
                    acc0[r][1] = fmaf(w[4], __uint_as_float(xp1.z << 16), acc0[r][1]);
                    acc1[r][1] = fmaf(w[5], __uint_as_float(xp1.z & 0xFFFF0000u), acc1[r][1]);
                    acc0[r][1] = fmaf(w[6], __uint_as_float(xp1.w << 16), acc0[r][1]);
                    acc1[r][1] = fmaf(w[7], __uint_as_float(xp1.w & 0xFFFF0000u), acc1[r][1]);
                };
                dot_one(st0, 0);
                dot_one(st1, 1);
            }
        };

        if constexpr (B_TOK == 1) {
            auto cur0 = loader.prefetch(w_base0 + static_cast<size_t>(w_cb0) * nwords);
            auto cur1 = loader.prefetch(w_base1 + static_cast<size_t>(w_cb0) * nwords);
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                auto nxt0 = UtqTileLoader<BPW_X2>::zero_raw();
                auto nxt1 = UtqTileLoader<BPW_X2>::zero_raw();
                if (cb + 1 < w_cb1) {
                    nxt0 = loader.prefetch(w_base0 + static_cast<size_t>(cb + 1) * nwords);
                    nxt1 = loader.prefetch(w_base1 + static_cast<size_t>(cb + 1) * nwords);
                }
                accum_pair(cb, cur0, cur1);
                cur0 = nxt0;
                cur1 = nxt1;
            }
        } else {
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                const auto cur0 = loader.prefetch(w_base0 + static_cast<size_t>(cb) * nwords);
                const auto cur1 = loader.prefetch(w_base1 + static_cast<size_t>(cb) * nwords);
                accum_pair(cb, cur0, cur1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int b = 0; b < B_TOK; ++b) {
            if (b < B_actual) s_warp_acc[warp][r][b][lane] = acc0[r][b] + acc1[r][b];
        }
    }
    __syncthreads();

    if (warp < 2u) {
        const uint32_t r = warp;
        const uint32_t g_rt = g_rt0 + r;
        if (g_rt < desc.total_n_rt) {
            if (sk_tot == 1) {
                const float* proj_srow = nullptr;
                uint32_t proj_col = 0u;
                uint32_t proj_orign = 0u;
                uint32_t ep_local_rt = 0u;
                utq_resolve_fused_epilogue(desc, g_rt, proj_srow, proj_col, proj_orign, ep_local_rt);
                const uint32_t local_row = ep_local_rt * 32u + lane;
                if (local_row < proj_orign) {
                    const float sc = __ldg(proj_srow + local_row);
                    const uint32_t out_col = proj_col + local_row;
                    #pragma unroll
                    for (int b = 0; b < B_TOK; ++b) {
                        const uint32_t row_out = tok_y + static_cast<uint32_t>(b);
                        if (row_out < static_cast<uint32_t>(B_actual)) {
                            const float s0 = (s_warp_acc[0][r][b][lane] + s_warp_acc[1][r][b][lane]) +
                                (s_warp_acc[2][r][b][lane] + s_warp_acc[3][r][b][lane]);
                            const float s1 = (s_warp_acc[4][r][b][lane] + s_warp_acc[5][r][b][lane]) +
                                (s_warp_acc[6][r][b][lane] + s_warp_acc[7][r][b][lane]);
                            const __nv_bfloat16 bv = __float2bfloat16_rn(((s0 + s1) * LUT_UNIT_SCALE) * sc);
                            const uint16_t raw_b = __bfloat16_as_ushort(bv);
                            Y_bf16[static_cast<size_t>(row_out) * desc.out_stride + out_col] = raw_b;
                        }
                    }
                }
            } else {
                const uint32_t total_N = desc.total_n_rt * 32u;
                const uint32_t g_row = g_rt * 32u + lane;
                const size_t plane_stride = static_cast<size_t>(B_actual) * total_N;
                #pragma unroll
                for (int b = 0; b < B_TOK; ++b) {
                    const uint32_t row_out = tok_y + static_cast<uint32_t>(b);
                    if (row_out < static_cast<uint32_t>(B_actual)) {
                        const float s0 = (s_warp_acc[0][r][b][lane] + s_warp_acc[1][r][b][lane]) +
                            (s_warp_acc[2][r][b][lane] + s_warp_acc[3][r][b][lane]);
                        const float s1 = (s_warp_acc[4][r][b][lane] + s_warp_acc[5][r][b][lane]) +
                            (s_warp_acc[6][r][b][lane] + s_warp_acc[7][r][b][lane]);
                        d_part[static_cast<size_t>(sk) * plane_stride + static_cast<size_t>(row_out) * total_N + g_row] = s0 + s1;
                    }
                }
            }
        }
    }
}

}
