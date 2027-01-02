// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "utq_common.cuh"

namespace utq {

// Cooperative warp-level SU + FWHT-128 into shared memory for a K-slice of 128-element blocks.
__device__ __forceinline__ void utq_rot_slice_to_smem(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ signs_bits,
    uint16_t* __restrict__ s_x,
    uint32_t b128_0,
    uint32_t b128_cnt,
    uint32_t warp,
    uint32_t nwarps,
    uint32_t lane) {
    for (uint32_t bi = warp; bi < b128_cnt; bi += nwarps) {
        const uint32_t blk = b128_0 + bi;
        const uint32_t col0 = (blk << 7) + (lane << 2);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(X_bf16 + col0));
        float4 v;
        v.x = __uint_as_float(raw.x << 16);
        v.y = __uint_as_float(raw.x & 0xFFFF0000u);
        v.z = __uint_as_float(raw.y << 16);
        v.w = __uint_as_float(raw.y & 0xFFFF0000u);
        utq_apply_su4(v, signs_bits, static_cast<int>(blk), static_cast<int>(lane));
        utq_fwht128_warp(v, static_cast<int>(lane));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
        const uint32_t u0 = __bfloat16_as_ushort(b01.x) | (static_cast<uint32_t>(__bfloat16_as_ushort(b01.y)) << 16);
        const uint32_t u1 = __bfloat16_as_ushort(b23.x) | (static_cast<uint32_t>(__bfloat16_as_ushort(b23.y)) << 16);
        *reinterpret_cast<uint2*>(s_x + (bi << 7) + (lane << 2)) = make_uint2(u0, u1);
    }
}

// Inline-rotated M=1 dense decode kernel (PIPE=2 prefetch, compact 4 KiB SMEM slice <= 2048 bf16).
template <uint32_t CB_ID, uint32_t BPW_X2, int RT_PER_CTA, int NWARPS>
__device__ __forceinline__ void utq_dense_dec_rot_b1_impl(
    UtqFusedDenseDesc desc,
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ signs_bits,
    float* __restrict__ d_part,
    uint16_t* __restrict__ Y_bf16,
    const int8_t* __restrict__ d_lut_i8,
    int split_k) {
    static_assert((RT_PER_CTA == 1 && NWARPS == 4) || (RT_PER_CTA == 2 && NWARPS == 8), "invalid CTA shape");
    constexpr uint32_t nwords = 4u * BPW_X2;

    const uint32_t g_rt0 = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(RT_PER_CTA);
    const uint32_t tok_y = static_cast<uint32_t>(blockIdx.y);
    const uint32_t rows = static_cast<uint32_t>(gridDim.y);
    const uint32_t sk = static_cast<uint32_t>(blockIdx.z);
    if (g_rt0 >= desc.total_n_rt) return;

    __shared__ UtqLutSmem<CB_ID> s_lut;
    alignas(16) __shared__ uint16_t s_x[2048];
    alignas(16) __shared__ float s_warp_acc[NWARPS][RT_PER_CTA][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_lut.load(d_lut_i8, tid);

    const uint32_t K = desc.K;
    const uint32_t n_b128 = K >> 7;
    const uint32_t sk_tot = (split_k > 1) ? static_cast<uint32_t>(split_k) : 1u;
    const uint32_t b_per = (n_b128 + sk_tot - 1u) / sk_tot;
    const uint32_t b128_0 = sk * b_per;
    const uint32_t b128_1 = (b128_0 + b_per < n_b128) ? (b128_0 + b_per) : n_b128;
    const uint32_t b128_cnt = (b128_1 > b128_0) ? (b128_1 - b128_0) : 0u;

    utq_rot_slice_to_smem(X_bf16 + static_cast<size_t>(tok_y) * K, signs_bits, s_x, b128_0, b128_cnt, warp, static_cast<uint32_t>(NWARPS), lane);
    __syncthreads();

    const uint32_t* proj_words0 = nullptr;
    uint32_t local_rt0 = 0u;
    utq_resolve_fused_words(desc, g_rt0, proj_words0, local_rt0);
    const uint32_t* proj_words1 = proj_words0;
    uint32_t local_rt1 = local_rt0;
    if constexpr (RT_PER_CTA == 2) {
        const uint32_t g_rt1 = (g_rt0 + 1u < desc.total_n_rt) ? (g_rt0 + 1u) : g_rt0;
        utq_resolve_fused_words(desc, g_rt1, proj_words1, local_rt1);
    }

    const int n_cb = static_cast<int>(K >> 3);
    const int cb0 = static_cast<int>(b128_0 << 4);
    const int cb1 = static_cast<int>(b128_1 << 4);
    const int cb_cnt = cb1 - cb0;
    const int cb_per_w = (cb_cnt + NWARPS - 1) / NWARPS;
    const int w_cb0 = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float acc0[RT_PER_CTA];
    float acc1[RT_PER_CTA];
    #pragma unroll
    for (int r = 0; r < RT_PER_CTA; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    if (w_cb0 < w_cb1) {
        const UtqTileLoader<BPW_X2> loader(lane);
        const uint32_t* w_base0 = proj_words0 + static_cast<size_t>(local_rt0) * static_cast<size_t>(n_cb) * nwords;
        const uint32_t* w_base1 = proj_words1 + static_cast<size_t>(local_rt1) * static_cast<size_t>(n_cb) * nwords;

        auto dot_row = [&](int r, const typename UtqTileLoader<BPW_X2>::Raw& raw,
            float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7) {
            uint32_t st[8];
            loader.unpack(raw, st);
            acc0[r] = fmaf(s_lut.lookup_i8_f32(st[0]), x0, acc0[r]);
            acc1[r] = fmaf(s_lut.lookup_i8_f32(st[1]), x1, acc1[r]);
            acc0[r] = fmaf(s_lut.lookup_i8_f32(st[2]), x2, acc0[r]);
            acc1[r] = fmaf(s_lut.lookup_i8_f32(st[3]), x3, acc1[r]);
            acc0[r] = fmaf(s_lut.lookup_i8_f32(st[4]), x4, acc0[r]);
            acc1[r] = fmaf(s_lut.lookup_i8_f32(st[5]), x5, acc1[r]);
            acc0[r] = fmaf(s_lut.lookup_i8_f32(st[6]), x6, acc0[r]);
            acc1[r] = fmaf(s_lut.lookup_i8_f32(st[7]), x7, acc1[r]);
        };

        auto step_cb = [&](int cb_idx, const typename UtqTileLoader<BPW_X2>::Raw& raw0,
            const typename UtqTileLoader<BPW_X2>::Raw& raw1) {
            const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>((cb_idx - cb0) << 3));
            const float x0 = __uint_as_float(xp.x << 16);
            const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(xp.y << 16);
            const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(xp.z << 16);
            const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(xp.w << 16);
            const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);
            dot_row(0, raw0, x0, x1, x2, x3, x4, x5, x6, x7);
            if constexpr (RT_PER_CTA == 2) dot_row(1, raw1, x0, x1, x2, x3, x4, x5, x6, x7);
        };

        typename UtqTileLoader<BPW_X2>::Raw p0[2];
        typename UtqTileLoader<BPW_X2>::Raw p1[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (w_cb0 + p < w_cb1) {
                p0[p] = loader.prefetch(w_base0 + static_cast<size_t>(w_cb0 + p) * nwords);
                if constexpr (RT_PER_CTA == 2) p1[p] = loader.prefetch(w_base1 + static_cast<size_t>(w_cb0 + p) * nwords);
            } else {
                p0[p] = UtqTileLoader<BPW_X2>::zero_raw();
                p1[p] = UtqTileLoader<BPW_X2>::zero_raw();
            }
        }

        int cb = w_cb0;
        for (; cb + 2 < w_cb1; cb += 2) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const auto c0 = p0[p];
                const auto c1 = p1[p];
                p0[p] = loader.prefetch(w_base0 + static_cast<size_t>(cb + p + 2) * nwords);
                if constexpr (RT_PER_CTA == 2) p1[p] = loader.prefetch(w_base1 + static_cast<size_t>(cb + p + 2) * nwords);
                step_cb(cb + p, c0, c1);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (cb + p < w_cb1) step_cb(cb + p, p0[p], p1[p]);
        }
    }

    #pragma unroll
    for (int r = 0; r < RT_PER_CTA; ++r) s_warp_acc[warp][r][lane] = acc0[r] + acc1[r];
    __syncthreads();

    if (warp < static_cast<uint32_t>(RT_PER_CTA)) {
        const uint32_t r = warp;
        const uint32_t g_rt = g_rt0 + r;
        if (g_rt < desc.total_n_rt) {
            float sum = (s_warp_acc[0][r][lane] + s_warp_acc[1][r][lane]) +
                (s_warp_acc[2][r][lane] + s_warp_acc[3][r][lane]);
            if constexpr (NWARPS == 8) {
                sum += (s_warp_acc[4][r][lane] + s_warp_acc[5][r][lane]) +
                    (s_warp_acc[6][r][lane] + s_warp_acc[7][r][lane]);
            }
            if (sk_tot == 1u) {
                const float* proj_srow = nullptr;
                uint32_t proj_col = 0u, proj_orign = 0u, ep_local_rt = 0u;
                utq_resolve_fused_epilogue(desc, g_rt, proj_srow, proj_col, proj_orign, ep_local_rt);
                const uint32_t local_row = ep_local_rt * 32u + lane;
                if (local_row < proj_orign) {
                    const float sc = __ldg(proj_srow + local_row);
                    const __nv_bfloat16 bv = __float2bfloat16_rn((sum * LUT_UNIT_SCALE) * sc);
                    Y_bf16[static_cast<size_t>(tok_y) * desc.out_stride + proj_col + local_row] = __bfloat16_as_ushort(bv);
                }
            } else {
                const uint32_t total_N = desc.total_n_rt * 32u;
                const size_t plane = static_cast<size_t>(rows) * total_N;
                d_part[static_cast<size_t>(sk) * plane + static_cast<size_t>(tok_y) * total_N + g_rt * 32u + lane] = sum;
            }
        }
    }
}

// Fused Split-K reduce + exact Qwen4 dense SwiGLU for M=1 shared gate+up (0-ULP vs reduce + qwen4_dense_act).
__device__ __forceinline__ void utq_dense_splitk_reduce_swiglu_impl(
    const float* __restrict__ d_part,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    uint16_t* __restrict__ Y_bf16,
    uint32_t N_half,
    int split_k) {
    const uint32_t col = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
        static_cast<uint32_t>(threadIdx.x);
    if (col >= N_half) return;
    const uint32_t tok_y = static_cast<uint32_t>(blockIdx.y);
    const size_t total_N = static_cast<size_t>(N_half) * 2u;
    const size_t plane = static_cast<size_t>(gridDim.y) * total_N;
    const size_t row_off = static_cast<size_t>(tok_y) * total_N;
    float sg = 0.0f, su = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sg += d_part[static_cast<size_t>(sk) * plane + row_off + col];
        su += d_part[static_cast<size_t>(sk) * plane + row_off + N_half + col];
    }
    const float gv = bf16_round_f32((sg * LUT_UNIT_SCALE) * __ldg(gate_scales + col));
    const float uv = bf16_round_f32((su * LUT_UNIT_SCALE) * __ldg(up_scales + col));
    const float silu = bf16_round_f32(gv / (1.0f + expf(-gv)));
    Y_bf16[static_cast<size_t>(tok_y) * N_half + col] = __bfloat16_as_ushort(__float2bfloat16_rn(silu * uv));
}

// Fused 64-thread (2-warp) row-invariant BF16 GEMV for two matrices sharing input x (grid.y = rows).
__device__ __forceinline__ void utq_bf16_pair_m1_impl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16* __restrict__ ya,
    __nv_bfloat16* __restrict__ yb,
    uint32_t na,
    uint32_t nb,
    uint32_t K,
    uint32_t stride_a,
    uint32_t stride_b) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tok_y = static_cast<uint32_t>(blockIdx.y);
    if (row >= na + nb) return;
    const bool is_b = (row >= na);
    const uint32_t local_row = is_b ? (row - na) : row;
    const uint4* wv = reinterpret_cast<const uint4*>((is_b ? wb : wa) + static_cast<size_t>(local_row) * K);
    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok_y) * K);
    const uint32_t nvec = K >> 3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < nvec; i += 64u) {
        const uint4 wq = __ldg(wv + i);
        const uint4 xq = __ldg(xv + i);
        a0 = fmaf(__uint_as_float(xq.x << 16), __uint_as_float(wq.x << 16), a0);
        a1 = fmaf(__uint_as_float(xq.x & 0xFFFF0000u), __uint_as_float(wq.x & 0xFFFF0000u), a1);
        a2 = fmaf(__uint_as_float(xq.y << 16), __uint_as_float(wq.y << 16), a2);
        a3 = fmaf(__uint_as_float(xq.y & 0xFFFF0000u), __uint_as_float(wq.y & 0xFFFF0000u), a3);
        a0 = fmaf(__uint_as_float(xq.z << 16), __uint_as_float(wq.z << 16), a0);
        a1 = fmaf(__uint_as_float(xq.z & 0xFFFF0000u), __uint_as_float(wq.z & 0xFFFF0000u), a1);
        a2 = fmaf(__uint_as_float(xq.w << 16), __uint_as_float(wq.w << 16), a2);
        a3 = fmaf(__uint_as_float(xq.w & 0xFFFF0000u), __uint_as_float(wq.w & 0xFFFF0000u), a3);
    }
    float sum = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    __shared__ float wsum[2];
    const uint32_t warp = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    if (lane == 0u) wsum[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        const size_t off = static_cast<size_t>(tok_y) * (is_b ? stride_b : stride_a) + local_row;
        (is_b ? yb : ya)[off] = __float2bfloat16_rn(wsum[0] + wsum[1]);
    }
}

// 0-ULP bit-exact multi-row (up to 8 rows/CTA) weight-reusing BF16 pair projection (identical per-row FMA order).
__device__ __forceinline__ void utq_bf16_pair_m8_impl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16* __restrict__ ya,
    __nv_bfloat16* __restrict__ yb,
    uint32_t na,
    uint32_t nb,
    uint32_t K,
    uint32_t rows,
    uint32_t stride_a,
    uint32_t stride_b) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t r0 = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (row >= na + nb || r0 >= rows) return;
    const uint32_t n_r = (rows - r0 < 8u) ? (rows - r0) : 8u;
    const bool is_b = (row >= na);
    const uint32_t local_row = is_b ? (row - na) : row;
    const uint4* wv = reinterpret_cast<const uint4*>((is_b ? wb : wa) + static_cast<size_t>(local_row) * K);
    const uint4* xv0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0) * K);
    const uint32_t nvec = K >> 3;

    float a0[8] = {}, a1[8] = {}, a2[8] = {}, a3[8] = {};
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < nvec; i += 64u) {
        const uint4 wq = __ldg(wv + i);
        const float w0 = __uint_as_float(wq.x << 16);
        const float w1 = __uint_as_float(wq.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(wq.y << 16);
        const float w3 = __uint_as_float(wq.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(wq.z << 16);
        const float w5 = __uint_as_float(wq.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(wq.w << 16);
        const float w7 = __uint_as_float(wq.w & 0xFFFF0000u);
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < n_r) {
                const uint4 xq = __ldg(xv0 + static_cast<size_t>(r) * nvec + i);
                a0[r] = fmaf(__uint_as_float(xq.x << 16), w0, a0[r]);
                a1[r] = fmaf(__uint_as_float(xq.x & 0xFFFF0000u), w1, a1[r]);
                a2[r] = fmaf(__uint_as_float(xq.y << 16), w2, a2[r]);
                a3[r] = fmaf(__uint_as_float(xq.y & 0xFFFF0000u), w3, a3[r]);
                a0[r] = fmaf(__uint_as_float(xq.z << 16), w4, a0[r]);
                a1[r] = fmaf(__uint_as_float(xq.z & 0xFFFF0000u), w5, a1[r]);
                a2[r] = fmaf(__uint_as_float(xq.w << 16), w6, a2[r]);
                a3[r] = fmaf(__uint_as_float(xq.w & 0xFFFF0000u), w7, a3[r]);
            }
        }
    }
    __shared__ float wsum[8][2];
    const uint32_t warp = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < n_r) {
            float sum = (a0[r] + a1[r]) + (a2[r] + a3[r]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0u) wsum[r][warp] = sum;
        }
    }
    __syncthreads();
    if (static_cast<uint32_t>(threadIdx.x) < n_r) {
        const uint32_t r = static_cast<uint32_t>(threadIdx.x);
        const size_t off = static_cast<size_t>(r0 + r) * (is_b ? stride_b : stride_a) + local_row;
        (is_b ? yb : ya)[off] = __float2bfloat16_rn(wsum[r][0] + wsum[r][1]);
    }
}

// 0-ULP bit-exact 1-barrier top-8 MoE router matching q4_route_ranked key order and softmax.
__device__ __forceinline__ void utq_route_ranked_impl(
    const __nv_bfloat16* __restrict__ logits,
    int* __restrict__ picks,
    __nv_bfloat16* __restrict__ weights) {
    const int row = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    const int warp = i >> 5, lane = i & 31;
    const __nv_bfloat16 x = __ldg(logits + row * 256 + i);
    const unsigned bits = __bfloat16_as_ushort(x), mag = bits & 0x7fffu;
    const int val_ord = mag > 0x7f80u ? 0x8000 : ((bits >> 15) ? -static_cast<int>(mag) : static_cast<int>(mag));
    int key = (val_ord + 0x8000) * 256 + (255 - i);
    const float fv = __bfloat162float(x);

    __shared__ int s_key[8][8];
    __shared__ float s_val[8][8];

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int wk = key;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wk = max(wk, __shfl_xor_sync(0xFFFFFFFFu, wk, off));
        if (key == wk) {
            s_key[warp][r] = key;
            s_val[warp][r] = fv;
            key = -2147483647;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int w = lane >> 2, sub = (lane & 3) * 2;
        int k0 = s_key[w][sub], k1 = s_key[w][sub + 1];
        const float v0 = s_val[w][sub], v1 = s_val[w][sub + 1];
        int top_ids[8];
        float top_vals[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int wk = max(k0, k1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) wk = max(wk, __shfl_xor_sync(0xFFFFFFFFu, wk, off));
            const bool m0 = (k0 == wk), m1 = (!m0 && k1 == wk);
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, m0 || m1);
            const int win_lane = __ffs(mask) - 1;
            const float win_val = __shfl_sync(0xFFFFFFFFu, m0 ? v0 : v1, win_lane);
            if (lane == 0) {
                top_ids[r] = 255 - (wk & 255);
                top_vals[r] = win_val;
            }
            if (m0) k0 = -2147483647;
            else if (m1) k1 = -2147483647;
        }
        if (lane == 0) {
            const float hi = top_vals[0];
            float sum = 0.0f;
            float ev[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ev[j] = expf(top_vals[j] - hi);
                sum += ev[j];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                picks[row * 8 + j] = top_ids[j];
                weights[row * 8 + j] = __float2bfloat16(ev[j] / sum);
            }
        }
    }
}

} // namespace utq
