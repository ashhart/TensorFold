// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/utq_mma.cuh"
#include "utq_common.cuh"

namespace utq {

template <unsigned CB>
struct PrefillStorage {
    alignas(16) uint16_t a[2][64][64];
    alignas(16) uint16_t w[128][64];
    UtqLutBf16Smem<CB> lut;
};

// 8-warp 64x128x64 2-stage cp.async swizzled ldmatrix BF16 TC prefill.
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_prefill_bf16_tc_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const UtqExpertTile* __restrict__ tiles,
    float* __restrict__ Y_f32,
    const int8_t* __restrict__ lut,
    int N,
    int K,
    __nv_bfloat16* __restrict__ dense,
    unsigned rows,
    const uint8_t* __restrict__ e_rate_cb,
    const uint64_t* __restrict__ e_word_off,
    PrefillStorage<CB_ID>& storage) {
    constexpr uint32_t nwords = 4u * BPW_X2;

    auto& s_A = storage.a;
    auto& s_W = storage.w;
    auto& s_lut = storage.lut;

    const unsigned start = blockIdx.y * 64u;
    const UtqExpertTile et = tiles ? tiles[blockIdx.y]
        : UtqExpertTile{ 0u, start, rows - start < 64u ? rows - start : 64u, 0u };
    if (et.m_cnt == 0u) return;
    constexpr uint8_t expected = utq_rate_code<CB_ID, BPW_X2>();
    if (e_rate_cb && e_rate_cb[et.expert] != expected) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t tg = lane & 3u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;

    s_lut.load(lut, tid);
    __syncthreads();

    const uint32_t rt0 = static_cast<uint32_t>(blockIdx.x) * 4u;
    const uint32_t n_rt = static_cast<uint32_t>(N >> 5);
    if (rt0 >= n_rt) return;
    const size_t n_cb = static_cast<size_t>(K >> 3);
    const uint32_t n_k64 = static_cast<uint32_t>(K >> 6);

    const uint32_t* w_exp = e_rate_cb
        ? words_all + e_word_off[et.expert]
        : words_all + static_cast<size_t>(et.expert) * n_rt * n_cb * nwords;

    const uint32_t a_r0 = tid >> 3, a_c0 = tid & 7u, a_r1 = a_r0 + 32u;
    const uint32_t a_swz0 = (a_c0 ^ (a_r0 & 7u)) * 8u;
    const uint32_t a_swz1 = (a_c0 ^ (a_r1 & 7u)) * 8u;
    const bool has_hi = (et.m_cnt > 64u);

    auto load_a = [&](uint32_t st, uint32_t kb, uint32_t m_off) {
        const size_t k0 = static_cast<size_t>(kb) * 64u + a_c0 * 8u;
        const bool ok0 = (m_off + a_r0) < et.m_cnt;
        qmm_frag::cp16z(&s_A[st][a_r0][a_swz0],
            ok0 ? (X_rot_bf16 + static_cast<size_t>(et.m_start + m_off + a_r0) * K + k0) : X_rot_bf16, ok0);
        const bool ok1 = (m_off + a_r1) < et.m_cnt;
        qmm_frag::cp16z(&s_A[st][a_r1][a_swz1],
            ok1 ? (X_rot_bf16 + static_cast<size_t>(et.m_start + m_off + a_r1) * K + k0) : X_rot_bf16, ok1);
        qmm_frag::commit();
    };

    const UtqTileLoader<BPW_X2> loader(lane);
    const uint32_t w_rt_sub = warp >> 1;
    const uint32_t w_k8_base = (warp & 1u) * 4u;
    const uint32_t w_row = w_rt_sub * 32u + lane;
    const uint32_t w_rt = (rt0 + w_rt_sub < n_rt) ? (rt0 + w_rt_sub) : rt0;
    const uint32_t* w_my_base = w_exp + static_cast<size_t>(w_rt) * n_cb * nwords;
    const uint32_t a_lr0 = wm * 32u + (lane & 15u), a_lr1 = a_lr0 + 16u;
    const uint32_t a_chi = (lane >> 4) & 1u, b_chi = (lane >> 3) & 1u;

    float acc[2][4][4] = {};
    float acc_hi[2][4][4] = {};
    if (n_k64 > 0u) load_a(0u, 0u, 0u);

    for (uint32_t kb = 0u; kb < n_k64; ++kb) {
        const uint32_t cur = has_hi ? 0u : (kb & 1u);
        if (has_hi) {
            load_a(1u, kb, 64u);
            qmm_frag::wait<1>();
        } else if (kb + 1u < n_k64) {
            load_a(cur ^ 1u, kb + 1u, 0u);
            qmm_frag::wait<1>();
        } else {
            qmm_frag::wait<0>();
        }
        const size_t cb0 = static_cast<size_t>(kb) * 8u + w_k8_base;
        typename UtqTileLoader<BPW_X2>::Raw raw[4];
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) raw[t] = loader.prefetch(w_my_base + (cb0 + t) * nwords);
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            uint32_t sw[8];
            loader.unpack(raw[t], sw);
            const uint32_t p0 = static_cast<uint32_t>(s_lut.lookup_bf16(sw[0])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(sw[1])) << 16);
            const uint32_t p1 = static_cast<uint32_t>(s_lut.lookup_bf16(sw[2])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(sw[3])) << 16);
            const uint32_t p2 = static_cast<uint32_t>(s_lut.lookup_bf16(sw[4])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(sw[5])) << 16);
            const uint32_t p3 = static_cast<uint32_t>(s_lut.lookup_bf16(sw[6])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(sw[7])) << 16);
            *reinterpret_cast<uint4*>(&s_W[w_row][((w_k8_base + t) ^ (w_row & 7u)) * 8u]) = make_uint4(p0, p1, p2, p3);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a[2][4];
            qmm_frag::ldmatrix4(a[0], &s_A[cur][a_lr0][((ks * 2u + a_chi) ^ (a_lr0 & 7u)) * 8u]);
            qmm_frag::ldmatrix4(a[1], &s_A[cur][a_lr1][((ks * 2u + a_chi) ^ (a_lr1 & 7u)) * 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t br = wn * 32u + j * 16u + (lane & 7u) + ((lane & 16u) >> 1);
                const uint32_t bc = ((ks * 2u + b_chi) ^ (br & 7u)) * 8u;
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, &s_W[br][bc]);
                qmm_frag::mma(acc[0][j * 2u], a[0], b[0], b[1]);
                qmm_frag::mma(acc[1][j * 2u], a[1], b[0], b[1]);
                qmm_frag::mma(acc[0][j * 2u + 1u], a[0], b[2], b[3]);
                qmm_frag::mma(acc[1][j * 2u + 1u], a[1], b[2], b[3]);
            }
        }
        if (has_hi) {
            qmm_frag::wait<0>();
            __syncthreads();
            if (kb + 1u < n_k64) load_a(0u, kb + 1u, 0u);
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint32_t a[2][4];
                qmm_frag::ldmatrix4(a[0], &s_A[1u][a_lr0][((ks * 2u + a_chi) ^ (a_lr0 & 7u)) * 8u]);
                qmm_frag::ldmatrix4(a[1], &s_A[1u][a_lr1][((ks * 2u + a_chi) ^ (a_lr1 & 7u)) * 8u]);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t br = wn * 32u + j * 16u + (lane & 7u) + ((lane & 16u) >> 1);
                    const uint32_t bc = ((ks * 2u + b_chi) ^ (br & 7u)) * 8u;
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, &s_W[br][bc]);
                    qmm_frag::mma(acc_hi[0][j * 2u], a[0], b[0], b[1]);
                    qmm_frag::mma(acc_hi[1][j * 2u], a[1], b[0], b[1]);
                    qmm_frag::mma(acc_hi[0][j * 2u + 1u], a[0], b[2], b[3]);
                    qmm_frag::mma(acc_hi[1][j * 2u + 1u], a[1], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    const size_t n_base = static_cast<size_t>(rt0) * 32u;
    const float* sr_e = scales_all + static_cast<size_t>(et.expert) * N + n_base;
    auto store_half = [&](const float (&a_tile)[2][4][4], uint32_t m_off) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t nc0 = wn * 32u + j * 8u + tg * 2u;
            if (n_base + nc0 >= static_cast<size_t>(N)) continue;
            const float sc0 = __ldg(sr_e + nc0);
            const float sc1 = __ldg(sr_e + nc0 + 1u);
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t mr0 = m_off + wm * 32u + mi * 16u + g;
                const uint32_t mr1 = mr0 + 8u;
                if (mr0 < et.m_cnt) {
                    const size_t pos = static_cast<size_t>(et.m_start + mr0) * N + n_base + nc0;
                    const float a0 = a_tile[mi][j][0] * sc0, b0 = a_tile[mi][j][1] * sc1;
                    if (dense) *reinterpret_cast<__nv_bfloat162*>(dense + pos) = __floats2bfloat162_rn(a0, b0);
                    else { Y_f32[pos] = a0; Y_f32[pos + 1u] = b0; }
                }
                if (mr1 < et.m_cnt) {
                    const size_t pos = static_cast<size_t>(et.m_start + mr1) * N + n_base + nc0;
                    const float a1 = a_tile[mi][j][2] * sc0, b1 = a_tile[mi][j][3] * sc1;
                    if (dense) *reinterpret_cast<__nv_bfloat162*>(dense + pos) = __floats2bfloat162_rn(a1, b1);
                    else { Y_f32[pos] = a1; Y_f32[pos + 1u] = b1; }
                }
            }
        }
    };
    store_half(acc, 0u);
    if (has_hi) store_half(acc_hi, 64u);
}

// Row-major BF16 dense weight dequantization via 128-bit vector stores.
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_dequant_dense_bf16_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_or_null,
    const int8_t* __restrict__ d_lut_i8,
    uint16_t* __restrict__ W_bf16,
    uint32_t rt_start,
    uint32_t row_count,
    uint32_t K) {
    constexpr uint32_t nwords = 4u * BPW_X2;
    constexpr int LD_BF16 = 136;

    __shared__ UtqLutSmem<CB_ID> s_lut;
    alignas(16) __shared__ uint16_t s_W[32][LD_BF16];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t blk = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rt_l = static_cast<uint32_t>(blockIdx.y);
    const uint32_t rt = rt_start + rt_l;
    const uint32_t n_cb = K >> 3;

    s_lut.load(d_lut_i8, tid);
    __syncthreads();

    const uint32_t global_row = rt * 32u + lane;
    const float sc_eff = (scales_or_null ? __ldg(scales_or_null + global_row) : 1.0f) * LUT_UNIT_SCALE;

    const UtqTileLoader<BPW_X2> loader(lane);
    const uint32_t* w_base = words_all + (static_cast<size_t>(rt) * n_cb + static_cast<size_t>(blk) * 16u) * nwords;

    typename UtqTileLoader<BPW_X2>::Raw raw[4];
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t k8 = warp * 4u + t;
        raw[t] = loader.prefetch(w_base + static_cast<size_t>(k8) * nwords);
    }
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t k8 = warp * 4u + t;
        uint32_t st[8];
        loader.unpack(raw[t], st);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[0]) * sc_eff, s_lut.lookup_i8_f32(st[1]) * sc_eff);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[2]) * sc_eff, s_lut.lookup_i8_f32(st[3]) * sc_eff);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[4]) * sc_eff, s_lut.lookup_i8_f32(st[5]) * sc_eff);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[6]) * sc_eff, s_lut.lookup_i8_f32(st[7]) * sc_eff);
        const uint32_t p0 = __bfloat16_as_ushort(b0.x) | (uint32_t(__bfloat16_as_ushort(b0.y)) << 16);
        const uint32_t p1 = __bfloat16_as_ushort(b1.x) | (uint32_t(__bfloat16_as_ushort(b1.y)) << 16);
        const uint32_t p2 = __bfloat16_as_ushort(b2.x) | (uint32_t(__bfloat16_as_ushort(b2.y)) << 16);
        const uint32_t p3 = __bfloat16_as_ushort(b3.x) | (uint32_t(__bfloat16_as_ushort(b3.y)) << 16);
        *reinterpret_cast<uint4*>(&s_W[lane][k8 * 8u]) = make_uint4(p0, p1, p2, p3);
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t idx16 = tid + p * 128u;
        const uint32_t lr = idx16 >> 4;
        const uint32_t lc = (idx16 & 15u) << 3;
        const uint32_t out_row = rt_l * 32u + lr;
        if (out_row < row_count) {
            *reinterpret_cast<uint4*>(W_bf16 + static_cast<size_t>(out_row) * K + blk * 128u + lc) =
                *reinterpret_cast<const uint4*>(&s_W[lr][lc]);
        }
    }
}

} // namespace utq
