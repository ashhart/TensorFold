// TFQ v6 A8 MoE projection, staged: X quantized once a block of 128 (or xq's codes copied), the next words read ahead.
#pragma once
#include "tfq6_moe.cuh"

// At most this many blocks of 128 inputs; X, words, decode, mma and fmaf order are tfq6m_proj_a8_mma's (its bits).
static constexpr uint32_t TFQ6_MOE_A8_STAGE_NBC = 16u;
static constexpr uint32_t TFQ6_MOE_A8_STAGE_ROW = TFQ6_MOE_A8_STAGE_NBC * 128u + 16u; // rows 4 banks apart, as a8's 144

struct Tfq6MoeA8StageSm {
    alignas(16) uint8_t a8[16 * TFQ6_MOE_A8_STAGE_ROW];
    alignas(16) float xsc[16 * TFQ6_MOE_A8_STAGE_NBC];
};

static_assert(sizeof(Tfq6MoeA8StageSm) <= 49152, "Tfq6MoeA8StageSm exceeds 48 KiB");

// tfq6_decode_steps_i8_dyn on words already read: a copy, so the shared helper and its other callers stay as they are.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_decode_words_i8(
    uint32_t w0, uint32_t w1, const Tfq6LaneDesc& d, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi
) {
    uint32_t tw_n = d.p0 >> 24, widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t t0_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo - 1u);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    uint32_t t1_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo);
    uint32_t t0_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi - 1u);
    uint32_t t1_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi);
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;

    uint32_t ph = lane & 3u, m0 = tfq6_m0_ph(ph), m1 = tfq6_m1_ph(ph);
    uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu)
                   + (b_lo_w & 0x0F0F0F0Fu) + ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu)
                   + (b_hi_w & 0x0F0F0F0Fu) + ((b_hi_w >> 4) & 0x0F0F0F0Fu);

    uint32_t fi_lo = d.p1 & 0xFFu, fi_hi = (d.p1 >> 8) & 0xFFu, f_sh = (d.p1 >> 16) & 0xFFu, a_mul = d.p1 >> 24;
    uint32_t f_lo = (__shfl_sync(0xFFFFFFFFu, w0, fi_lo) >> f_sh) & d.f_mask;
    uint32_t f_hi;
    if constexpr (!HIGH_RATE) {
        f_hi = (__shfl_sync(0xFFFFFFFFu, w0, fi_hi) >> f_sh) & d.f_mask;
    } else {
        f_hi = (tfq6_shfl_w(w0, w1, fi_hi) >> f_sh) & d.f_mask;
        if (tw_n <= 40u) {
            f_lo |= (((__shfl_sync(0xFFFFFFFFu, w0, fi_lo + 8u) >> f_sh) & 0x01010101u) << 1)
                 |  (((tfq6_shfl_w(w0, w1, fi_lo + 16u) >> f_sh) & 0x01010101u) << 2);
            f_hi |= (((__shfl_sync(0xFFFFFFFFu, w0, fi_hi + 8u) >> f_sh) & 0x01010101u) << 1)
                 |  (((tfq6_shfl_w(w0, w1, fi_hi + 16u) >> f_sh) & 0x01010101u) << 2);
        }
    }
    uint32_t u_lo = s4_lo * a_mul + f_lo * d.b2;
    uint32_t u_hi = s4_hi * a_mul + f_hi * d.b2;
    pk_lo = (u_lo + d.bias_swar) ^ 0x80808080u;
    pk_hi = (u_hi + d.bias_swar) ^ 0x80808080u;
}

// A block's eight steps' words for this lane (step s at blk + (8 s + warp) tw), as tfq6_decode_steps_i8_dyn reads them.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6m_a8_words(const uint32_t* __restrict__ blk, uint32_t tw_n, uint32_t warp, uint32_t lane, uint32_t (&w0)[8], uint32_t (&w1)[8]) {
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t* tw = blk + (8u * s + warp) * tw_n;
        w0[s] = (HIGH_RATE || lane < tw_n) ? __ldg(tw + lane) : 0u;
        w1[s] = (HIGH_RATE && (lane + 32u) < tw_n) ? __ldg(tw + 32u + lane) : 0u;
    }
}

// A pair's X for one projection, quantized as the staged loop does it: x's codes at col and their warp's scale.
__device__ __forceinline__ void tfq6m_a8_quant(
    const void* __restrict__ x_in, uint64_t row_off, uint32_t col, uint32_t dims_c, uint32_t in_f32,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su, uint32_t lane, uint32_t& pk, float& sc
) {
    float4 vx = tfq6_load4_x(x_in, row_off, col, dims_c, in_f32);
    vx = tfq6_mul_su(vx, su_sv, su_off, col, has_su);
    tfq6_fwht128_simd4(vx, lane);
    tfq6_quant_a8_warp(vx, pk, sc);
}

template <bool IS_INPUT_ROW, bool HIGH_RATE, bool XQ>
__device__ __forceinline__ void tfq6m_proj_a8_staged_r(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_slots, uint32_t top_k, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6MoeA8StageSm& sm, float (&acc)[8], uint32_t warp, uint32_t lane,
    const uint8_t* __restrict__ xq, const float* __restrict__ xs
) {
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t g = lane >> 2, t = lane & 3u, tw_n = d.tw();
    uint32_t w0[8], w1[8];
    tfq6m_a8_words<HIGH_RATE>(row_w, tw_n, warp, lane, w0, w1);
    if constexpr (XQ) {
        // each row's codes as xq holds them (16 bytes a lane at a time) and its scales; rows past nb 0 as above
        for (uint32_t rl = warp; rl < 16u; rl += 8u) {
            uint4* dst = reinterpret_cast<uint4*>(sm.a8 + rl * TFQ6_MOE_A8_STAGE_ROW);
            uint64_t sl = rl < nb ? s_slots[rl] : 0u;
            const uint4* src = reinterpret_cast<const uint4*>(xq + sl * (nbc * 128u));
            for (uint32_t i = lane; i < nbc * 8u; i += 32u) dst[i] = rl < nb ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
            if (lane < nbc) sm.xsc[rl * TFQ6_MOE_A8_STAGE_NBC + lane] = rl < nb ? __ldg(xs + sl * nbc + lane) : 0.0f;
        }
    } else for (uint32_t bc = 0u; bc < nbc; ++bc) {
        for (uint32_t rl = warp; rl < 16u; rl += 8u) {
            uint32_t pk = 0u;
            float sc = 0.0f;
            if (rl < nb) {
                uint32_t sl = s_slots[rl];
                uint32_t src_row = IS_INPUT_ROW ? (sl / top_k) : sl;
                uint32_t col = bc * 128u + lane * 4u;
                tfq6m_a8_quant(x_in, static_cast<uint64_t>(src_row) * x_stride, col, dims_c, in_f32, su_sv, su_off, has_su, lane, pk, sc);
            }
            *reinterpret_cast<uint32_t*>(sm.a8 + rl * TFQ6_MOE_A8_STAGE_ROW + bc * 128u + lane * 4u) = pk;
            if (lane == 0u) sm.xsc[rl * TFQ6_MOE_A8_STAGE_NBC + bc] = sc;
        }
    }
    __syncthreads();
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        uint32_t n0[8], n1[8];
        if (bc + 1u < nbc) tfq6m_a8_words<HIGH_RATE>(row_w + static_cast<uint64_t>(bc + 1u) * (tw_n << 6), tw_n, warp, lane, n0, n1);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        int32_t d0[4] = { 0, 0, 0, 0 }, d1[4] = { 0, 0, 0, 0 };
        #pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint32_t b_lo[2], b_hi[2];
            tfq6_decode_words_i8<HIGH_RATE>(w0[2u * tk], w1[2u * tk], d, lane, b_lo[0], b_hi[0]);
            tfq6_decode_words_i8<HIGH_RATE>(w0[2u * tk + 1u], w1[2u * tk + 1u], d, lane, b_lo[1], b_hi[1]);
            const uint8_t* a0p = sm.a8 + g * TFQ6_MOE_A8_STAGE_ROW + bc * 128u + tk * 32u + t * 4u;
            const uint8_t* a1p = a0p + 8u * TFQ6_MOE_A8_STAGE_ROW;
            uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(a0p),
                *reinterpret_cast<const uint32_t*>(a1p),
                *reinterpret_cast<const uint32_t*>(a0p + 16u),
                *reinterpret_cast<const uint32_t*>(a1p + 16u),
            };
            tfq6_mma_s8(d0, a, b_lo);
            tfq6_mma_s8(d1, a, b_hi);
        }
        float sc0 = fsc * sm.xsc[g * TFQ6_MOE_A8_STAGE_NBC + bc], sc1 = fsc * sm.xsc[(g + 8u) * TFQ6_MOE_A8_STAGE_NBC + bc];
        acc[0] = fmaf(static_cast<float>(d0[0]), sc0, acc[0]); acc[1] = fmaf(static_cast<float>(d0[1]), sc0, acc[1]);
        acc[2] = fmaf(static_cast<float>(d0[2]), sc1, acc[2]); acc[3] = fmaf(static_cast<float>(d0[3]), sc1, acc[3]);
        acc[4] = fmaf(static_cast<float>(d1[0]), sc0, acc[4]); acc[5] = fmaf(static_cast<float>(d1[1]), sc0, acc[5]);
        acc[6] = fmaf(static_cast<float>(d1[2]), sc1, acc[6]); acc[7] = fmaf(static_cast<float>(d1[3]), sc1, acc[7]);
        if (bc + 1u < nbc) {
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) { w0[s] = n0[s]; w1[s] = n1[s]; }
        }
    }
}

// xq null: X quantized here; else its codes and scales (xs) quantized ahead, the same bytes.
template <bool IS_INPUT_ROW>
__device__ __forceinline__ void tfq6m_proj_a8_staged(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_slots, uint32_t top_k, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6MoeA8StageSm& sm, float (&acc)[8], uint32_t warp, uint32_t lane,
    const uint8_t* __restrict__ xq, const float* __restrict__ xs
) {
    if (rate_x2 < 1u || rate_x2 > 12u) return;
    bool hr = rate_x2 > 8u;
    if (xq != nullptr) {
        if (!hr) tfq6m_proj_a8_staged_r<IS_INPUT_ROW, false, true>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_slots, top_k, nbc, rate_x2, nb, sm, acc, warp, lane, xq, xs);
        else tfq6m_proj_a8_staged_r<IS_INPUT_ROW, true, true>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_slots, top_k, nbc, rate_x2, nb, sm, acc, warp, lane, xq, xs);
    } else if (!hr) {
        tfq6m_proj_a8_staged_r<IS_INPUT_ROW, false, false>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_slots, top_k, nbc, rate_x2, nb, sm, acc, warp, lane, xq, xs);
    } else {
        tfq6m_proj_a8_staged_r<IS_INPUT_ROW, true, false>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_slots, top_k, nbc, rate_x2, nb, sm, acc, warp, lane, xq, xs);
    }
}

// A warp a (pair, block of 128): down's act row as its staged loop makes it; q [pairs][inter], qs [pairs][inter/128].
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_a8_xq(
    const void* __restrict__ act, uint32_t inter, uint32_t in_f32,
    const int32_t* __restrict__ picks, uint32_t top_k, uint32_t pick_stride,
    const Tfq6ExpertMeta* __restrict__ metas, uint32_t experts, const uint16_t* __restrict__ su_sv,
    uint8_t* __restrict__ q, float* __restrict__ qs, uint32_t pairs
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, nbc = inter >> 7;
    uint64_t item = static_cast<uint64_t>(blockIdx.x) * 8u + warp;
    if (nbc == 0u || item >= static_cast<uint64_t>(pairs) * nbc) return;
    uint32_t p = static_cast<uint32_t>(item / nbc), bc = static_cast<uint32_t>(item % nbc);
    uint32_t row = p / top_k, slot = p - row * top_k;
    int32_t e = picks[static_cast<uint64_t>(row) * pick_stride + slot];
    if (e < 0 || static_cast<uint32_t>(e) >= experts) return;
    Tfq6ExpertMeta em = metas[e];
    uint32_t col = bc * 128u + lane * 4u, pk;
    float sc;
    tfq6m_a8_quant(act, static_cast<uint64_t>(p) * inter, col, inter, in_f32, su_sv, em.down_su_off, (em.flags & 16u) != 0u, lane, pk, sc);
    *reinterpret_cast<uint32_t*>(q + static_cast<uint64_t>(p) * inter + col) = pk;
    if (lane == 0u) qs[static_cast<uint64_t>(p) * nbc + bc] = sc;
}
