// One row's TFQ v6 gate and up side by side: each step's wait for its words hides behind the other matrix's.
#pragma once
#include "tfq6_common.cuh"

// tfq6m_dot_hi_rate's sums at any rate, four steps' words and inputs asked for before the four at hand decode.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6p_dot(
    const uint32_t* __restrict__ rw, const uint16_t* __restrict__ rsc,
    const uint32_t* __restrict__ xp, const float* __restrict__ xsp,
    uint32_t nbc, const Tfq6LaneDesc& d, uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi
) {
    constexpr uint32_t STEPS = 4u;
    const uint32_t t = lane & 3u, tw = d.tw(), turns = nbc * (8u / STEPS);
    uint32_t w0[2][STEPS], w1[2][STEPS], x[2][STEPS];
    auto ask = [&](uint32_t turn, uint32_t s) {
        #pragma unroll
        for (uint32_t i = 0u; i < STEPS; ++i) {
            const uint32_t step = turn * STEPS + i;
            tfq6_load_steps_dyn<HIGH_RATE>(rw + static_cast<uint64_t>(8u * step + warp) * tw, d, lane, w0[s][i], w1[s][i]);
            x[s][i] = __ldg(xp + step * 4u + t);
        }
    };
    acc_lo = 0.0f; acc_hi = 0.0f;
    int32_t ilo = 0, ihi = 0;
    ask(0u, 0u);
    #pragma unroll 2
    for (uint32_t turn = 0u; turn < turns; ++turn) {
        const uint32_t s = turn & 1u;
        if (turn + 1u < turns) ask(turn + 1u, s ^ 1u);
        #pragma unroll
        for (uint32_t i = 0u; i < STEPS; ++i) {
            uint32_t pk_lo, pk_hi;
            tfq6_decode_words_i8_dyn<HIGH_RATE>(w0[s][i], w1[s][i], d, lane, pk_lo, pk_hi);
            ilo = __dp4a(static_cast<int32_t>(pk_lo), static_cast<int32_t>(x[s][i]), ilo);
            ihi = __dp4a(static_cast<int32_t>(pk_hi), static_cast<int32_t>(x[s][i]), ihi);
        }
        if ((turn & 1u) == 0u) continue;  // a column block is two turns
        const uint32_t bc = turn >> 1;
        const float wsc = __half2float(*reinterpret_cast<const __half*>(&rsc[bc])) * d.unit, fsc = wsc * __ldg(xsp + bc);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
        acc_lo = fmaf(static_cast<float>(ilo), fsc, acc_lo);
        acc_hi = fmaf(static_cast<float>(ihi), fsc, acc_hi);
        ilo = 0; ihi = 0;
    }
}

// tf_tfq6_moe_gu_smem_a8's bytes, gate in the first eight warps and up in the last.
extern "C" __global__ __launch_bounds__(512, 1) void tf_tfq6_moe_gu_pair_a8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ gx_i8, const float* __restrict__ gx_sc,
    const uint32_t* __restrict__ ux_i8, const float* __restrict__ ux_sc,
    const int32_t* __restrict__ picks,
    uint32_t* __restrict__ act_i8, float* __restrict__ act_sc,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride,
    uint32_t act_mode, float param0, float param1
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    __shared__ float s_y[2][128];
    const uint32_t tid = threadIdx.x, up = tid >> 8, warp = (tid >> 5) & 7u, lane = tid & 31u, g = lane >> 2, nbc = dims >> 7;
    const Tfq6ExpertMeta em = metas[eid];
    const uint32_t rate = up ? em.up_rate_x2 : em.gate_rate_x2;
    const uint64_t slot = slot_flat, first = static_cast<uint64_t>(br) * nbc;
    const uint32_t* rw = words + (up ? em.up_word_off : em.gate_word_off) + first * (256ull * rate);
    const uint16_t* rsc = scales + (up ? em.up_sc_off : em.gate_sc_off) + first;
    const uint32_t* xp = (up ? ux_i8 : gx_i8) + slot * (dims >> 2);
    const float* xsp = (up ? ux_sc : gx_sc) + slot * nbc;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(rate, lane);
    float lo, hi;
    if (rate <= 8u) tfq6p_dot<false>(rw, rsc, xp, xsp, nbc, d, warp, lane, lo, hi);
    else tfq6p_dot<true>(rw, rsc, xp, xsp, nbc, d, warp, lane, lo, hi);
    if ((lane & 3u) == 0u) { s_y[up][warp * 16u + g] = lo; s_y[up][warp * 16u + g + 8u] = hi; }
    __syncthreads();
    if (tid >= 32u) return;
    const uint32_t col = br * 128u + lane * 4u;
    float4 vg = *reinterpret_cast<const float4*>(s_y[0] + lane * 4u);
    float4 vu = *reinterpret_cast<const float4*>(s_y[1] + lane * 4u);
    tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
    vg = tfq6_mul_su(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
    vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
    float4 va = make_float4(
        tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
        tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
    );
    va = tfq6_mul_su(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
    tfq6_fwht128_simd4(va, lane);
    uint32_t pk; float sc; tfq6_quant_a8_warp(va, pk, sc);
    act_i8[slot * (inter >> 2) + br * 32u + lane] = pk;
    if (lane == 0u) act_sc[slot * (inter >> 7) + br] = sc;
}
