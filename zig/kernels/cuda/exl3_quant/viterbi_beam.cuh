// 1-barrier 32-bit uint Bitonic Island Beam-Viterbi (M=1024, 16-bit full states, 2.0-5.0 bpw, all codebooks).
#pragma once

#include "common.cuh"

template <uint32_t Cb>
__device__ __forceinline__ void tf_exl3q_beam_diff4(
    uint32_t base_x, uint32_t mult, half2 h_scale2, half2 h_off2, half2 target2, half2& d01, half2& d23) {
    uint32_t x0 = base_x;
    uint32_t x1 = base_x + mult;
    uint32_t x2 = base_x + 2u * mult;
    uint32_t x3 = base_x + 3u * mult;
    if constexpr (Cb == 2u) {
        const uint32_t t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
        const uint32_t t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
        const uint32_t t2 = (x2 & 0x00FF00FFu) + ((x2 >> 8) & 0x00FF00FFu);
        const uint32_t t3 = (x3 & 0x00FF00FFu) + ((x3 >> 8) & 0x00FF00FFu);
        const half2 h01 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(0x6400u | ((t0 + (t0 >> 16)) & 0xFFFFu))),
                                         __ushort_as_half(static_cast<uint16_t>(0x6400u | ((t1 + (t1 >> 16)) & 0xFFFFu))));
        const half2 h23 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(0x6400u | ((t2 + (t2 >> 16)) & 0xFFFFu))),
                                         __ushort_as_half(static_cast<uint16_t>(0x6400u | ((t3 + (t3 >> 16)) & 0xFFFFu))));
        d01 = __hfma2(h01, h_scale2, h_off2);
        d23 = __hfma2(h23, h_scale2, h_off2);
        return;
    } else {
        if constexpr (Cb == 0u) {
            x0 += 64248484u;
            x1 += 64248484u;
            x2 += 64248484u;
            x3 += 64248484u;
        }
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x2 = (x2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x3 = (x3 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        const half2 lo01 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x0)), __ushort_as_half(static_cast<uint16_t>(x1)));
        const half2 hi01 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x0 >> 16)), __ushort_as_half(static_cast<uint16_t>(x1 >> 16)));
        const half2 lo23 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x2)), __ushort_as_half(static_cast<uint16_t>(x3)));
        const half2 hi23 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x2 >> 16)), __ushort_as_half(static_cast<uint16_t>(x3 >> 16)));
        d01 = __hsub2(__hadd2(lo01, hi01), target2);
        d23 = __hsub2(__hadd2(lo23, hi23), target2);
    }
}

__device__ __forceinline__ uint32_t tf_exl3q_beam_pack32(half cost, uint32_t meta) {
    return (static_cast<uint32_t>(__half_as_ushort(cost)) << 16) | (meta & 0xFFFFu);
}

__device__ __forceinline__ void tf_exl3q_beam_cswap32(uint32_t& a, uint32_t& b) {
    const uint32_t lo = (a < b) ? a : b;
    const uint32_t hi = (a < b) ? b : a;
    a = lo;
    b = hi;
}

__device__ __forceinline__ void tf_exl3q_beam_sort4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    tf_exl3q_beam_cswap32(a0, a1);
    tf_exl3q_beam_cswap32(a2, a3);
    tf_exl3q_beam_cswap32(a0, a2);
    tf_exl3q_beam_cswap32(a1, a3);
    tf_exl3q_beam_cswap32(a1, a2);
}

__device__ __forceinline__ void tf_exl3q_beam_merge4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    a0 = (a0 < b3) ? a0 : b3;
    a1 = (a1 < b2) ? a1 : b2;
    a2 = (a2 < b1) ? a2 : b1;
    a3 = (a3 < b0) ? a3 : b0;
    tf_exl3q_beam_cswap32(a0, a2);
    tf_exl3q_beam_cswap32(a1, a3);
    tf_exl3q_beam_cswap32(a0, a1);
    tf_exl3q_beam_cswap32(a2, a3);
}

__device__ __forceinline__ void tf_exl3q_beam_group4_top8(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t lane, uint32_t& r0, uint32_t& r1) {
    const bool hi_half = (lane & 1u) != 0u;
    const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, a3, 1);
    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, a2, 1);
    const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
    const uint32_t p3 = __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
    uint32_t m0 = hi_half ? (a0 > p0 ? a0 : p0) : (a0 < p0 ? a0 : p0);
    uint32_t m1 = hi_half ? (a1 > p1 ? a1 : p1) : (a1 < p1 ? a1 : p1);
    uint32_t m2 = hi_half ? (a2 > p2 ? a2 : p2) : (a2 < p2 ? a2 : p2);
    uint32_t m3 = hi_half ? (a3 > p3 ? a3 : p3) : (a3 < p3 ? a3 : p3);
    tf_exl3q_beam_cswap32(m0, m2);
    tf_exl3q_beam_cswap32(m1, m3);
    tf_exl3q_beam_cswap32(m0, m1);
    tf_exl3q_beam_cswap32(m2, m3);
    const uint32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, m3, 3);
    const uint32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, m2, 3);
    r0 = (m0 < q3) ? m0 : q3;
    r1 = (m1 < q2) ? m1 : q2;
}

template <uint32_t TgThreads>
struct TfExl3qBeam1024Shared {
    static constexpr uint32_t SgCount = TgThreads / 32u;
    union {
        struct {
            uint32_t beam_cs[2][1024];
        } dp;
        struct {
            uint16_t tg_emitted[256];
            uint32_t tg_words32[64];
        } pk;
    } u;
    half tg_target[256];
    float tg_sg_min[SgCount];
    uint32_t tg_sg_arg[SgCount];
};

__device__ __forceinline__ half tf_exl3q_beam_clamp_ob(half v, half pc, half h_ob, bool has_ob) {
    if (tf_exl3q_h_is_inf(pc)) return tf_exl3q_h_inf();
    if (!has_ob) return v;
    return tf_exl3q_h_clamp_cost(v, h_ob);
}

template <uint32_t K, uint32_t MetaShift, uint32_t Cb, bool TailStep>
__device__ __forceinline__ void tf_exl3q_beam_expand_top4(
    uint32_t pidx, uint32_t cur_n, uint32_t cs_word, half h_prev, half h_ob, bool has_ob,
    uint32_t fixed_mask, uint32_t fixed_val, half2 h_scale2, half2 h_off2, half2 target2,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    constexpr uint32_t Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
    constexpr uint32_t Chunks = 1u << (K - 2u);
    const half raw_c = (pidx < cur_n) ? __ushort_as_half(static_cast<uint16_t>(cs_word >> 16)) : tf_exl3q_h_inf();
    const half pc = tf_exl3q_h_sub_pos(raw_c, h_prev);
    const half2 pc2 = __half2half2(pc);
    const uint16_t base_s = static_cast<uint16_t>((cs_word & 0xFFFFu) << K);
    const uint32_t base_x = static_cast<uint32_t>(base_s) * Mult;
    const uint32_t p_hi = pidx << MetaShift;

    half2 d01, d23;
    tf_exl3q_beam_diff4<Cb>(base_x, Mult, h_scale2, h_off2, target2, d01, d23);
    const half2 t01 = __hfma2(d01, d01, pc2);
    const half2 t23 = __hfma2(d23, d23, pc2);
    const half c0 = tf_exl3q_beam_clamp_ob(__low2half(t01), pc, h_ob, has_ob);
    const half c1 = tf_exl3q_beam_clamp_ob(__high2half(t01), pc, h_ob, has_ob);
    const half c2 = tf_exl3q_beam_clamp_ob(__low2half(t23), pc, h_ob, has_ob);
    const half c3 = tf_exl3q_beam_clamp_ob(__high2half(t23), pc, h_ob, has_ob);
    if constexpr (TailStep) {
        o0 = tf_exl3q_beam_pack32(((0u & fixed_mask) == fixed_val) ? c0 : tf_exl3q_h_inf(), p_hi | 0u);
        o1 = tf_exl3q_beam_pack32(((1u & fixed_mask) == fixed_val) ? c1 : tf_exl3q_h_inf(), p_hi | 1u);
        o2 = tf_exl3q_beam_pack32(((2u & fixed_mask) == fixed_val) ? c2 : tf_exl3q_h_inf(), p_hi | 2u);
        o3 = tf_exl3q_beam_pack32(((3u & fixed_mask) == fixed_val) ? c3 : tf_exl3q_h_inf(), p_hi | 3u);
    } else {
        o0 = tf_exl3q_beam_pack32(c0, p_hi | 0u);
        o1 = tf_exl3q_beam_pack32(c1, p_hi | 1u);
        o2 = tf_exl3q_beam_pack32(c2, p_hi | 2u);
        o3 = tf_exl3q_beam_pack32(c3, p_hi | 3u);
    }
    tf_exl3q_beam_sort4(o0, o1, o2, o3);

#pragma unroll
    for (uint32_t ch = 1u; ch < Chunks; ++ch) {
        const uint32_t eb = ch * 4u;
        tf_exl3q_beam_diff4<Cb>(base_x + eb * Mult, Mult, h_scale2, h_off2, target2, d01, d23);
        const half2 tc01 = __hfma2(d01, d01, pc2);
        const half2 tc23 = __hfma2(d23, d23, pc2);
        const half k0 = tf_exl3q_beam_clamp_ob(__low2half(tc01), pc, h_ob, has_ob);
        const half k1 = tf_exl3q_beam_clamp_ob(__high2half(tc01), pc, h_ob, has_ob);
        const half k2 = tf_exl3q_beam_clamp_ob(__low2half(tc23), pc, h_ob, has_ob);
        const half k3 = tf_exl3q_beam_clamp_ob(__high2half(tc23), pc, h_ob, has_ob);
        uint32_t b0, b1, b2, b3;
        if constexpr (TailStep) {
            b0 = tf_exl3q_beam_pack32((((eb + 0u) & fixed_mask) == fixed_val) ? k0 : tf_exl3q_h_inf(), p_hi | (eb + 0u));
            b1 = tf_exl3q_beam_pack32((((eb + 1u) & fixed_mask) == fixed_val) ? k1 : tf_exl3q_h_inf(), p_hi | (eb + 1u));
            b2 = tf_exl3q_beam_pack32((((eb + 2u) & fixed_mask) == fixed_val) ? k2 : tf_exl3q_h_inf(), p_hi | (eb + 2u));
            b3 = tf_exl3q_beam_pack32((((eb + 3u) & fixed_mask) == fixed_val) ? k3 : tf_exl3q_h_inf(), p_hi | (eb + 3u));
        } else {
            b0 = tf_exl3q_beam_pack32(k0, p_hi | (eb + 0u));
            b1 = tf_exl3q_beam_pack32(k1, p_hi | (eb + 1u));
            b2 = tf_exl3q_beam_pack32(k2, p_hi | (eb + 2u));
            b3 = tf_exl3q_beam_pack32(k3, p_hi | (eb + 3u));
        }
        tf_exl3q_beam_sort4(b0, b1, b2, b3);
        tf_exl3q_beam_merge4(o0, o1, o2, o3, b0, b1, b2, b3);
    }
}

template <uint32_t TgThreads, uint32_t K, uint32_t MetaShift, uint32_t Cb, bool RecordPred, bool TailStep>
__device__ __forceinline__ void tf_exl3q_beam1024_step(
    TfExl3qBeam1024Shared<TgThreads>& sh,
    uint32_t buf_in, uint32_t buf_out,
    uint16_t* pred_row,
    half target_h,
    uint32_t fixed_mask, uint32_t fixed_val,
    uint32_t cur_n, uint32_t& next_n,
    float& prev_min,
    uint32_t step_p, uint32_t tid, uint32_t sg, uint32_t lane) {
    constexpr uint32_t M = 1024u;
    constexpr uint32_t SgCount = TgThreads / 32u;
    constexpr uint32_t PerThread = M / TgThreads;
    constexpr uint32_t Branch = 1u << K;
    constexpr uint32_t SgStride = M / SgCount;
    constexpr uint32_t EMask = (1u << MetaShift) - 1u;
    constexpr uint32_t Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);

    const float target = __half2float(target_h);
    const float abs_t = fabsf(target);
    const bool has_ob = (abs_t > 4.5f);
    const float ob = has_ob ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
    const half h_prev = __float2half_rn(fminf(fmaxf(prev_min, 0.0f), 60000.0f));
    const half h_ob = __float2half_rn(fminf(ob, 60000.0f));
    const half2 h_scale2 = __half2half2(__ushort_as_half(0x1EEEu));
    const half2 h_off2 = __float2half2_rn(tf_exl3q_clampf(__half2float(__ushort_as_half(0xC931u)) - target, -120.0f, 120.0f));
    const half2 target2 = __half2half2(target_h);

    if (!TailStep && cur_n * Branch <= M) {
        half lmin = tf_exl3q_h_inf();
        for (uint32_t i = 0u; i < PerThread; ++i) {
            const uint32_t pidx = i * TgThreads + tid;
            if (pidx < cur_n) {
                const uint32_t cs = sh.u.dp.beam_cs[buf_in][pidx];
                const half raw_c = __ushort_as_half(static_cast<uint16_t>(cs >> 16));
                const half pc = tf_exl3q_h_sub_pos(raw_c, h_prev);
                const half2 pc2 = __half2half2(pc);
                const uint16_t base_s = static_cast<uint16_t>((cs & 0xFFFFu) << K);
                const uint32_t base_x = static_cast<uint32_t>(base_s) * Mult;
                constexpr uint32_t Chunks = 1u << (K - 2u);
#pragma unroll
                for (uint32_t ch = 0u; ch < Chunks; ++ch) {
                    const uint32_t eb = ch * 4u;
                    half2 d01, d23;
                    tf_exl3q_beam_diff4<Cb>(base_x + eb * Mult, Mult, h_scale2, h_off2, target2, d01, d23);
                    const half2 tc01 = __hfma2(d01, d01, pc2);
                    const half2 tc23 = __hfma2(d23, d23, pc2);
                    const half vals[4] = {
                        tf_exl3q_beam_clamp_ob(__low2half(tc01), pc, h_ob, has_ob),
                        tf_exl3q_beam_clamp_ob(__high2half(tc01), pc, h_ob, has_ob),
                        tf_exl3q_beam_clamp_ob(__low2half(tc23), pc, h_ob, has_ob),
                        tf_exl3q_beam_clamp_ob(__high2half(tc23), pc, h_ob, has_ob),
                    };
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        const uint32_t ee = eb + e;
                        const uint32_t sl = pidx * Branch + ee;
                        lmin = tf_exl3q_h_min_nn(lmin, vals[e]);
                        sh.u.dp.beam_cs[buf_out][sl] = (static_cast<uint32_t>(__half_as_ushort(vals[e])) << 16) |
                                                       static_cast<uint32_t>(base_s | static_cast<uint16_t>(ee));
                        if constexpr (RecordPred) pred_row[sl] = static_cast<uint16_t>((pidx << MetaShift) | ee);
                    }
                }
            }
        }
        const float smin = tf_exl3q_warp_min_f32(tf_exl3q_h_is_inf(lmin) ? TF_EXL3Q_INF : __half2float(lmin));
        if (lane == 0u) sh.tg_sg_min[sg] = smin;
        next_n = cur_n * Branch;
        __syncthreads();
        const float gmin = tf_exl3q_warp_min_f32((lane < SgCount) ? sh.tg_sg_min[lane] : TF_EXL3Q_INF);
        prev_min = (gmin < TF_EXL3Q_INF * 0.5f) ? gmin : 0.0f;
        return;
    }

    half lmin = tf_exl3q_h_inf();
    const uint32_t rot = step_p & (SgCount - 1u);
    const uint32_t dst_lane_base = ((lane / SgCount) + (sg * (32u / SgCount))) & 31u;

#pragma unroll
    for (uint32_t sub = 0u; sub < (PerThread >> 1); ++sub) {
        const uint32_t p0 = sg * SgStride + (sub * 64u) + lane;
        const uint32_t p1 = p0 + 32u;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        tf_exl3q_beam_expand_top4<K, MetaShift, Cb, TailStep>(
            p0, cur_n, sh.u.dp.beam_cs[buf_in][p0], h_prev, h_ob, has_ob, fixed_mask, fixed_val, h_scale2, h_off2, target2, a0, a1, a2, a3);
        tf_exl3q_beam_expand_top4<K, MetaShift, Cb, TailStep>(
            p1, cur_n, sh.u.dp.beam_cs[buf_in][p1], h_prev, h_ob, has_ob, fixed_mask, fixed_val, h_scale2, h_off2, target2, b0, b1, b2, b3);
        tf_exl3q_beam_merge4(a0, a1, a2, a3, b0, b1, b2, b3);

        uint32_t r0, r1;
        tf_exl3q_beam_group4_top8(a0, a1, a2, a3, lane, r0, r1);

        const uint32_t meta0 = r0 & 0xFFFFu;
        const uint32_t meta1 = r1 & 0xFFFFu;
        const uint16_t s0 = static_cast<uint16_t>(((sh.u.dp.beam_cs[buf_in][meta0 >> MetaShift] & 0xFFFFu) << K) | (meta0 & EMask));
        const uint16_t s1 = static_cast<uint16_t>(((sh.u.dp.beam_cs[buf_in][meta1 >> MetaShift] & 0xFFFFu) << K) | (meta1 & EMask));
        lmin = tf_exl3q_h_min_nn(lmin, tf_exl3q_h_min_nn(__ushort_as_half(static_cast<uint16_t>(r0 >> 16)),
                                                         __ushort_as_half(static_cast<uint16_t>(r1 >> 16))));

        const uint32_t dst_sg0 = (lane + rot) & (SgCount - 1u);
        const uint32_t dst_sg1 = (lane + rot + 1u) & (SgCount - 1u);
        const uint32_t dst_sub0 = sub;
        const uint32_t dst_sub1 = sub ^ ((PerThread >> 1) - 1u);
        const uint32_t slot0 = dst_sg0 * SgStride + dst_sub0 * 64u + dst_lane_base;
        const uint32_t slot1 = dst_sg1 * SgStride + dst_sub1 * 64u + 32u + (dst_lane_base ^ 13u);

        sh.u.dp.beam_cs[buf_out][slot0] = (r0 & 0xFFFF0000u) | static_cast<uint32_t>(s0);
        sh.u.dp.beam_cs[buf_out][slot1] = (r1 & 0xFFFF0000u) | static_cast<uint32_t>(s1);
        if constexpr (RecordPred) {
            pred_row[slot0] = static_cast<uint16_t>(meta0);
            pred_row[slot1] = static_cast<uint16_t>(meta1);
        }
    }

    const float smin = tf_exl3q_warp_min_f32(tf_exl3q_h_is_inf(lmin) ? TF_EXL3Q_INF : __half2float(lmin));
    if (lane == 0u) sh.tg_sg_min[sg] = smin;
    next_n = M;
    __syncthreads();
    const float gmin = tf_exl3q_warp_min_f32((lane < SgCount) ? sh.tg_sg_min[lane] : TF_EXL3Q_INF);
    prev_min = (gmin < TF_EXL3Q_INF * 0.5f) ? gmin : 0.0f;
}

template <uint32_t TgThreads, uint32_t Halves, uint32_t Cb>
__device__ __forceinline__ void tf_exl3q_viterbi_beam1024_impl(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    uint8_t* __restrict__ pred_buf,
    const TfExl3qViterbiArgs& a,
    TfExl3qBeam1024Shared<TgThreads>& sh) {
    const uint32_t tg = blockIdx.x;
    if (tg >= a.batch_tiles) return;
    constexpr uint32_t M = 1024u;
    constexpr uint32_t SgCount = TgThreads / 32u;
    constexpr uint32_t KEven = Halves >> 1;
    constexpr uint32_t KOdd = (Halves & 1u) ? (KEven + 1u) : KEven;
    constexpr uint32_t MetaShift = (KOdd <= 3u) ? 3u : ((KOdd <= 4u) ? 4u : 5u);
    constexpr uint32_t EMask = (1u << MetaShift) - 1u;
    constexpr uint32_t RingBits = 128u * Halves;
    constexpr uint32_t TailStart = RingBits - 16u;
    constexpr uint32_t Warmup = 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t sg = tid >> 5;

    uint32_t trellis_idx, row_base, hat_row_base, col_base;
    tf_exl3q_tile_coords(a, tg, trellis_idx, row_base, hat_row_base, col_base);

    uint32_t p_row = 0u, p_col = 0u;
    if (tid < 256u) {
        const uint32_t pl = tid >> 3;
        const uint32_t pj = tid & 7u;
        p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
        p_col = (pl >> 2) + 8u * (pj >> 2);
        sh.tg_target[tid] = __float2half_rn(w_in[static_cast<uint64_t>(row_base + p_row) * a.n + (col_base + p_col)]);
    }
    for (uint32_t i = tid; i < M; i += TgThreads) sh.u.dp.beam_cs[0][i] = (i * 65536u) / M;
    __syncthreads();

    const uint32_t raw_qs = a.q_stride >> a.pred_pack_shift;
    const uint32_t q_stride_bytes = (raw_qs > M * 2u) ? raw_qs : (M * 2u);
    uint8_t* pred_tile_b = pred_buf + static_cast<uint64_t>(tg) * 256ull * q_stride_bytes;

    uint32_t cur_n = M, bi = 0u;
    float prev_min = 0.0f;
    for (uint32_t p = 256u - Warmup; p < 256u; ++p) {
        uint32_t nn = 0u;
        if (KEven == KOdd || (p & 1u) == 0u) {
            tf_exl3q_beam1024_step<TgThreads, KEven, MetaShift, Cb, false, false>(
                sh, bi, bi ^ 1u, reinterpret_cast<uint16_t*>(pred_tile_b), sh.tg_target[p], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
        } else {
            tf_exl3q_beam1024_step<TgThreads, KOdd, MetaShift, Cb, false, false>(
                sh, bi, bi ^ 1u, reinterpret_cast<uint16_t*>(pred_tile_b), sh.tg_target[p], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
        }
        bi ^= 1u;
        cur_n = nn;
    }

    half best_c = tf_exl3q_h_inf();
    uint16_t best_s = 0u;
    for (uint32_t i = tid; i < cur_n; i += TgThreads) {
        const uint32_t cs = sh.u.dp.beam_cs[bi][i];
        const half c = __ushort_as_half(static_cast<uint16_t>(cs >> 16));
        if (tf_exl3q_h_lt_nn(c, best_c)) {
            best_c = c;
            best_s = static_cast<uint16_t>(cs & 0xFFFFu);
        }
    }
    float w_val = tf_exl3q_h_is_inf(best_c) ? TF_EXL3Q_INF : __half2float(best_c);
    uint32_t w_idx = best_s;
    tf_exl3q_warp_argmin(w_val, w_idx);
    if (lane == 0u) {
        sh.tg_sg_min[sg] = w_val;
        sh.tg_sg_arg[sg] = w_idx;
    }
    __syncthreads();
    float g_val = (lane < SgCount) ? sh.tg_sg_min[lane] : TF_EXL3Q_INF;
    uint32_t g_idx = (lane < SgCount) ? sh.tg_sg_arg[lane] : 0xFFFFFFFFu;
    tf_exl3q_warp_argmin(g_val, g_idx);
    const uint16_t anchor16 = static_cast<uint16_t>(g_idx);
    __syncthreads();

    bi = 0u;
    if (tid == 0u) sh.u.dp.beam_cs[0][0] = static_cast<uint32_t>(anchor16);
    __syncthreads();

    cur_n = 1u;
    prev_min = 0.0f;
    uint32_t bit_pos = 0u;
    for (uint32_t p = 0u; p < 256u; ++p) {
        const uint32_t k = (p & 1u) ? KOdd : KEven;
        uint32_t fmask = 0u, fval = 0u;
        if (bit_pos + k > TailStart) {
            for (uint32_t b = 0u; b < k; ++b) {
                const uint32_t bidx = bit_pos + b;
                if (bidx >= TailStart) {
                    const uint32_t apos = 15u - (bidx - TailStart);
                    const uint32_t abit = (static_cast<uint32_t>(anchor16) >> apos) & 1u;
                    const uint32_t epos = k - 1u - b;
                    fmask |= (1u << epos);
                    fval |= (abit << epos);
                }
            }
        }
        bit_pos += k;
        uint16_t* pred_row = reinterpret_cast<uint16_t*>(pred_tile_b + static_cast<uint64_t>(p) * q_stride_bytes);
        uint32_t nn = 0u;
        if (fmask == 0u) {
            if (KEven == KOdd || (p & 1u) == 0u) {
                tf_exl3q_beam1024_step<TgThreads, KEven, MetaShift, Cb, true, false>(
                    sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
            } else {
                tf_exl3q_beam1024_step<TgThreads, KOdd, MetaShift, Cb, true, false>(
                    sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
            }
        } else {
            if (KEven == KOdd || (p & 1u) == 0u) {
                tf_exl3q_beam1024_step<TgThreads, KEven, MetaShift, Cb, true, true>(
                    sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], fmask, fval, cur_n, nn, prev_min, p, tid, sg, lane);
            } else {
                tf_exl3q_beam1024_step<TgThreads, KOdd, MetaShift, Cb, true, true>(
                    sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], fmask, fval, cur_n, nn, prev_min, p, tid, sg, lane);
            }
        }
        bi ^= 1u;
        cur_n = nn;
    }
    __syncthreads();

    if (tid == 0u) {
        float bc = TF_EXL3Q_INF;
        uint32_t best_i = 0u;
        for (uint32_t i = 0u; i < cur_n; ++i) {
            const half hc = __ushort_as_half(static_cast<uint16_t>(sh.u.dp.beam_cs[bi][i] >> 16));
            const float c = tf_exl3q_h_is_inf(hc) ? TF_EXL3Q_INF : __half2float(hc);
            if (c < bc) {
                bc = c;
                best_i = i;
            }
        }
        uint32_t idx = best_i;
        for (int p = 255; p >= 0; --p) {
            const uint16_t* prow = reinterpret_cast<const uint16_t*>(pred_tile_b + static_cast<uint64_t>(p) * q_stride_bytes);
            const uint16_t meta = prow[idx];
            sh.u.pk.tg_emitted[p] = static_cast<uint16_t>(meta & EMask);
            idx = static_cast<uint32_t>(meta >> MetaShift);
        }
        constexpr uint32_t n_u32 = Halves * 4u;
        for (uint32_t i = 0u; i < n_u32; ++i) sh.u.pk.tg_words32[i] = 0u;
        uint32_t bp = 0u;
        for (uint32_t p = 0u; p < 256u; ++p) {
            const uint32_t k = (p & 1u) ? KOdd : KEven;
            const uint32_t ch = static_cast<uint32_t>(sh.u.pk.tg_emitted[p]) & ((1u << k) - 1u);
            for (uint32_t b = 0u; b < k; ++b) {
                const uint32_t bit = (ch >> (k - 1u - b)) & 1u;
                sh.u.pk.tg_words32[bp >> 5] |= bit << (31u - (bp & 31u));
                bp += 1u;
            }
        }
        const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * (Halves * 8u);
        for (uint32_t i = 0u; i < n_u32; ++i) {
            const uint32_t w32 = sh.u.pk.tg_words32[i];
            trellis_out[out_base + 2ull * i] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
            trellis_out[out_base + 2ull * i + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
        }
    }
    __syncthreads();

    if (a.write_deq != 0u && tid < 256u) {
        const uint16_t s16 = tf_exl3q_ring_state(sh.u.pk.tg_words32, tid, Halves);
        w_hat[static_cast<uint64_t>(hat_row_base + p_row) * a.n + (col_base + p_col)] =
            __half2float(tf_exl3q_value_cb<Cb>(s16));
    }
}

#define TF_EXL3Q_BEAM_KERNEL(NAME, TG, H) \
    extern "C" __global__ void __launch_bounds__(TG) NAME( \
        const float* __restrict__ w_in, float* __restrict__ w_hat, \
        int16_t* __restrict__ trellis_out, uint8_t* __restrict__ pred_buf, \
        TfExl3qViterbiArgs a, const void* __restrict__ lut_fast) { \
        (void)lut_fast; \
        __shared__ TfExl3qBeam1024Shared<TG> sh; \
        if (a.codebook == 2u) tf_exl3q_viterbi_beam1024_impl<TG, H, 2u>(w_in, w_hat, trellis_out, pred_buf, a, sh); \
        else if (a.codebook == 1u) tf_exl3q_viterbi_beam1024_impl<TG, H, 1u>(w_in, w_hat, trellis_out, pred_buf, a, sh); \
        else tf_exl3q_viterbi_beam1024_impl<TG, H, 0u>(w_in, w_hat, trellis_out, pred_buf, a, sh); \
    }

TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h4_256, 256u, 4u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h5_256, 256u, 5u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h6_256, 256u, 6u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h7_256, 256u, 7u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h8_256, 256u, 8u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h9_256, 256u, 9u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h10_256, 256u, 10u)
#undef TF_EXL3Q_BEAM_KERNEL
