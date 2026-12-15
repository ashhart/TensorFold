// Specialized 12-bit __shared__-SRAM DDFSE Viterbi for k >= 4 using L1-tiled half2x2 LUTs and branchless argmin.
#pragma once

#include "common.cuh"

// Unpacks one uint32_t (2 packed FP16 values) into a half2 without relying on non-standard casts.
__device__ __forceinline__ half2 tf_exl3q_u32_to_h2(uint32_t w) {
    return __halves2half2(__ushort_as_half(static_cast<uint16_t>(w & 0xFFFFu)),
                          __ushort_as_half(static_cast<uint16_t>(w >> 16)));
}

__device__ __forceinline__ uint32_t tf_exl3q_min_u32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

template <uint32_t TgThreads, bool RecordPred, uint32_t FixedK>
__device__ __forceinline__ void tf_exl3q_fast_dp_step_ge4(
    half* tg_cost,
    float* tg_sg_min,
    uint8_t* pred_row,
    const uint2* __restrict__ lut_cb,
    float target,
    float& prev_min,
    uint32_t k_dyn,
    uint32_t pred_pack_shift,
    uint32_t sg,
    uint32_t lane) {
    constexpr uint32_t SgCount = TgThreads / 32u;
    constexpr uint32_t GCount = 4096u / TgThreads;
    const uint32_t k = (FixedK != 0u) ? FixedK : k_dyn;
    const float abs_t = fabsf(target);
    const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
    const half h_prev = __float2half_rn(fminf(fmaxf(prev_min, 0.0f), 60000.0f));
    const half h_ob = __float2half_rn(fminf(ob, 60000.0f));
    const half2 h_target2 = __float2half2_rn(tf_exl3q_clampf(target, -120.0f, 120.0f));

    half out_c[GCount];
    half local_min = tf_exl3q_h_inf();

    if (k == 4u) {
        const uint32_t r = lane & 15u;
        for (uint32_t g = 0u; g < GCount; ++g) {
            const uint32_t s_base = g * TgThreads + (sg << 5);
            const uint32_t s12 = s_base + lane;
            const uint32_t q = s12 >> 4;
            const half my_pc = tf_exl3q_h_sub_pos(tg_cost[tf_exl3q_cost_idx(q | (r << 8))], h_prev);
            const uint16_t my_pc_u = __half_as_ushort(my_pc);
            const uint2* lut_blk = lut_cb + ((s12 >> 8) << 10) + (s12 & 255u);
            half best_total;
            if constexpr (!RecordPred) {
                uint16_t m0 = TF_EXL3Q_HALF_INF, m1 = TF_EXL3Q_HALF_INF;
                uint16_t m2 = TF_EXL3Q_HALF_INF, m3 = TF_EXL3Q_HALF_INF;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint16_t p0 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 0u));
                    const uint16_t p1 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 1u));
                    const uint16_t p2 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 2u));
                    const uint16_t p3 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 3u));
                    const uint2 lv = __ldg(lut_blk + (j << 8));
                    const half2 d01 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.x));
                    const half2 d23 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.y));
                    const half2 c01 = __hfma2(d01, d01, __halves2half2(__ushort_as_half(p0), __ushort_as_half(p1)));
                    const half2 c23 = __hfma2(d23, d23, __halves2half2(__ushort_as_half(p2), __ushort_as_half(p3)));
                    const uint16_t u0 = __half_as_ushort(__low2half(c01));
                    const uint16_t u1 = __half_as_ushort(__high2half(c01));
                    const uint16_t u2 = __half_as_ushort(__low2half(c23));
                    const uint16_t u3 = __half_as_ushort(__high2half(c23));
                    if (u0 < m0) m0 = u0;
                    if (u1 < m1) m1 = u1;
                    if (u2 < m2) m2 = u2;
                    if (u3 < m3) m3 = u3;
                }
                const uint16_t ma = (m0 < m1) ? m0 : m1;
                const uint16_t mb = (m2 < m3) ? m2 : m3;
                best_total = __ushort_as_half(ma < mb ? ma : mb);
            } else {
                uint32_t b0 = 0x7C000u, b1 = 0x7C000u, b2 = 0x7C000u, b3 = 0x7C000u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint16_t p0 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 0u));
                    const uint16_t p1 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 1u));
                    const uint16_t p2 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 2u));
                    const uint16_t p3 = __shfl_xor_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(4u * j + 3u));
                    const uint2 lv = __ldg(lut_blk + (j << 8));
                    const half2 d01 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.x));
                    const half2 d23 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.y));
                    const half2 c01 = __hfma2(d01, d01, __halves2half2(__ushort_as_half(p0), __ushort_as_half(p1)));
                    const half2 c23 = __hfma2(d23, d23, __halves2half2(__ushort_as_half(p2), __ushort_as_half(p3)));
                    b0 = tf_exl3q_min_u32(b0, (static_cast<uint32_t>(__half_as_ushort(__low2half(c01))) << 4) | (4u * j + 0u));
                    b1 = tf_exl3q_min_u32(b1, (static_cast<uint32_t>(__half_as_ushort(__high2half(c01))) << 4) | (4u * j + 1u));
                    b2 = tf_exl3q_min_u32(b2, (static_cast<uint32_t>(__half_as_ushort(__low2half(c23))) << 4) | (4u * j + 2u));
                    b3 = tf_exl3q_min_u32(b3, (static_cast<uint32_t>(__half_as_ushort(__high2half(c23))) << 4) | (4u * j + 3u));
                }
                const uint32_t best_xy = tf_exl3q_min_u32(tf_exl3q_min_u32(b0, b1), tf_exl3q_min_u32(b2, b3));
                best_total = __ushort_as_half(static_cast<uint16_t>(best_xy >> 4));
                const uint32_t best_u = r ^ (best_xy & 0xFu);
                const uint32_t p2 = (best_u & 0xFu) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1u) & 0xFu) << 4);
                const uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2u) << 8);
                const uint32_t p8 = p4 | (__shfl_down_sync(0xFFFFFFFFu, p4, 4u) << 16);
                const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, p8, 8u);
                const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, p8, 16u);
                const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, p8, 24u);
                if (lane == 0u) reinterpret_cast<uint4*>(pred_row)[s_base >> 5] = make_uint4(p8, q1, q2, q3);
            }
            const half h_stored = tf_exl3q_h_clamp_cost(best_total, h_ob);
            out_c[g] = h_stored;
            local_min = tf_exl3q_h_min_nn(local_min, h_stored);
        }
    } else {
        const uint32_t q_count = 1u << (12u - k);
        const uint32_t branch = 1u << k;
        const uint32_t h_lane = lane & 15u;
        for (uint32_t g = 0u; g < GCount; ++g) {
            const uint32_t s_base = g * TgThreads + (sg << 5);
            const uint32_t s12 = s_base + lane;
            const uint32_t q = s12 >> k;
            half my_ph = tf_exl3q_h_inf();
            uint32_t my_hu = h_lane;
            if (k == 5u) {
                const uint16_t c0 = __half_as_ushort(tg_cost[tf_exl3q_cost_idx(q + lane * 128u)]);
                const uint16_t c1 = __shfl_down_sync(0xFFFFFFFFu, c0, 16u);
                const bool take1 = (c1 < c0);
                const uint16_t best_c = take1 ? c1 : c0;
                my_hu = take1 ? (lane + 16u) : lane;
                my_ph = tf_exl3q_h_sub_pos(__ushort_as_half(best_c), h_prev);
            } else if (lane < 16u) {
                for (uint32_t u = h_lane; u < branch; u += 16u) {
                    const half c = tg_cost[tf_exl3q_cost_idx(q + u * q_count)];
                    if (tf_exl3q_h_lt_nn(c, my_ph)) {
                        my_ph = c;
                        my_hu = u;
                    }
                }
                my_ph = tf_exl3q_h_sub_pos(my_ph, h_prev);
            }
            const uint16_t my_ph_u = __half_as_ushort(my_ph);
            const uint2* lut_blk = lut_cb + ((s12 >> 8) << 10) + (s12 & 255u);
            half best_total;
            if constexpr (!RecordPred) {
                uint16_t m0 = TF_EXL3Q_HALF_INF, m1 = TF_EXL3Q_HALF_INF;
                uint16_t m2 = TF_EXL3Q_HALF_INF, m3 = TF_EXL3Q_HALF_INF;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint16_t p0 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 0u));
                    const uint16_t p1 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 1u));
                    const uint16_t p2 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 2u));
                    const uint16_t p3 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 3u));
                    const uint2 lv = __ldg(lut_blk + (j << 8));
                    const half2 d01 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.x));
                    const half2 d23 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.y));
                    const half2 c01 = __hfma2(d01, d01, __halves2half2(__ushort_as_half(p0), __ushort_as_half(p1)));
                    const half2 c23 = __hfma2(d23, d23, __halves2half2(__ushort_as_half(p2), __ushort_as_half(p3)));
                    const uint16_t u0 = __half_as_ushort(__low2half(c01));
                    const uint16_t u1 = __half_as_ushort(__high2half(c01));
                    const uint16_t u2 = __half_as_ushort(__low2half(c23));
                    const uint16_t u3 = __half_as_ushort(__high2half(c23));
                    if (u0 < m0) m0 = u0;
                    if (u1 < m1) m1 = u1;
                    if (u2 < m2) m2 = u2;
                    if (u3 < m3) m3 = u3;
                }
                const uint16_t ma = (m0 < m1) ? m0 : m1;
                const uint16_t mb = (m2 < m3) ? m2 : m3;
                best_total = __ushort_as_half(ma < mb ? ma : mb);
            } else {
                uint32_t b0 = 0x7C000u, b1 = 0x7C000u, b2 = 0x7C000u, b3 = 0x7C000u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint16_t p0 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 0u));
                    const uint16_t p1 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 1u));
                    const uint16_t p2 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 2u));
                    const uint16_t p3 = __shfl_sync(0xFFFFFFFFu, my_ph_u, static_cast<int>(4u * j + 3u));
                    const uint2 lv = __ldg(lut_blk + (j << 8));
                    const half2 d01 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.x));
                    const half2 d23 = __hsub2(h_target2, tf_exl3q_u32_to_h2(lv.y));
                    const half2 c01 = __hfma2(d01, d01, __halves2half2(__ushort_as_half(p0), __ushort_as_half(p1)));
                    const half2 c23 = __hfma2(d23, d23, __halves2half2(__ushort_as_half(p2), __ushort_as_half(p3)));
                    b0 = tf_exl3q_min_u32(b0, (static_cast<uint32_t>(__half_as_ushort(__low2half(c01))) << 4) | (4u * j + 0u));
                    b1 = tf_exl3q_min_u32(b1, (static_cast<uint32_t>(__half_as_ushort(__high2half(c01))) << 4) | (4u * j + 1u));
                    b2 = tf_exl3q_min_u32(b2, (static_cast<uint32_t>(__half_as_ushort(__low2half(c23))) << 4) | (4u * j + 2u));
                    b3 = tf_exl3q_min_u32(b3, (static_cast<uint32_t>(__half_as_ushort(__high2half(c23))) << 4) | (4u * j + 3u));
                }
                const uint32_t best_xy = tf_exl3q_min_u32(tf_exl3q_min_u32(b0, b1), tf_exl3q_min_u32(b2, b3));
                best_total = __ushort_as_half(static_cast<uint16_t>(best_xy >> 4));
                const uint32_t best_u = __shfl_sync(0xFFFFFFFFu, my_hu, static_cast<int>(best_xy & 0xFu));
                if (k == 5u) {
                    const uint32_t p2 = (best_u & 0xFFu) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1u) & 0xFFu) << 8);
                    const uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2u) << 16);
                    if ((lane & 3u) == 0u) reinterpret_cast<uint32_t*>(pred_row)[(s_base + lane) >> 2] = p4;
                } else {
                    tf_exl3q_fast_store_pred(pred_row, s_base, lane, best_u, pred_pack_shift);
                }
            }
            const half h_stored = tf_exl3q_h_clamp_cost(best_total, h_ob);
            out_c[g] = h_stored;
            local_min = tf_exl3q_h_min_nn(local_min, h_stored);
        }
    }

    const float smin = tf_exl3q_warp_min_f32(tf_exl3q_h_is_inf(local_min) ? TF_EXL3Q_INF : __half2float(local_min));
    if (lane == 0u) tg_sg_min[sg] = smin;
    __syncthreads();
    for (uint32_t g = 0u; g < GCount; ++g) {
        const uint32_t s12 = g * TgThreads + (sg << 5) + lane;
        tg_cost[tf_exl3q_cost_idx(s12)] = out_c[g];
    }
    const float step_min = tf_exl3q_warp_min_f32((lane < SgCount) ? tg_sg_min[lane] : TF_EXL3Q_INF);
    prev_min = (step_min < TF_EXL3Q_INF * 0.5f) ? step_min : 0.0f;
    __syncthreads();
}

struct TfExl3qFastGe4Shared {
    half tg_cost[4112];
    float tg_target[256];
    float tg_sg_min[32];
    uint32_t tg_sg_arg[32];
    uint16_t tg_emitted[256];
    uint32_t tg_words32[64];
};

template <uint32_t TgThreads, uint32_t FixedK>
__device__ __forceinline__ void tf_exl3q_viterbi_ge4_impl(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    uint8_t* __restrict__ pred_buf,
    const TfExl3qViterbiArgs& a,
    const uint2* __restrict__ lut_fast,
    TfExl3qFastGe4Shared& sh) {
    const uint32_t tg = blockIdx.x;
    if (tg >= a.batch_tiles) return;
    constexpr uint32_t SgCount = TgThreads / 32u;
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
        sh.tg_target[tid] = w_in[static_cast<uint64_t>(row_base + p_row) * a.n + (col_base + p_col)];
    }

    const uint32_t k = (FixedK != 0u) ? FixedK : (a.halves >> 1);
    const uint32_t cb = a.codebook;
    const uint32_t pshift = (FixedK == 4u) ? 1u : ((FixedK >= 5u) ? 0u : a.pred_pack_shift);
    const uint32_t q_stride_bytes = a.q_stride >> pshift;
    uint8_t* pred_tile = pred_buf + static_cast<uint64_t>(tg) * 256ull * q_stride_bytes;
    const uint2* lut_cb = lut_fast + static_cast<uint64_t>(cb) * 32768ull + ((k == 4u) ? 0ull : 16384ull);

    for (uint32_t s12 = tid; s12 < 4096u; s12 += TgThreads) sh.tg_cost[tf_exl3q_cost_idx(s12)] = tf_exl3q_h_zero();
    __syncthreads();

    float prev_min = 0.0f;
    for (uint32_t p = 224u; p < 256u; ++p) {
        tf_exl3q_fast_dp_step_ge4<TgThreads, false, FixedK>(sh.tg_cost, sh.tg_sg_min, pred_tile, lut_cb, sh.tg_target[p], prev_min, k, pshift, sg, lane);
    }

    half t_best = tf_exl3q_h_inf();
    uint32_t t_arg = 0u;
    for (uint32_t s12 = tid; s12 < 4096u; s12 += TgThreads) {
        const half c = sh.tg_cost[tf_exl3q_cost_idx(s12)];
        if (tf_exl3q_h_lt_nn(c, t_best)) {
            t_best = c;
            t_arg = s12;
        }
    }
    float w_val = tf_exl3q_h_is_inf(t_best) ? TF_EXL3Q_INF : __half2float(t_best);
    uint32_t w_idx = t_arg;
    tf_exl3q_warp_argmin(w_val, w_idx);
    if (lane == 0u) {
        sh.tg_sg_min[sg] = w_val;
        sh.tg_sg_arg[sg] = w_idx;
    }
    __syncthreads();
    float g_val = (lane < SgCount) ? sh.tg_sg_min[lane] : TF_EXL3Q_INF;
    uint32_t g_idx = (lane < SgCount) ? sh.tg_sg_arg[lane] : 0xFFFFFFFFu;
    tf_exl3q_warp_argmin(g_val, g_idx);
    const uint32_t anchor12 = g_idx;
    __syncthreads();

    for (uint32_t s12 = tid; s12 < 4096u; s12 += TgThreads) {
        sh.tg_cost[tf_exl3q_cost_idx(s12)] = (s12 == anchor12) ? tf_exl3q_h_zero() : tf_exl3q_h_inf();
    }
    __syncthreads();

    prev_min = 0.0f;
    for (uint32_t p = 0u; p < 255u; ++p) {
        uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * q_stride_bytes;
        tf_exl3q_fast_dp_step_ge4<TgThreads, true, FixedK>(sh.tg_cost, sh.tg_sg_min, pred_row, lut_cb, sh.tg_target[p], prev_min, k, pshift, sg, lane);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t s12 = anchor12;
        {
            const uint32_t q = s12 >> k;
            const uint32_t q_count = 1u << (12u - k);
            const uint32_t branch = 1u << k;
            float best_any_c = TF_EXL3Q_INF;
            uint32_t best_any_u = 0u;
            for (uint32_t u = 0u; u < branch; ++u) {
                const uint32_t bp = q + u * q_count;
                const half hpc = sh.tg_cost[tf_exl3q_cost_idx(bp)];
                if (tf_exl3q_h_is_inf(hpc)) continue;
                const uint32_t s16 = ((u & 0xFu) << 12) | s12;
                const float diff = sh.tg_target[255] - __half2float(tf_exl3q_value(static_cast<uint16_t>(s16), cb));
                const float total = fmaf(diff, diff, __half2float(hpc) - prev_min);
                if (total < best_any_c) {
                    best_any_c = total;
                    best_any_u = u;
                }
            }
            sh.tg_emitted[255] = static_cast<uint16_t>(s12 & ((1u << k) - 1u));
            s12 = (q | (best_any_u << (12u - k))) & 0xFFFu;
        }
        const uint32_t mask = (1u << k) - 1u;
        for (uint32_t rev = 1u; rev < 256u; ++rev) {
            const uint32_t step = 255u - rev;
            const uint32_t q = s12 >> k;
            sh.tg_emitted[step] = static_cast<uint16_t>(s12 & mask);
            const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * q_stride_bytes + (s12 >> pshift)];
            const uint32_t u = (pshift == 1u) ? ((pb >> ((s12 & 1u) << 2)) & 0xFu) : pb;
            s12 = (q | (u << (12u - k))) & 0xFFFu;
        }
        if constexpr (FixedK != 4u && FixedK != 5u) {
            const uint32_t n_u32 = a.halves * 4u;
            for (uint32_t i = 0u; i < n_u32; ++i) sh.tg_words32[i] = 0u;
            uint32_t bit_pos = 0u;
            for (uint32_t p = 0u; p < 256u; ++p) {
                const uint32_t chunk = static_cast<uint32_t>(sh.tg_emitted[p]) & mask;
                for (uint32_t b = 0u; b < k; ++b) {
                    const uint32_t bit = (chunk >> (k - 1u - b)) & 1u;
                    sh.tg_words32[bit_pos >> 5] |= bit << (31u - (bit_pos & 31u));
                    bit_pos += 1u;
                }
            }
            const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * (a.halves * 8u);
            for (uint32_t i = 0u; i < n_u32; ++i) {
                const uint32_t w32 = sh.tg_words32[i];
                trellis_out[out_base + 2ull * i] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
                trellis_out[out_base + 2ull * i + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
            }
        }
    }

    __syncthreads();
    if constexpr (FixedK == 4u) {
        if (tid < 32u) {
            const uint32_t base = tid << 3;
            const uint32_t w32 = (static_cast<uint32_t>(sh.tg_emitted[base + 0u]) << 28) |
                                 (static_cast<uint32_t>(sh.tg_emitted[base + 1u]) << 24) |
                                 (static_cast<uint32_t>(sh.tg_emitted[base + 2u]) << 20) |
                                 (static_cast<uint32_t>(sh.tg_emitted[base + 3u]) << 16) |
                                 (static_cast<uint32_t>(sh.tg_emitted[base + 4u]) << 12) |
                                 (static_cast<uint32_t>(sh.tg_emitted[base + 5u]) << 8) |
                                 (static_cast<uint32_t>(sh.tg_emitted[base + 6u]) << 4) |
                                 static_cast<uint32_t>(sh.tg_emitted[base + 7u]);
            sh.tg_words32[tid] = w32;
            const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * 64ull;
            trellis_out[out_base + 2ull * tid] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
            trellis_out[out_base + 2ull * tid + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
        }
        __syncthreads();
    } else if constexpr (FixedK == 5u) {
        if (tid < 40u) {
            const uint32_t w_start = tid << 5;
            const uint32_t w_end = w_start + 32u;
            const uint32_t p_first = w_start / 5u;
            const uint32_t p_last = ((w_end - 1u) / 5u < 255u) ? ((w_end - 1u) / 5u) : 255u;
            uint32_t w32 = 0u;
            for (uint32_t p = p_first; p <= p_last; ++p) {
                const uint32_t p_start = p * 5u;
                const uint32_t p_end = p_start + 5u;
                const uint32_t chunk = static_cast<uint32_t>(sh.tg_emitted[p]) & 31u;
                if (p_start >= w_start) {
                    w32 |= (p_end <= w_end) ? (chunk << (w_end - p_end)) : (chunk >> (p_end - w_end));
                } else {
                    const uint32_t keep = p_end - w_start;
                    w32 |= (chunk & ((1u << keep) - 1u)) << (32u - keep);
                }
            }
            sh.tg_words32[tid] = w32;
            const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * 80ull;
            trellis_out[out_base + 2ull * tid] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
            trellis_out[out_base + 2ull * tid + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
        }
        __syncthreads();
    }

    if (a.write_deq != 0u && tid < 256u) {
        const uint16_t s16 = tf_exl3q_ring_state(sh.tg_words32, tid, a.halves);
        w_hat[static_cast<uint64_t>(hat_row_base + p_row) * a.n + (col_base + p_col)] =
            __half2float(tf_exl3q_value(s16, cb));
    }
}

#define TF_EXL3Q_FAST_GE4_KERNEL(NAME, TG, FIXED_K) \
    extern "C" __global__ void __launch_bounds__(TG) NAME( \
        const float* __restrict__ w_in, float* __restrict__ w_hat, \
        int16_t* __restrict__ trellis_out, uint8_t* __restrict__ pred_buf, \
        TfExl3qViterbiArgs a, const uint2* __restrict__ lut_fast) { \
        __shared__ TfExl3qFastGe4Shared sh; \
        tf_exl3q_viterbi_ge4_impl<TG, FIXED_K>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, sh); \
    }

TF_EXL3Q_FAST_GE4_KERNEL(tf_exl3q_viterbi_tiles_fast_ge4, 256u, 0u)
TF_EXL3Q_FAST_GE4_KERNEL(tf_exl3q_viterbi_tiles_fast_k4_256, 256u, 4u)
TF_EXL3Q_FAST_GE4_KERNEL(tf_exl3q_viterbi_tiles_fast_k4_512, 512u, 4u)
TF_EXL3Q_FAST_GE4_KERNEL(tf_exl3q_viterbi_tiles_fast_k4_1024, 1024u, 4u)
TF_EXL3Q_FAST_GE4_KERNEL(tf_exl3q_viterbi_tiles_fast_k5_256, 256u, 5u)
TF_EXL3Q_FAST_GE4_KERNEL(tf_exl3q_viterbi_tiles_fast_k5_512, 512u, 5u)
#undef TF_EXL3Q_FAST_GE4_KERNEL
