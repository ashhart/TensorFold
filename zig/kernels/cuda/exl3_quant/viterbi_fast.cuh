// Fast 12-bit (4,096-state) __shared__-SRAM unfactored DDFSE Viterbi for k < 4 + EXL3 circular bit-packer.
#pragma once

#include "common.cuh"

template <bool RecordPred, uint32_t Cb>
__device__ __forceinline__ float tf_exl3q_fast_dp_step_cb(
    half* tg_cost,
    uint8_t* tg_hi4,
    uint8_t* pred_row,
    float target,
    float prev_min,
    uint32_t k,
    uint32_t pred_pack_shift,
    uint32_t sg,
    uint32_t lane) {
    const uint32_t q_count = 1u << (12u - k);
    const uint32_t branch = 1u << k;
    const uint32_t shift_hi = 12u - k;
    const float abs_t = fabsf(target);
    const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
    const half h_prev = __float2half_rn(fminf(fmaxf(prev_min, 0.0f), 60000.0f));
    const half h_ob = __float2half_rn(fminf(ob, 60000.0f));
    const float f_scale = __half2float(__ushort_as_half(0x1EEEu));
    const float f_off = tf_exl3q_clampf(__half2float(__ushort_as_half(0xC931u)) - target, -120.0f, 120.0f);
    const float f_target = tf_exl3q_clampf(target, -120.0f, 120.0f);

    half out_c[16];
    uint8_t out_h[16];
    half local_min = tf_exl3q_h_inf();

    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint32_t s_base = (g << 8) + (sg << 5);
        const uint32_t s12 = s_base + lane;
        const uint32_t q = s12 >> k;
        half best_total = tf_exl3q_h_inf();
        uint32_t best_u = 0u;
        uint32_t best_hi4 = 0u;

        if (k == 4u) {
            const uint32_t half_base = lane & 16u;
            const uint32_t r = lane & 15u;
            const half my_pc = tf_exl3q_h_sub_pos(tg_cost[tf_exl3q_cost_idx(q | (r << 8))], h_prev);
            const uint16_t my_pc_u = __half_as_ushort(my_pc);
            if constexpr (Cb == 2u) {
                uint32_t x = s12 * 0x83DCD12Du;
                const uint32_t base_h = 1024u + (x & 255u);
#pragma unroll
                for (uint32_t u = 0u; u < 16u; ++u) {
                    const uint16_t pc_u = __shfl_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(half_base | u));
                    const uint32_t h = base_h + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
                    const float diff = fmaf(static_cast<float>(h), f_scale, f_off);
                    const half total = (pc_u < TF_EXL3Q_HALF_INF)
                                           ? __float2half_rn(fmaf(diff, diff, __half2float(__ushort_as_half(pc_u))))
                                           : tf_exl3q_h_inf();
                    if (tf_exl3q_h_lt_nn(total, best_total)) {
                        best_total = total;
                        best_u = u;
                        best_hi4 = u;
                    }
                    x += 0xCD12D000u;
                }
            } else {
#pragma unroll
                for (uint32_t u = 0u; u < 16u; ++u) {
                    const uint16_t pc_u = __shfl_sync(0xFFFFFFFFu, my_pc_u, static_cast<int>(half_base | u));
                    const float diff = f_target - __half2float(tf_exl3q_value_cb<Cb>(static_cast<uint16_t>((u << 12) | s12)));
                    const half total = (pc_u < TF_EXL3Q_HALF_INF)
                                           ? __float2half_rn(fmaf(diff, diff, __half2float(__ushort_as_half(pc_u))))
                                           : tf_exl3q_h_inf();
                    if (tf_exl3q_h_lt_nn(total, best_total)) {
                        best_total = total;
                        best_u = u;
                        best_hi4 = u;
                    }
                }
            }
        } else if (k < 4u) {
            for (uint32_t u = 0u; u < branch; ++u) {
                const uint32_t pred_s12 = q + u * q_count;
                const half raw_pc = tg_cost[tf_exl3q_cost_idx(pred_s12)];
                if (RecordPred && tf_exl3q_h_is_inf(raw_pc)) continue;
                const float pc = __half2float(tf_exl3q_h_sub_pos(raw_pc, h_prev));
                const uint32_t hi4 = (((static_cast<uint32_t>(tg_hi4[pred_s12]) << 12) | pred_s12) >> shift_hi) & 0xFu;
                const uint32_t s16 = (hi4 << 12) | s12;
                float diff;
                if constexpr (Cb == 2u) {
                    const uint32_t x = s16 * 0x83DCD12Du;
                    const uint32_t h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
                    diff = fmaf(static_cast<float>(h), f_scale, f_off);
                } else {
                    diff = f_target - __half2float(tf_exl3q_value_cb<Cb>(static_cast<uint16_t>(s16)));
                }
                const half total = tf_exl3q_h_is_inf(raw_pc) ? tf_exl3q_h_inf() : __float2half_rn(fmaf(diff, diff, pc));
                if (tf_exl3q_h_lt_nn(total, best_total)) {
                    best_total = total;
                    best_u = u;
                    best_hi4 = hi4;
                }
            }
        } else {
            for (uint32_t h = 0u; h < 16u; ++h) {
                half best_ph = tf_exl3q_h_inf();
                uint32_t best_hu = h;
                for (uint32_t u = h; u < branch; u += 16u) {
                    const half c = tg_cost[tf_exl3q_cost_idx(q + u * q_count)];
                    if (tf_exl3q_h_lt_nn(c, best_ph)) {
                        best_ph = c;
                        best_hu = u;
                    }
                }
                if (RecordPred && tf_exl3q_h_is_inf(best_ph)) continue;
                const float pc = __half2float(tf_exl3q_h_sub_pos(best_ph, h_prev));
                const uint32_t s16 = (h << 12) | s12;
                float diff;
                if constexpr (Cb == 2u) {
                    const uint32_t x = s16 * 0x83DCD12Du;
                    const uint32_t hval = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
                    diff = fmaf(static_cast<float>(hval), f_scale, f_off);
                } else {
                    diff = f_target - __half2float(tf_exl3q_value_cb<Cb>(static_cast<uint16_t>(s16)));
                }
                const half total = tf_exl3q_h_is_inf(best_ph) ? tf_exl3q_h_inf() : __float2half_rn(fmaf(diff, diff, pc));
                if (tf_exl3q_h_lt_nn(total, best_total)) {
                    best_total = total;
                    best_u = best_hu;
                    best_hi4 = h;
                }
            }
        }

        if constexpr (RecordPred) tf_exl3q_fast_store_pred(pred_row, s_base, lane, best_u, pred_pack_shift);
        const half h_stored = tf_exl3q_h_clamp_cost(best_total, h_ob);
        out_c[g] = h_stored;
        out_h[g] = static_cast<uint8_t>(best_hi4);
        local_min = tf_exl3q_h_min_nn(local_min, h_stored);
    }

    __syncthreads();
    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint32_t s12 = (g << 8) + (sg << 5) + lane;
        tg_cost[tf_exl3q_cost_idx(s12)] = out_c[g];
        tg_hi4[s12] = out_h[g];
    }
    return tf_exl3q_h_is_inf(local_min) ? TF_EXL3Q_INF : __half2float(local_min);
}

template <bool RecordPred>
__device__ __forceinline__ float tf_exl3q_fast_dp_step(
    half* tg_cost, uint8_t* tg_hi4, uint8_t* pred_row, float target, float prev_min,
    uint32_t k, uint32_t codebook, uint32_t pred_pack_shift, uint32_t sg, uint32_t lane) {
    if (codebook == 2u) return tf_exl3q_fast_dp_step_cb<RecordPred, 2u>(tg_cost, tg_hi4, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
    if (codebook == 1u) return tf_exl3q_fast_dp_step_cb<RecordPred, 1u>(tg_cost, tg_hi4, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
    return tf_exl3q_fast_dp_step_cb<RecordPred, 0u>(tg_cost, tg_hi4, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
}

// 12-bit SRAM unfactored DDFSE Viterbi for k < 4 (Grid: batch_tiles, Block: 256).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_viterbi_tiles_fast(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    uint8_t* __restrict__ pred_buf,
    TfExl3qViterbiArgs a) {
    const uint32_t tg = blockIdx.x;
    if (tg >= a.batch_tiles) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t sg = tid >> 5;

    __shared__ half tg_cost[4112];
    __shared__ uint8_t tg_hi4[4096];
    __shared__ float tg_target[256];
    __shared__ float tg_sg_min[8];
    __shared__ uint32_t tg_sg_arg[8];
    __shared__ uint16_t tg_emitted[256];
    __shared__ uint32_t tg_words32[64];

    uint32_t trellis_idx, row_base, hat_row_base, col_base;
    tf_exl3q_tile_coords(a, tg, trellis_idx, row_base, hat_row_base, col_base);

    const uint32_t pl = tid >> 3;
    const uint32_t pj = tid & 7u;
    const uint32_t p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
    const uint32_t p_col = (pl >> 2) + 8u * (pj >> 2);
    tg_target[tid] = w_in[static_cast<uint64_t>(row_base + p_row) * a.n + (col_base + p_col)];

    const uint32_t q_stride_bytes = a.q_stride >> a.pred_pack_shift;
    uint8_t* pred_tile = pred_buf + static_cast<uint64_t>(tg) * 256ull * q_stride_bytes;

    for (uint32_t s12 = tid; s12 < 4096u; s12 += 256u) {
        tg_cost[tf_exl3q_cost_idx(s12)] = tf_exl3q_h_zero();
        tg_hi4[s12] = 0u;
    }
    __syncthreads();

    float prev_min = 0.0f;
    for (uint32_t p = 192u; p < 256u; ++p) {
        const uint32_t k = tf_exl3q_step_bits(a.halves, p);
        const float lmin = tf_exl3q_fast_dp_step<false>(tg_cost, tg_hi4, pred_tile, tg_target[p], prev_min, k, a.codebook, a.pred_pack_shift, sg, lane);
        const float smin = tf_exl3q_warp_min_f32(lmin);
        if (lane == 0u) tg_sg_min[sg] = smin;
        __syncthreads();
        const float step_min = tf_exl3q_warp_min_f32((lane < 8u) ? tg_sg_min[lane] : TF_EXL3Q_INF);
        prev_min = (step_min < TF_EXL3Q_INF * 0.5f) ? step_min : 0.0f;
    }

    half t_best = tf_exl3q_h_inf();
    uint32_t t_arg = 0u;
    for (uint32_t s12 = tid; s12 < 4096u; s12 += 256u) {
        const half c = tg_cost[tf_exl3q_cost_idx(s12)];
        if (tf_exl3q_h_lt_nn(c, t_best)) {
            t_best = c;
            t_arg = s12;
        }
    }
    float w_val = tf_exl3q_h_is_inf(t_best) ? TF_EXL3Q_INF : __half2float(t_best);
    uint32_t w_idx = t_arg;
    tf_exl3q_warp_argmin(w_val, w_idx);
    if (lane == 0u) {
        tg_sg_min[sg] = w_val;
        tg_sg_arg[sg] = w_idx;
    }
    __syncthreads();
    float g_val = (lane < 8u) ? tg_sg_min[lane] : TF_EXL3Q_INF;
    uint32_t g_idx = (lane < 8u) ? tg_sg_arg[lane] : 0xFFFFFFFFu;
    tf_exl3q_warp_argmin(g_val, g_idx);
    const uint32_t anchor12 = g_idx;
    const uint8_t anchor_hi4 = tg_hi4[anchor12];
    __syncthreads();

    for (uint32_t s12 = tid; s12 < 4096u; s12 += 256u) {
        tg_cost[tf_exl3q_cost_idx(s12)] = (s12 == anchor12) ? tf_exl3q_h_zero() : tf_exl3q_h_inf();
        tg_hi4[s12] = (s12 == anchor12) ? anchor_hi4 : 0u;
    }
    __syncthreads();

    prev_min = 0.0f;
    for (uint32_t p = 0u; p < 255u; ++p) {
        const uint32_t k = tf_exl3q_step_bits(a.halves, p);
        uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * q_stride_bytes;
        const float lmin = tf_exl3q_fast_dp_step<true>(tg_cost, tg_hi4, pred_row, tg_target[p], prev_min, k, a.codebook, a.pred_pack_shift, sg, lane);
        const float smin = tf_exl3q_warp_min_f32(lmin);
        if (lane == 0u) tg_sg_min[sg] = smin;
        __syncthreads();
        const float step_min = tf_exl3q_warp_min_f32((lane < 8u) ? tg_sg_min[lane] : TF_EXL3Q_INF);
        prev_min = (step_min < TF_EXL3Q_INF * 0.5f) ? step_min : 0.0f;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t s12 = anchor12;
        {
            const uint32_t k = tf_exl3q_step_bits(a.halves, 255u);
            const uint32_t k0 = tf_exl3q_step_bits(a.halves, 0u);
            const uint32_t q = s12 >> k;
            const uint32_t q_count = 1u << (12u - k);
            const uint32_t branch = 1u << k;
            const uint32_t mask_hi = (k0 < 4u) ? ((1u << (4u - k0)) - 1u) : 0u;
            float best_match_c = TF_EXL3Q_INF, best_any_c = TF_EXL3Q_INF;
            uint32_t best_match_u = 0u, best_any_u = 0u;
            for (uint32_t u = 0u; u < branch; ++u) {
                const uint32_t bp = q + u * q_count;
                const half hpc = tg_cost[tf_exl3q_cost_idx(bp)];
                if (tf_exl3q_h_is_inf(hpc)) continue;
                const uint32_t nh4 = (((static_cast<uint32_t>(tg_hi4[bp]) << 12) | bp) >> (12u - k)) & 0xFu;
                const uint32_t s16 = (nh4 << 12) | s12;
                const float diff = tg_target[255] - __half2float(tf_exl3q_value(static_cast<uint16_t>(s16), a.codebook));
                const float total = fmaf(diff, diff, __half2float(hpc) - prev_min);
                if (total < best_any_c) {
                    best_any_c = total;
                    best_any_u = u;
                }
                if (((nh4 ^ static_cast<uint32_t>(anchor_hi4)) & mask_hi) == 0u && total < best_match_c) {
                    best_match_c = total;
                    best_match_u = u;
                }
            }
            const uint32_t chosen_u = (best_match_c < TF_EXL3Q_INF * 0.5f) ? best_match_u : best_any_u;
            tg_emitted[255] = static_cast<uint16_t>(s12 & ((1u << k) - 1u));
            s12 = (q | (chosen_u << (12u - k))) & 0xFFFu;
        }
        for (uint32_t rev = 1u; rev < 256u; ++rev) {
            const uint32_t step = 255u - rev;
            const uint32_t k = tf_exl3q_step_bits(a.halves, step);
            const uint32_t mask = (1u << k) - 1u;
            const uint32_t q = s12 >> k;
            tg_emitted[step] = static_cast<uint16_t>(s12 & mask);
            const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * q_stride_bytes + (s12 >> a.pred_pack_shift)];
            uint32_t u;
            if (a.pred_pack_shift == 2u) u = (pb >> ((s12 & 3u) << 1)) & 3u;
            else if (a.pred_pack_shift == 1u) u = (pb >> ((s12 & 1u) << 2)) & 0xFu;
            else u = pb;
            s12 = (q | (u << (12u - k))) & 0xFFFu;
        }
        const uint32_t n_u32 = a.halves * 4u;
        for (uint32_t i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
        uint32_t bit_pos = 0u;
        for (uint32_t p = 0u; p < 256u; ++p) {
            const uint32_t k = tf_exl3q_step_bits(a.halves, p);
            const uint32_t chunk = static_cast<uint32_t>(tg_emitted[p]) & ((1u << k) - 1u);
            for (uint32_t b = 0u; b < k; ++b) {
                const uint32_t bit = (chunk >> (k - 1u - b)) & 1u;
                tg_words32[bit_pos >> 5] |= bit << (31u - (bit_pos & 31u));
                bit_pos += 1u;
            }
        }
        const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * (a.halves * 8u);
        for (uint32_t i = 0u; i < n_u32; ++i) {
            const uint32_t w32 = tg_words32[i];
            trellis_out[out_base + 2ull * i] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
            trellis_out[out_base + 2ull * i + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
        }
    }

    __syncthreads();
    if (a.write_deq != 0u) {
        const uint16_t s16 = tf_exl3q_ring_state(tg_words32, tid, a.halves);
        w_hat[static_cast<uint64_t>(hat_row_base + p_row) * a.n + (col_base + p_col)] =
            __half2float(tf_exl3q_value(s16, a.codebook));
    }
}
