// Exact 65,536-state factored 2-pass tail-biting Viterbi solver and EXL3 circular bit-packer (DRAM DP).
#pragma once

#include "common.cuh"

template <typename CostT>
__device__ __forceinline__ CostT tf_exl3q_cost_inf() {
    if constexpr (sizeof(CostT) == 2) return tf_exl3q_h_inf();
    else return TF_EXL3Q_INF;
}

template <typename CostT>
__device__ __forceinline__ CostT tf_exl3q_cost_zero() {
    if constexpr (sizeof(CostT) == 2) return tf_exl3q_h_zero();
    else return 0.0f;
}

template <typename CostT>
__device__ __forceinline__ float tf_exl3q_cost_to_f32(CostT v) {
    if constexpr (sizeof(CostT) == 2) return tf_exl3q_h_is_inf(v) ? TF_EXL3Q_INF : __half2float(v);
    else return v;
}

template <typename CostT>
__device__ __forceinline__ CostT tf_exl3q_cost_from_f32(float v) {
    if constexpr (sizeof(CostT) == 2) return (v < TF_EXL3Q_INF * 0.5f) ? __float2half_rn(fminf(fmaxf(v, 0.0f), 60000.0f)) : tf_exl3q_h_inf();
    else return v;
}

template <typename CostT>
__device__ __forceinline__ bool tf_exl3q_cost_lt(CostT a, CostT b) {
    if constexpr (sizeof(CostT) == 2) return tf_exl3q_h_lt_nn(a, b);
    else return a < b;
}

template <typename CostT>
__device__ __forceinline__ CostT tf_exl3q_cost_min(CostT a, CostT b) {
    return tf_exl3q_cost_lt(a, b) ? a : b;
}

template <typename CostT, bool RecordPred, uint32_t Cb>
__device__ __forceinline__ float tf_exl3q_dp_step_cb(
    const CostT* __restrict__ cur,
    CostT* __restrict__ nxt,
    uint8_t* __restrict__ pred_row,
    float target,
    float prev_min,
    uint32_t k,
    uint32_t pred_pack_shift,
    uint32_t sg,
    uint32_t lane) {
    const uint32_t q_count = 1u << (16u - k);
    const uint32_t branch = 1u << k;
    const float abs_t = fabsf(target);
    const float ob = (sizeof(CostT) == 2 && abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
    float local_min = TF_EXL3Q_INF;

    for (uint32_t q_group = 0u; q_group < q_count; q_group += 256u) {
        const uint32_t q_base = q_group + sg * 32u;
        const uint32_t q = q_base + lane;
        CostT best_raw = tf_exl3q_cost_inf<CostT>();
        float best_cost;
        if constexpr (RecordPred) {
            uint32_t best_u = 0u;
            for (uint32_t u = 0u; u < branch; ++u) {
                const CostT c = cur[q + u * q_count];
                if (tf_exl3q_cost_lt(c, best_raw)) {
                    best_raw = c;
                    best_u = u;
                }
            }
            tf_exl3q_store_pred(pred_row, q_base, lane, best_u, pred_pack_shift);
            best_cost = tf_exl3q_cost_to_f32(best_raw);
            if (best_cost < TF_EXL3Q_INF * 0.5f) best_cost -= prev_min;
        } else {
            for (uint32_t u = 0u; u < branch; ++u) best_raw = tf_exl3q_cost_min(best_raw, cur[q + u * q_count]);
            best_cost = tf_exl3q_cost_to_f32(best_raw);
            if (best_cost < TF_EXL3Q_INF * 0.5f) best_cost -= prev_min;
        }

        const uint32_t s_base = q_base << k;
        for (uint32_t m = 0u; m < branch; ++m) {
            const uint32_t offset = (m << 5) + lane;
            const uint32_t s = s_base + offset;
            const int src_lane = static_cast<int>(offset >> k);
            const float bc = __shfl_sync(0xFFFFFFFFu, best_cost, src_lane);
            const float diff = target - __half2float(tf_exl3q_value_cb<Cb>(static_cast<uint16_t>(s)));
            const float total = (bc < TF_EXL3Q_INF * 0.5f) ? (fmaf(diff, diff, bc) - ob) : TF_EXL3Q_INF;
            const CostT stored = tf_exl3q_cost_from_f32<CostT>(total);
            nxt[s] = stored;
            local_min = fminf(local_min, tf_exl3q_cost_to_f32(stored));
        }
    }
    return local_min;
}

template <typename CostT, bool RecordPred>
__device__ __forceinline__ float tf_exl3q_dp_step(
    const CostT* cur, CostT* nxt, uint8_t* pred_row, float target, float prev_min,
    uint32_t k, uint32_t codebook, uint32_t pred_pack_shift, uint32_t sg, uint32_t lane) {
    if (codebook == 2u) return tf_exl3q_dp_step_cb<CostT, RecordPred, 2u>(cur, nxt, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
    if (codebook == 1u) return tf_exl3q_dp_step_cb<CostT, RecordPred, 1u>(cur, nxt, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
    return tf_exl3q_dp_step_cb<CostT, RecordPred, 0u>(cur, nxt, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
}

template <typename CostT>
__device__ __forceinline__ void tf_exl3q_viterbi_impl(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    CostT* __restrict__ cost_a_buf,
    CostT* __restrict__ cost_b_buf,
    uint8_t* __restrict__ pred_buf,
    const TfExl3qViterbiArgs& a) {
    const uint32_t tg = blockIdx.x;
    if (tg >= a.batch_tiles) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t sg = tid >> 5;

    __shared__ float tg_target[256];
    __shared__ float tg_sg_min[16];
    __shared__ uint32_t tg_sg_arg[8];
    __shared__ float tg_deq[256];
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
    CostT* cost_a = cost_a_buf + static_cast<uint64_t>(tg) * 65536ull;
    CostT* cost_b = cost_b_buf + static_cast<uint64_t>(tg) * 65536ull;
    uint8_t* pred_tile = pred_buf + static_cast<uint64_t>(tg) * 256ull * q_stride_bytes;

    for (uint32_t s = tid; s < 65536u; s += 256u) cost_a[s] = tf_exl3q_cost_zero<CostT>();
    __syncthreads();

    CostT* cur = cost_a;
    CostT* nxt = cost_b;
    float prev_min = 0.0f;
    const uint32_t p_start = (sizeof(CostT) == 2) ? 128u : 192u;
    for (uint32_t p = p_start; p < 256u; ++p) {
        const uint32_t k = tf_exl3q_step_bits(a.halves, p);
        const float lmin = tf_exl3q_dp_step<CostT, false>(cur, nxt, pred_tile, tg_target[p], prev_min, k, a.codebook, a.pred_pack_shift, sg, lane);
        const float smin = tf_exl3q_warp_min_f32(lmin);
        const uint32_t slot = (p & 1u) * 8u;
        if (lane == 0u) tg_sg_min[slot + sg] = smin;
        __syncthreads();
        const float step_min = tf_exl3q_warp_min_f32((lane < 8u) ? tg_sg_min[slot + lane] : TF_EXL3Q_INF);
        prev_min = (step_min < TF_EXL3Q_INF * 0.5f) ? step_min : 0.0f;
        CostT* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    // 1-barrier warp-shuffle deterministic argmin over 65,536 Pass 1 costs.
    CostT t_best = tf_exl3q_cost_inf<CostT>();
    uint32_t t_arg = 0u;
    for (uint32_t s = tid; s < 65536u; s += 256u) {
        const CostT c = cur[s];
        if (tf_exl3q_cost_lt(c, t_best)) {
            t_best = c;
            t_arg = s;
        }
    }
    float w_val = tf_exl3q_cost_to_f32(t_best);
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
    const uint32_t anchor = g_idx;

    for (uint32_t s = tid; s < 65536u; s += 256u) {
        cost_a[s] = (s == anchor) ? tf_exl3q_cost_zero<CostT>() : tf_exl3q_cost_inf<CostT>();
    }
    __syncthreads();

    cur = cost_a;
    nxt = cost_b;
    prev_min = 0.0f;
    for (uint32_t p = 0u; p < 256u; ++p) {
        const uint32_t k = tf_exl3q_step_bits(a.halves, p);
        uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * q_stride_bytes;
        const float lmin = tf_exl3q_dp_step<CostT, true>(cur, nxt, pred_row, tg_target[p], prev_min, k, a.codebook, a.pred_pack_shift, sg, lane);
        const float smin = tf_exl3q_warp_min_f32(lmin);
        const uint32_t slot = (p & 1u) * 8u;
        if (lane == 0u) tg_sg_min[slot + sg] = smin;
        __syncthreads();
        const float step_min = tf_exl3q_warp_min_f32((lane < 8u) ? tg_sg_min[slot + lane] : TF_EXL3Q_INF);
        prev_min = (step_min < TF_EXL3Q_INF * 0.5f) ? step_min : 0.0f;
        CostT* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (tid == 0u) {
        uint32_t state = anchor;
        for (uint32_t rev = 0u; rev < 256u; ++rev) {
            const uint32_t step = 255u - rev;
            const uint32_t k = tf_exl3q_step_bits(a.halves, step);
            const uint32_t mask = (1u << k) - 1u;
            const uint32_t q = state >> k;
            tg_emitted[step] = static_cast<uint16_t>(state & mask);
            if (a.write_deq != 0u) tg_deq[step] = __half2float(tf_exl3q_value(static_cast<uint16_t>(state), a.codebook));
            const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * q_stride_bytes + (q >> a.pred_pack_shift)];
            uint32_t u;
            if (a.pred_pack_shift == 2u) u = (pb >> ((q & 3u) << 1)) & 3u;
            else if (a.pred_pack_shift == 1u) u = (pb >> ((q & 1u) << 2)) & 0xFu;
            else u = pb;
            state = q | (u << (16u - k));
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
        w_hat[static_cast<uint64_t>(hat_row_base + p_row) * a.n + (col_base + p_col)] = tg_deq[tid];
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_exl3q_viterbi_tiles(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    const void* __restrict__ lut,
    half* __restrict__ cost_a_buf,
    half* __restrict__ cost_b_buf,
    uint8_t* __restrict__ pred_buf,
    TfExl3qViterbiArgs a) {
    (void)lut;
    tf_exl3q_viterbi_impl<half>(w_in, w_hat, trellis_out, cost_a_buf, cost_b_buf, pred_buf, a);
}

extern "C" __global__ void __launch_bounds__(256) tf_exl3q_viterbi_tiles_f32(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    const void* __restrict__ lut,
    float* __restrict__ cost_a_buf,
    float* __restrict__ cost_b_buf,
    uint8_t* __restrict__ pred_buf,
    TfExl3qViterbiArgs a) {
    (void)lut;
    tf_exl3q_viterbi_impl<float>(w_in, w_hat, trellis_out, cost_a_buf, cost_b_buf, pred_buf, a);
}
