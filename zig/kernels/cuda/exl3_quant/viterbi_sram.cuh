// Lossless __shared__-SRAM exact 65,536-state tail-biting Viterbi (4..8 bpw) fusing emission into 2^(16-k) states.
#pragma once

#include "viterbi_exact.cuh"

// 0-ULP exact mul1 codebook via FP16 exponent bit-trick (identical to tf_exl3q_value_cb<2> for all 65,536 states).
template <uint32_t Cb>
__device__ __forceinline__ half tf_exl3q_sram_val(uint16_t state) {
    if constexpr (Cb == 2u) {
        const uint32_t x = static_cast<uint32_t>(state) * 0x83DCD12Du;
        const uint32_t t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
        const uint32_t h = (t + (t >> 16)) & 0xFFFFu;
        const float fh = __half2float(__ushort_as_half(static_cast<uint16_t>(0x6400u | h)));
        const float sc = __half2float(__ushort_as_half(0x1EEEu));
        const float off = __half2float(__ushort_as_half(0xC931u));
        return __float2half_rn(fmaf(fh, sc, off));
    } else {
        return tf_exl3q_value_cb<Cb>(state);
    }
}

template <typename CostT, uint32_t K, uint32_t Cb, bool RecordPred>
__device__ __forceinline__ float tf_exl3q_sram_step_cb(
    const CostT* cur,
    CostT* nxt,
    uint8_t* pred_row,
    float target,
    float prev_min,
    uint32_t pred_pack_shift,
    uint32_t sg,
    uint32_t lane) {
    constexpr uint32_t Q = 1u << (16u - K);
    constexpr uint32_t B = 1u << K;
    constexpr uint32_t U_SHIFT = 16u - K;
    const float abs_t = fabsf(target);
    const float ob = (sizeof(CostT) == 2 && abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
    float local_min = TF_EXL3Q_INF;

    for (uint32_t q_group = 0u; q_group < Q; q_group += 256u) {
        const uint32_t q_base = q_group + sg * 32u;
        const uint32_t q_next = q_base + lane;
        CostT best_raw = tf_exl3q_cost_inf<CostT>();
        uint32_t best_u = 0u;
        for (uint32_t u = 0u; u < B; ++u) {
            const uint32_t s = (u << U_SHIFT) | q_next;
            const float bc = tf_exl3q_cost_to_f32(cur[s >> K]);
            if (bc < TF_EXL3Q_INF * 0.5f) {
                const float diff = target - __half2float(tf_exl3q_sram_val<Cb>(static_cast<uint16_t>(s)));
                const float total = fmaf(diff, diff, bc - prev_min) - ob;
                const CostT c = tf_exl3q_cost_from_f32<CostT>(total);
                if (tf_exl3q_cost_lt(c, best_raw)) {
                    best_raw = c;
                    best_u = u;
                }
            }
        }
        nxt[q_next] = best_raw;
        local_min = fminf(local_min, tf_exl3q_cost_to_f32(best_raw));
        if constexpr (RecordPred) tf_exl3q_store_pred(pred_row, q_base, lane, best_u, pred_pack_shift);
    }
    return local_min;
}

template <typename CostT, uint32_t K, bool RecordPred>
__device__ __forceinline__ float tf_exl3q_sram_step(
    const CostT* cur, CostT* nxt, uint8_t* pred_row, float target, float prev_min,
    uint32_t codebook, uint32_t pred_pack_shift, uint32_t sg, uint32_t lane) {
    if (codebook == 2u) return tf_exl3q_sram_step_cb<CostT, K, 2u, RecordPred>(cur, nxt, pred_row, target, prev_min, pred_pack_shift, sg, lane);
    if (codebook == 1u) return tf_exl3q_sram_step_cb<CostT, K, 1u, RecordPred>(cur, nxt, pred_row, target, prev_min, pred_pack_shift, sg, lane);
    return tf_exl3q_sram_step_cb<CostT, K, 0u, RecordPred>(cur, nxt, pred_row, target, prev_min, pred_pack_shift, sg, lane);
}

template <typename CostT, uint32_t K, uint32_t Cb>
__device__ __forceinline__ void tf_exl3q_sram_anchor_cb(
    const CostT* cur, float target, float prev_min, uint32_t tid, CostT& best_out, uint32_t& arg_out) {
    const float abs_t = fabsf(target);
    const float ob = (sizeof(CostT) == 2 && abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
    CostT t_best = tf_exl3q_cost_inf<CostT>();
    uint32_t t_arg = 0u;
    for (uint32_t s = tid; s < 65536u; s += 256u) {
        const float bc = tf_exl3q_cost_to_f32(cur[s >> K]);
        if (bc < TF_EXL3Q_INF * 0.5f) {
            const float diff = target - __half2float(tf_exl3q_sram_val<Cb>(static_cast<uint16_t>(s)));
            const float total = fmaf(diff, diff, bc - prev_min) - ob;
            const CostT c = tf_exl3q_cost_from_f32<CostT>(total);
            if (tf_exl3q_cost_lt(c, t_best)) {
                t_best = c;
                t_arg = s;
            }
        }
    }
    best_out = t_best;
    arg_out = t_arg;
}

template <typename CostT, uint32_t K>
__device__ __forceinline__ void tf_exl3q_viterbi_sram_impl(
    const float* __restrict__ w_in,
    float* __restrict__ w_hat,
    int16_t* __restrict__ trellis_out,
    uint8_t* __restrict__ pred_buf,
    const TfExl3qViterbiArgs& a,
    CostT* cost_a,
    CostT* cost_b) {
    const uint32_t tg = blockIdx.x;
    if (tg >= a.batch_tiles) return;
    constexpr uint32_t Q = 1u << (16u - K);
    constexpr uint32_t U_SHIFT = 16u - K;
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
    uint8_t* pred_tile = pred_buf + static_cast<uint64_t>(tg) * 256ull * q_stride_bytes;

    for (uint32_t q = tid; q < Q; q += 256u) cost_a[q] = tf_exl3q_cost_zero<CostT>();
    __syncthreads();

    CostT* cur = cost_a;
    CostT* nxt = cost_b;
    float prev_min = 0.0f;
    const uint32_t p_start = (sizeof(CostT) == 2) ? 128u : 192u;
    for (uint32_t p = p_start; p < 255u; ++p) {
        const float lmin = tf_exl3q_sram_step<CostT, K, false>(cur, nxt, pred_tile, tg_target[p], prev_min, a.codebook, a.pred_pack_shift, sg, lane);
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

    CostT t_best = tf_exl3q_cost_inf<CostT>();
    uint32_t t_arg = 0u;
    if (a.codebook == 2u) tf_exl3q_sram_anchor_cb<CostT, K, 2u>(cur, tg_target[255], prev_min, tid, t_best, t_arg);
    else if (a.codebook == 1u) tf_exl3q_sram_anchor_cb<CostT, K, 1u>(cur, tg_target[255], prev_min, tid, t_best, t_arg);
    else tf_exl3q_sram_anchor_cb<CostT, K, 0u>(cur, tg_target[255], prev_min, tid, t_best, t_arg);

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

    const uint32_t q_init = anchor & (Q - 1u);
    const uint32_t u_init = anchor >> U_SHIFT;
    for (uint32_t q_group = 0u; q_group < Q; q_group += 256u) {
        const uint32_t q_base = q_group + sg * 32u;
        const uint32_t q = q_base + lane;
        cost_a[q] = (q == q_init) ? tf_exl3q_cost_zero<CostT>() : tf_exl3q_cost_inf<CostT>();
        tf_exl3q_store_pred(pred_tile, q_base, lane, (q == q_init) ? u_init : 0u, a.pred_pack_shift);
    }
    __syncthreads();

    cur = cost_a;
    nxt = cost_b;
    prev_min = 0.0f;
    for (uint32_t p = 0u; p < 255u; ++p) {
        uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p + 1u) * q_stride_bytes;
        const float lmin = tf_exl3q_sram_step<CostT, K, true>(cur, nxt, pred_row, tg_target[p], prev_min, a.codebook, a.pred_pack_shift, sg, lane);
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
    __syncthreads();

    if (tid == 0u) {
        uint32_t state = anchor;
        constexpr uint32_t mask = (1u << K) - 1u;
        for (uint32_t rev = 0u; rev < 256u; ++rev) {
            const uint32_t step = 255u - rev;
            const uint32_t q = state >> K;
            tg_emitted[step] = static_cast<uint16_t>(state & mask);
            if (a.write_deq != 0u) tg_deq[step] = __half2float(tf_exl3q_value(static_cast<uint16_t>(state), a.codebook));
            const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * q_stride_bytes + (q >> a.pred_pack_shift)];
            const uint32_t u = (a.pred_pack_shift == 1u) ? ((pb >> ((q & 1u) << 2)) & 0xFu) : pb;
            state = q | (u << U_SHIFT);
        }
        const uint32_t n_u32 = K * 8u;
        for (uint32_t i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
        uint32_t bit_pos = 0u;
        for (uint32_t p = 0u; p < 256u; ++p) {
            const uint32_t chunk = static_cast<uint32_t>(tg_emitted[p]) & mask;
            for (uint32_t b = 0u; b < K; ++b) {
                const uint32_t bit = (chunk >> (K - 1u - b)) & 1u;
                tg_words32[bit_pos >> 5] |= bit << (31u - (bit_pos & 31u));
                bit_pos += 1u;
            }
        }
        const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * (K * 16u);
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

#define TF_EXL3Q_SRAM_KERNEL(NAME, COST_T, K_BITS, Q_SZ) \
    extern "C" __global__ void __launch_bounds__(256) NAME( \
        const float* __restrict__ w_in, float* __restrict__ w_hat, \
        int16_t* __restrict__ trellis_out, uint8_t* __restrict__ pred_buf, TfExl3qViterbiArgs a) { \
        __shared__ COST_T cost_a[Q_SZ]; \
        __shared__ COST_T cost_b[Q_SZ]; \
        tf_exl3q_viterbi_sram_impl<COST_T, K_BITS>(w_in, w_hat, trellis_out, pred_buf, a, cost_a, cost_b); \
    }

TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4, half, 4u, 4096)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k5, float, 5u, 2048)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k6, float, 6u, 1024)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k7, float, 7u, 512)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k8, float, 8u, 256)
#undef TF_EXL3Q_SRAM_KERNEL
