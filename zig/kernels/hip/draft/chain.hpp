#pragma once

// In-graph DFlash2 greedy chain selector (bf16 codebooks, topk <= 20; status = 0 or 1-based first failing step).
// Grid (streams), block (640 = 20 waves).

extern "C" {

__global__ void __launch_bounds__(640)
tf_draft_chain_probs(const unsigned* __restrict__ frame_ids, const unsigned* __restrict__ top_ids,
                     const uint16_t* __restrict__ top_vals, const uint16_t* __restrict__ hp,
                     const uint16_t* __restrict__ pred_book, const uint16_t* __restrict__ succ_book,
                     int block_rows, int per, int topk, int rank, int vocab,
                     unsigned* __restrict__ out_ids, double* __restrict__ out_probs, unsigned* __restrict__ status) {
#if defined(__gfx942__)
    (void)frame_ids; (void)top_ids; (void)top_vals; (void)hp; (void)pred_book; (void)succ_book;
    (void)block_rows; (void)per; (void)topk; (void)rank; (void)vocab; (void)out_ids; (void)out_probs; (void)status;
    __builtin_trap();
    return;
#endif
    constexpr int kWaves = 20;
    const int s = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;
    __shared__ float s_scores[20];
    __shared__ unsigned s_cids[20];
    __shared__ unsigned s_pred;
    __shared__ unsigned s_err;

    if (t == 0) {
        s_pred = frame_ids[s * block_rows];
        s_err = (s_pred >= static_cast<unsigned>(vocab)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_err) {
        if (t == 0) status[s] = 1u;
        return;
    }

    for (int r = 0; r < per; ++r) {
        const int row = s * per + r;
        const unsigned pred = s_pred;
        const uint16_t* prow = pred_book + static_cast<long long>(pred) * rank;
        const uint16_t* hrow = hp + static_cast<long long>(row) * rank;

        // Match CPU select.zig:56 bit-for-bit: coalesced wave loads + strict serial k=0..rank-1 FP32 sum (no FMA).
        for (int j = wave; j < topk; j += kWaves) {
            const unsigned cid = top_ids[static_cast<long long>(row) * topk + j];
            const float uval = bf16_to_float(top_vals[static_cast<long long>(row) * topk + j]);
            if (lane == 0) s_cids[j] = cid;
            if (cid >= static_cast<unsigned>(vocab) || isnan(uval) || uval == INFINITY) {
                if (lane == 0) atomicOr(&s_err, 1u);
            } else {
                const uint16_t* sr = succ_book + static_cast<long long>(cid) * rank;
                float acc = 0.0f;
                for (int k0 = 0; k0 < rank; k0 += 32) {
                    const int k = k0 + lane;
                    const float ph = (k < rank) ? (bf16_to_float(prow[k]) * bf16_to_float(hrow[k])) : 0.0f;
                    const float term = (k < rank) ? (ph * bf16_to_float(sr[k])) : 0.0f;
                    const int lim = min(32, rank - k0);
                    for (int i = 0; i < lim; ++i) {
                        const float v = __shfl(term, i, 32);
                        if (lane == 0) acc = acc + v;
                    }
                }
                if (lane == 0) {
                    const float sc = uval + acc;
                    if (!isfinite(acc) || isnan(sc) || sc == INFINITY) atomicOr(&s_err, 1u);
                    s_scores[j] = sc;
                }
            }
        }
        __syncthreads();
        if (s_err) {
            if (t == 0) status[s] = static_cast<unsigned>(r + 1);
            return;
        }

        if (t == 0) {
            float best = -INFINITY;
            int best_j = topk;
            for (int j = 0; j < topk; ++j) {
                const float sc = s_scores[j];
                if (sc > best) {
                    best = sc;
                    best_j = j;
                }
            }
            if (best_j >= topk) {
                s_err = 1u;
            } else {
                double sum = 0.0;
                for (int j = 0; j < topk; ++j) sum += exp(static_cast<double>(s_scores[j] - best));
                const unsigned picked = s_cids[best_j];
                out_ids[row] = picked;
                out_probs[row] = (isfinite(sum) && sum > 0.0) ? (1.0 / sum) : 0.0;
                s_pred = picked;
            }
        }
        __syncthreads();
        if (s_err) {
            if (t == 0) status[s] = static_cast<unsigned>(r + 1);
            return;
        }
    }
    if (t == 0) status[s] = 0u;
}

}  // extern "C"
