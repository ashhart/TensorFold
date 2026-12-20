// GPU best-first DFlash-2 CandidateSelector tree grower + in-place tap compactor (sm_80..sm_121, 0-spill).
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace mg_df {

struct TreeParams {
    uint64_t seed;
    uint64_t pos0;
    float inv_t;
    float noise_w;
    float min_prob;
    int root_branch;
    int deep_branch;
    int max_nodes;
};

__device__ __forceinline__ uint64_t sm64_mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Matches lanes.gpu_rule.uniform24(seed, position, id) bit-for-bit.
__device__ __forceinline__ float key_uniform24(uint64_t seed, uint64_t position, uint32_t id) {
    const uint64_t base = sm64_mix(sm64_mix(seed + 0x9E3779B97F4A7C15ULL) ^ (position * 0xD1B54A32D192ED03ULL));
    const uint64_t bits = sm64_mix(base ^ static_cast<uint64_t>(id));
    const uint32_t top = static_cast<uint32_t>(bits >> 40);
    const float u = (static_cast<float>(top) + 0.5f) * (1.0f / 16777216.0f);
    return (u < 0.99999994f) ? u : 0.99999994f;
}

}  // namespace mg_df

// Best-first 15-node DFlash-2 tree builder (256 threads, graph-safe); out_parents[15] = count.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_tree_walk(const float* __restrict__ uv, const uint32_t* __restrict__ ui,
                   const uint16_t* __restrict__ sg_h, const uint16_t* __restrict__ pred_cb,
                   const uint16_t* __restrict__ succ_cb, const uint32_t* __restrict__ anchor_dev,
                   const mg_df::TreeParams* __restrict__ params_dev,
                   uint32_t* __restrict__ out_drafts, int32_t* __restrict__ out_parents,
                   int slots, int rank, int top, int vocab) {
    constexpr int kFmax = 64;
    __shared__ float ah_sm[256];
    __shared__ float cscore[16];
    __shared__ float cprob[16];
    __shared__ float f_cp[kFmax];
    __shared__ uint32_t f_tok[kFmax];
    __shared__ uint32_t f_dep[kFmax];
    __shared__ int32_t f_par[kFmax];
    __shared__ uint8_t f_used[kFmax];
    __shared__ uint32_t exp_tok, exp_slot, f_len, emitted, done_flag;
    __shared__ int32_t exp_idx;
    __shared__ float exp_cp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const mg_df::TreeParams pr = *params_dev;
    const int max_n = (pr.max_nodes < slots) ? pr.max_nodes : slots;

    if (tid == 0) {
        exp_tok = anchor_dev[0];
        exp_idx = -1;
        exp_slot = 0u;
        exp_cp = 1.0f;
        f_len = 0u;
        emitted = 0u;
        done_flag = (exp_tok >= static_cast<uint32_t>(vocab) || max_n <= 0 || slots <= 0) ? 1u : 0u;
    }
    if (tid < kFmax) f_used[tid] = 0u;
    __syncthreads();

    for (int step = 0; step < max_n; ++step) {
        if (done_flag != 0u) break;
        if (exp_tok < static_cast<uint32_t>(vocab) && exp_slot < static_cast<uint32_t>(slots)) {
            if (tid < rank) {
                const float pv = mg_df::load_bf16(pred_cb, static_cast<int64_t>(exp_tok) * rank + tid);
                const float hv = mg_df::load_bf16(sg_h, static_cast<int64_t>(exp_slot) * rank + tid);
                ah_sm[tid] = mg_df::rbf(__fmul_rn(pv, hv));
            }
            __syncthreads();

            const int64_t row_off = static_cast<int64_t>(exp_slot) * top;
            const uint64_t draw_pos = pr.pos0 + static_cast<uint64_t>(exp_slot);
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                const int c = warp * 2 + ci;
                if (c < top) {
                    const uint32_t raw_cand = ui[row_off + c];
                    const bool ok = (raw_cand < static_cast<uint32_t>(vocab));
                    const uint32_t cand = ok ? raw_cand : 0u;
                    const int64_t bbase = static_cast<int64_t>(cand) * rank + lane * 8;
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float bv = mg_df::load_bf16(succ_cb, bbase + j);
                        dot = __fmaf_rn(ah_sm[lane * 8 + j], bv, dot);
                    }
                    const float pair = mg_df::warp_sum(dot);
                    if (lane == 0) {
                        float sc = ok ? __fadd_rn(uv[row_off + c], pair) : -INFINITY;
                        if (ok && pr.noise_w > 0.0f && isfinite(sc)) {
                            const float u = mg_df::key_uniform24(pr.seed, draw_pos, cand);
                            const float gumbel = -logf(-logf(u));
                            sc = __fmaf_rn(pr.noise_w, gumbel, __fmul_rn(sc, pr.inv_t));
                        } else if (ok && isfinite(sc)) {
                            sc = __fmul_rn(sc, pr.inv_t);
                        }
                        cscore[c] = isfinite(sc) ? sc : -INFINITY;
                    }
                }
            }
            __syncthreads();

            if (warp == 0) {
                const float my_s = (lane < top) ? cscore[lane] : -INFINITY;
                float best = my_s;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, off));
                }
                const float p_num = (lane < top && isfinite(my_s) && isfinite(best)) ? expf(__fsub_rn(my_s, best)) : 0.0f;
                const float p_den = mg_df::warp_sum(p_num);
                if (lane < top) cprob[lane] = (p_den > 0.0f && isfinite(my_s)) ? (p_num / p_den) : 0.0f;
            }
            __syncthreads();

            if (tid == 0) {
                const int rb = (exp_idx < 0) ? pr.root_branch : pr.deep_branch;
                const int bcap = (rb < top) ? rb : top;
                uint32_t picked = 0u;
                for (int rk = 0; rk < bcap; ++rk) {
                    float best_p = -1.0f;
                    int best_c = -1;
                    for (int c = 0; c < top; ++c) {
                        if ((picked & (1u << c)) != 0u) continue;
                        if (ui[row_off + c] < static_cast<uint32_t>(vocab) && cprob[c] > best_p) {
                            best_p = cprob[c];
                            best_c = c;
                        }
                    }
                    if (best_c < 0 || best_p <= 0.0f) break;
                    picked |= (1u << best_c);
                    const float cp = __fmul_rn(exp_cp, best_p);
                    if (cp < pr.min_prob && !(emitted == 0u && f_len == 0u && rk == 0)) break;
                    int ins = kFmax;
                    for (uint32_t j = 0u; j < f_len; ++j) {
                        if (f_used[j] == 0u) { ins = static_cast<int>(j); break; }
                    }
                    if (ins == kFmax && f_len < static_cast<uint32_t>(kFmax)) ins = static_cast<int>(f_len++);
                    if (ins == kFmax) {
                        float worst_p = cp;
                        for (int j = 0; j < kFmax; ++j) {
                            if (f_used[j] != 0u && f_cp[j] < worst_p) { worst_p = f_cp[j]; ins = j; }
                        }
                    }
                    if (ins < kFmax) {
                        f_tok[ins] = ui[row_off + best_c];
                        f_par[ins] = exp_idx;
                        f_dep[ins] = exp_slot;
                        f_cp[ins] = cp;
                        f_used[ins] = 1u;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int best_j = -1;
            float best_cp = -1.0f;
            uint32_t best_dep = 99u;
            for (uint32_t j = 0u; j < f_len; ++j) {
                if (f_used[j] == 0u) continue;
                const float cp = f_cp[j];
                if (cp > best_cp || (cp == best_cp && f_dep[j] < best_dep)) {
                    best_cp = cp;
                    best_dep = f_dep[j];
                    best_j = static_cast<int>(j);
                }
            }
            if (best_j < 0) {
                done_flag = 1u;
            } else {
                f_used[best_j] = 0u;
                const uint32_t m = emitted;
                out_drafts[m] = f_tok[best_j];
                out_parents[m] = f_par[best_j];
                emitted = m + 1u;
                exp_tok = f_tok[best_j];
                exp_idx = static_cast<int32_t>(m);
                exp_slot = f_dep[best_j] + 1u;
                exp_cp = f_cp[best_j];
            }
        }
        __syncthreads();
    }

    if (tid == 0) out_parents[15] = static_cast<int32_t>(emitted);
}

// In-place compaction of kept tree rows taps_buf[path[i]] -> taps_buf[i] (0 = path[0] < path[1] < ... < path[L-1]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_taps_compact(uint16_t* __restrict__ taps_buf, uint64_t path_nibbles, int kept_len, int row_elems) {
    const int col4 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int stride_u2 = row_elems >> 2;
    if (col4 >= stride_u2) return;
    uint2* base = reinterpret_cast<uint2*>(taps_buf);
    for (int i = 1; i < kept_len; ++i) {
        const int src = static_cast<int>((path_nibbles >> (i * 4)) & 0xFULL);
        if (src != i) {
            base[static_cast<int64_t>(i) * stride_u2 + col4] = base[static_cast<int64_t>(src) * stride_u2 + col4];
        }
    }
}
