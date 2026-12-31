// Clean-room 2-pass SMEM histogram compaction (1-CTA & sm_90+ 8-CTA cluster) and exact tie-breaking finalizer.
#pragma once

#include <stdint.h>

#include "flashnext_qsa_int8_common.cuh"

namespace fn_qsa_i8 {

__device__ __forceinline__ int block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < warps ? warp_sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += n;
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_sums[warp - 1];
    *total = warp_sums[warps - 1];
    __syncthreads();
    return v;
}

__device__ __forceinline__ void bin_cut(const int* hist, int need, uint32_t cut, int shift, uint32_t* cut_s, int* need_s) {
    const int lane = threadIdx.x & 31;
    int c[8], local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[lane * 8 + j];
        local += c[j];
    }
    int above = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above -= local;
    int best = -1, rest = 0, s = above;
#pragma unroll
    for (int j = 7; j >= 0; --j) {
        const int d = lane * 8 + j;
        if (best < 0 && d >= 1 && s + c[j] >= need) {
            best = d;
            rest = need - s;
        }
        s += c[j];
    }
    const int top_d = __reduce_max_sync(0xffffffffu, best);
    if (top_d < 0) {
        const int s1 = __shfl_sync(0xffffffffu, s - c[0], 0);
        if (lane == 0) {
            *need_s = need - s1;
            *cut_s = cut;
        }
    } else if (best == top_d) {
        *need_s = rest;
        *cut_s = cut | (static_cast<uint32_t>(top_d) << shift);
    }
}

// 1-CTA-per-row 8192-bin SMEM histogram on lo_f16 (1 pass) + compact hi_c16 >= tau16 (1 pass).
__device__ __forceinline__ void compact_int8_body(const uint32_t* PACKED, const int* POS0,
                                                  const int* ROW_NF, int* CAND_IDS, int* CAND_N,
                                                  int* NKR, int* SPR, int NB, int TOP, int RATIO, int r0) {
    __shared__ int hist[kHistBins];  // 32 KiB SMEM
    __shared__ int warp_sums[32];
    __shared__ int tau16_s;

    const int sl = blockIdx.x;
    const int r = r0 + sl;
    const int end = *POS0 + r + 1;
    const int complete = end / RATIO;
    if (complete <= TOP) {
        if (threadIdx.x == 0) {
            NKR[r] = end;
            SPR[r] = 0;
            CAND_N[sl] = 0;
        }
        return;
    }

    int* out_cand = CAND_IDS + static_cast<long long>(sl) * NB;
    if (ROW_NF[r] != 0) {
        for (int b = threadIdx.x; b < complete; b += blockDim.x) out_cand[b] = b;
        if (threadIdx.x == 0) CAND_N[sl] = complete;
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int i = tid; i < kHistBins; i += blockDim.x) hist[i] = 0;
    __syncthreads();

    const uint32_t* row = PACKED + static_cast<long long>(r) * NB;
    // Pass 1: build 8192-bin SMEM histogram of lo_f16 >> 2 (3.125% resolution)
    constexpr int U = 8;
    for (int b0 = 0; b0 < complete; b0 += U * blockDim.x) {
        uint32_t v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = b0 + u * blockDim.x + tid;
            v[u] = b < complete ? row[b] : 0u;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = b0 + u * blockDim.x + tid;
            if (b < complete) atomicAdd(&hist[(v[u] >> 18) & 0x1fffu], 1);
        }
    }
    __syncthreads();

    // Reverse suffix sum across 8192 bins (1024 threads x 8 bins each)
    int c[8];
    int my_sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[tid * 8 + j];
        my_sum += c[j];
    }
    int w_inc = my_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, w_inc, o);
        if (lane + o < 32) w_inc += v;
    }
    if (lane == 0) warp_sums[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        int ws = warp_sums[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_down_sync(0xffffffffu, ws, o);
            if (lane + o < 32) ws += v;
        }
        warp_sums[lane] = ws;
    }
    __syncthreads();
    const int above_warp = (warp + 1 < 32) ? warp_sums[warp + 1] : 0;
    const int above = above_warp + (w_inc - my_sum);
    if (above < TOP && above + my_sum >= TOP) {
        int s = above;
        int cut_bin = tid * 8;
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            s += c[j];
            if (s >= TOP) {
                cut_bin = tid * 8 + j;
                break;
            }
        }
        tau16_s = cut_bin << 2;  // exact 16-bit floor of cut_bin
    }
    if (tid == 0 && warp_sums[0] < TOP) tau16_s = 0;
    __syncthreads();

    const uint32_t tau16 = static_cast<uint32_t>(tau16_s);
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;

    // Pass 2: count + compact hi_c16 >= tau16 in ascending block order
    int cnt = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const bool keep = b < complete && (row[b] & 0xffffu) >= tau16;
        cnt += __popc(__ballot_sync(0xffffffffu, keep));
    }
    int tot = 0;
    int pos = __shfl_sync(0xffffffffu, block_scan(lane == 0 ? cnt : 0, warp_sums, &tot), 0) - cnt;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const bool keep = b < complete && (row[b] & 0xffffu) >= tau16;
        const unsigned m = __ballot_sync(0xffffffffu, keep);
        if (keep) out_cand[pos + __popc(m & below)] = b;
        pos += __popc(m);
    }
    if (tid == 0) CAND_N[sl] = tot;
}

// Finalizer: 4-pass radix cut + lowest-block tie-break (FAULT: 0 = exact rescore, 1 = skip rescore).
template <int FAULT = 0>
__device__ __forceinline__ void finalize_int8_body(const uint32_t* PACKED, const int* CAND_IDS, const float* CAND_SC,
                                                   const int* CAND_N, const int* POS0, int* ROW_NF,
                                                   int* IDS, int* NKR, int* SPR,
                                                   int NB, int IDW, int TOP, int RATIO, int r0) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s;

    const int sl = blockIdx.x;
    const int r = r0 + sl;
    const int end = *POS0 + r + 1;
    const int complete = end / RATIO;
    if (threadIdx.x == 0) ROW_NF[r] = 0;
    if (complete <= TOP) return;

    const int n_cand = CAND_N[sl];
    const int* row_cand = CAND_IDS + static_cast<long long>(sl) * NB;
    const float* row_sc = CAND_SC + static_cast<long long>(sl) * NB;
    const uint32_t* row_p = PACKED + static_cast<long long>(r) * NB;
    int* out = IDS + static_cast<long long>(r) * IDW;

    auto key_at = [&](int idx) -> uint32_t {
        if (FAULT == 1) {
            return 0x80000000u | ((row_p[row_cand[idx]] & 0xffffu) << 16);
        }
        return qsa_key(row_sc[idx]);
    };

    uint32_t cut = 0u;
    int need = TOP;
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cand; idx += blockDim.x) {
            const uint32_t k = key_at(idx);
            if (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8))) {
                atomicAdd(&hist[(k >> shift) & 0xffu], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int steps = (n_cand + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;

    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int idx = w0 + st * 32 + lane;
        const uint32_t k = idx < n_cand ? key_at(idx) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, idx < n_cand && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, idx < n_cand && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int idx = w0 + st * 32 + lane;
        const uint32_t k = idx < n_cand ? key_at(idx) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, idx < n_cand && k == cut);
        const bool chosen = idx < n_cand && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            const int b = row_cand[idx];
            if (at < TOP) {
                for (int j = 0; j < RATIO; ++j) out[at * RATIO + j] = b * RATIO + j;
            }
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    for (int j = threadIdx.x; j < RATIO; j += blockDim.x) {
        const int tail = RATIO * complete + j;
        if (tail < end) out[TOP * RATIO + j] = tail;
    }
    if (threadIdx.x == 0) {
        NKR[r] = TOP * RATIO + end - RATIO * complete;
        SPR[r] = 1;
    }
}

}  // namespace fn_qsa_i8
