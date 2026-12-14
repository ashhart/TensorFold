#pragma once

#include "common/arch.hpp"
#include "common.hpp"

// Argmax and top-k of logits rows.

namespace {

constexpr int kThreads = 1024;
constexpr int kWaves = kThreads / 32;

__device__ __forceinline__ float widen(uint16_t bits, int kind) {
    if (kind == 1) return __half2float(__ushort_as_half(bits));
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// torch's argmax order: a NaN beats every value, then the larger value, then the lower index.
__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return argmaxBetter(a, ia, b, ib); }

extern "C" __global__ void tf_argmax(const uint16_t* logits, int kind, int n, int* out) {
    const uint16_t* row = logits + static_cast<long long>(blockIdx.x) * n;
    float top = 0.0f;
    int at = -1;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        float v = widen(row[i], kind);
        if (at < 0 || better(v, i, top, at)) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kThreads];
    __shared__ int si[kThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

constexpr int kPartThreads = 256;

// tf_argmax over part p of each row (`per` values): its best value and index; `better` is a total order.
extern "C" __global__ void __launch_bounds__(kPartThreads)
    tf_argmax_part(const uint16_t* logits, int kind, int n, int per, float* part_v, int* part_i) {
    const uint16_t* row = logits + static_cast<long long>(blockIdx.y) * n;
    const int from = blockIdx.x * per, to = from + per < n ? from + per : n;
    float top = 0.0f;
    int at = -1;
    for (int i = from + threadIdx.x; i < to; i += kPartThreads) {
        float v = widen(row[i], kind);
        if (at < 0 || better(v, i, top, at)) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kPartThreads];
    __shared__ int si[kPartThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kPartThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part_v[blockIdx.y * gridDim.x + blockIdx.x] = sv[0];
        part_i[blockIdx.y * gridDim.x + blockIdx.x] = si[0];
    }
}

// The best of a row's `parts` candidates (tf_argmax_part's): the row's tf_argmax.
extern "C" __global__ void __launch_bounds__(kPartThreads)
    tf_argmax_join(const float* part_v, const int* part_i, int parts, int* out) {
    float top = 0.0f;
    int at = -1;
    for (int p = threadIdx.x; p < parts; p += kPartThreads) {
        const float v = part_v[blockIdx.x * parts + p];
        const int i = part_i[blockIdx.x * parts + p];
        if (i >= 0 && (at < 0 || better(v, i, top, at))) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kPartThreads];
    __shared__ int si[kPartThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kPartThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

// A monotone 16-bit key of a value's bits (-0 and +0 share one), so equal keys are equal values.
__device__ __forceinline__ uint32_t order_key(uint16_t bits) {
    if (bits == 0x8000) bits = 0;
    return (bits & 0x8000) ? (~bits & 0xffffu) : (bits | 0x8000u);
}

// Row r's ks[r] largest by (value desc, id asc): two histograms of the k-th key, then one ordered compaction.
extern "C" __global__ void tf_topk(const uint16_t* logits, int n, const int* ks, int stride, int* ids, uint16_t* values) {
    const int r = blockIdx.x, k = ks[r];
    if (k <= 0) return;
    const uint16_t* row = logits + static_cast<long long>(r) * n;
    __shared__ int hist[256];
    __shared__ int pick[4];  // high byte, low byte, count above, count of the k-th key to take
    __shared__ int wave_gt[kWaves], wave_eq[kWaves];
    for (int i = threadIdx.x; i < 256; i += kThreads) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kThreads) atomicAdd(&hist[order_key(row[i]) >> 8], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int above = 0, b = 255;
        for (; b > 0 && above + hist[b] < k; --b) above += hist[b];
        pick[0] = b;
        pick[2] = above;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += kThreads) hist[i] = 0;
    __syncthreads();
    const uint32_t high = pick[0];
    for (int i = threadIdx.x; i < n; i += kThreads) {
        uint32_t key = order_key(row[i]);
        if ((key >> 8) == high) atomicAdd(&hist[key & 255u], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int above = pick[2], b = 255;
        for (; b > 0 && above + hist[b] < k; --b) above += hist[b];
        pick[1] = b;
        pick[2] = above;       // the keys above the k-th
        pick[3] = k - above;   // how many of the k-th's to take, lowest ids first
    }
    __syncthreads();
    const uint32_t kth = (high << 8) | static_cast<uint32_t>(pick[1]);
    const int above = pick[2], take = pick[3];
    int seen_gt = 0, seen_eq = 0;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int base = 0; base < n; base += kThreads) {
        int i = base + threadIdx.x;
        uint16_t bits = i < n ? row[i] : 0;
        uint32_t key = order_key(bits);
        bool gt = i < n && key > kth, eq = i < n && key == kth;
        unsigned long long mg = tf::subwave_ballot(gt), me = tf::subwave_ballot(eq);
        unsigned long long below = (1ull << lane) - 1;
        if (lane == 0) {
            wave_gt[wave] = __popcll(mg);
            wave_eq[wave] = __popcll(me);
        }
        __syncthreads();
        int gt_before = seen_gt, eq_before = seen_eq;
        for (int w = 0; w < wave; ++w) {
            gt_before += wave_gt[w];
            eq_before += wave_eq[w];
        }
        if (gt) {
            int slot = gt_before + __popcll(mg & below);
            ids[r * stride + slot] = i;
            values[r * stride + slot] = bits;
        }
        if (eq) {
            int rank = eq_before + __popcll(me & below);
            if (rank < take) {
                ids[r * stride + above + rank] = i;
                values[r * stride + above + rank] = bits;
            }
        }
        for (int w = 0; w < kWaves; ++w) {
            seen_gt += wave_gt[w];
            seen_eq += wave_eq[w];
        }
        __syncthreads();
        if (seen_eq >= take && seen_gt >= above) break;
    }
}

// Total order matching tf_topk: larger order_key wins; equal order_key picks lower token id.
__device__ __forceinline__ bool topk_better(uint32_t ka, int ia, uint32_t kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

constexpr int kMergeMaxK = 64;

// Merges tail_n logits at global ids [tail_offset, tail_offset + tail_n) into each row's ks[r] winners.
extern "C" __global__ void __launch_bounds__(32)
tf_topk_merge_tail(const uint16_t* tail_logits, int tail_n, int tail_offset, const int* ks, int stride, int* ids,
                   uint16_t* values) {
    const int r = blockIdx.x, lane = threadIdx.x, k = ks[r];
    if (k <= 0 || k > kMergeMaxK || k > stride || tail_n <= 0) return;
    __shared__ uint32_t sk[kMergeMaxK];
    __shared__ int si[kMergeMaxK];
    __shared__ uint16_t sb[kMergeMaxK];
    __shared__ uint32_t ck[32];
    __shared__ int ci[32];
    __shared__ uint16_t cb[32];

    const long long out_base = static_cast<long long>(r) * stride;
    for (int i = lane; i < k; i += 32) {
        const uint16_t bits = values[out_base + i];
        si[i] = ids[out_base + i];
        sb[i] = bits;
        sk[i] = order_key(bits);
    }
    __syncthreads();

    int w_pos = 0;
    uint32_t w_key = 0;
    int w_id = 0;
    if (lane == 0) {
        w_key = sk[0];
        w_id = si[0];
        for (int i = 1; i < k; ++i) {
            if (topk_better(w_key, w_id, sk[i], si[i])) {
                w_pos = i;
                w_key = sk[i];
                w_id = si[i];
            }
        }
    }
    w_key = __shfl(w_key, 0, 32);
    w_id = __shfl(w_id, 0, 32);

    const uint16_t* row = tail_logits + static_cast<long long>(r) * tail_n;
    for (int base = 0; base < tail_n; base += 32) {
        const int j = base + lane;
        const bool active = j < tail_n;
        const uint16_t bits = active ? row[j] : 0;
        const uint32_t key = order_key(bits);
        const int id = active ? (tail_offset + j) : 0;
        const bool beats = active && topk_better(key, id, w_key, w_id);
        unsigned long long mask = __ballot(beats);
        if (mask == 0ull) continue;
        if (beats) {
            ck[lane] = key;
            ci[lane] = id;
            cb[lane] = bits;
        }
        __syncthreads();
        if (lane == 0) {
            while (mask != 0ull) {
                const int l = __ffsll(mask) - 1;
                mask &= mask - 1ull;
                if (topk_better(ck[l], ci[l], w_key, w_id)) {
                    sk[w_pos] = ck[l];
                    si[w_pos] = ci[l];
                    sb[w_pos] = cb[l];
                    w_pos = 0;
                    w_key = sk[0];
                    w_id = si[0];
                    for (int i = 1; i < k; ++i) {
                        if (topk_better(w_key, w_id, sk[i], si[i])) {
                            w_pos = i;
                            w_key = sk[i];
                            w_id = si[i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        w_key = __shfl(w_key, 0, 32);
        w_id = __shfl(w_id, 0, 32);
    }

    // Sort k winners by (order_key desc, id asc) so equal logits keep lowest token id first.
    if (lane == 0) {
        for (int i = 1; i < k; ++i) {
            const uint32_t key = sk[i];
            const int id = si[i];
            const uint16_t bits = sb[i];
            int j = i - 1;
            while (j >= 0 && topk_better(key, id, sk[j], si[j])) {
                sk[j + 1] = sk[j];
                si[j + 1] = si[j];
                sb[j + 1] = sb[j];
                --j;
            }
            sk[j + 1] = key;
            si[j + 1] = id;
            sb[j + 1] = bits;
        }
    }
    __syncthreads();
    for (int i = lane; i < k; i += 32) {
        ids[out_base + i] = si[i];
        values[out_base + i] = sb[i];
    }
}

}  // namespace
