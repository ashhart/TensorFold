// Flash Next's MTP drafts (cuda_mtp.zig): a score row's best value, its first id and the row's log-sum-exp.

#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>

namespace fn_mtp {

static __device__ __forceinline__ void better(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

}  // namespace fn_mtp

// Program (row), 1024 threads: out [rows, 4] fp32 holds the best of a row's first V values, its log-sum-exp, its id, 0.
extern "C" __global__ void __launch_bounds__(1024) fn_row_best(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                               float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    for (int i = t; i < V; i += blockDim.x) {
        const float x = __bfloat162float(row[i]);
        if (x > v) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float top;
    __shared__ int top_at;
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)(blockDim.x >> 5) ? sv[lane] : -CUDART_INF_F;
        at = lane < (int)(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
        if (lane == 0) {
            top = v;
            top_at = at;
        }
    }
    __syncthreads();
    const float m = top;
    float sum = 0.0f;
    for (int i = t; i < V; i += blockDim.x) sum += expf(__bfloat162float(row[i]) - m);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __shared__ float ss[32];
    if (lane == 0) ss[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < (int)(blockDim.x >> 5) ? ss[lane] : 0.0f;
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            out[r * 4 + 0] = m;
            out[r * 4 + 1] = m + logf(sum);
            out[r * 4 + 2] = __int_as_float(top_at);
            out[r * 4 + 3] = 0.0f;
        }
    }
}

// fn_row_best's first pass, block (row, warp) as its warp: part [rows, 32, 2] = each warp's best and id bits.
extern "C" __global__ void __launch_bounds__(32) fn_row_best_max(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                                 float* __restrict__ part) {
    using namespace fn_mtp;
    const int r = blockIdx.x, warp = blockIdx.y, lane = threadIdx.x;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    for (int i = warp * 32 + lane; i < V; i += 1024) {
        const float x = __bfloat162float(row[i]);
        if (x > v) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    if (lane == 0) {
        part[(r * 32 + warp) * 2 + 0] = v;
        part[(r * 32 + warp) * 2 + 1] = __int_as_float(at);
    }
}

// fn_row_best's second pass, same bits: warp sums into sums [rows, 32]; a row's last block (done = 0) folds them.
extern "C" __global__ void __launch_bounds__(32) fn_row_best_sum(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                                 const float* __restrict__ part, float* sums,
                                                                 unsigned int* done, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, warp = blockIdx.y, lane = threadIdx.x;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = part[(r * 32 + lane) * 2 + 0];
    int at = __float_as_int(part[(r * 32 + lane) * 2 + 1]);
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    const float m = __shfl_sync(0xffffffffu, v, 0);
    const int top_at = __shfl_sync(0xffffffffu, at, 0);
    float sum = 0.0f;
    for (int i = warp * 32 + lane; i < V; i += 1024) sum += expf(__bfloat162float(row[i]) - m);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    unsigned int ticket = 0;
    if (lane == 0) {
        sums[r * 32 + warp] = sum;
        __threadfence();
        ticket = atomicAdd(&done[r], 1u);
    }
    if (__shfl_sync(0xffffffffu, ticket, 0) != 31u) return;
    __threadfence();
    sum = reinterpret_cast<volatile float*>(sums)[r * 32 + lane];
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        out[r * 4 + 0] = m;
        out[r * 4 + 1] = m + logf(sum);
        out[r * 4 + 2] = __int_as_float(top_at);
        out[r * 4 + 3] = 0.0f;
        done[r] = 0u;
    }
}

namespace fn_mtp {
// A bf16 value's order as an unsigned key (larger value, larger key); -0 as +0, so equal values tie as drawRow's do.
static __device__ __forceinline__ unsigned int order_key(unsigned short u) {
    if (u == 0x8000u) u = 0;
    return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
}
}  // namespace fn_mtp

// A row's K best of its first V values as drawRow ranks them (ties: lowest columns): those above the K-th, then ties.
extern "C" __global__ void __launch_bounds__(1024) fn_row_topk(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                               int K, unsigned short* __restrict__ out_v,
                                                               int* __restrict__ out_c) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + static_cast<long long>(r) * ld);
    unsigned short* ov = out_v + static_cast<long long>(r) * K;
    int* oc = out_c + static_cast<long long>(r) * K;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int scan[1024], scan_eq[1024];
    __shared__ unsigned int pick_hi, pick_lo, above;
    for (int i = t; i < 256; i += nt) hist[i] = 0;
    __syncthreads();
    int bad = 0;
    for (int i = t; i < V; i += nt) {
        const unsigned short u = row[i];
        bad |= ((u & 0x7fff) > 0x7f80) | (u == 0x7f80);
        atomicAdd(&hist[order_key(u) >> 8], 1u);
    }
    const int row_bad = __syncthreads_or(bad);
    if (t == 0) {
        unsigned int cum = 0;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + hist[b] >= static_cast<unsigned int>(K)) break;
            cum += hist[b];
        }
        pick_hi = b;
        above = cum;
    }
    __syncthreads();
    const unsigned int hi = pick_hi;
    for (int i = t; i < 256; i += nt) hist[i] = 0;
    __syncthreads();
    for (int i = t; i < V; i += nt) {
        const unsigned int k = order_key(row[i]);
        if ((k >> 8) == hi) atomicAdd(&hist[k & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
        unsigned int cum = above;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + hist[b] >= static_cast<unsigned int>(K)) break;
            cum += hist[b];
        }
        pick_lo = b;
        above = cum;
    }
    __syncthreads();
    const unsigned int kth = (hi << 8) | pick_lo, high = above, need = K - high;
    // each thread's contiguous columns: the values above the K-th and those equal to it, counted, scanned in order
    const int per = (V + nt - 1) / nt, lo = t * per, end = min(V, lo + per);
    unsigned int gt = 0, eq = 0;
    for (int i = lo; i < end; ++i) {
        const unsigned int k = order_key(row[i]);
        gt += k > kth;
        eq += k == kth;
    }
    scan[t] = gt;
    scan_eq[t] = eq;
    __syncthreads();
    if (t == 0) {
        unsigned int s = 0, q = 0;
        for (int i = 0; i < nt; ++i) {
            const unsigned int x = scan[i], y = scan_eq[i];
            scan[i] = s;
            scan_eq[i] = q;
            s += x;
            q += y;
        }
    }
    __syncthreads();
    // in column order: the values above the K-th fill the first `high` slots, the first `need` ties the rest
    unsigned int at = scan[t], rank = scan_eq[t];
    for (int i = lo; i < end; ++i) {
        const unsigned int k = order_key(row[i]);
        if (k > kth) {
            ov[at] = row[i];
            oc[at] = i;
            ++at;
        } else if (k == kth && rank < need) {
            ov[high + rank] = row[i];
            oc[high + rank] = i;
            ++rank;
        }
    }
    __syncthreads();
    if (t == 0 && row_bad) oc[0] = -1;
}

namespace fn_mtp {
constexpr int TOPK_PARTS = 20;
constexpr int TOPK_CAND = 512;

static __device__ __forceinline__ unsigned long long block_max_u64(unsigned long long v, unsigned long long* sm) {
    for (int o = 16; o; o >>= 1) {
        const unsigned long long ov = __shfl_xor_sync(0xffffffffu, v, o);
        if (ov > v) v = ov;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < 8 ? sm[lane] : 0ull;
        for (int o = 4; o; o >>= 1) {
            const unsigned long long ov = __shfl_xor_sync(0xffffffffu, v, o);
            if (ov > v) v = ov;
        }
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    return sm[0];
}
}  // namespace fn_mtp

// Multi-block exact top-K stage 1: grid (rows, 20), block 256. Each block extracts exact top-K keys
// ((order_key << 32) | ~col) over its slice with zero shared-memory histogram atomics.
extern "C" __global__ void __launch_bounds__(256) fn_row_topk_part(
    const __nv_bfloat16* __restrict__ L, int V, long long ld, int K,
    unsigned long long* __restrict__ part_key, int* __restrict__ part_bad) {
    using namespace fn_mtp;
    const int r = blockIdx.x, p = blockIdx.y, tid = threadIdx.x;
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + static_cast<long long>(r) * ld);
    const int per = (V + TOPK_PARTS - 1) / TOPK_PARTS;
    const int lo = p * per, hi = min(V, lo + per);
    unsigned long long best = 0ull;
    int bad = 0;
    for (int i = lo + tid; i < hi; i += 256) {
        const unsigned short u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        const unsigned long long k = (static_cast<unsigned long long>(order_key(u)) << 32) | (0xffffffffu - static_cast<unsigned int>(i));
        if (k > best) best = k;
    }
    const int any_bad = __syncthreads_or(bad);
    if (tid == 0) part_bad[r * TOPK_PARTS + p] = any_bad;

    __shared__ unsigned long long tbest[256];
    __shared__ unsigned long long cand[TOPK_CAND];
    __shared__ unsigned long long s_thr;
    __shared__ unsigned long long s_red[8];
    __shared__ unsigned int s_cnt;
    tbest[tid] = best;
    if (tid == 0) {
        s_thr = 0ull;
        s_cnt = 0u;
    }
    __syncthreads();

    // K-th largest per-thread maximum is an exact lower bound on the slice's K-th largest element.
    int rank = 0;
    if (best != 0ull) {
        for (int j = 0; j < 256; ++j) rank += (tbest[j] > best);
        if (rank == K - 1) s_thr = best;
    }
    __syncthreads();
    const unsigned long long thr = s_thr;

    if (best != 0ull && best >= thr) {
        for (int i = lo + tid; i < hi; i += 256) {
            const unsigned long long k = (static_cast<unsigned long long>(order_key(row[i])) << 32) | (0xffffffffu - static_cast<unsigned int>(i));
            if (k >= thr) {
                const unsigned int at = atomicAdd(&s_cnt, 1u);
                if (at < TOPK_CAND) cand[at] = k;
            }
        }
    }
    __syncthreads();
    const unsigned int cnt = s_cnt;
    unsigned long long* out = part_key + (static_cast<long long>(r) * TOPK_PARTS + p) * K;
    if (cnt <= TOPK_CAND) {
        unsigned long long c0 = tid < cnt ? cand[tid] : 0ull;
        unsigned long long c1 = tid + 256 < cnt ? cand[tid + 256] : 0ull;
        for (int j = 0; j < K; ++j) {
            const unsigned long long v = c0 > c1 ? c0 : c1;
            const unsigned long long top = block_max_u64(v, s_red);
            if (tid == 0) out[j] = top;
            if (c0 == top) c0 = 0ull;
            else if (c1 == top) c1 = 0ull;
        }
    } else {
        // Adversarial overflow fallback: exact K passes over active threads (tbest >= thr), guaranteed exact.
        unsigned long long ceil_k = ~0ull;
        for (int j = 0; j < K; ++j) {
            unsigned long long loc = 0ull;
            if (best != 0ull && best >= thr) {
                for (int i = lo + tid; i < hi; i += 256) {
                    const unsigned long long k = (static_cast<unsigned long long>(order_key(row[i])) << 32) | (0xffffffffu - static_cast<unsigned int>(i));
                    if (k < ceil_k && k > loc) loc = k;
                }
            }
            const unsigned long long top = block_max_u64(loc, s_red);
            if (tid == 0) out[j] = top;
            ceil_k = top;
        }
    }
}

// Multi-block exact top-K stage 2: grid (rows, 1), block 256. Merges 20*K (<= 1280) keys into exact top-K.
extern "C" __global__ void __launch_bounds__(256) fn_row_topk_merge(
    const __nv_bfloat16* __restrict__ L, long long ld, int K,
    const unsigned long long* __restrict__ part_key, const int* __restrict__ part_bad,
    unsigned short* __restrict__ out_v, int* __restrict__ out_c) {
    using namespace fn_mtp;
    const int r = blockIdx.x, tid = threadIdx.x;
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + static_cast<long long>(r) * ld);
    unsigned short* ov = out_v + static_cast<long long>(r) * K;
    int* oc = out_c + static_cast<long long>(r) * K;
    const int bad = tid < TOPK_PARTS ? part_bad[r * TOPK_PARTS + tid] : 0;
    const int row_bad = __syncthreads_or(bad);
    const int total = TOPK_PARTS * K;
    const unsigned long long* pk = part_key + static_cast<long long>(r) * total;
    unsigned long long kv[5];
#pragma unroll
    for (int e = 0; e < 5; ++e) {
        const int idx = tid + e * 256;
        kv[e] = idx < total ? pk[idx] : 0ull;
    }
    __shared__ unsigned long long s_red[8];
    for (int j = 0; j < K; ++j) {
        unsigned long long v = kv[0];
#pragma unroll
        for (int e = 1; e < 5; ++e) if (kv[e] > v) v = kv[e];
        const unsigned long long top = block_max_u64(v, s_red);
        if (tid == 0) {
            const int col = static_cast<int>(0xffffffffu - static_cast<unsigned int>(top & 0xffffffffull));
            ov[j] = row[col];
            oc[j] = col;
        }
#pragma unroll
        for (int e = 0; e < 5; ++e) if (kv[e] == top) kv[e] = 0ull;
    }
    if (tid == 0 && row_bad) oc[0] = -1;
}

#include "flashnext_head2.cuh"
