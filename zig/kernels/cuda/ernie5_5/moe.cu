// ERNIE 5.5's router: two routers' logits as two sigmoid scores summed, the top k of score + bias, weights scaled.

#include <math.h>

#include "common/glue_math.cuh"
#include "common/topk_rows.cuh"

namespace ernie55r {

constexpr int E = 512, T = 64, K = 32;

enum Fault { none, one_sigmoid, biased_weights };

// Row blockIdx.x: logits [2 E] ls apart (the first router's row, then the second's); picks and weights k a row.
template <Fault F>
__device__ __forceinline__ void route(const float* __restrict__ logits, long long ls, const float* __restrict__ bias,
                                      const float* __restrict__ scale, int* __restrict__ ids, float* __restrict__ wts,
                                      int k) {
    __shared__ __align__(16) float sel[E];
    __shared__ float score[E];
    __shared__ int pick[K];
    const long long row = blockIdx.x;
    const float* l = logits + row * ls;
    for (int e = threadIdx.x; e < E; e += T) {
        // sigmoid(l0) + sigmoid(l1) (the control: one sigmoid of l0 + l1), then + bias; a NaN ranks as -inf
        const float s = F == one_sigmoid ? tf_glue::tf_sigmoid(__fadd_rn(l[e], l[E + e]))
                                         : __fadd_rn(tf_glue::tf_sigmoid(l[e]), tf_glue::tf_sigmoid(l[E + e]));
        const float v = __fadd_rn(s, bias[e]);
        score[e] = s;
        sel[e] = v == v ? v : -INFINITY;
    }
    __syncthreads();
    tf_topk::select_row<T>(sel, E, k, pick);  // the k best, ties to the lower id, in ascending ids
    __syncthreads();
    if (threadIdx.x != 0) return;
    // the picks' scores (the control: score + bias) summed in id order, over max(sum, 1e-20), times the expert's scale
    float total = 0.0f;
    for (int j = 0; j < k; ++j) total = __fadd_rn(total, F == biased_weights ? sel[pick[j]] : score[pick[j]]);
    const float d = fmaxf(total, 1e-20f);
    for (int j = 0; j < k; ++j) {
        const int e = pick[j];
        ids[row * k + j] = e;
        wts[row * k + j] = __fmul_rn(__fdiv_rn(F == biased_weights ? sel[e] : score[e], d), scale[e]);
    }
}

// A pair a thread: its expert's id in [first, first + count) or -1, its weight or 0; EDGE, SHIFT: the controls.
template <bool EDGE, bool SHIFT>
__device__ __forceinline__ void own(const int* __restrict__ ids, const float* __restrict__ wts, int* __restrict__ oid,
                                    float* __restrict__ owt, int pairs, int first, int count) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    const int e = ids[p];
    const bool in = e >= first && (EDGE ? e <= first + count : e < first + count);
    if (oid) oid[p] = in ? (SHIFT ? e : e - first) : -1;
    if (owt) owt[p] = in ? wts[p] : 0.0f;
}

enum Take { mine, every, skip };

// Row blockIdx.x's partial at dim d: tf_moe_combine's fma chain, y read where own >= 0 and 0 taken at the others.
template <Take T>
__device__ __forceinline__ void combine(const float* __restrict__ y, const float* __restrict__ w,
                                        const int* __restrict__ own, float* __restrict__ out, int slots, int dims) {
    const long long r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= dims) return;
    float acc = 0.0f;
    for (int k = 0; k < slots; k += 8) {  // eight slots' loads in flight, then folded in order
        float v[8], wk[8];
        bool in[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const long long p = r * slots + k + i;
            const bool there = k + i < slots;
            in[i] = there && (T == every || own[p] >= 0);
            wk[i] = there ? w[p] : 0.0f;
            v[i] = in[i] ? y[p * dims + d] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (k + i < slots && (T != skip || in[i])) acc = __fmaf_rn(wk[i], v[i], acc);
    }
    out[r * dims + d] = acc;
}

}  // namespace ernie55r

// A rank's fp32 partial [rows][dims] from y [rows][slots][dims] and weights [rows][slots], y read at its slots only.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_moe_combine(const float* __restrict__ y, const float* __restrict__ w, const int* __restrict__ own,
                           float* __restrict__ out, int slots, int dims) {
    ernie55r::combine<ernie55r::mine>(y, w, own, out, slots, dims);
}

// The contract's planted controls: y read at every slot, and the others' fma left out.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_moe_combine_every(const float* __restrict__ y, const float* __restrict__ w,
                                     const int* __restrict__ own, float* __restrict__ out, int slots, int dims) {
    ernie55r::combine<ernie55r::every>(y, w, own, out, slots, dims);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_moe_combine_skip(const float* __restrict__ y, const float* __restrict__ w,
                                    const int* __restrict__ own, float* __restrict__ out, int slots, int dims) {
    ernie55r::combine<ernie55r::skip>(y, w, own, out, slots, dims);
}

// A rank's picks as its experts' ids, or an owner's weights with the other's slots 0; 256 pairs a block.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_moe_own(const int* __restrict__ ids, const float* __restrict__ wts, int* __restrict__ oid,
                       float* __restrict__ owt, int pairs, int first, int count) {
    ernie55r::own<false, false>(ids, wts, oid, owt, pairs, first, count);
}

// The contract's planted control: the range's end taken in.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_moe_own_edge(const int* __restrict__ ids, const float* __restrict__ wts, int* __restrict__ oid,
                                float* __restrict__ owt, int pairs, int first, int count) {
    ernie55r::own<true, false>(ids, wts, oid, owt, pairs, first, count);
}

// The contract's planted control: the ids not moved to the range's start.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_moe_own_shift(const int* __restrict__ ids, const float* __restrict__ wts, int* __restrict__ oid,
                                 float* __restrict__ owt, int pairs, int first, int count) {
    ernie55r::own<false, true>(ids, wts, oid, owt, pairs, first, count);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_ernie55_route(const float* __restrict__ logits, long long ls, const float* __restrict__ bias,
                     const float* __restrict__ scale, int* __restrict__ ids, float* __restrict__ wts, int k) {
    ernie55r::route<ernie55r::none>(logits, ls, bias, scale, ids, wts, k);
}

// The contract's planted controls: one sigmoid of the two logits summed, and weights from score + bias.
extern "C" __global__ void __launch_bounds__(64)
    tf_ctl_ernie55_route_one_sigmoid(const float* __restrict__ logits, long long ls, const float* __restrict__ bias,
                                     const float* __restrict__ scale, int* __restrict__ ids, float* __restrict__ wts,
                                     int k) {
    ernie55r::route<ernie55r::one_sigmoid>(logits, ls, bias, scale, ids, wts, k);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_ctl_ernie55_route_biased_weights(const float* __restrict__ logits, long long ls,
                                        const float* __restrict__ bias, const float* __restrict__ scale,
                                        int* __restrict__ ids, float* __restrict__ wts, int k) {
    ernie55r::route<ernie55r::biased_weights>(logits, ls, bias, scale, ids, wts, k);
}
