// MoE glue for every CUDA family (float64 references: core/moe_ref.zig): sigmoid top-k and the weighted combine.

// Every row's bits depend on that row alone; kinds 0 fp32, 1 fp16, 2 bf16 (as norms.cu).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"

namespace tf_moe {

constexpr int NT = 256;
constexpr int MOST = 4096; // experts a row ranks

__device__ __forceinline__ float load(const void* p, int kind, int64_t i) {
    if (kind == 0) return static_cast<const float*>(p)[i];
    if (kind == 1) return __half2float(static_cast<const __half*>(p)[i]);
    return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
}

__device__ __forceinline__ void store(void* p, int kind, int64_t i, float v) {
    if (kind == 0) static_cast<float*>(p)[i] = v;
    else if (kind == 1) static_cast<__half*>(p)[i] = __float2half_rn(v);
    else static_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(v);
}

// (value, id) wins over (other value, other id): the larger value, the lower id among equals.
__device__ __forceinline__ bool beats(float v, int i, float w, int j) {
    return v > w || (v == w && i < j);
}

}  // namespace tf_moe

using namespace tf_moe;

// Top `topk` by logit + bias (ties: lower id), weights sigmoid(logit) [normalized] * scale; `shared`: slot topk = ne.
extern "C" __global__ void __launch_bounds__(NT) tf_moe_topk_sigmoid(const float* logits, const float* bias, int* pick,
                                                                     float* wts, int ne, int topk, int shared,
                                                                     int normalize, float scale) {
    __shared__ float v[MOST];
    __shared__ float best_v[NT / 32];
    __shared__ int best_i[NT / 32];
    __shared__ int picked[64];
    const int64_t r = blockIdx.x;
    const float* lg = logits + r * ne;
    for (int e = threadIdx.x; e < ne; e += NT) v[e] = __fadd_rn(lg[e], bias != nullptr ? bias[e] : 0.f);
    __syncthreads();
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = ne;
        for (int e = threadIdx.x; e < ne; e += NT)
            if (beats(v[e], e, bv, bi)) bv = v[e], bi = e;
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (beats(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if ((threadIdx.x & 31) == 0) best_v[threadIdx.x >> 5] = bv, best_i[threadIdx.x >> 5] = bi;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tv = best_v[0];
            int ti = best_i[0];
            for (int w = 1; w < NT / 32; ++w)
                if (beats(best_v[w], best_i[w], tv, ti)) tv = best_v[w], ti = best_i[w];
            picked[k] = ti;
            v[ti] = -INFINITY;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int slots = topk + (shared ? 1 : 0);
        float sum = 0.f;
        float w[64];
        for (int k = 0; k < topk; ++k) {
            w[k] = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-lg[picked[k]])));
            sum = __fadd_rn(sum, w[k]);
        }
        for (int k = 0; k < topk; ++k) {
            pick[r * slots + k] = picked[k];
            wts[r * slots + k] = __fmul_rn(normalize ? __fdiv_rn(w[k], sum) : w[k], scale);
        }
        if (shared) pick[r * slots + topk] = ne, wts[r * slots + topk] = 1.f;
    }
}

// A float's order as an unsigned (-0 as +0, so equal values stay equal).
__device__ __forceinline__ unsigned ordered(float v) {
    const unsigned u = __float_as_uint(__fadd_rn(v, 0.f));
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// tf_moe_topk_sigmoid with a warp a row (up to 32 * PER experts): values in registers, no block barrier.
constexpr int PER = 16;

extern "C" __global__ void __launch_bounds__(256) tf_moe_topk_sigmoid_warp(const float* logits, const float* bias,
                                                                          int* pick, float* wts, int rows, int ne,
                                                                          int topk, int shared, int normalize,
                                                                          float scale) {
    const int lane = threadIdx.x & 31;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float* lg = logits + r * ne;
    float v[PER], x[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        x[j] = e < ne ? lg[e] : 0.f;
        v[j] = e < ne ? __fadd_rn(x[j], bias != nullptr ? bias[e] : 0.f) : -INFINITY;
    }
    const int slots = topk + (shared ? 1 : 0);
    float xk = 0.f; // lane k's pick's logit
    int pk = 0;     // lane k's pick
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = ne;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            if (e < ne && beats(v[j], e, bv, bi)) bv = v[j], bi = e;
        }
        { // the warp's best: the largest value (redux on an order-keeping key), then the lowest id among equals
            const unsigned key = ordered(bv);
            const unsigned top = __reduce_max_sync(0xFFFFFFFFu, key);
            bi = static_cast<int>(__reduce_min_sync(0xFFFFFFFFu, key == top ? static_cast<unsigned>(bi) : 0xFFFFFFFFu));
        }
        float xb = 0.f;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (lane + 32 * j == bi) v[j] = -INFINITY, xb = x[j];
        xb = __shfl_sync(0xFFFFFFFFu, xb, bi & 31);
        if (lane == k) xk = xb, pk = bi;
    }
    // the weights after the picks, each in its lane; the sum in pick order
    const float wk = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-xk)));
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) sum = __fadd_rn(sum, __shfl_sync(0xFFFFFFFFu, wk, k));
    if (lane < topk) {
        pick[r * slots + lane] = pk;
        wts[r * slots + lane] = __fmul_rn(normalize ? __fdiv_rn(wk, sum) : wk, scale);
    }
    if (shared && lane == 0) pick[r * slots + topk] = ne, wts[r * slots + topk] = 1.f;
}

// The warp form ranking sigmoid(logit) + bias, logit the `slices` partials [slices, rows, ne] summed in order.
constexpr int MAXSK = 8; // slices the score form sums

// Group-limited selection: experts outside the `keep` groups of best top-2 sums go to -inf (ties: lower group).
template <int P, bool HIGH = false>
__device__ __forceinline__ void keep_groups(float (&v)[P], int lane, int ne, int groups, int keep) {
    const int gs = ne / groups;
    float gscore = -INFINITY; // lane g: group g's two best values summed
    for (int gi = 0; gi < groups; ++gi) {
        float a = -INFINITY, b = -INFINITY; // this lane's best two in group gi, a >= b
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const int e = lane + 32 * j;
            if (e < ne && e / gs == gi) {
                if (v[j] > a) b = a, a = v[j];
                else if (v[j] > b) b = v[j];
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            const float oa = __shfl_xor_sync(0xFFFFFFFFu, a, m), ob = __shfl_xor_sync(0xFFFFFFFFu, b, m);
            b = fmaxf(fminf(a, oa), fmaxf(b, ob));
            a = fmaxf(a, oa);
        }
        if (lane == gi) gscore = __fadd_rn(a, b);
    }
    unsigned kept = 0u;
    bool live = lane < groups;
    for (int k = 0; k < keep; ++k) { // the best live group: the largest sum, then the lowest group among equals
        const unsigned key = live ? ordered(gscore) : 0u;
        const unsigned top = __reduce_max_sync(0xFFFFFFFFu, key);
        unsigned id = __reduce_min_sync(0xFFFFFFFFu, live && key == top ? static_cast<unsigned>(lane) : 32u);
        if constexpr (HIGH) { // the contract's control: the highest group among equals
            const unsigned hi = __reduce_max_sync(0xFFFFFFFFu, live && key == top ? lane + 1u : 0u);
            id = hi == 0u ? 32u : hi - 1u;
        }
        if (id >= 32u) break;
        kept |= 1u << id;
        if (lane == static_cast<int>(id)) live = false;
    }
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int e = lane + 32 * j;
        if (e < ne && !((kept >> (e / gs)) & 1u)) v[j] = -INFINITY;
    }
}

// A lane holds experts lane + 32 j, j < P; every slice's and the bias's load issued before the sums.
template <int P, bool GROUPS = false, bool HIGH = false>
__device__ __forceinline__ void score_warp(const float* logits, const float* bias, int* pick, float* wts, int rows, int ne,
                                           int topk, int shared, int normalize, float scale, int slices, int groups = 1,
                                           int keep = 1) {
    const int lane = threadIdx.x & 31;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float* lg = logits + r * ne;
    float v[P], x[P], part[P][MAXSK], b[P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int e = lane + 32 * j;
        b[j] = e < ne && bias != nullptr ? bias[e] : 0.f;
#pragma unroll
        for (int s = 0; s < MAXSK; ++s) part[j][s] = e < ne && s < slices ? lg[static_cast<int64_t>(s) * rows * ne + e] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int e = lane + 32 * j;
        float l = part[j][0];
#pragma unroll
        for (int s = 1; s < MAXSK; ++s)
            if (s < slices) l = __fadd_rn(l, part[j][s]);
        x[j] = e < ne ? tf_glue::tf_sigmoid(l) : 0.f;
        const float vj = __fadd_rn(x[j], b[j]);
        v[j] = e < ne && vj == vj ? vj : -INFINITY; // a NaN logit is never picked ahead of a number
    }
    if constexpr (GROUPS) keep_groups<P, HIGH>(v, lane, ne, groups, keep);
    const int slots = topk + shared;
    float xk = 0.f; // lane k's pick's score
    int pk = 0;     // lane k's pick
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = ne;
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const int e = lane + 32 * j;
            if (e < ne && beats(v[j], e, bv, bi)) bv = v[j], bi = e;
        }
        { // the warp's best: the largest value (redux on an order-keeping key), then the lowest id among equals
            const unsigned key = ordered(bv);
            const unsigned top = __reduce_max_sync(0xFFFFFFFFu, key);
            bi = static_cast<int>(__reduce_min_sync(0xFFFFFFFFu, key == top ? static_cast<unsigned>(bi) : 0xFFFFFFFFu));
        }
        float xb = 0.f;
#pragma unroll
        for (int j = 0; j < P; ++j)
            if (lane + 32 * j == bi) v[j] = -INFINITY, xb = x[j];
        xb = __shfl_sync(0xFFFFFFFFu, xb, bi & 31);
        if (lane == k) xk = xb, pk = bi;
    }
    // the weights in their lanes; the sum in pick order, + 1e-20: picks all underflowed to 0 weigh 0, not NaN
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) sum = __fadd_rn(sum, __shfl_sync(0xFFFFFFFFu, xk, k));
    if (lane < topk) {
        pick[r * slots + lane] = pk;
        wts[r * slots + lane] = __fmul_rn(normalize ? __fdiv_rn(xk, __fadd_rn(sum, 1e-20f)) : xk, scale);
    }
    if (lane < shared) pick[r * slots + topk + lane] = ne + lane, wts[r * slots + topk + lane] = 1.f;
}

// Up to 512 experts.
extern "C" __global__ void __launch_bounds__(256) tf_moe_topk_sigmoid_score_warp(const float* logits, const float* bias,
                                                                                int* pick, float* wts, int rows, int ne,
                                                                                int topk, int shared, int normalize,
                                                                                float scale, int slices) {
    score_warp<PER>(logits, bias, pick, wts, rows, ne, topk, shared, normalize, scale, slices);
}

// Up to 128 experts (Lightning's): four a lane, so the slices' loads fit in registers beside the rest.
extern "C" __global__ void __launch_bounds__(256) tf_moe_topk_sigmoid_score_warp_128(const float* logits, const float* bias,
                                                                                    int* pick, float* wts, int rows, int ne,
                                                                                    int topk, int shared, int normalize,
                                                                                    float scale, int slices) {
    score_warp<4>(logits, bias, pick, wts, rows, ne, topk, shared, normalize, scale, slices);
}

// The score form up to 512 experts with group-limited selection: `groups` equal groups, the best `keep` kept (Ling).
extern "C" __global__ void __launch_bounds__(256) tf_moe_topk_sigmoid_score_groups(const float* logits, const float* bias,
                                                                                  int* pick, float* wts, int rows, int ne,
                                                                                  int topk, int shared, int normalize,
                                                                                  float scale, int slices, int groups,
                                                                                  int keep) {
    score_warp<PER, true>(logits, bias, pick, wts, rows, ne, topk, shared, normalize, scale, slices, groups, keep);
}

// score_warp's group-limited picks, a block a row and an expert a thread; each group is whole warps, ne <= 512.
template <bool HIGH = false>
__device__ __forceinline__ void score_row(const float* logits, const float* bias, int* pick, float* wts, int rows,
                                          int ne, int topk, int shared, int normalize, float scale, int slices,
                                          int groups, int keep) {
    __shared__ float s_a[16], s_b[16], s_x[32];
    __shared__ unsigned s_key[2][16], s_id[2][16], s_kept;
    __shared__ int s_pick[32];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, nw = blockDim.x >> 5;
    const int64_t r = blockIdx.x;
    const bool live = e < ne;
    const float* lg = logits + r * ne;
    float part[MAXSK];
    const float b = live && bias != nullptr ? bias[e] : 0.f;
#pragma unroll
    for (int s = 0; s < MAXSK; ++s) part[s] = live && s < slices ? lg[static_cast<int64_t>(s) * rows * ne + e] : 0.f;
    float l = part[0];
#pragma unroll
    for (int s = 1; s < MAXSK; ++s)
        if (s < slices) l = __fadd_rn(l, part[s]);
    const float x = live ? tf_glue::tf_sigmoid(l) : 0.f;
    const float vj = __fadd_rn(x, b);
    float v = live && vj == vj ? vj : -INFINITY;
    const int gs = ne / groups, wpg = gs >> 5;
    { // each warp's best two, then each group's from its warps, as keep_groups merges lanes
        float a = v, c = -INFINITY;
        for (int m = 16; m > 0; m >>= 1) {
            const float oa = __shfl_xor_sync(0xFFFFFFFFu, a, m), oc = __shfl_xor_sync(0xFFFFFFFFu, c, m);
            c = fmaxf(fminf(a, oa), fmaxf(c, oc));
            a = fmaxf(a, oa);
        }
        if (lane == 0) s_a[warp] = a, s_b[warp] = c;
    }
    __syncthreads();
    if (warp == 0) {
        float gscore = -INFINITY;
        bool on = lane < groups;
        if (on) {
            float a = s_a[lane * wpg], c = s_b[lane * wpg];
            for (int w = 1; w < wpg; ++w) {
                const float oa = s_a[lane * wpg + w], oc = s_b[lane * wpg + w];
                c = fmaxf(fminf(a, oa), fmaxf(c, oc));
                a = fmaxf(a, oa);
            }
            gscore = __fadd_rn(a, c);
        }
        unsigned kept = 0u;
        for (int k = 0; k < keep; ++k) { // keep_groups' rule: the largest sum, then the lowest group among equals
            const unsigned key = on ? ordered(gscore) : 0u;
            const unsigned top = __reduce_max_sync(0xFFFFFFFFu, key);
            unsigned id = __reduce_min_sync(0xFFFFFFFFu, on && key == top ? static_cast<unsigned>(lane) : 32u);
            if constexpr (HIGH) {
                const unsigned hi = __reduce_max_sync(0xFFFFFFFFu, on && key == top ? lane + 1u : 0u);
                id = hi == 0u ? 32u : hi - 1u;
            }
            if (id >= 32u) break;
            kept |= 1u << id;
            if (lane == static_cast<int>(id)) on = false;
        }
        if (lane == 0) s_kept = kept;
    }
    __syncthreads();
    if (live && !((s_kept >> (e / gs)) & 1u)) v = -INFINITY;
    for (int k = 0; k < topk; ++k) { // the largest value, then the lowest id among equals; buffers alternate a pick
        const unsigned key = live ? ordered(v) : 0u;
        const unsigned top = __reduce_max_sync(0xFFFFFFFFu, key);
        const unsigned mine = live && key == top ? static_cast<unsigned>(e) : 0xFFFFFFFFu;
        const unsigned id = __reduce_min_sync(0xFFFFFFFFu, mine);
        if (lane == 0) s_key[k & 1][warp] = top, s_id[k & 1][warp] = id;
        __syncthreads();
        const unsigned wk = lane < nw ? s_key[k & 1][lane] : 0u;
        const unsigned wt = __reduce_max_sync(0xFFFFFFFFu, wk);
        const unsigned bi = __reduce_min_sync(0xFFFFFFFFu, lane < nw && wk == wt ? s_id[k & 1][lane] : ~0u);
        if (static_cast<unsigned>(e) == bi) s_x[k] = x, s_pick[k] = e, v = -INFINITY;
    }
    __syncthreads();
    if (warp != 0) return;
    const int slots = topk + shared;
    const float xk = lane < topk ? s_x[lane] : 0.f;
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) sum = __fadd_rn(sum, __shfl_sync(0xFFFFFFFFu, xk, k));
    if (lane < topk) {
        pick[r * slots + lane] = s_pick[lane];
        wts[r * slots + lane] = __fmul_rn(normalize ? __fdiv_rn(xk, __fadd_rn(sum, 1e-20f)) : xk, scale);
    }
    if (lane < shared) pick[r * slots + topk + lane] = ne + lane, wts[r * slots + topk + lane] = 1.f;
}

#define TF_MOE_ROW_ARGS                                                                                        \
    const float *logits, const float *bias, int *pick, float *wts, int rows, int ne, int topk, int shared,   \
        int normalize, float scale, int slices, int groups, int keep
#define TF_MOE_ROW_PASS logits, bias, pick, wts, rows, ne, topk, shared, normalize, scale, slices, groups, keep
extern "C" __global__ void __launch_bounds__(512) tf_moe_topk_sigmoid_score_groups_row(TF_MOE_ROW_ARGS) {
    score_row(TF_MOE_ROW_PASS);
}

// The row form's planted control: the highest of equal groups kept.
extern "C" __global__ void __launch_bounds__(512) tf_ctl_moe_topk_score_groups_row_high(TF_MOE_ROW_ARGS) {
    score_row<true>(TF_MOE_ROW_PASS);
}
#undef TF_MOE_ROW_ARGS
#undef TF_MOE_ROW_PASS

// The contract's planted control for the tie rule: tf_moe_topk_sigmoid_score_groups keeping the highest equal group.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_moe_topk_score_groups_high(const float* logits, const float* bias,
                                                                                    int* pick, float* wts, int rows, int ne,
                                                                                    int topk, int shared, int normalize,
                                                                                    float scale, int slices, int groups,
                                                                                    int keep) {
    score_warp<PER, true, true>(logits, bias, pick, wts, rows, ne, topk, shared, normalize, scale, slices, groups, keep);
}

// out[r, d] = sum over the row's slots, in slot order, of w[r, k] * y[r, k, d] (fp32 fma), rounded once to out's kind.
template <int YK, int OK>
__device__ __forceinline__ void combine_row(const void* y, const float* w, void* out, int slots, int dims, int64_t r, int d) {
    float acc = 0.f;
    int k = 0;
    for (; k + 8 <= slots; k += 8) { // eight slots' loads in flight, then folded in order
        float v[8], wk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = load(y, YK, (r * slots + k + i) * dims + d), wk[i] = w[r * slots + k + i];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = __fmaf_rn(wk[i], v[i], acc);
    }
    if (k < slots) {
        float v[8], wk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = k + i < slots ? load(y, YK, (r * slots + k + i) * dims + d) : 0.f;
            wk[i] = k + i < slots ? w[r * slots + k + i] : 0.f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (k + i < slots) acc = __fmaf_rn(wk[i], v[i], acc);
    }
    store(out, OK, r * dims + d, acc);
}

extern "C" __global__ void __launch_bounds__(NT) tf_moe_combine(const void* y, int y_kind, const float* w, void* out,
                                                                int out_kind, int slots, int dims) {
    const int64_t r = blockIdx.x;
    const int d = blockIdx.y * NT + threadIdx.x;
    if (d >= dims) return;
    // the kinds picked once a thread (a branch an element costs instruction fetch on small calls)
    if (y_kind == 0 && out_kind == 2) combine_row<0, 2>(y, w, out, slots, dims, r, d);
    else if (y_kind == 2 && out_kind == 2) combine_row<2, 2>(y, w, out, slots, dims, r, d);
    else if (y_kind == 0 && out_kind == 0) combine_row<0, 0>(y, w, out, slots, dims, r, d);
    else {
        float acc = 0.f;
        for (int k = 0; k < slots; ++k) acc = __fmaf_rn(w[r * slots + k], load(y, y_kind, (r * slots + k) * dims + d), acc);
        store(out, out_kind, r * dims + d, acc);
    }
}
