// The torch-op kernels as one code object: each job's header is part of this translation unit.

#include "common.hpp"
#include "elementwise.hpp"
#include "columns.hpp"
#include "vision.hpp"
#include "dense_text.hpp"
#include "attention.hpp"
#include "linear.hpp"
#include "rope.hpp"
#include "norms.hpp"
#include "moe.hpp"
#include "nemotron_moe.hpp"
#include "draw.hpp"
#include "tp.hpp"

namespace {

constexpr int kPruneSelectThreads = 512;
constexpr int kPruneSelectMax = 1024;

// Order-preserving float->u32 key: NaN -> 0 (strictly below -Inf), -0.0 == +0.0, branchless inner rank compare.
__device__ __forceinline__ uint32_t float_order_key(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

}  // namespace

// Fused top-k rank select with compacted CASE slot pruning (keeps top keep_k of top_k with full top_k denominator).
extern "C" __global__ void __launch_bounds__(kPruneSelectThreads)
tf_moe_select_pruned(const float* __restrict__ logits, int* __restrict__ pick, float* __restrict__ wts,
                     int* __restrict__ items, int* __restrict__ members, int capacity, int experts, int top_k,
                     int keep_k) {
    __shared__ uint32_t key[kPruneSelectMax];
    __shared__ float top_v[32];
    __shared__ int top_i[32];
    __shared__ float ex[32];
    const int row = blockIdx.x;
    const float* l = logits + static_cast<long long>(row) * (experts + 1);
    for (int i = threadIdx.x; i < experts; i += kPruneSelectThreads) key[i] = float_order_key(l[i]);
    __syncthreads();
    for (int i = threadIdx.x; i < experts; i += kPruneSelectThreads) {
        const uint32_t ki = key[i];
        int rank = 0;
#pragma unroll 16
        for (int j = 0; j < experts; ++j) {
            const uint32_t kj = key[j];
            rank += static_cast<int>(kj > ki) + static_cast<int>((kj == ki) & (j < i));
        }
        if (rank < top_k) {
            top_v[rank] = l[i];
            top_i[rank] = i;
        }
    }
    __syncthreads();
    const int out_slots = keep_k + 1;
    if (threadIdx.x == 0) {
        const float top = top_v[0];
        float total = 0.f;
        for (int k = 0; k < top_k; ++k) {
            ex[k] = expf(top_v[k] - top);
            total += ex[k];
        }
        const long long base = static_cast<long long>(row) * out_slots;
        for (int k = 0; k < keep_k; ++k) {
            pick[base + k] = top_i[k];
            wts[base + k] = rounded(ex[k] / total, 2);
        }
        const float gate = rounded(l[experts], 2);
        pick[base + keep_k] = experts;
        wts[base + keep_k] = rounded(1.f / (1.f + expf(-gate)), 2);
    }
    if (items != nullptr) {
        __syncthreads();
        for (int k = threadIdx.x; k < capacity; k += kPruneSelectThreads) {
            const bool real = k < out_slots;
            items[3 * k] = real ? pick[k] : 0;
            items[3 * k + 1] = real ? k : 0;
            items[3 * k + 2] = real ? 1 : 0;
            if (real) members[k] = k;
        }
    }
}
