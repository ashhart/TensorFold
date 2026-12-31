// Opt-in full-vocab DSpark Markov top-1 partial kernel (TF_DSV41_DRAFT_FULL_MARKOV=1), exact to markovZ/greedy.
#pragma once
#include <cstdint>

namespace dsv41_ds_mk {

constexpr int NT = 256;
constexpr int SMEM_RANK = 512;
constexpr int NONE_ID = -1;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Order-preserving IEEE-754 float key: NaN -> 0, -inf -> 0x007FFFFF, -0.0 == +0.0 -> 0x80000000.
__device__ __forceinline__ uint32_t fkey(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Strict total order: higher value wins, ties go to lower global token id, NONE_ID always loses.
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) {
    if (ia == NONE_ID) return false;
    if (ib == NONE_ID) return true;
    const uint32_t ka = fkey(va);
    const uint32_t kb = fkey(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

}  // namespace dsv41_ds_mk

extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_top1_part(const float* __restrict__ base_row,
                          const uint16_t* __restrict__ w1,
                          const uint16_t* __restrict__ w2,
                          int prev,
                          int local_v,
                          int vocab_lo,
                          int rank,
                          float* __restrict__ part_val,
                          int* __restrict__ part_id) {
    __shared__ float s_w1[dsv41_ds_mk::SMEM_RANK];
    __shared__ float s_val[dsv41_ds_mk::NT];
    __shared__ int s_id[dsv41_ds_mk::NT];

    const int tid = threadIdx.x;
    const uint16_t* w1_prev = w1 + static_cast<long long>(prev) * rank;
    const bool use_smem = (rank <= dsv41_ds_mk::SMEM_RANK);
    if (use_smem) {
        for (int r = tid; r < rank; r += dsv41_ds_mk::NT) {
            s_w1[r] = dsv41_ds_mk::bf16_to_f32(w1_prev[r]);
        }
        __syncthreads();
    }

    float best_v = -INFINITY;
    int best_id = dsv41_ds_mk::NONE_ID;
    const long long stride = static_cast<long long>(gridDim.x) * dsv41_ds_mk::NT;
    for (long long j = static_cast<long long>(blockIdx.x) * dsv41_ds_mk::NT + tid; j < local_v; j += stride) {
        const int gid = vocab_lo + static_cast<int>(j);
        const uint16_t* w2_row = w2 + static_cast<long long>(gid) * rank;
        float acc = 0.0f;
        if (use_smem) {
            for (int r = 0; r < rank; ++r) {
                acc = __fadd_rn(acc, __fmul_rn(s_w1[r], dsv41_ds_mk::bf16_to_f32(w2_row[r])));
            }
        } else {
            for (int r = 0; r < rank; ++r) {
                acc = __fadd_rn(acc, __fmul_rn(dsv41_ds_mk::bf16_to_f32(w1_prev[r]), dsv41_ds_mk::bf16_to_f32(w2_row[r])));
            }
        }
        const float z = __fadd_rn(base_row[j], acc);
        if (dsv41_ds_mk::better(z, gid, best_v, best_id)) {
            best_v = z;
            best_id = gid;
        }
    }

    s_val[tid] = best_v;
    s_id[tid] = best_id;
    __syncthreads();

    for (int off = dsv41_ds_mk::NT >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = s_val[tid + off];
            const int oi = s_id[tid + off];
            if (dsv41_ds_mk::better(ov, oi, s_val[tid], s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        part_val[blockIdx.x] = s_val[0];
        part_id[blockIdx.x] = s_id[0];
    }
}
