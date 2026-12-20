// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 12 tiny-sort & masked MoE reduce (gfx1201, 0 spills).
#include "exl3_common.hpp"

__device__ __forceinline__ int32_t w12_wave_excl_scan(int32_t v, int lane) {
    int32_t x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up(x, d);
        if (lane >= d) x += up;
    }
    return x - v;
}

extern "C" {

// Parallel 128-thread LDS-atomic MoE bucket sort (E <= 128, any total_pairs; ~1.5 us vs 30 us).
__global__ void __launch_bounds__(128) tf_ml5_w12_moe_bucket_sort_small(
    const int32_t* __restrict__ top_ids, const uint64_t* __restrict__ trellis_ptrs,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ active_experts,
    int32_t* __restrict__ n_active, int32_t total_pairs, int32_t E) {
    __shared__ int32_t sh_cnt[128], sh_off[128], w_ctot[4], w_atot[4];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    sh_cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 128) {
        const int32_t e = top_ids[p];
        if (e >= 0 && e < E && trellis_ptrs[e] != 0) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();
    const int32_t c = (tid < E) ? sh_cnt[tid] : 0;
    const int32_t act = (c > 0) ? 1 : 0;
    const int32_t c_w = w12_wave_excl_scan(c, lane);
    const int32_t a_w = w12_wave_excl_scan(act, lane);
    if (lane == 31) {
        w_ctot[w] = c_w + c;
        w_atot[w] = a_w + act;
    }
    __syncthreads();
    int32_t c_base = 0, a_base = 0;
    if (w > 0) { c_base += w_ctot[0]; a_base += w_atot[0]; }
    if (w > 1) { c_base += w_ctot[1]; a_base += w_atot[1]; }
    if (w > 2) { c_base += w_ctot[2]; a_base += w_atot[2]; }
    const int32_t off = c_base + c_w;
    const int32_t aidx = a_base + a_w;
    if (tid < E) {
        expert_counts[tid] = c;
        expert_offsets[tid] = off;
        sh_off[tid] = off;
        if (c > 0) active_experts[aidx] = tid;
    }
    if (tid == 0) *n_active = w_atot[0] + w_atot[1] + w_atot[2] + w_atot[3];
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 128) {
        const int32_t e = top_ids[p];
        if (e >= 0 && e < E && trellis_ptrs[e] != 0) {
            const int32_t dst = atomicAdd(&sh_off[e], 1);
            sorted_pairs[dst] = p;
        }
    }
}

// Vectorized float4->bf16x4 MoE partial reduction skipping non-local experts (exact d_actual_rows + d_skip_flag).
__global__ void __launch_bounds__(256) tf_ml5_w12_reduce_f32_to_bf16_masked(
    const float* __restrict__ partials, uint16_t* __restrict__ out,
    const int32_t* __restrict__ top_ids, const uint64_t* __restrict__ trellis_ptrs,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t topk, int32_t split_k, int32_t dim, int32_t E) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return;
    const int32_t eff_rows = (d_actual_rows != nullptr)
        ? min(rows, max(1, static_cast<int32_t>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))))
        : rows;
    const int32_t dim4 = dim >> 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(eff_rows) * dim4;
    if (idx >= tot) return;
    const int32_t r = static_cast<int32_t>(idx / dim4);
    const int32_t c4 = static_cast<int32_t>(idx - static_cast<int64_t>(r) * dim4);
    const int32_t* ids_r = top_ids + static_cast<int64_t>(r) * topk;
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t k = 0; k < topk; ++k) {
        const int32_t e = ids_r[k];
        if (e < 0 || e >= E || trellis_ptrs[e] == 0) continue;
        const int64_t base = (static_cast<int64_t>(r) * topk + k) * split_k;
        for (int32_t ks = 0; ks < split_k; ++ks) {
            const float4 v = p4[(base + ks) * dim4 + c4];
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
    }
    const uint32_t w0 = static_cast<uint32_t>(f32_to_bf16_rn(s0)) | (static_cast<uint32_t>(f32_to_bf16_rn(s1)) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f32_to_bf16_rn(s2)) | (static_cast<uint32_t>(f32_to_bf16_rn(s3)) << 16);
    reinterpret_cast<uint2*>(out)[idx] = make_uint2(w0, w1);
}

}  // extern "C"
