// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 16A: GPU-side adaptive spec1..7 early-exit + conditional P2P.
#include "common.hpp"

namespace {

constexpr int w16e_max_k = 64;

__device__ __forceinline__ void w16e_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
template <int CTRL>
__device__ __forceinline__ float w16e_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w16e_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w16e_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w16e_wave_sum(float v) {
    v += w16e_dpp_f<0xb1>(v);
    v += w16e_dpp_f<0x4e>(v);
    v += w16e_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w16e_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w16e_permx16_f(v);
}

__device__ __forceinline__ float w16e_sys_load_f32(const float* p) {
    return __uint_as_float(__hip_atomic_load(
        reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}
__device__ __forceinline__ int32_t w16e_sys_load_i32(const int32_t* p) {
    return static_cast<int32_t>(__hip_atomic_load(
        reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}
__device__ __forceinline__ void w16e_sys_store_f32(float* p, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w16e_sys_store_i32(int32_t* p, int32_t v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), static_cast<uint32_t>(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w16e_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {}
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ int32_t w16e_map_id(int32_t id, const uint32_t* lut, int lut_len) {
    if (lut != nullptr && lut_len > 0 && id >= 0 && id < lut_len) return static_cast<int32_t>(lut[id]);
    return id;
}
__device__ __forceinline__ bool w16e_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}
// Wave 43A: strict net-gain Stage-2 gate (min_d=3 full Stage-1 + per-step floor + decaying Stage-2 continuation).
__device__ __forceinline__ bool w16e_should_stop(
    int32_t step_idx, int32_t min_d, float thresh, float eff_thresh, float p_step, float margin, float cum_p, float s1_min) {
    if (eff_thresh <= 0.0f || (step_idx + 1) < min_d) return false;
    if (thresh > 1.0f) return margin < thresh;
    const float step_floor = exp2f(0.40f * log2f(eff_thresh));
    if ((step_idx + 1) == min_d) return (cum_p < eff_thresh) || (s1_min < step_floor);
    float decay = 1.0f;
    for (int32_t i = min_d; i < step_idx + 1; ++i) decay *= 0.86f;
    return (cum_p < eff_thresh * decay) || (p_step < 0.82f * step_floor);
}
__device__ __forceinline__ uint64_t w16e_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ uint64_t w16e_add4_bf16(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}
__device__ __forceinline__ void w16e_p2p_copy(uint16_t* dst, const uint16_t* src, int n, int tid) {
    const int n8 = n >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst);
    for (int i = tid; i < n8; i += 256) {
        const uint4 v = s4[i];
        __hip_atomic_store(d64 + 2 * i, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(d64 + 2 * i + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (int i = (n8 << 3) + tid; i < n; i += 256)
        __hip_atomic_store(dst + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w16e_p2p_add_inplace(uint16_t* dst, const uint16_t* peer_src, int n, int tid) {
    const int n4 = n >> 2;
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(peer_src);
    for (int i = tid; i < n4; i += 256) {
        const uint2 v = d2[i];
        const uint64_t p = __hip_atomic_load(p64 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t s = w16e_add4_bf16(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), p);
        d2[i] = make_uint2(static_cast<uint32_t>(s), static_cast<uint32_t>(s >> 32));
    }
    for (int i = (n4 << 2) + tid; i < n; i += 256) {
        const uint16_t b = __hip_atomic_load(peer_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        dst[i] = f32_to_bf16_rn(bf16_to_f32(dst[i]) + bf16_to_f32(b));
    }
}

}  // namespace

extern "C" {

// Per-rank top-2 + exact online softmax LSE stage 1 for TP2 p_max early-exit (skip-aware).
__global__ void __launch_bounds__(256) tf_ml5_w16_top2_f32_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    const int32_t* __restrict__ d_skip_flag, int32_t vocab_size, int32_t idx_offset) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int rb = static_cast<int>(blockIdx.x);
    if (rb >= 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sv1[8], sv2[8], slse[8];
    __shared__ int32_t si1[8], si2[8];
    const int64_t begin = static_cast<int64_t>(vocab_size) * rb / 64;
    const int64_t end = static_cast<int64_t>(vocab_size) * (rb + 1) / 64;
    float v1 = -1e30f, v2 = -1e30f, lse = 0.0f;
    int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
    for (int64_t i = begin + tid; i < end; i += 256) {
        const float v = logits[i];
        const int32_t id = static_cast<int32_t>(i);
        if (i1 == 0x7fffffff) {
            v1 = v; i1 = id; lse = 1.0f;
        } else if (w16e_better(v, id, v1, i1)) {
            lse = lse * expf(v1 - v) + 1.0f;
            v2 = v1; i2 = i1; v1 = v; i1 = id;
        } else {
            lse += expf(v - v1);
            if (w16e_better(v, id, v2, i2)) { v2 = v; i2 = id; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor(v1, off, 32), ov2 = __shfl_xor(v2, off, 32);
        const float olse = __shfl_xor(lse, off, 32);
        const int32_t oi1 = __shfl_xor(i1, off, 32), oi2 = __shfl_xor(i2, off, 32);
        if (oi1 != 0x7fffffff) {
            if (i1 == 0x7fffffff) {
                lse = olse;
            } else {
                const float mn = fmaxf(v1, ov1);
                lse = lse * expf(v1 - mn) + olse * expf(ov1 - mn);
            }
        }
        auto merge = [&](float cv, int32_t ci) {
            if (ci == 0x7fffffff || ci == i1) return;
            if (i1 == 0x7fffffff || w16e_better(cv, ci, v1, i1)) { v2 = v1; i2 = i1; v1 = cv; i1 = ci; }
            else if (ci != i2 && (i2 == 0x7fffffff || w16e_better(cv, ci, v2, i2))) { v2 = cv; i2 = ci; }
        };
        merge(ov1, oi1);
        merge(ov2, oi2);
    }
    if (lane == 0) { sv1[warp] = v1; si1[warp] = i1; sv2[warp] = v2; si2[warp] = i2; slse[warp] = lse; }
    w16e_lds_barrier();
    if (tid == 0) {
        float bv1 = -1e30f, bv2 = -1e30f, blse = 0.0f;
        int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
        auto merge = [&](float cv, int32_t ci) {
            if (ci == 0x7fffffff || ci == bi1) return;
            if (bi1 == 0x7fffffff || w16e_better(cv, ci, bv1, bi1)) { bv2 = bv1; bi2 = bi1; bv1 = cv; bi1 = ci; }
            else if (ci != bi2 && (bi2 == 0x7fffffff || w16e_better(cv, ci, bv2, bi2))) { bv2 = cv; bi2 = ci; }
        };
        for (int w = 0; w < 8; ++w) {
            if (si1[w] != 0x7fffffff) {
                if (bi1 == 0x7fffffff) {
                    blse = slse[w];
                } else {
                    const float mn = fmaxf(bv1, sv1[w]);
                    blse = blse * expf(bv1 - mn) + slse[w] * expf(sv1[w] - mn);
                }
            }
            merge(sv1[w], si1[w]);
            merge(sv2[w], si2[w]);
        }
        pvals[rb * 3 + 0] = bv1; pvals[rb * 3 + 1] = bv2; pvals[rb * 3 + 2] = blse;
        pids[rb * 2 + 0] = (bi1 == 0x7fffffff) ? -1 : (bi1 + idx_offset);
        pids[rb * 2 + 1] = (bi2 == 0x7fffffff) ? -1 : (bi2 + idx_offset);
    }
}

__global__ void __launch_bounds__(64) tf_ml5_w16_top2_f32_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ d_skip_flag, int32_t n_blocks) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sv1[2], sv2[2], slse[2];
    __shared__ int32_t si1[2], si2[2];
    float v1 = (tid < n_blocks) ? pvals[tid * 3 + 0] : -1e30f;
    int32_t i1 = (tid < n_blocks) ? pids[tid * 2 + 0] : -1;
    float v2 = (tid < n_blocks) ? pvals[tid * 3 + 1] : -1e30f;
    int32_t i2 = (tid < n_blocks) ? pids[tid * 2 + 1] : -1;
    float lse = (tid < n_blocks && i1 >= 0) ? pvals[tid * 3 + 2] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor(v1, off, 32), ov2 = __shfl_xor(v2, off, 32);
        const float olse = __shfl_xor(lse, off, 32);
        const int32_t oi1 = __shfl_xor(i1, off, 32), oi2 = __shfl_xor(i2, off, 32);
        if (oi1 >= 0) {
            if (i1 < 0) {
                lse = olse;
            } else {
                const float mn = fmaxf(v1, ov1);
                lse = lse * expf(v1 - mn) + olse * expf(ov1 - mn);
            }
        }
        auto merge = [&](float cv, int32_t ci) {
            if (ci < 0 || ci == i1) return;
            if (i1 < 0 || w16e_better(cv, ci, v1, i1)) { v2 = v1; i2 = i1; v1 = cv; i1 = ci; }
            else if (ci != i2 && (i2 < 0 || w16e_better(cv, ci, v2, i2))) { v2 = cv; i2 = ci; }
        };
        merge(ov1, oi1);
        merge(ov2, oi2);
    }
    if (lane == 0) { sv1[warp] = v1; si1[warp] = i1; sv2[warp] = v2; si2[warp] = i2; slse[warp] = lse; }
    w16e_lds_barrier();
    if (tid == 0) {
        float bv1 = -1e30f, bv2 = -1e30f, blse = 0.0f;
        int32_t bi1 = -1, bi2 = -1;
        auto merge = [&](float cv, int32_t ci) {
            if (ci < 0 || ci == bi1) return;
            if (bi1 < 0 || w16e_better(cv, ci, bv1, bi1)) { bv2 = bv1; bi2 = bi1; bv1 = cv; bi1 = ci; }
            else if (ci != bi2 && (bi2 < 0 || w16e_better(cv, ci, bv2, bi2))) { bv2 = cv; bi2 = ci; }
        };
        for (int w = 0; w < 2; ++w) {
            if (si1[w] >= 0) {
                if (bi1 < 0) {
                    blse = slse[w];
                } else {
                    const float mn = fmaxf(bv1, sv1[w]);
                    blse = blse * expf(bv1 - mn) + slse[w] * expf(sv1[w] - mn);
                }
            }
            merge(sv1[w], si1[w]);
            merge(sv2[w], si2[w]);
        }
        out_vals[0] = bv1; out_ids[0] = (bi1 >= 0) ? bi1 : 0;
        out_vals[1] = bv2; out_ids[1] = bi2;
        out_vals[2] = blse;
    }
}

// Skip-aware P2P AllReduce kernels for MTP draft chain (sync-safe when both ranks early-exit together).
__global__ void __launch_bounds__(256) tf_ml5_w16_p2p_ar_bf16_cond(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    const int32_t* __restrict__ d_skip_flag, int64_t n) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int tid = threadIdx.x;
    w16e_p2p_copy(peer_in, buf, static_cast<int>(n), tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w16e_lds_barrier();
    if (tid == 0) w16e_p2p_barrier(remote_flag, local_flag, local_seq);
    w16e_lds_barrier();
    w16e_p2p_add_inplace(buf, local_in, static_cast<int>(n), tid);
}

__global__ void __launch_bounds__(256) tf_ml5_w16_p2p_ar_pair_cond(
    uint16_t* __restrict__ buf_a, int64_t n_a, uint16_t* __restrict__ buf_b, int64_t n_b,
    uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    const int32_t* __restrict__ d_skip_flag) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int tid = threadIdx.x;
    w16e_p2p_copy(peer_in, buf_a, static_cast<int>(n_a), tid);
    w16e_p2p_copy(peer_in + n_a, buf_b, static_cast<int>(n_b), tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w16e_lds_barrier();
    if (tid == 0) w16e_p2p_barrier(remote_flag, local_flag, local_seq);
    w16e_lds_barrier();
    w16e_p2p_add_inplace(buf_a, local_in, static_cast<int>(n_a), tid);
    w16e_p2p_add_inplace(buf_b, local_in + n_a, static_cast<int>(n_b), tid);
}

// GPU-side adaptive spec1..7 early-exit P2P draft merge: bit-identical across TP2 ranks, writes d_actual_rows!
__global__ void __launch_bounds__(128) tf_ml5_w16_p2p_draft_step_merge_v3(
    const float* __restrict__ local_vals, const int32_t* __restrict__ local_ids,
    const uint32_t* __restrict__ draft_lut,
    float* __restrict__ peer_in_vals, int32_t* __restrict__ peer_in_ids,
    float* __restrict__ local_in_vals, int32_t* __restrict__ local_in_ids,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ d_step_meta, int32_t* __restrict__ d_actual_rows,
    int32_t* __restrict__ out_draft_ids, int32_t* __restrict__ verify_ids,
    float* __restrict__ out_merged_vals, int32_t* __restrict__ out_merged_ids,
    float* __restrict__ out_draft_conf,
    int32_t step_idx, int32_t max_depth, int32_t k_per_rank, int32_t lut_len, int32_t stochastic, int32_t rank_id) {
    if (d_actual_rows != nullptr && d_actual_rows[2] != 0) return;
    (void)max_depth;
    const int tid = threadIdx.x;
    int k = k_per_rank;
    if (k < 1) k = 1;
    if (k > w16e_max_k) k = w16e_max_k;
    const int ntotal = 2 * k;

    if (stochastic == 0) {
        const int send_k = (k >= 2) ? 2 : 1;
        const int send_v = (k >= 2) ? 3 : 1;
        if (tid < send_v) w16e_sys_store_f32(peer_in_vals + tid, local_vals[tid]);
        if (tid < send_k) {
            const int32_t gid = w16e_map_id(local_ids[tid], draft_lut, lut_len);
            w16e_sys_store_i32(peer_in_ids + tid, gid);
        }
        asm volatile("s_wait_storecnt 0" ::: "memory");
        w16e_lds_barrier();
        if (tid == 0) w16e_p2p_barrier(remote_flag, local_flag, local_seq);
        w16e_lds_barrier();
        if (tid == 0) {
            float best_v = -INFINITY, second_v = -INFINITY;
            int32_t best_id = -1;
            auto consider = [&](float cand_v, int32_t cand_id) {
                if (cand_id < 0 || !isfinite(cand_v) || cand_id == best_id) return;
                if (best_id < 0 || w16e_better(cand_v, cand_id, best_v, best_id)) {
                    if (best_id >= 0 && best_v > second_v) second_v = best_v;
                    best_v = cand_v;
                    best_id = cand_id;
                } else if (cand_v > second_v) {
                    second_v = cand_v;
                }
            };
            // Canonical rank-0 then rank-1 order guarantees bit-identical p_max/margin & stop decision on both GPUs.
            for (int r_ord = 0; r_ord < 2; ++r_ord) {
                const bool is_mine = (r_ord == rank_id);
                for (int i = 0; i < send_k; ++i) {
                    const float cv = is_mine ? local_vals[i] : w16e_sys_load_f32(local_in_vals + i);
                    const int32_t cid = is_mine ? w16e_map_id(local_ids[i], draft_lut, lut_len) : w16e_sys_load_i32(local_in_ids + i);
                    consider(cv, cid);
                }
            }
            const int32_t tok = (best_id >= 0) ? best_id : 0;
            const float margin = isfinite(second_v) ? (best_v - second_v) : 10.0f;
            float p_max = 1.0f;
            if (send_v >= 3 && isfinite(best_v)) {
                const float v1_r0 = (rank_id == 0) ? local_vals[0] : w16e_sys_load_f32(local_in_vals + 0);
                const float v1_r1 = (rank_id == 1) ? local_vals[0] : w16e_sys_load_f32(local_in_vals + 0);
                const float lse_r0 = (rank_id == 0) ? local_vals[2] : w16e_sys_load_f32(local_in_vals + 2);
                const float lse_r1 = (rank_id == 1) ? local_vals[2] : w16e_sys_load_f32(local_in_vals + 2);
                const float z0 = (lse_r0 > 0.0f && isfinite(v1_r0)) ? (lse_r0 * expf(v1_r0 - best_v)) : 0.0f;
                const float z1 = (lse_r1 > 0.0f && isfinite(v1_r1)) ? (lse_r1 * expf(v1_r1 - best_v)) : 0.0f;
                const float z = z0 + z1;
                p_max = (z > 0.0f && isfinite(z)) ? fminf(1.0f / z, 1.0f) : 1.0f;
            }
            const float thresh = (d_actual_rows != nullptr) ? __uint_as_float(static_cast<uint32_t>(d_actual_rows[3])) : 0.0f;
            const float prev_cum = (step_idx == 0 || d_actual_rows == nullptr)
                                       ? 1.0f
                                       : __uint_as_float(static_cast<uint32_t>(d_actual_rows[6]));
            const float prev_min = (step_idx == 0 || d_actual_rows == nullptr)
                                       ? 1.0f
                                       : __uint_as_float(static_cast<uint32_t>(d_actual_rows[7]));
            const float cum_p = prev_cum * p_max;
            const float s1_min = fminf(prev_min, p_max);
            const float conf = (thresh > 1.0f) ? margin : cum_p;
            out_draft_ids[step_idx] = tok;
            if (verify_ids != nullptr) verify_ids[1 + step_idx] = tok;
            if (out_draft_conf != nullptr) out_draft_conf[step_idx] = conf;
            bool stop_now = false;
            if (d_actual_rows != nullptr) {
                d_actual_rows[1] = step_idx + 1;
                d_actual_rows[0] = step_idx + 2;
                d_actual_rows[6] = static_cast<int32_t>(__float_as_uint(cum_p));
                d_actual_rows[7] = static_cast<int32_t>(__float_as_uint(s1_min));
                const int32_t min_d = d_actual_rows[4];
                if (w16e_should_stop(step_idx, min_d, thresh, thresh, p_max, margin, cum_p, s1_min)) {
                    d_actual_rows[2] = 1;
                    stop_now = true;
                }
            }
            d_step_meta[0] = tok;
            if (stop_now) { d_step_meta[1] = -1; d_step_meta[2] = 0; }
            else { d_step_meta[1] = d_step_meta[1] + 1; d_step_meta[2] = d_step_meta[2] + 1; }
        }
        return;
    }

    __shared__ float sh_val[128], sh_prob[128], sh_zsum[4], sh_wsum[4];
    __shared__ int32_t sh_id[128], s_nvalid;
    if (tid == 0) s_nvalid = 0;
    if (tid < k) {
        const float v = local_vals[tid];
        const int32_t gid = w16e_map_id(local_ids[tid], draft_lut, lut_len);
        w16e_sys_store_f32(peer_in_vals + tid, v);
        w16e_sys_store_i32(peer_in_ids + tid, gid);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w16e_lds_barrier();
    if (tid == 0) w16e_p2p_barrier(remote_flag, local_flag, local_seq);
    w16e_lds_barrier();

    float v = -INFINITY;
    int32_t id = -1;
    bool valid = false;
    if (tid < ntotal) {
        const bool from_r0 = (tid < k);
        const int j = from_r0 ? tid : (tid - k);
        const bool is_mine = (from_r0 == (rank_id == 0));
        v = is_mine ? local_vals[j] : w16e_sys_load_f32(local_in_vals + j);
        id = is_mine ? w16e_map_id(local_ids[j], draft_lut, lut_len) : w16e_sys_load_i32(local_in_ids + j);
        valid = (id >= 0) && isfinite(v);
    }
    if (!valid) { v = -INFINITY; id = -1; }
    sh_val[tid] = v; sh_id[tid] = id;
    if (valid) atomicAdd(&s_nvalid, 1);
    w16e_lds_barrier();

    for (int size = 2; size <= 128; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int ixj = tid ^ stride;
            if (ixj > tid) {
                const float va = sh_val[tid], vb = sh_val[ixj];
                const int32_t ia = sh_id[tid], ib = sh_id[ixj];
                const bool ab = w16e_better(va, ia, vb, ib);
                const bool bb = w16e_better(vb, ib, va, ia);
                const bool asc = (tid & size) == 0;
                if (asc ? bb : ab) { sh_val[tid] = vb; sh_id[tid] = ib; sh_val[ixj] = va; sh_id[ixj] = ia; }
            }
            w16e_lds_barrier();
        }
    }
    if (out_merged_vals != nullptr && out_merged_ids != nullptr) {
        const long long off = static_cast<long long>(step_idx) * 128 + tid;
        out_merged_vals[off] = sh_val[tid];
        out_merged_ids[off] = sh_id[tid];
    }

    // Wave 37F: 128-thread parallel __expf + 4-wave DPP sum (eliminates 128x serial expf on tid==0!).
    const int nvalid = s_nvalid;
    const float temperature = (nvalid > 0) ? __uint_as_float(static_cast<uint32_t>(d_step_meta[5])) : 0.0f;
    const int32_t top_k = (nvalid > 0) ? d_step_meta[6] : 0;
    const int eff_k = (top_k > 0 && top_k < nvalid) ? top_k : nvalid;
    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    const float max_v = sh_val[0];
    const float w_i = (nvalid > 0 && tid < nvalid) ? __expf((sh_val[tid] - max_v) * inv_t) : 0.0f;
    sh_prob[tid] = w_i;
    const float zs_w = w16e_wave_sum(w_i);
    const float ws_w = w16e_wave_sum((tid < eff_k) ? w_i : 0.0f);
    if ((tid & 31) == 0) { sh_zsum[tid >> 5] = zs_w; sh_wsum[tid >> 5] = ws_w; }
    w16e_lds_barrier();
    if (tid != 0) return;

    int32_t tok = 0;
    float conf = 0.0f;
    if (nvalid > 0) {
        const float top_p = __uint_as_float(static_cast<uint32_t>(d_step_meta[7]));
        const float min_p = __uint_as_float(static_cast<uint32_t>(d_step_meta[8]));
        const float margin = (nvalid > 1 && isfinite(sh_val[1])) ? ((max_v - sh_val[1]) * inv_t) : 10.0f;
        const float thresh_m = (d_actual_rows != nullptr) ? __uint_as_float(static_cast<uint32_t>(d_actual_rows[3])) : 0.0f;
        const float z128_t = (sh_zsum[0] + sh_zsum[1]) + (sh_zsum[2] + sh_zsum[3]);
        if (temperature <= 0.0f) {
            const float p_max = (z128_t > 0.0f && isfinite(z128_t)) ? fminf(1.0f / z128_t, 1.0f) : 1.0f;
            conf = (thresh_m > 1.0f) ? margin : p_max;
            tok = sh_id[0];
        } else {
            const float sum_w = (sh_wsum[0] + sh_wsum[1]) + (sh_wsum[2] + sh_wsum[3]);
            const float p_max_t = (z128_t > 0.0f && isfinite(z128_t)) ? fminf(1.0f / z128_t, 1.0f) : 1.0f;
            float p_tok = p_max_t;
            if (sum_w <= 0.0f || !isfinite(sum_w)) {
                tok = sh_id[0];
            } else {
                const float inv_sw = 1.0f / sum_w;
                const float min_thresh = (min_p > 0.0f) ? (sh_prob[0] * inv_sw) * min_p : 0.0f;
                int keep = 0;
                float cum_p = 0.0f, kept_sum = 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    const float wi = sh_prob[i], p = wi * inv_sw;
                    if (keep > 0 && p < min_thresh) break;
                    if (keep != i) sh_id[keep] = sh_id[i];
                    sh_prob[keep] = wi; kept_sum += wi; cum_p += p; ++keep;
                    if (top_p > 0.0f && top_p < 1.0f && cum_p >= top_p) break;
                }
                const uint64_t seed = (static_cast<uint64_t>(static_cast<uint32_t>(d_step_meta[4])) << 32) |
                                      static_cast<uint32_t>(d_step_meta[3]);
                const uint64_t mixed = w16e_splitmix64(seed ^
                    (static_cast<uint64_t>(static_cast<uint32_t>(step_idx)) * 0x9E3779B97F4A7C15ULL));
                const float u = static_cast<float>(mixed >> 40) * (1.0f / 16777216.0f) * kept_sum;
                int picked = keep - 1;
                float acc_p = 0.0f;
                for (int i = 0; i < keep; ++i) { acc_p += sh_prob[i]; if (u <= acc_p) { picked = i; break; } }
                tok = sh_id[picked];
                // Wave 43A: linear Simpson collision-entropy estimator (C2>=0.88 -> alpha>=0.93 -> cum3>=0.80).
                const float inv_ks = 1.0f / kept_sum;
                float c2 = 0.0f;
                for (int i = 0; i < keep; ++i) { const float qi = sh_prob[i] * inv_ks; c2 = fmaf(qi, qi, c2); }
                const float kappa = fminf(fmaxf(0.42f * inv_t, 0.30f), 0.80f);
                p_tok = fminf(fmaxf(1.0f - kappa * fmaxf(0.0f, 1.0f - c2), 0.35f), 0.99f);
            }
            conf = (thresh_m > 1.0f) ? margin : p_tok;
        }
    }
    out_draft_ids[step_idx] = tok;
    if (verify_ids != nullptr) verify_ids[1 + step_idx] = tok;
    float out_conf = conf;
    bool stop_now = false;
    if (d_actual_rows != nullptr) {
        const float thresh = __uint_as_float(static_cast<uint32_t>(d_actual_rows[3]));
        const float prev_cum = (step_idx == 0) ? 1.0f : __uint_as_float(static_cast<uint32_t>(d_actual_rows[6]));
        const float prev_min = (step_idx == 0) ? 1.0f : __uint_as_float(static_cast<uint32_t>(d_actual_rows[7]));
        const float cum_p = (thresh > 1.0f) ? prev_cum : (prev_cum * conf);
        const float s1_min = (thresh > 1.0f) ? prev_min : fminf(prev_min, conf);
        if (thresh <= 1.0f) out_conf = cum_p;
        d_actual_rows[1] = step_idx + 1;
        d_actual_rows[0] = step_idx + 2;
        d_actual_rows[6] = static_cast<int32_t>(__float_as_uint(cum_p));
        d_actual_rows[7] = static_cast<int32_t>(__float_as_uint(s1_min));
        const int32_t min_d = d_actual_rows[4];
        float eff_thresh = thresh;
        if (stochastic != 0 && temperature > 0.0f && thresh <= 1.0f) {
            const float stoch_base = __uint_as_float(static_cast<uint32_t>(d_actual_rows[5]));
            if (stoch_base > 0.0f && stoch_base <= 1.0f) eff_thresh = stoch_base;
        }
        if (w16e_should_stop(step_idx, min_d, thresh, eff_thresh, conf, conf, cum_p, s1_min)) {
            d_actual_rows[2] = 1;
            stop_now = true;
        }
    }
    if (out_draft_conf != nullptr) out_draft_conf[step_idx] = out_conf;
    d_step_meta[0] = tok;
    if (stop_now) { d_step_meta[1] = -1; d_step_meta[2] = 0; }
    else { d_step_meta[1] = d_step_meta[1] + 1; d_step_meta[2] = d_step_meta[2] + 1; }
}

}  // extern "C"
