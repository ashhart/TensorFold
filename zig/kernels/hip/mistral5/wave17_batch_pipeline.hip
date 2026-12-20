// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 17B/37F: multi-row Q2/Q4 GEMM & fast batched P2P draft merge.
#include "common.hpp"

namespace {

constexpr int w17_max_k = 64;
constexpr int w17_max_b = 16;

__device__ __forceinline__ void w17_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}

template <int CTRL>
__device__ __forceinline__ float w17_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w17_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w17_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w17_wave_sum(float v) {
    v += w17_dpp_f<0xb1>(v);
    v += w17_dpp_f<0x4e>(v);
    v += w17_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w17_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w17_permx16_f(v);
}

// Relaxed system loads: safe after w17_p2p_barrier()'s ACQUIRE fence (0 redundant global_inv).
__device__ __forceinline__ float w17_sys_load_f32(const float* p) {
    return __uint_as_float(__hip_atomic_load(
        reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}
__device__ __forceinline__ int32_t w17_sys_load_i32(const int32_t* p) {
    return static_cast<int32_t>(__hip_atomic_load(
        reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}
__device__ __forceinline__ void w17_sys_store_f32(float* p, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w17_sys_store_i32(int32_t* p, int32_t v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), static_cast<uint32_t>(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w17_sys_store_u64(void* p, uint32_t lo, uint32_t hi) {
    const uint64_t v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    __hip_atomic_store(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w17_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {}
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ int32_t w17_map_id(int32_t id, const uint32_t* lut, int lut_len) {
    if (lut != nullptr && lut_len > 0 && id >= 0 && id < lut_len) return static_cast<int32_t>(lut[id]);
    return id;
}

__device__ __forceinline__ uint64_t w17_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ bool w17_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float w17_dot4_q4_bf16(uint32_t w4, const uint16_t* xp) {
    const uint4 xv = *reinterpret_cast<const uint4*>(xp);
    float acc = static_cast<float>(static_cast<int>(w4 & 0xfu) - 8) * bf16_to_f32(static_cast<uint16_t>(xv.x));
    acc = fmaf(static_cast<float>(static_cast<int>((w4 >> 4) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)), acc);
    acc = fmaf(static_cast<float>(static_cast<int>((w4 >> 8) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.y)), acc);
    acc = fmaf(static_cast<float>(static_cast<int>((w4 >> 12) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)), acc);
    acc = fmaf(static_cast<float>(static_cast<int>((w4 >> 16) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.z)), acc);
    acc = fmaf(static_cast<float>(static_cast<int>((w4 >> 20) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.z >> 16)), acc);
    acc = fmaf(static_cast<float>(static_cast<int>((w4 >> 24) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.w)), acc);
    return fmaf(static_cast<float>(static_cast<int>((w4 >> 28) & 0xfu) - 8), bf16_to_f32(static_cast<uint16_t>(xv.w >> 16)), acc);
}

__device__ __forceinline__ void w17_dot16_q2_bf16(uint32_t w16, const uint16_t* xp, float& dot_q, float& sum_x) {
    float dq = 0.0f, sx = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xp + p * 8);
        const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
        const int sh = p * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_to_f32(static_cast<uint16_t>(ws[j]));
            const float x1 = bf16_to_f32(static_cast<uint16_t>(ws[j] >> 16));
            dq = fmaf(static_cast<float>((w16 >> (sh + 4 * j)) & 0x3u), x0, dq);
            dq = fmaf(static_cast<float>((w16 >> (sh + 4 * j + 2)) & 0x3u), x1, dq);
            sx += x0 + x1;
        }
    }
    dot_q += dq;
    sum_x += sx;
}

}  // namespace

extern "C" {

// Multi-row (rows=2..16) Q4-g32 fallback GEMM (0 ds_bpermute, 0 sub16B_NT).
__global__ void __launch_bounds__(128) tf_ml5_w17_q4g32_gemm_mr16(
    const uint16_t* __restrict__ x, const uint4* __restrict__ w_codes, const __half* __restrict__ w_scales,
    void* __restrict__ y, int32_t out_dtype, int32_t rows, int32_t N, int32_t K) {
    if (rows <= 0 || rows > w17_max_b) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave;
    const int ng = K >> 5;
    const int grp_l = lane >> 1, half_l = lane & 1;

    __shared__ __align__(16) uint16_t sh_x[w17_max_b][512];
    const uint4* w_row = (n < N) ? (w_codes + static_cast<int64_t>(n) * ng) : nullptr;
    const __half* sc_row = (n < N) ? (w_scales + static_cast<int64_t>(n) * ng) : nullptr;

    float acc[w17_max_b];
#pragma unroll
    for (int r = 0; r < w17_max_b; ++r) acc[r] = 0.0f;

    for (int g0 = 0; g0 < ng; g0 += 16) {
        const int g_rem = min(16, ng - g0);
        const int cols8 = g_rem << 2;
        const int k0 = g0 << 5;
        for (int r = 0; r < rows; ++r) {
            if (tid < cols8) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * K + k0 + tid * 8);
                *reinterpret_cast<uint4*>(sh_x[r] + tid * 8) = xv;
            }
        }
        w17_lds_barrier();

        if (n < N && grp_l < g_rem) {
            const int g = g0 + grp_l;
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row + g);
            const uint2 pk = *reinterpret_cast<const uint2*>(w32 + half_l * 2);
            const float sc = __half2float(sc_row[g]);
            const int col_off = (grp_l << 5) + (half_l << 4);
#pragma unroll
            for (int r = 0; r < w17_max_b; ++r) {
                if (r < rows) {
                    const uint16_t* xp = sh_x[r] + col_off;
                    const float gsum = w17_dot4_q4_bf16(pk.x, xp) + w17_dot4_q4_bf16(pk.y, xp + 8);
                    acc[r] = fmaf(sc, gsum, acc[r]);
                }
            }
        }
        w17_lds_barrier();
    }

    if (n < N) {
#pragma unroll
        for (int r = 0; r < w17_max_b; ++r) {
            if (r < rows) {
                const float tot = w17_wave_sum(acc[r]);
                if (lane == 0) {
                    const int64_t oidx = static_cast<int64_t>(r) * N + n;
                    if (out_dtype == 0) reinterpret_cast<float*>(y)[oidx] = tot;
                    else reinterpret_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(tot);
                }
            }
        }
    }
}

// Multi-row (rows=2..16) Q2-g32 fallback GEMM (0 ds_bpermute, 0 sub16B_NT).
__global__ void __launch_bounds__(128) tf_ml5_w17_q2g32_gemm_mr16(
    const uint16_t* __restrict__ x, const uint2* __restrict__ w_codes, const uint32_t* __restrict__ w_sz_h2,
    void* __restrict__ y, int32_t out_dtype, int32_t rows, int32_t N, int32_t K) {
    if (rows <= 0 || rows > w17_max_b) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave;
    const int ng = K >> 5;
    const int grp_l = lane >> 1, half_l = lane & 1;

    __shared__ __align__(16) uint16_t sh_x[w17_max_b][512];
    const uint2* w_row = (n < N) ? (w_codes + static_cast<int64_t>(n) * ng) : nullptr;
    const uint32_t* sz_row = (n < N) ? (w_sz_h2 + static_cast<int64_t>(n) * ng) : nullptr;

    float acc[w17_max_b];
#pragma unroll
    for (int r = 0; r < w17_max_b; ++r) acc[r] = 0.0f;

    for (int g0 = 0; g0 < ng; g0 += 16) {
        const int g_rem = min(16, ng - g0);
        const int cols8 = g_rem << 2;
        const int k0 = g0 << 5;
        for (int r = 0; r < rows; ++r) {
            if (tid < cols8) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * K + k0 + tid * 8);
                *reinterpret_cast<uint4*>(sh_x[r] + tid * 8) = xv;
            }
        }
        w17_lds_barrier();

        if (n < N && grp_l < g_rem) {
            const int g = g0 + grp_l;
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row + g);
            const uint32_t w16 = w32[half_l];
            const __half2 sz = __builtin_bit_cast(__half2, sz_row[g]);
            const float sc = __low2float(sz), zp = __high2float(sz);
            const int col_off = (grp_l << 5) + (half_l << 4);
#pragma unroll
            for (int r = 0; r < w17_max_b; ++r) {
                if (r < rows) {
                    float dq = 0.0f, sx = 0.0f;
                    w17_dot16_q2_bf16(w16, sh_x[r] + col_off, dq, sx);
                    acc[r] = fmaf(sc, dq, fmaf(zp, sx, acc[r]));
                }
            }
        }
        w17_lds_barrier();
    }

    if (n < N) {
#pragma unroll
        for (int r = 0; r < w17_max_b; ++r) {
            if (r < rows) {
                const float tot = w17_wave_sum(acc[r]);
                if (lane == 0) {
                    const int64_t oidx = static_cast<int64_t>(r) * N + n;
                    if (out_dtype == 0) reinterpret_cast<float*>(y)[oidx] = tot;
                    else reinterpret_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(tot);
                }
            }
        }
    }
}

// Wave 17B/37F Batched TP2 P2P draft merge: 64b P2P stores, relaxed loads, 128T parallel expf, direct verify scatter.
__global__ void __launch_bounds__(128) tf_ml5_w17_p2p_batch_draft_merge(
    const float* __restrict__ local_vals, const int32_t* __restrict__ local_ids,
    const uint32_t* __restrict__ draft_lut,
    float* __restrict__ peer_in_vals, int32_t* __restrict__ peer_in_ids,
    float* __restrict__ local_in_vals, int32_t* __restrict__ local_in_ids,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ draft_tok_ids, int32_t* __restrict__ batch_pos,
    const int32_t* __restrict__ slot_meta,
    int32_t* __restrict__ out_draft_ids, int32_t* __restrict__ verify_ids,
    float* __restrict__ out_merged_vals, int32_t* __restrict__ out_merged_ids,
    int32_t B, int32_t depth, int32_t step_idx, int32_t k_per_rank, int32_t lut_len, int32_t stochastic) {
    const int b = static_cast<int>(blockIdx.x), tid = threadIdx.x;
    if (b >= B) return;
    int k = k_per_rank;
    if (k < 1) k = 1;
    if (k > w17_max_k) k = w17_max_k;
    const int M = depth + 1;
    const bool is_last_step = (step_idx + 1 >= depth);
    const int64_t row_off = static_cast<int64_t>(b) * (stochastic ? k : 1);
    const int64_t p2p_off = static_cast<int64_t>(b) * w17_max_k;
    const float* lv = local_vals + row_off;
    const int32_t* li = local_ids + row_off;
    float* pv = peer_in_vals + p2p_off;
    int32_t* pi = peer_in_ids + p2p_off;
    float* iv = local_in_vals + p2p_off;
    int32_t* ii = local_in_ids + p2p_off;

    if (stochastic == 0) {
        if (tid == 0) {
            const float v0 = lv[0];
            const int32_t id0 = w17_map_id(li[0], draft_lut, lut_len);
            w17_sys_store_f32(pv, v0);
            w17_sys_store_i32(pi, id0);
            asm volatile("s_wait_storecnt 0" ::: "memory");
            w17_p2p_barrier(remote_flag + b, local_flag + b, local_seq + b);
            const float v1 = w17_sys_load_f32(iv);
            const int32_t id1 = w17_sys_load_i32(ii);
            const int32_t tok = w17_better(v1, id1, v0, id0) ? (id1 >= 0 ? id1 : 0) : (id0 >= 0 ? id0 : 0);
            batch_pos[b] = batch_pos[b] + 1;
            out_draft_ids[b * depth + step_idx] = tok;
            verify_ids[b * M + 1 + step_idx] = tok;
            if (!is_last_step) {
                draft_tok_ids[b] = tok;
            } else {
                for (int r = 0; r < M; ++r) draft_tok_ids[b * M + r] = (r == M - 1) ? tok : verify_ids[b * M + r];
            }
        }
        return;
    }

    __shared__ float sh_val[128], sh_prob[128], sh_wsum[4];
    __shared__ int32_t sh_id[128], s_nvalid;
    if (tid == 0) s_nvalid = 0;
    if ((k & 1) == 0) {
        if (tid < (k >> 1)) {
            const int j = tid << 1;
            w17_sys_store_u64(pv + j, __float_as_uint(lv[j]), __float_as_uint(lv[j + 1]));
            w17_sys_store_u64(pi + j, static_cast<uint32_t>(w17_map_id(li[j], draft_lut, lut_len)),
                              static_cast<uint32_t>(w17_map_id(li[j + 1], draft_lut, lut_len)));
        }
    } else if (tid < k) {
        w17_sys_store_f32(pv + tid, lv[tid]);
        w17_sys_store_i32(pi + tid, w17_map_id(li[tid], draft_lut, lut_len));
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w17_lds_barrier();
    if (tid == 0) w17_p2p_barrier(remote_flag + b, local_flag + b, local_seq + b);
    w17_lds_barrier();

    float v = -INFINITY;
    int32_t id = -1;
    bool valid = false;
    if (tid < k) {
        v = lv[tid];
        id = w17_map_id(li[tid], draft_lut, lut_len);
        valid = (id >= 0) && isfinite(v);
    } else if (tid < 2 * k) {
        const int j = tid - k;
        v = w17_sys_load_f32(iv + j);
        id = w17_sys_load_i32(ii + j);
        valid = (id >= 0) && isfinite(v);
    }
    if (!valid) { v = -INFINITY; id = -1; }
    sh_val[tid] = v;
    sh_id[tid] = id;
    if (valid) atomicAdd(&s_nvalid, 1);
    w17_lds_barrier();

    for (int size = 2; size <= 128; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int ixj = tid ^ stride;
            if (ixj > tid) {
                const float va = sh_val[tid], vb = sh_val[ixj];
                const int32_t ia = sh_id[tid], ib = sh_id[ixj];
                const bool ab = w17_better(va, ia, vb, ib);
                const bool bb = w17_better(vb, ib, va, ia);
                const bool asc = (tid & size) == 0;
                if (asc ? bb : ab) {
                    sh_val[tid] = vb; sh_id[tid] = ib;
                    sh_val[ixj] = va; sh_id[ixj] = ia;
                }
            }
            w17_lds_barrier();
        }
    }

    if (out_merged_vals != nullptr && out_merged_ids != nullptr) {
        const int64_t moff = static_cast<int64_t>(b * depth + step_idx) * 128 + tid;
        out_merged_vals[moff] = sh_val[tid];
        out_merged_ids[moff] = sh_id[tid];
    }

    // Parallel 128-thread expf + 4-wave DPP sum (eliminates 128x serial expf stall on tid==0!).
    const int nvalid = s_nvalid;
    const int32_t* sm = slot_meta + b * 8;
    const float temperature = __uint_as_float(static_cast<uint32_t>(sm[2]));
    const int32_t top_k = sm[3];
    const int eff_k = (top_k > 0 && top_k < nvalid) ? top_k : nvalid;
    float w_i = 0.0f;
    if (nvalid > 0 && temperature > 0.0f && tid < eff_k) {
        w_i = __expf((sh_val[tid] - sh_val[0]) * (1.0f / temperature));
    }
    sh_prob[tid] = w_i;
    const float ws = w17_wave_sum(w_i);
    if ((tid & 31) == 0) sh_wsum[tid >> 5] = ws;
    w17_lds_barrier();
    if (tid != 0) return;

    int32_t tok = 0;
    if (nvalid > 0) {
        const float top_p = __uint_as_float(static_cast<uint32_t>(sm[4]));
        const float min_p = __uint_as_float(static_cast<uint32_t>(sm[5]));
        if (temperature <= 0.0f) {
            tok = sh_id[0];
        } else {
            const float sum_w = (sh_wsum[0] + sh_wsum[1]) + (sh_wsum[2] + sh_wsum[3]);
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
                    sh_prob[keep] = wi;
                    kept_sum += wi;
                    cum_p += p;
                    ++keep;
                    if (top_p > 0.0f && top_p < 1.0f && cum_p >= top_p) break;
                }
                const float inv_kept = 1.0f / kept_sum;
                const uint64_t seed = (static_cast<uint64_t>(static_cast<uint32_t>(sm[1])) << 32) |
                                      static_cast<uint32_t>(sm[0]);
                const uint64_t mixed = w17_splitmix64(seed ^
                    (static_cast<uint64_t>(static_cast<uint32_t>(step_idx)) * 0x9E3779B97F4A7C15ULL));
                const float u = static_cast<float>(mixed >> 40) * (1.0f / 16777216.0f) * kept_sum;
                tok = sh_id[keep - 1];
                float acc = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    acc += sh_prob[i];
                    if (u <= acc) { tok = sh_id[i]; break; }
                }
                (void)inv_kept;
            }
        }
    }
    batch_pos[b] = batch_pos[b] + 1;
    out_draft_ids[b * depth + step_idx] = tok;
    verify_ids[b * M + 1 + step_idx] = tok;
    if (!is_last_step) {
        draft_tok_ids[b] = tok;
    } else {
        for (int r = 0; r < M; ++r) draft_tok_ids[b * M + r] = (r == M - 1) ? tok : verify_ids[b * M + r];
    }
}

}  // extern "C"
