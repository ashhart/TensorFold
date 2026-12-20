// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 15B/15C: Q2/Q4-g32 MTP drafter GEMV,
#include "common.hpp"

namespace {

constexpr int w15p_max_k = 64;

__device__ __forceinline__ float w15p_sys_load_f32(const float* p) {
    return __uint_as_float(__hip_atomic_load(
        reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}

__device__ __forceinline__ int32_t w15p_sys_load_i32(const int32_t* p) {
    return static_cast<int32_t>(__hip_atomic_load(
        reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}

__device__ __forceinline__ void w15p_sys_store_f32(float* p, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w15p_sys_store_i32(int32_t* p, int32_t v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), static_cast<uint32_t>(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w15p_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {}
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ int32_t w15p_map_id(int32_t id, const uint32_t* lut, int lut_len) {
    if (lut != nullptr && lut_len > 0 && id >= 0 && id < lut_len) return static_cast<int32_t>(lut[id]);
    return id;
}

__device__ __forceinline__ uint64_t w15p_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ bool w15p_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ uint64_t w15p_add4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}

__device__ __forceinline__ void w15p_p2p_copy_row(uint16_t* dst, const uint16_t* src, int n, int tid) {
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

__device__ __forceinline__ void w15p_wres_row(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ local_in, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int r, int nres, int dim, float max_forget, float eps) {
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr);
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        if (do_read) s_rf[tid] = sigmoid_f32(bf16_to_f32(read_logit[tid]));
    }
    __syncthreads();
    const int64_t roff = static_cast<int64_t>(r) * dim;
    const int64_t sbase = static_cast<int64_t>(r) * nres * dim;
    const uint2* own2 = reinterpret_cast<const uint2*>(buf + roff);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(local_in + roff);
    const int n4 = dim >> 2;
    uint32_t mix_bf2[8];
    float sum_sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n4) {
            const uint2 v = own2[ch];
            const uint64_t p64 = __hip_atomic_load(peer64 + ch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t a0 = w15p_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), p64);
            const float u0 = bf16_to_f32(static_cast<uint16_t>(a0));
            const float u1 = bf16_to_f32(static_cast<uint16_t>(a0 >> 16));
            const float u2 = bf16_to_f32(static_cast<uint16_t>(a0 >> 32));
            const float u3 = bf16_to_f32(static_cast<uint16_t>(a0 >> 48));
            const int c0 = ch << 2;
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            for (int s = 0; s < nres; ++s) {
                float4* sp = reinterpret_cast<float4*>(streams + sbase + static_cast<int64_t>(s) * dim + c0);
                float4 sv = *sp;
                const float rw = s_ret[s], ww = s_ww[s];
                sv.x = sv.x * rw + u0 * ww; sv.y = sv.y * rw + u1 * ww;
                sv.z = sv.z * rw + u2 * ww; sv.w = sv.w * rw + u3 * ww;
                *sp = sv;
                if (do_read) {
                    const float rf = s_rf[s];
                    ax = fmaf(rf, sv.x, ax); ay = fmaf(rf, sv.y, ay);
                    az = fmaf(rf, sv.z, az); aw = fmaf(rf, sv.w, aw);
                }
            }
            if (do_read) {
                const float r0 = bf16r(ax), r1 = bf16r(ay), r2 = bf16r(az), r3 = bf16r(aw);
                mix_bf2[2 * g] = f32_to_bf16_rn(r0) | (f32_to_bf16_rn(r1) << 16);
                mix_bf2[2 * g + 1] = f32_to_bf16_rn(r2) | (f32_to_bf16_rn(r3) << 16);
                sum_sq += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
            }
        }
    }
    if (!do_read) return;
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    uint2* dst2 = reinterpret_cast<uint2*>(norm_out + roff);
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n4) {
            const uint2 nw = nw2[ch];
            const uint32_t m0 = mix_bf2[2 * g], m1 = mix_bf2[2 * g + 1];
            const uint32_t o0 = f32_to_bf16_rn(bf16_to_f32(m0 & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu)) |
                (f32_to_bf16_rn(bf16_to_f32(m0 >> 16) * inv * bf16_to_f32(nw.x >> 16)) << 16);
            const uint32_t o1 = f32_to_bf16_rn(bf16_to_f32(m1 & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu)) |
                (f32_to_bf16_rn(bf16_to_f32(m1 >> 16) * inv * bf16_to_f32(nw.y >> 16)) << 16);
            dst2[ch] = make_uint2(o0, o1);
        }
    }
}

using w15p_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using w15p_u32x2 = uint32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float w15p_dot4_q4_u32(uint32_t w4, const float* xp) {
    // 8 nibbles packed into 1 uint32 (low nibble first), unsigned 0..15 with bias -8.
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = static_cast<float>(static_cast<int>((w4 >> (4 * i)) & 0xfu) - 8);
        acc = fmaf(q, xp[i], acc);
    }
    return acc;
}

__device__ __forceinline__ void w15p_dot16_q2_u32(uint32_t w16, const float* xp, float& dot_q, float& sum_x) {
    // 16 2-bit codes packed into 1 uint32 (LSB first), values 0..3.
    float dq = 0.0f;
    float sx = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float xv = xp[i];
        const float q = static_cast<float>((w16 >> (2 * i)) & 0x3u);
        dq = fmaf(q, xv, dq);
        sx += xv;
    }
    dot_q += dq;
    sum_x += sx;
}

}  // namespace

extern "C" {

// ============================================================================
__global__ void __launch_bounds__(128) tf_ml5_w15_q4g32_gemv_nt(
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_codes,
    const __half* __restrict__ w_scales,
    void* __restrict__ y,
    int32_t out_dtype,
    int32_t rows,
    int32_t N,
    int32_t K) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave;
    const int ng = K >> 5;

    __shared__ float sh_x[1024];  // 32 groups * 32 floats = 4 KB
    const uint16_t* xr = x + static_cast<int64_t>(r) * K;
    const uint4* w_row = (n < N) ? (w_codes + static_cast<int64_t>(n) * ng) : nullptr;
    const __half* sc_row = (n < N) ? (w_scales + static_cast<int64_t>(n) * ng) : nullptr;

    float acc = 0.0f;
    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int g_rem = min(32, ng - g0);
        const int elems = g_rem << 5;
        const int k0 = g0 << 5;
        for (int i = tid; i < elems; i += 128) {
            sh_x[i] = bf16_to_f32(xr[k0 + i]);
        }
        __syncthreads();

        if (n < N && lane < g_rem) {
            const int g = g0 + lane;
            const w15p_u32x4 pk = __builtin_nontemporal_load(reinterpret_cast<const w15p_u32x4*>(w_row + g));
            const uint16_t sc_bits = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(sc_row + g));
            const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));
            const float* xp = sh_x + (lane << 5);
            float gsum = w15p_dot4_q4_u32(pk[0], xp);
            gsum += w15p_dot4_q4_u32(pk[1], xp + 8);
            gsum += w15p_dot4_q4_u32(pk[2], xp + 16);
            gsum += w15p_dot4_q4_u32(pk[3], xp + 24);
            acc = fmaf(sc, gsum, acc);
        }
        __syncthreads();
    }

    if (n < N) {
        acc = wave_reduce_sum(acc);
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(r) * N + n;
            if (out_dtype == 0) reinterpret_cast<float*>(y)[out_idx] = acc;
            else reinterpret_cast<uint16_t*>(y)[out_idx] = f32_to_bf16_rn(acc);
        }
    }
}

__global__ void __launch_bounds__(128) tf_ml5_w15_q2g32_gemv_nt(
    const uint16_t* __restrict__ x,
    const uint2* __restrict__ w_codes,
    const uint32_t* __restrict__ w_sz_h2,
    void* __restrict__ y,
    int32_t out_dtype,
    int32_t rows,
    int32_t N,
    int32_t K) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave;
    const int ng = K >> 5;

    __shared__ float sh_x[1024];  // 4 KB
    const uint16_t* xr = x + static_cast<int64_t>(r) * K;
    const uint2* w_row = (n < N) ? (w_codes + static_cast<int64_t>(n) * ng) : nullptr;
    const uint32_t* sz_row = (n < N) ? (w_sz_h2 + static_cast<int64_t>(n) * ng) : nullptr;

    float acc = 0.0f;
    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int g_rem = min(32, ng - g0);
        const int elems = g_rem << 5;
        const int k0 = g0 << 5;
        for (int i = tid; i < elems; i += 128) {
            sh_x[i] = bf16_to_f32(xr[k0 + i]);
        }
        __syncthreads();

        if (n < N && lane < g_rem) {
            const int g = g0 + lane;
            const w15p_u32x2 pk = __builtin_nontemporal_load(reinterpret_cast<const w15p_u32x2*>(w_row + g));
            const uint32_t sz_bits = __builtin_nontemporal_load(sz_row + g);
            const __half2 sz = *reinterpret_cast<const __half2*>(&sz_bits);
            const float sc = __low2float(sz);
            const float zp = __high2float(sz);
            const float* xp = sh_x + (lane << 5);
            float dot_q = 0.0f;
            float sum_x = 0.0f;
            w15p_dot16_q2_u32(pk[0], xp, dot_q, sum_x);
            w15p_dot16_q2_u32(pk[1], xp + 16, dot_q, sum_x);
            acc = fmaf(sc, dot_q, fmaf(zp, sum_x, acc));
        }
        __syncthreads();
    }

    if (n < N) {
        acc = wave_reduce_sum(acc);
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(r) * N + n;
            if (out_dtype == 0) reinterpret_cast<float*>(y)[out_idx] = acc;
            else reinterpret_cast<uint16_t*>(y)[out_idx] = f32_to_bf16_rn(acc);
        }
    }
}

// ============================================================================
__global__ void __launch_bounds__(128) tf_ml5_w15_p2p_draft_step_merge_v2(
    const float* __restrict__ local_vals, const int32_t* __restrict__ local_ids,
    const uint32_t* __restrict__ draft_lut,
    float* __restrict__ peer_in_vals, int32_t* __restrict__ peer_in_ids,
    float* __restrict__ local_in_vals, int32_t* __restrict__ local_in_ids,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ d_step_meta,
    int32_t* __restrict__ out_draft_ids, int32_t* __restrict__ verify_ids,
    float* __restrict__ out_merged_vals, int32_t* __restrict__ out_merged_ids,
    float* __restrict__ out_draft_conf,
    int32_t step_idx, int32_t k_per_rank, int32_t lut_len, int32_t stochastic) {
    const int tid = threadIdx.x;
    int k = k_per_rank;
    if (k < 1) k = 1;
    if (k > w15p_max_k) k = w15p_max_k;
    const int ntotal = 2 * k;

    if (stochastic == 0) {
        const int send_k = (k >= 2) ? 2 : 1;
        if (tid < send_k) {
            const float v = local_vals[tid];
            const int32_t gid = w15p_map_id(local_ids[tid], draft_lut, lut_len);
            w15p_sys_store_f32(peer_in_vals + tid, v);
            w15p_sys_store_i32(peer_in_ids + tid, gid);
        }
        asm volatile("s_wait_storecnt 0" ::: "memory");
        __syncthreads();
        if (tid == 0) w15p_p2p_barrier(remote_flag, local_flag, local_seq);
        __syncthreads();
        if (tid == 0) {
            float best_v = -INFINITY, second_v = -INFINITY;
            int32_t best_id = -1;
            auto consider = [&](float cand_v, int32_t cand_id) {
                if (cand_id < 0) return;
                if (best_id < 0 || w15p_better(cand_v, cand_id, best_v, best_id)) {
                    if (best_id >= 0 && best_v > second_v) second_v = best_v;
                    best_v = cand_v;
                    best_id = cand_id;
                } else if (cand_v > second_v) {
                    second_v = cand_v;
                }
            };
            for (int i = 0; i < send_k; ++i) {
                consider(local_vals[i], w15p_map_id(local_ids[i], draft_lut, lut_len));
                consider(w15p_sys_load_f32(local_in_vals + i), w15p_sys_load_i32(local_in_ids + i));
            }
            const int32_t tok = (best_id >= 0) ? best_id : 0;
            d_step_meta[0] = tok;
            d_step_meta[1] = d_step_meta[1] + 1;
            d_step_meta[2] = d_step_meta[2] + 1;
            out_draft_ids[step_idx] = tok;
            if (verify_ids != nullptr) verify_ids[1 + step_idx] = tok;
            if (out_draft_conf != nullptr) {
                out_draft_conf[step_idx] = isfinite(second_v) ? (best_v - second_v) : 10.0f;
            }
        }
        return;
    }

    __shared__ float sh_val[128];
    __shared__ int32_t sh_id[128];
    __shared__ float sh_prob[128];
    __shared__ int32_t s_nvalid;
    if (tid == 0) s_nvalid = 0;
    if (tid < k) {
        const float v = local_vals[tid];
        const int32_t gid = w15p_map_id(local_ids[tid], draft_lut, lut_len);
        w15p_sys_store_f32(peer_in_vals + tid, v);
        w15p_sys_store_i32(peer_in_ids + tid, gid);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w15p_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();

    float v = -INFINITY;
    int32_t id = -1;
    bool valid = false;
    if (tid < k) {
        v = local_vals[tid];
        id = w15p_map_id(local_ids[tid], draft_lut, lut_len);
        valid = (id >= 0) && isfinite(v);
    } else if (tid < ntotal) {
        const int j = tid - k;
        v = w15p_sys_load_f32(local_in_vals + j);
        id = w15p_sys_load_i32(local_in_ids + j);
        valid = (id >= 0) && isfinite(v);
    }
    if (!valid) { v = -INFINITY; id = -1; }
    sh_val[tid] = v;
    sh_id[tid] = id;
    if (valid) atomicAdd(&s_nvalid, 1);
    __syncthreads();

    for (int size = 2; size <= 128; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int ixj = tid ^ stride;
            if (ixj > tid) {
                const float va = sh_val[tid], vb = sh_val[ixj];
                const int32_t ia = sh_id[tid], ib = sh_id[ixj];
                const bool ab = w15p_better(va, ia, vb, ib);
                const bool bb = w15p_better(vb, ib, va, ia);
                const bool asc = (tid & size) == 0;
                if (asc ? bb : ab) {
                    sh_val[tid] = vb; sh_id[tid] = ib;
                    sh_val[ixj] = va; sh_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (out_merged_vals != nullptr && out_merged_ids != nullptr) {
        const long long off = static_cast<long long>(step_idx) * 128 + tid;
        out_merged_vals[off] = sh_val[tid];
        out_merged_ids[off] = sh_id[tid];
    }
    if (tid != 0) return;

    int32_t tok = 0;
    float conf = 0.0f;
    const int nvalid = s_nvalid;
    if (nvalid > 0) {
        const float temperature = __uint_as_float(static_cast<uint32_t>(d_step_meta[5]));
        const int32_t top_k = d_step_meta[6];
        const float top_p = __uint_as_float(static_cast<uint32_t>(d_step_meta[7]));
        const float min_p = __uint_as_float(static_cast<uint32_t>(d_step_meta[8]));
        conf = (nvalid > 1 && isfinite(sh_val[1])) ? (sh_val[0] - sh_val[1]) : 10.0f;
        if (temperature <= 0.0f) {
            tok = sh_id[0];
        } else {
            int eff_k = nvalid;
            if (top_k > 0 && top_k < eff_k) eff_k = top_k;
            const float inv_t = 1.0f / temperature;
            const float max_v = sh_val[0];
            float sum_w = 0.0f;
            for (int i = 0; i < eff_k; ++i) {
                const float w = expf((sh_val[i] - max_v) * inv_t);
                sh_prob[i] = w;
                sum_w += w;
            }
            if (sum_w <= 0.0f || !isfinite(sum_w)) {
                tok = sh_id[0];
            } else {
                const float w0 = sh_prob[0];
                const float min_thresh = (min_p > 0.0f) ? (w0 / sum_w) * min_p : 0.0f;
                int keep = 0;
                float cum_p = 0.0f, kept_sum = 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    const float wi = sh_prob[i];
                    const float p = wi / sum_w;
                    if (keep > 0 && p < min_thresh) break;
                    if (keep != i) sh_id[keep] = sh_id[i];
                    sh_prob[keep] = wi;
                    kept_sum += wi;
                    cum_p += p;
                    ++keep;
                    if (top_p > 0.0f && top_p < 1.0f && cum_p >= top_p) break;
                }
                const float inv_kept = 1.0f / kept_sum;
                for (int i = 0; i < keep; ++i) sh_prob[i] *= inv_kept;
                const uint64_t seed = (static_cast<uint64_t>(static_cast<uint32_t>(d_step_meta[4])) << 32) |
                                      static_cast<uint32_t>(d_step_meta[3]);
                const uint64_t mixed = w15p_splitmix64(seed ^
                    (static_cast<uint64_t>(static_cast<uint32_t>(step_idx)) * 0x9E3779B97F4A7C15ULL));
                const float u = static_cast<float>(mixed >> 40) * (1.0f / 16777216.0f);
                tok = sh_id[keep - 1];
                float acc = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    acc += sh_prob[i];
                    if (u <= acc) { tok = sh_id[i]; break; }
                }
            }
        }
    }
    d_step_meta[0] = tok;
    d_step_meta[1] = d_step_meta[1] + 1;
    d_step_meta[2] = d_step_meta[2] + 1;
    out_draft_ids[step_idx] = tok;
    if (verify_ids != nullptr) verify_ids[1 + step_idx] = tok;
    if (out_draft_conf != nullptr) out_draft_conf[step_idx] = conf;
}

// ============================================================================
__global__ void __launch_bounds__(256) tf_ml5_w15_p2p_ar_wres_exact(
    const uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    const int32_t* __restrict__ d_actual_rows,
    int32_t max_rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int bx = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x), tid = threadIdx.x;
    const int lim = min((d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows, max_rows);
    if (bx >= lim || nres <= 0 || nres > 8 || dim > 4096) return;
    for (int r = bx; r < lim; r += gx) {
        const int64_t roff = static_cast<int64_t>(r) * dim;
        w15p_p2p_copy_row(peer_in + roff, buf + roff, dim, tid);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    const int foff = (bx + 1) * 16;  // 64B cache-line padded per block (zero PCIe false sharing).
    if (tid == 0) w15p_p2p_barrier(remote_flag + foff, local_flag + foff, local_seq + foff);
    __syncthreads();
    for (int r = bx; r < lim; r += gx) {
        w15p_wres_row(buf, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                      r, nres, dim, max_forget, eps);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_w15_p2p_ar_pair_wres_exact(
    const uint16_t* __restrict__ buf_a, int32_t max_rows, int32_t dim,
    uint16_t* __restrict__ buf_b, int32_t lat,
    uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    const int32_t* __restrict__ d_actual_rows,
    int32_t nres, float max_forget, float eps) {
    const int bx = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x), tid = threadIdx.x;
    const int lim = min((d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows, max_rows);
    if (bx >= lim || nres <= 0 || nres > 8 || dim > 4096) return;
    const int64_t base_b = static_cast<int64_t>(max_rows) * dim;
    for (int r = bx; r < lim; r += gx) {
        const int64_t a_off = static_cast<int64_t>(r) * dim;
        const int64_t b_off = static_cast<int64_t>(r) * lat;
        w15p_p2p_copy_row(peer_in + a_off, buf_a + a_off, dim, tid);
        w15p_p2p_copy_row(peer_in + base_b + b_off, buf_b + b_off, lat, tid);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    const int foff = (bx + 1) * 16;
    if (tid == 0) w15p_p2p_barrier(remote_flag + foff, local_flag + foff, local_seq + foff);
    __syncthreads();
    const int lat4 = lat >> 2;
    for (int r = bx; r < lim; r += gx) {
        const int64_t b_off = static_cast<int64_t>(r) * lat;
        uint2* d2 = reinterpret_cast<uint2*>(buf_b + b_off);
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(local_in + base_b + b_off);
        for (int i = tid; i < lat4; i += 256) {
            const uint2 v = d2[i];
            const uint64_t p = __hip_atomic_load(p64 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t s = w15p_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), p);
            d2[i] = make_uint2(static_cast<uint32_t>(s), static_cast<uint32_t>(s >> 32));
        }
        w15p_wres_row(buf_a, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                      r, nres, dim, max_forget, eps);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_w15_p2p_ar_bf16_exact(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    const int32_t* __restrict__ d_actual_rows, int32_t max_rows, int32_t cols) {
    const int bx = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x), tid = threadIdx.x;
    const int lim = min((d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows, max_rows);
    if (bx >= lim || cols <= 0) return;
    for (int r = bx; r < lim; r += gx) {
        const int64_t roff = static_cast<int64_t>(r) * cols;
        w15p_p2p_copy_row(peer_in + roff, buf + roff, cols, tid);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    const int foff = (bx + 1) * 16;
    if (tid == 0) w15p_p2p_barrier(remote_flag + foff, local_flag + foff, local_seq + foff);
    __syncthreads();
    const int c4 = cols >> 2;
    for (int r = bx; r < lim; r += gx) {
        const int64_t roff = static_cast<int64_t>(r) * cols;
        uint2* d2 = reinterpret_cast<uint2*>(buf + roff);
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(local_in + roff);
        for (int i = tid; i < c4; i += 256) {
            const uint2 v = d2[i];
            const uint64_t p = __hip_atomic_load(p64 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t s = w15p_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), p);
            d2[i] = make_uint2(static_cast<uint32_t>(s), static_cast<uint32_t>(s >> 32));
        }
        for (int i = (c4 << 2) + tid; i < cols; i += 256) {
            const uint16_t a = buf[roff + i];
            const uint16_t b = __hip_atomic_load(local_in + roff + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            buf[roff + i] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
        }
    }
}

}  // extern "C"
