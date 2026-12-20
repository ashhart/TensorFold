// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 14 GPU-chained MTP draft P2P merge and sampling kernel.
#include "common.hpp"

namespace {
constexpr int w14_max_k = 64;

__device__ __forceinline__ float w14_system_load_f32(const float* p) {
    const uint32_t bits = __hip_atomic_load(reinterpret_cast<const uint32_t*>(p),
                                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t w14_system_load_i32(const int32_t* p) {
    return static_cast<int32_t>(__hip_atomic_load(reinterpret_cast<const uint32_t*>(p),
                                                  __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}

__device__ __forceinline__ void w14_system_store_f32(float* p, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w14_system_store_i32(int32_t* p, int32_t v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), static_cast<uint32_t>(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w14_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ int32_t w14_map_id(int32_t id, const uint32_t* lut, int lut_len) {
    if (lut != nullptr && lut_len > 0 && id >= 0 && id < lut_len) return static_cast<int32_t>(lut[id]);
    return id;
}

__device__ __forceinline__ uint64_t w14_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ bool w14_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}
}  // namespace

extern "C" {
// One block per rank; exchanges k_per_rank (val, global_id) pairs and emits next draft token in-kernel.
__global__ void __launch_bounds__(128) tf_ml5_w14_p2p_draft_step_merge(
    const float* __restrict__ local_vals, const int32_t* __restrict__ local_ids,
    const uint32_t* __restrict__ draft_lut,
    float* __restrict__ peer_in_vals, int32_t* __restrict__ peer_in_ids,
    float* __restrict__ local_in_vals, int32_t* __restrict__ local_in_ids,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ d_step_meta,
    int32_t* __restrict__ out_draft_ids, int32_t* __restrict__ verify_ids,
    float* __restrict__ out_merged_vals, int32_t* __restrict__ out_merged_ids,
    int32_t step_idx, int32_t k_per_rank, int32_t lut_len, int32_t stochastic) {
    const int tid = threadIdx.x;
    int k = k_per_rank;
    if (k < 1) k = 1;
    if (k > w14_max_k) k = w14_max_k;
    const int ntotal = 2 * k;

    if (stochastic == 0) {
        if (tid == 0) {
            const float v = local_vals[0];
            const int32_t gid = w14_map_id(local_ids[0], draft_lut, lut_len);
            w14_system_store_f32(peer_in_vals, v);
            w14_system_store_i32(peer_in_ids, gid);
        }
        asm volatile("s_wait_storecnt 0" ::: "memory");
        __syncthreads();
        if (tid == 0) w14_p2p_barrier(remote_flag, local_flag, local_seq);
        __syncthreads();
        if (tid == 0) {
            const float v0 = local_vals[0];
            const int32_t id0 = w14_map_id(local_ids[0], draft_lut, lut_len);
            const float v1 = w14_system_load_f32(local_in_vals);
            const int32_t id1 = w14_system_load_i32(local_in_ids);
            int32_t tok = id0;
            if (v1 > v0 || (v1 == v0 && id1 < id0)) tok = id1;
            d_step_meta[0] = tok;
            d_step_meta[1] = d_step_meta[1] + 1;
            d_step_meta[2] = d_step_meta[2] + 1;
            out_draft_ids[step_idx] = tok;
            if (verify_ids != nullptr) verify_ids[1 + step_idx] = tok;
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
        const int32_t gid = w14_map_id(local_ids[tid], draft_lut, lut_len);
        w14_system_store_f32(peer_in_vals + tid, v);
        w14_system_store_i32(peer_in_ids + tid, gid);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w14_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();

    float v = -INFINITY;
    int32_t id = -1;
    bool valid = false;
    if (tid < k) {
        v = local_vals[tid];
        id = w14_map_id(local_ids[tid], draft_lut, lut_len);
        valid = (id >= 0) && isfinite(v);
    } else if (tid < ntotal) {
        const int j = tid - k;
        v = w14_system_load_f32(local_in_vals + j);
        id = w14_system_load_i32(local_in_ids + j);
        valid = (id >= 0) && isfinite(v);
    }
    if (!valid) {
        v = -INFINITY;
        id = -1;
    }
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
                const bool ab = w14_better(va, ia, vb, ib);
                const bool bb = w14_better(vb, ib, va, ia);
                const bool asc = (tid & size) == 0;
                if (asc ? bb : ab) {
                    sh_val[tid] = vb;
                    sh_id[tid] = ib;
                    sh_val[ixj] = va;
                    sh_id[ixj] = ia;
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
    const int nvalid = s_nvalid;
    if (nvalid > 0) {
        const float temperature = __uint_as_float(static_cast<uint32_t>(d_step_meta[5]));
        const int32_t top_k = d_step_meta[6];
        const float top_p = __uint_as_float(static_cast<uint32_t>(d_step_meta[7]));
        const float min_p = __uint_as_float(static_cast<uint32_t>(d_step_meta[8]));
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
                float cum_p = 0.0f;
                float kept_sum = 0.0f;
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
                const uint64_t mixed = w14_splitmix64(seed ^
                    (static_cast<uint64_t>(static_cast<uint32_t>(step_idx)) * 0x9E3779B97F4A7C15ULL));
                const float u = static_cast<float>(mixed >> 40) * (1.0f / 16777216.0f);
                tok = sh_id[keep - 1];
                float acc = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    acc += sh_prob[i];
                    if (u <= acc) {
                        tok = sh_id[i];
                        break;
                    }
                }
            }
        }
    }
    d_step_meta[0] = tok;
    d_step_meta[1] = d_step_meta[1] + 1;
    d_step_meta[2] = d_step_meta[2] + 1;
    out_draft_ids[step_idx] = tok;
    if (verify_ids != nullptr) verify_ids[1 + step_idx] = tok;
}

__device__ __forceinline__ uint64_t w14_p2p_add4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}

__device__ __forceinline__ void w14_p2p_copy_row(uint16_t* dst, const uint16_t* src, int n, int tid) {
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

__device__ __forceinline__ void w14_mb_wres_row(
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
    const int64_t roff = static_cast<int64_t>(r) * dim, sbase = static_cast<int64_t>(r) * nres * dim;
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
            const uint64_t a0 = w14_p2p_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), p64);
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

__global__ void __launch_bounds__(256) tf_ml5_w14_p2p_ar_wres_mb(
    const uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x;
    if (r >= rows || nres <= 0 || nres > 8 || dim > 4096) return;
    const int64_t roff = static_cast<int64_t>(r) * dim;
    w14_p2p_copy_row(peer_in + roff, buf + roff, dim, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w14_p2p_barrier(remote_flag + r + 1, local_flag + r + 1, local_seq + r + 1);
    __syncthreads();
    w14_mb_wres_row(buf, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                    r, nres, dim, max_forget, eps);
}

__global__ void __launch_bounds__(256) tf_ml5_w14_p2p_ar_pair_wres_mb(
    const uint16_t* __restrict__ buf_a, int32_t rows, int32_t dim, uint16_t* __restrict__ buf_b, int32_t n_b,
    uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t nres, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x;
    if (r >= rows || nres <= 0 || nres > 8 || dim > 4096) return;
    const int64_t n_a = static_cast<int64_t>(rows) * dim;
    const int lat = n_b / rows;
    const int64_t a_off = static_cast<int64_t>(r) * dim;
    const int64_t b_off = static_cast<int64_t>(r) * lat;
    w14_p2p_copy_row(peer_in + a_off, buf_a + a_off, dim, tid);
    w14_p2p_copy_row(peer_in + n_a + b_off, buf_b + b_off, lat, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w14_p2p_barrier(remote_flag + r + 1, local_flag + r + 1, local_seq + r + 1);
    __syncthreads();
    const int lat4 = lat >> 2;
    uint2* d2 = reinterpret_cast<uint2*>(buf_b + b_off);
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(local_in + n_a + b_off);
    for (int i = tid; i < lat4; i += 256) {
        const uint2 v = d2[i];
        const uint64_t p = __hip_atomic_load(p64 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t s = w14_p2p_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), p);
        d2[i] = make_uint2(static_cast<uint32_t>(s), static_cast<uint32_t>(s >> 32));
    }
    w14_mb_wres_row(buf_a, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                    r, nres, dim, max_forget, eps);
}
}  // extern "C"
