// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 6 decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;

typedef __bf16 w6_bf2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint64_t bf16x4_add_w4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}

__device__ __forceinline__ void shm_pair_barrier(uint32_t* my, const uint32_t* peer) {
    const uint32_t next_seq = __hip_atomic_load(my, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + 1u;
    __hip_atomic_store(my, next_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(peer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - next_seq) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint64_t shm_load64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void shm_store64(uint64_t* p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void shm_copy_u16(uint16_t* dst, const uint16_t* src, int64_t n, int tid, int nthr) {
    const int64_t n8 = n >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst);
    for (int64_t i = tid; i < n8; i += nthr) {
        const uint4 v = s4[i];
        shm_store64(d64 + 2 * i, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32));
        shm_store64(d64 + 2 * i + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32));
    }
    const int64_t base = n8 << 3;
    for (int64_t i = base + tid; i < n; i += nthr)
        __hip_atomic_store(dst + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w6_wres_body(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ shm_peer, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int rows, int nres, int dim, float max_forget, float eps) {
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr);
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        if (do_read) s_rf[tid] = sigmoid_f32(bf16_to_f32(read_logit[tid]));
    }
    __syncthreads();
    const int r = (warp * rows) >> 4;
    const int w0 = (16 * r + rows - 1) / rows;
    const int w1 = (16 * (r + 1) + rows - 1) / rows;
    const int trow = (warp - w0) * 32 + lane;
    const int ntrow = (w1 - w0) * 32;
    const int nch = dim >> 3;
    const int64_t roff = static_cast<int64_t>(r) * dim;
    const int64_t sbase = static_cast<int64_t>(r) * nres * dim;
    const uint4* own4 = reinterpret_cast<const uint4*>(buf + roff);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(shm_peer + roff);
    float mix[32];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const uint4 v = own4[ch];
            const uint64_t a0 = bf16x4_add_w4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                              shm_load64(peer64 + 2 * ch));
            const uint64_t a1 = bf16x4_add_w4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                              shm_load64(peer64 + 2 * ch + 1));
            float u[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u[j] = bf16_to_f32(static_cast<uint16_t>(a0 >> (16 * j)));
                u[4 + j] = bf16_to_f32(static_cast<uint16_t>(a1 >> (16 * j)));
            }
            const int c0 = ch << 3;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            auto step = [&](int s) {
                const float rw = s_ret[s], ww = s_ww[s], rf = do_read ? s_rf[s] : 0.0f;
                float4* p4 = reinterpret_cast<float4*>(streams + sbase + static_cast<int64_t>(s) * dim + c0);
                float4 a = p4[0], b = p4[1];
                a.x = a.x * rw + u[0] * ww; a.y = a.y * rw + u[1] * ww;
                a.z = a.z * rw + u[2] * ww; a.w = a.w * rw + u[3] * ww;
                b.x = b.x * rw + u[4] * ww; b.y = b.y * rw + u[5] * ww;
                b.z = b.z * rw + u[6] * ww; b.w = b.w * rw + u[7] * ww;
                p4[0] = a; p4[1] = b;
                if (do_read) {
                    acc[0] += rf * a.x; acc[1] += rf * a.y; acc[2] += rf * a.z; acc[3] += rf * a.w;
                    acc[4] += rf * b.x; acc[5] += rf * b.y; acc[6] += rf * b.z; acc[7] += rf * b.w;
                }
            };
            if (nres == 3) { step(0); step(1); step(2); }
            else for (int s = 0; s < nres; ++s) step(s);
            if (do_read) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float m = bf16r(acc[j]);
                    mix[k * 8 + j] = m;
                    sum_sq += m * m;
                }
            }
        }
    }
    if (!do_read) return;
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    __syncthreads();
    float tot = 0.0f;
    for (int w = w0; w < w1; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    uint16_t* dst = norm_out + roff;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const int c0 = ch << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dst[c0 + j] = f32_to_bf16_rn(mix[k * 8 + j] * inv * bf16_to_f32(norm_w[c0 + j]));
        }
    }
}

template <bool R4>
__device__ __forceinline__ void w6_dense_k12_sk_body(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k,
    uint32_t* sh_stage, uint4* sh_x, uint32_t* s_prev) {
    constexpr int TW = 48;
    const _Float16* xh16 = reinterpret_cast<const _Float16*>(xh);
    const int nb = blockIdx.x, sk = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nkt = K >> 4;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    uint32_t* st = sh_stage + wave * (8 * TW);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (!R4) {
        ml5_mul24::strip_1row_x4<12>(tiles, static_cast<long long>(stride_k), kt0, ktn, xh16, st, lane, acc);
    } else {
        const int ar = min(lane >> 1, rows - 1);
        ml5_mul24::strip_rows_part_x4<12, 4, 8, 0>(tiles, static_cast<long long>(stride_k), kt0, ktn,
            xh16 + static_cast<size_t>(ar) * K, rows, st, sh_x + wave * 32, lane, acc);
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w) {
            if constexpr (!R4) {
                if (lane < 16) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int idx = t * 16 + lane;
                        if (w == 0) red[idx] = acc[t][0]; else red[idx] += acc[t][0];
                    }
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int rr = 2 * i + (lane >> 4);
                        if (rr < rows) {
                            const int idx = rr * 128 + t * 16 + (lane & 15);
                            if (w == 0) red[idx] = acc[t][i]; else red[idx] += acc[t][i];
                        }
                    }
            }
        }
        __syncthreads();
    }
    const float sc = kMul24Scale * kHadScale * 0.25f;
    if (split_k == 1) {
        if constexpr (!R4) {
            if (wave == 0) {
                const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, y_dtype, col, v);
            }
        } else {
            for (int r = wave; r < rows; r += 4) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, y_dtype, static_cast<long long>(r) * N + col, v);
            }
        }
        return;
    }
    if constexpr (!R4) {
        if (wave == 0) {
            const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
            const long long poff = (static_cast<long long>(nb) * split_k + sk) * rows * 128 + 4 * lane;
            *reinterpret_cast<float4*>(partials + poff) = u;
        }
    } else {
        for (int r = wave; r < rows; r += 4) {
            const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
            *reinterpret_cast<float4*>(partials +
                ((static_cast<long long>(nb) * split_k + sk) * rows + r) * 128 + 4 * lane) = u;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if constexpr (!R4) {
        if (wave == 0) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    (static_cast<long long>(nb) * split_k + s) * rows * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, y_dtype, col, v);
        }
    } else {
        for (int r = wave; r < rows; r += 4) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    ((static_cast<long long>(nb) * split_k + s) * rows + r) * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, y_dtype, static_cast<long long>(r) * N + col, v);
        }
    }
}

__device__ __forceinline__ float dot_i8_bf16_4(uint32_t wv, uint32_t x0, uint32_t x1) {
    float d = static_cast<float>(static_cast<int8_t>(wv & 0xffu)) * bf16_to_f32(static_cast<uint16_t>(x0 & 0xffffu));
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(x0 >> 16)), d);
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(x1 & 0xffffu)), d);
    return fmaf(static_cast<float>(static_cast<int8_t>(wv >> 24)), bf16_to_f32(static_cast<uint16_t>(x1 >> 16)), d);
}

__device__ __forceinline__ float dot_i8_bf16_16(const int4 wv, uint4 xa, uint4 xb) {
    float d = dot_i8_bf16_4(wv.x, xa.x, xa.y);
    d += dot_i8_bf16_4(wv.y, xa.z, xa.w);
    d += dot_i8_bf16_4(wv.z, xb.x, xb.y);
    d += dot_i8_bf16_4(wv.w, xb.z, xb.w);
    return d;
}

template <int RM>
__device__ __forceinline__ void w6_i8w32_rows_small(
    const int4* __restrict__ wrow, const __half* __restrict__ srow, const uint4* __restrict__ x4,
    float* __restrict__ y, int n, int rows, int N, int kh, int lane) {
    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;
    for (int i = lane; i < kh; i += 32) {
        const int4 wv = wrow[i];
        const float sc = __half2float(srow[i >> 1]);
#pragma unroll
        for (int r = 0; r < RM; ++r)
            acc[r] = fmaf(sc, dot_i8_bf16_16(wv, x4[static_cast<int64_t>(r) * (kh * 2) + 2 * i],
                                                 x4[static_cast<int64_t>(r) * (kh * 2) + 2 * i + 1]), acc[r]);
    }
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const float v = wave_reduce_sum(acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r) * N + n] = v;
    }
}

__device__ __forceinline__ void w6_i8w32_rows_many(
    const int4* __restrict__ wrow, const __half* __restrict__ srow, const uint4* __restrict__ x4,
    float* __restrict__ y, int n, int rows, int N, int kh, int lane) {
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int i = lane; i < kh; i += 32) {
        const int4 wv = wrow[i];
        const float sc = __half2float(srow[i >> 1]);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < rows) {
                const int64_t xo = static_cast<int64_t>(r) * (kh * 2) + 2 * i;
                acc[r] = fmaf(sc, dot_i8_bf16_16(wv, x4[xo], x4[xo + 1]), acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < rows) {
            const float v = wave_reduce_sum(acc[r]);
            if (lane == 0) y[static_cast<int64_t>(r) * N + n] = v;
        }
    }
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_r1_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ uint32_t s_prev;
    w6_dense_k12_sk_body<false>(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, rows, N, K,
                                split_k, &sh_stage[0][0], nullptr, &s_prev);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_r4_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ __align__(16) uint4 sh_x[4][32];
    __shared__ uint32_t s_prev;
    w6_dense_k12_sk_body<true>(xh, T, stride_k, stride_nb, svh, y, partials, done_cnt, y_dtype, rows, N, K,
                               split_k, &sh_stage[0][0], &sh_x[0][0], &s_prev);
}

__global__ void __launch_bounds__(512) tf_ml5_shm_ar_wres_m4_graph(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ shm_my, const uint16_t* __restrict__ shm_peer,
    uint32_t* __restrict__ flag_my, const uint32_t* __restrict__ flag_peer, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    if (rows <= 0 || rows > 5 || dim <= 0 || (dim & 7) != 0 || dim > (rows <= 4 ? 4096 : 3072) || nres <= 0 || nres > 8) return;
    const int tid = threadIdx.x;
    shm_copy_u16(shm_my, buf, static_cast<int64_t>(rows) * dim, tid, 512);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) shm_pair_barrier(flag_my, flag_peer);
    __syncthreads();
    w6_wres_body(buf, shm_peer, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                 rows, nres, dim, max_forget, eps);
}

__global__ void __launch_bounds__(512) tf_ml5_shm_ar_pair_wres_graph(
    uint16_t* __restrict__ buf_a, int32_t rows, int32_t dim, uint16_t* __restrict__ buf_b, int32_t n_b,
    uint16_t* __restrict__ shm_my, const uint16_t* __restrict__ shm_peer, uint32_t* __restrict__ flag_my,
    const uint32_t* __restrict__ flag_peer, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t nres, float max_forget, float eps) {
    if (rows <= 0 || rows > 5 || dim <= 0 || (dim & 7) != 0 || dim > (rows <= 4 ? 4096 : 3072) || nres <= 0 || nres > 8 || n_b < 0) return;
    const int tid = threadIdx.x;
    const int64_t na = static_cast<int64_t>(rows) * dim;
    const int64_t ob = (na + 7) & ~7LL;
    shm_copy_u16(shm_my, buf_a, na, tid, 512);
    shm_copy_u16(shm_my + ob, buf_b, n_b, tid, 512);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) shm_pair_barrier(flag_my, flag_peer);
    __syncthreads();
    const int64_t nb8 = static_cast<int64_t>(n_b) >> 3;
    const uint4* srcb = reinterpret_cast<const uint4*>(buf_b);
    uint4* dstb = reinterpret_cast<uint4*>(buf_b);
    const uint64_t* peerb = reinterpret_cast<const uint64_t*>(shm_peer + ob);
    for (int64_t i = tid; i < nb8; i += 512) {
        const uint4 v = srcb[i];
        const uint64_t a0 = bf16x4_add_w4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                          shm_load64(peerb + 2 * i));
        const uint64_t a1 = bf16x4_add_w4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                          shm_load64(peerb + 2 * i + 1));
        dstb[i] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32),
                             static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32));
    }
    for (int64_t i = (nb8 << 3) + tid; i < n_b; i += 512) {
        const uint16_t a = buf_b[i];
        const uint16_t b = __hip_atomic_load(shm_peer + ob + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf_b[i] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
    w6_wres_body(buf_a, shm_peer, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                 rows, nres, dim, max_forget, eps);
}

__global__ void __launch_bounds__(128) tf_ml5_i8w32_gemv_mr_f32out_v2(
    const int8_t* __restrict__ W, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ x,
    float* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;
    const int ngroups = K >> 5;
    const int kh = K >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(W + static_cast<int64_t>(n) * K);
    const __half* srow = reinterpret_cast<const __half*>(scales) + static_cast<int64_t>(n) * ngroups;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    switch (rows) {
        case 1: w6_i8w32_rows_small<1>(wrow, srow, x4, y, n, 1, N, kh, lane); break;
        case 2: w6_i8w32_rows_small<2>(wrow, srow, x4, y, n, 2, N, kh, lane); break;
        case 3: w6_i8w32_rows_small<3>(wrow, srow, x4, y, n, 3, N, kh, lane); break;
        case 4: w6_i8w32_rows_small<4>(wrow, srow, x4, y, n, 4, N, kh, lane); break;
        default: if (rows > 4 && rows <= 16) w6_i8w32_rows_many(wrow, srow, x4, y, n, rows, N, kh, lane); break;
    }
}

__global__ void __launch_bounds__(256) tf_ml5_mtp_embed_norm_concat(
    const int8_t* __restrict__ emb_qw, const uint16_t* __restrict__ emb_sc,
    const uint16_t* __restrict__ h_in, const uint16_t* __restrict__ norm_e,
    const uint16_t* __restrict__ norm_h, uint16_t* __restrict__ concat_out,
    const int32_t* __restrict__ d_step_meta, int32_t dim, float eps) {
    if (d_step_meta[1] < 0) return;
    const int tid = threadIdx.x;
    const int tok = d_step_meta[0];
    const int8_t* qrow = emb_qw + static_cast<int64_t>(tok) * dim;
    const __half* srow = reinterpret_cast<const __half*>(emb_sc) + static_cast<int64_t>(tok) * (dim >> 5);
    const bool do_norm = (norm_e != nullptr && norm_h != nullptr);
    if (dim <= 256 * 24) {
        float er[24], hr[24];
        float se = 0.0f, sh = 0.0f;
#pragma unroll
        for (int k = 0; k < 24; ++k) {
            const int c = tid + k * 256;
            float e = 0.0f, h = 0.0f;
            if (c < dim) {
                e = bf16r(static_cast<float>(qrow[c]) * __half2float(srow[c >> 5]));
                h = bf16_to_f32(h_in[c]);
                se += e * e;
                sh += h * h;
            }
            er[k] = e; hr[k] = h;
        }
        if (!do_norm) {
#pragma unroll
            for (int k = 0; k < 24; ++k) {
                const int c = tid + k * 256;
                if (c < dim) {
                    concat_out[c] = f32_to_bf16_rn(er[k]);
                    concat_out[dim + c] = f32_to_bf16_rn(hr[k]);
                }
            }
            return;
        }
        __shared__ float wre[8], wrh[8];
        se = wave_reduce_sum(se); sh = wave_reduce_sum(sh);
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            wre[w] = se; wrh[w] = sh;
        }
        __syncthreads();
        float te = 0.0f, th = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { te += wre[w]; th += wrh[w]; }
        const float ie = rsqrtf(te / static_cast<float>(dim) + eps);
        const float ih = rsqrtf(th / static_cast<float>(dim) + eps);
#pragma unroll
        for (int k = 0; k < 24; ++k) {
            const int c = tid + k * 256;
            if (c < dim) {
                concat_out[c] = f32_to_bf16_rn(er[k] * ie * bf16_to_f32(norm_e[c]));
                concat_out[dim + c] = f32_to_bf16_rn(hr[k] * ih * bf16_to_f32(norm_h[c]));
            }
        }
        return;
    }
    float se = 0.0f, sh = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        const float e = bf16r(static_cast<float>(qrow[c]) * __half2float(srow[c >> 5]));
        const float h = bf16_to_f32(h_in[c]);
        se += e * e; sh += h * h;
    }
    if (!do_norm) {
        for (int c = tid; c < dim; c += 256) {
            const float e = bf16r(static_cast<float>(qrow[c]) * __half2float(srow[c >> 5]));
            concat_out[c] = f32_to_bf16_rn(e);
            concat_out[dim + c] = h_in[c];
        }
        return;
    }
    __shared__ float wre2[8], wrh2[8];
    se = wave_reduce_sum(se); sh = wave_reduce_sum(sh);
    if ((tid & 31) == 0) { const int w = tid >> 5; wre2[w] = se; wrh2[w] = sh; }
    __syncthreads();
    float te = 0.0f, th = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { te += wre2[w]; th += wrh2[w]; }
    const float ie = rsqrtf(te / static_cast<float>(dim) + eps);
    const float ih = rsqrtf(th / static_cast<float>(dim) + eps);
    for (int c = tid; c < dim; c += 256) {
        const float e = bf16r(static_cast<float>(qrow[c]) * __half2float(srow[c >> 5]));
        concat_out[c] = f32_to_bf16_rn(e * ie * bf16_to_f32(norm_e[c]));
        concat_out[dim + c] = f32_to_bf16_rn(bf16_to_f32(h_in[c]) * ih * bf16_to_f32(norm_h[c]));
    }
}

}  // extern "C"
