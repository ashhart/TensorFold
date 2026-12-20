// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 12 P2P batch + multi4 r8 HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;

__device__ __forceinline__ uint64_t w12_add4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}
__device__ __forceinline__ uint64_t w12_ld64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w12_p2p_copy(uint16_t* dst, const uint16_t* src, int64_t n, int tid) {
    const int64_t stride = blockDim.x, n8 = n >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst);
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 v = s4[i];
        __hip_atomic_store(d64 + 2 * i, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(d64 + 2 * i + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride)
        __hip_atomic_store(dst + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w12_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w12_sum_inplace(uint16_t* dst, const uint16_t* peer, int64_t n, int tid) {
    const int64_t stride = blockDim.x, n8 = n >> 3;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(peer);
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 v = d4[i];
        const uint64_t a0 = w12_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                     w12_ld64(p64 + 2 * i));
        const uint64_t a1 = w12_add4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                     w12_ld64(p64 + 2 * i + 1));
        d4[i] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32),
                           static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32));
    }
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
        const uint16_t a = dst[i];
        const uint16_t b = __hip_atomic_load(peer + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        dst[i] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}
__device__ __forceinline__ void w12_wres_body_m16(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ local_in, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int rows, int nres, int dim, float max_forget, float eps) {
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr);
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        if (do_read) s_rf[tid] = sigmoid_f32(bf16_to_f32(read_logit[tid]));
    }
    __syncthreads();
    const int r = (warp * rows) >> 5;
    const int w0 = (32 * r + rows - 1) / rows, w1 = (32 * (r + 1) + rows - 1) / rows;
    const int trow = (warp - w0) * 32 + lane, ntrow = (w1 - w0) * 32, nch = dim >> 3;
    const int64_t roff = static_cast<int64_t>(r) * dim, sbase = static_cast<int64_t>(r) * nres * dim;
    const uint4* own4 = reinterpret_cast<const uint4*>(buf + roff);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(local_in + roff);
    uint32_t mix_bf2[32];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const uint4 v = own4[ch];
            const uint64_t a0 = w12_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                         w12_ld64(peer64 + 2 * ch));
            const uint64_t a1 = w12_add4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                         w12_ld64(peer64 + 2 * ch + 1));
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
                for (int p = 0; p < 4; ++p) {
                    const float m0 = bf16r(acc[2 * p]), m1 = bf16r(acc[2 * p + 1]);
                    mix_bf2[k * 4 + p] = f32_to_bf16_rn(m0) | (f32_to_bf16_rn(m1) << 16);
                    sum_sq += m0 * m0 + m1 * m1;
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
    for (int k = 0; k < 8; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const int c0 = ch << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t pk = mix_bf2[k * 4 + (j >> 1)];
                const uint16_t bits = static_cast<uint16_t>((j & 1) ? (pk >> 16) : (pk & 0xffffu));
                dst[c0 + j] = f32_to_bf16_rn(bf16_to_f32(bits) * inv * bf16_to_f32(norm_w[c0 + j]));
            }
        }
    }
}
__device__ __forceinline__ void w12_multi4_r8_body(
    const __half* xh0, const uint32_t* T0, const __half* svh0, void* y0,
    const __half* xh1, const uint32_t* T1, const __half* svh1, void* y1,
    const __half* xh2, const uint32_t* T2, const __half* svh2, void* y2,
    const __half* xh3, const uint32_t* T3, const __half* svh3, void* y3,
    float* partials, uint32_t* done_cnt, int nb0, int nb1, int nb2, int nb3, int rows, int K, int split_k,
    uint32_t* sh_stage, uint4* sh_x, uint32_t* s_prev) {
    constexpr int TW = 48;
    const int bi = blockIdx.x, sk = blockIdx.y, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total || rows <= 0 || rows > 8) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    const int Np = nbp * 128;
    const long long stride_k = static_cast<long long>(nbp) * 384;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * 384;
    uint32_t* st = sh_stage + wave * (8 * TW);
    const float sc = kMul24Scale * kHadScale * 0.25f;
    auto do_tile = [&](int r0, int mr) {
        f32x8 acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        if (ktn > 0) {
            const int ar = min(lane >> 1, mr - 1);
            ml5_mul24::strip_rows_part_x4<12, 4, 8, 0>(tiles, stride_k, kt0, ktn,
                reinterpret_cast<const _Float16*>(xh) + static_cast<size_t>(r0 + ar) * K, mr,
                st, sh_x + wave * 32, lane, acc);
        }
        __syncthreads();
        float* red = reinterpret_cast<float*>(sh_stage);
        for (int w = 0; w < 4; ++w) {
            if (wave == w) {
#pragma unroll
                for (int t = 0; t < 8; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int rr = 2 * i + (lane >> 4);
                        if (rr < mr) {
                            const int idx = rr * 128 + t * 16 + (lane & 15);
                            if (w == 0) red[idx] = acc[t][i]; else red[idx] += acc[t][i];
                        }
                    }
            }
            __syncthreads();
        }
        if (split_k == 1) {
            for (int r = wave; r < mr; r += 4) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, 1, static_cast<long long>(r0 + r) * Np + col, v);
            }
        } else {
            for (int r = wave; r < mr; r += 4) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                *reinterpret_cast<float4*>(partials +
                    ((static_cast<long long>(bi) * split_k + sk) * rows + (r0 + r)) * 128 + 4 * lane) = u;
            }
        }
        __syncthreads();
    };
    do_tile(0, min(4, rows));
    if (rows > 4) do_tile(4, rows - 4);
    if (split_k == 1) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[bi], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[bi], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll 1
    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int mr = min(4, rows - r0);
        for (int r = wave; r < mr; r += 4) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    ((static_cast<long long>(bi) * split_k + s) * rows + (r0 + r)) * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, 1, static_cast<long long>(r0 + r) * Np + col, v);
        }
    }
}
}  // namespace

extern "C" {
__global__ void __launch_bounds__(1024) tf_ml5_w12_p2p_ar_wres_m16(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ remote_buf, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    if (rows <= 0 || rows > 16 || dim <= 0 || (dim & 7) != 0 || dim > 4096 || nres <= 0 || nres > 8) return;
    const int tid = threadIdx.x;
    w12_p2p_copy(remote_buf, buf, static_cast<int64_t>(rows) * dim, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w12_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w12_wres_body_m16(buf, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                      rows, nres, dim, max_forget, eps);
}
__global__ void __launch_bounds__(1024) tf_ml5_w12_p2p_ar_pair_wres_m16(
    uint16_t* __restrict__ buf_a, int32_t rows, int32_t dim, uint16_t* __restrict__ buf_b, int32_t n_b,
    uint16_t* __restrict__ remote_buf, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t nres, float max_forget, float eps) {
    if (rows <= 0 || rows > 16 || dim <= 0 || (dim & 7) != 0 || dim > 4096 ||
        nres <= 0 || nres > 8 || n_b < 0) return;
    const int tid = threadIdx.x;
    const int64_t na = static_cast<int64_t>(rows) * dim, ob = (na + 7) & ~7LL;
    w12_p2p_copy(remote_buf, buf_a, na, tid);
    w12_p2p_copy(remote_buf + ob, buf_b, n_b, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w12_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w12_sum_inplace(buf_b, local_in + ob, n_b, tid);
    w12_wres_body_m16(buf_a, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                      rows, nres, dim, max_forget, eps);
}
__global__ void __launch_bounds__(128) tf_ml5_w12_dense_multi4_r8_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ __align__(16) uint4 sh_x[4][32];
    __shared__ uint32_t s_prev;
    w12_multi4_r8_body(xh0, T0, svh0, y0, xh1, T1, svh1, y1, xh2, T2, svh2, y2, xh3, T3, svh3, y3,
                       partials, done_cnt, nb0, nb1, nb2, nb3, rows, K, split_k,
                       &sh_stage[0][0], &sh_x[0][0], &s_prev);
}
}  // extern "C"
