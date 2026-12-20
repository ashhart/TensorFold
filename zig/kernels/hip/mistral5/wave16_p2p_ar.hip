// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 16C single-barrier M=1..8 fused P2P-VRAM AllReduce + RMSNorm.
#include "common.hpp"

namespace {

__device__ __forceinline__ void w16p_wait_stores() {
    asm volatile("s_wait_storecnt 0" ::: "memory");
}

__device__ __forceinline__ void w16p_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint64_t w16p_ld64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w16p_p2p_copy(uint16_t* dst, const uint16_t* src, int64_t n, int tid) {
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
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
        __hip_atomic_store(dst + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ uint64_t w16p_add4_bf16(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a)) + bf16_to_f32(static_cast<uint16_t>(b)));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a >> 16)) + bf16_to_f32(static_cast<uint16_t>(b >> 16)));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a >> 32)) + bf16_to_f32(static_cast<uint16_t>(b >> 32)));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a >> 48)) + bf16_to_f32(static_cast<uint16_t>(b >> 48)));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}

__device__ __forceinline__ void w16p_sum_inplace(uint16_t* dst, const uint16_t* peer, int64_t n, int tid) {
    const int64_t stride = blockDim.x, n8 = n >> 3;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(peer);
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 v = d4[i];
        const uint64_t a0 = w16p_add4_bf16(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), w16p_ld64(p64 + 2 * i));
        const uint64_t a1 = w16p_add4_bf16(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32), w16p_ld64(p64 + 2 * i + 1));
        d4[i] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32),
                           static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32));
    }
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
        const uint16_t a = dst[i];
        const uint16_t b = __hip_atomic_load(peer + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        dst[i] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}

__device__ __forceinline__ void w16p_wres_m8_body(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ local_in, float* __restrict__ streams,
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
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(local_in + roff);
    uint32_t mix_bf2[32];
    float sum_sq = 0.0f;
    const int n_iter = (nch + ntrow - 1) / ntrow;
    const float rw0 = s_ret[0], ww0 = s_ww[0], rf0 = do_read ? s_rf[0] : 0.0f;
    const float rw1 = (nres > 1) ? s_ret[1] : 0.0f, ww1 = (nres > 1) ? s_ww[1] : 0.0f, rf1 = (do_read && nres > 1) ? s_rf[1] : 0.0f;
    const float rw2 = (nres > 2) ? s_ret[2] : 0.0f, ww2 = (nres > 2) ? s_ww[2] : 0.0f, rf2 = (do_read && nres > 2) ? s_rf[2] : 0.0f;
    for (int k = 0; k < n_iter; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const uint4 v = own4[ch];
            const uint64_t p0 = w16p_ld64(peer64 + 2 * ch);
            const uint64_t p1 = w16p_ld64(peer64 + 2 * ch + 1);
            const float u0 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.x)) + bf16_to_f32(static_cast<uint16_t>(p0)));
            const float u1 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.x >> 16)) + bf16_to_f32(static_cast<uint16_t>(p0 >> 16)));
            const float u2 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.y)) + bf16_to_f32(static_cast<uint16_t>(p0 >> 32)));
            const float u3 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.y >> 16)) + bf16_to_f32(static_cast<uint16_t>(p0 >> 48)));
            const float u4 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.z)) + bf16_to_f32(static_cast<uint16_t>(p1)));
            const float u5 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.z >> 16)) + bf16_to_f32(static_cast<uint16_t>(p1 >> 16)));
            const float u6 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.w)) + bf16_to_f32(static_cast<uint16_t>(p1 >> 32)));
            const float u7 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.w >> 16)) + bf16_to_f32(static_cast<uint16_t>(p1 >> 48)));
            const int c0 = ch << 3;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            auto step_s = [&](int s, float rw, float ww, float rf) {
                float4* sp = reinterpret_cast<float4*>(streams + sbase + static_cast<int64_t>(s) * dim + c0);
                float4 sa = sp[0], sb = sp[1];
                sa.x = sa.x * rw + u0 * ww; sa.y = sa.y * rw + u1 * ww;
                sa.z = sa.z * rw + u2 * ww; sa.w = sa.w * rw + u3 * ww;
                sb.x = sb.x * rw + u4 * ww; sb.y = sb.y * rw + u5 * ww;
                sb.z = sb.z * rw + u6 * ww; sb.w = sb.w * rw + u7 * ww;
                sp[0] = sa; sp[1] = sb;
                if (do_read) {
                    a0 = fmaf(rf, sa.x, a0); a1 = fmaf(rf, sa.y, a1);
                    a2 = fmaf(rf, sa.z, a2); a3 = fmaf(rf, sa.w, a3);
                    a4 = fmaf(rf, sb.x, a4); a5 = fmaf(rf, sb.y, a5);
                    a6 = fmaf(rf, sb.z, a6); a7 = fmaf(rf, sb.w, a7);
                }
            };
            if (nres == 3) {
                step_s(0, rw0, ww0, rf0);
                step_s(1, rw1, ww1, rf1);
                step_s(2, rw2, ww2, rf2);
            } else {
                for (int s = 0; s < nres; ++s) step_s(s, s_ret[s], s_ww[s], do_read ? s_rf[s] : 0.0f);
            }
            if (do_read) {
                const float m0 = bf16r(a0), m1 = bf16r(a1), m2 = bf16r(a2), m3 = bf16r(a3);
                const float m4 = bf16r(a4), m5 = bf16r(a5), m6 = bf16r(a6), m7 = bf16r(a7);
                mix_bf2[k * 4 + 0] = f32_to_bf16_rn(m0) | (f32_to_bf16_rn(m1) << 16);
                mix_bf2[k * 4 + 1] = f32_to_bf16_rn(m2) | (f32_to_bf16_rn(m3) << 16);
                mix_bf2[k * 4 + 2] = f32_to_bf16_rn(m4) | (f32_to_bf16_rn(m5) << 16);
                mix_bf2[k * 4 + 3] = f32_to_bf16_rn(m6) | (f32_to_bf16_rn(m7) << 16);
                sum_sq += ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)) +
                          ((m4 * m4 + m5 * m5) + (m6 * m6 + m7 * m7));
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
    uint4* dst4 = reinterpret_cast<uint4*>(norm_out + roff);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    for (int k = 0; k < n_iter; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const uint4 nw = nw4[ch];
            const uint32_t m0 = mix_bf2[k * 4 + 0], m1 = mix_bf2[k * 4 + 1];
            const uint32_t m2 = mix_bf2[k * 4 + 2], m3 = mix_bf2[k * 4 + 3];
            const uint32_t o0 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m0)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.x))) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m0 >> 16)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.x >> 16))) << 16);
            const uint32_t o1 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m1)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.y))) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m1 >> 16)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.y >> 16))) << 16);
            const uint32_t o2 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m2)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.z))) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m2 >> 16)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.z >> 16))) << 16);
            const uint32_t o3 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m3)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.w))) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(m3 >> 16)) * inv * bf16_to_f32(static_cast<uint16_t>(nw.w >> 16))) << 16);
            dst4[ch] = make_uint4(o0, o1, o2, o3);
        }
    }
}

}  // namespace

extern "C" {

// Single-block (512T, 1 PCIe barrier) exact-M P2P AllReduce + WideResidual + RMSNorm for M=1..8.
__global__ void __launch_bounds__(512) tf_ml5_w16_p2p_ar_wres_m8(
    const uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    const int32_t* __restrict__ d_actual_rows,
    int32_t max_rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    int rows = (d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows;
    if (rows > max_rows) rows = max_rows;
    if (rows <= 0 || rows > 8 || dim <= 0 || (dim & 7) != 0 || dim > 4096 || nres <= 0 || nres > 8) return;
    const int tid = threadIdx.x;
    w16p_p2p_copy(peer_in, buf, static_cast<int64_t>(rows) * dim, tid);
    w16p_wait_stores();
    __syncthreads();
    if (tid == 0) w16p_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w16p_wres_m8_body(buf, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                      rows, nres, dim, max_forget, eps);
}

// Single-block (512T, 1 PCIe barrier) exact-M P2P Pair (mixer_out + latent_out) + WideResidual + RMSNorm for M=1..8.
__global__ void __launch_bounds__(512) tf_ml5_w16_p2p_ar_pair_wres_m8(
    const uint16_t* __restrict__ buf_a, int32_t max_rows, int32_t dim,
    uint16_t* __restrict__ buf_b, int32_t lat,
    uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    const int32_t* __restrict__ d_actual_rows,
    int32_t nres, float max_forget, float eps) {
    int rows = (d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows;
    if (rows > max_rows) rows = max_rows;
    if (rows <= 0 || rows > 8 || dim <= 0 || (dim & 7) != 0 || dim > 4096 || nres <= 0 || nres > 8 || lat < 0) return;
    const int tid = threadIdx.x;
    const int64_t n_a = static_cast<int64_t>(rows) * dim;
    const int64_t n_b = static_cast<int64_t>(rows) * lat;
    const int64_t off_b = (n_a + 7) & ~static_cast<int64_t>(7);
    w16p_p2p_copy(peer_in, buf_a, n_a, tid);
    if (n_b > 0) w16p_p2p_copy(peer_in + off_b, buf_b, n_b, tid);
    w16p_wait_stores();
    __syncthreads();
    if (tid == 0) w16p_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    if (n_b > 0) w16p_sum_inplace(buf_b, local_in + off_b, n_b, tid);
    w16p_wres_m8_body(buf_a, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                      rows, nres, dim, max_forget, eps);
}

// Single-block (512T, 1 PCIe barrier) exact-M P2P BF16 AllReduce for M=1..8 (or any count <= slot).
__global__ void __launch_bounds__(512) tf_ml5_w16_p2p_ar_bf16_m8(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    const int32_t* __restrict__ d_actual_rows, int32_t max_rows, int32_t cols) {
    int rows = (d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows;
    if (rows > max_rows) rows = max_rows;
    if (rows <= 0 || cols <= 0) return;
    const int tid = threadIdx.x;
    const int64_t n = static_cast<int64_t>(rows) * cols;
    w16p_p2p_copy(peer_in, buf, n, tid);
    w16p_wait_stores();
    __syncthreads();
    if (tid == 0) w16p_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w16p_sum_inplace(buf, local_in, n, tid);
}

// Single-block (512T, 1 PCIe barrier) P2P BF16 Pair AllReduce (e.g. MTP mixer_out + latent_out).
__global__ void __launch_bounds__(512) tf_ml5_w16_p2p_ar_pair_m8(
    uint16_t* __restrict__ buf_a, int64_t n_a, uint16_t* __restrict__ buf_b, int64_t n_b,
    uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq) {
    if (n_a <= 0 && n_b <= 0) return;
    const int tid = threadIdx.x;
    const int64_t off_b = (n_a + 7) & ~static_cast<int64_t>(7);
    if (n_a > 0) w16p_p2p_copy(peer_in, buf_a, n_a, tid);
    if (n_b > 0) w16p_p2p_copy(peer_in + off_b, buf_b, n_b, tid);
    w16p_wait_stores();
    __syncthreads();
    if (tid == 0) w16p_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    if (n_a > 0) w16p_sum_inplace(buf_a, local_in, n_a, tid);
    if (n_b > 0) w16p_sum_inplace(buf_b, local_in + off_b, n_b, tid);
}

}  // extern "C"
