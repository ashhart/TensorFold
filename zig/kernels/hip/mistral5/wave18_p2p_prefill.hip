// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 18B/19D 64-CU single-pass FP8 P2P Ring AllReduce.
#include "common.hpp"

namespace {

typedef float w18p_f2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void w18p_nt_st64(void* p, uint64_t v) {
    __hip_atomic_store(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w18p_nt_st32(void* p, uint32_t v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint64_t w18p_sys_ld64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ float w18p_sys_ldf32(const float* p) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}
__device__ __forceinline__ void w18p_wait_stores() {
    asm volatile("s_wait_storecnt 0" ::: "memory");
}

__device__ __forceinline__ void w18p_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ float w18p_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint32_t w18p_pack_fp8_4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
}

__device__ __forceinline__ uint64_t w18p_bf16x8_to_fp8x8(uint4 raw, float inv) {
    const uint32_t lo = w18p_pack_fp8_4(
        bf16_to_f32(static_cast<uint16_t>(raw.x)) * inv,
        bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)) * inv,
        bf16_to_f32(static_cast<uint16_t>(raw.y)) * inv,
        bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)) * inv);
    const uint32_t hi = w18p_pack_fp8_4(
        bf16_to_f32(static_cast<uint16_t>(raw.z)) * inv,
        bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)) * inv,
        bf16_to_f32(static_cast<uint16_t>(raw.w)) * inv,
        bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)) * inv);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ float w18p_bf16x8_amax(uint4 v) {
    const float m0 = fmaxf(fabsf(bf16_to_f32(static_cast<uint16_t>(v.x))),
                           fabsf(bf16_to_f32(static_cast<uint16_t>(v.x >> 16))));
    const float m1 = fmaxf(fabsf(bf16_to_f32(static_cast<uint16_t>(v.y))),
                           fabsf(bf16_to_f32(static_cast<uint16_t>(v.y >> 16))));
    const float m2 = fmaxf(fabsf(bf16_to_f32(static_cast<uint16_t>(v.z))),
                           fabsf(bf16_to_f32(static_cast<uint16_t>(v.z >> 16))));
    const float m3 = fmaxf(fabsf(bf16_to_f32(static_cast<uint16_t>(v.w))),
                           fabsf(bf16_to_f32(static_cast<uint16_t>(v.w >> 16))));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

// Single-pass register-cached BF16 -> FP8 P2P push (2 rows/iter for cols<=3072: 100% wave util, 4x fewer barriers).
__device__ __forceinline__ void w18p_push_fp8_rows(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ peer_fp8, float* __restrict__ peer_sc,
    int r_beg, int r_end, int cols, float (*s_max)[8]) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n8 = cols >> 3;
    if (cols <= 3072) {
        const int half = tid >> 7, ltid = tid & 127, lwave = ltid >> 5;
        for (int rb = r_beg, it = 0; rb < r_end; rb += 2, ++it) {
            const int r = rb + half;
            const bool active = (r < r_end);
            const uint4* s4 = active ? reinterpret_cast<const uint4*>(src + static_cast<int64_t>(r) * cols) : nullptr;
            uint64_t* d64 = active ? reinterpret_cast<uint64_t*>(peer_fp8 + static_cast<int64_t>(r) * cols) : nullptr;
            uint4 rv[3];
            float amax = 0.0f;
            if (active) {
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const int ch = g * 128 + ltid;
                    if (ch < n8) {
                        rv[g] = s4[ch];
                        amax = fmaxf(amax, w18p_bf16x8_amax(rv[g]));
                    }
                }
            }
            amax = w18p_wave_max(amax);
            const int slot = it & 1;
            if (lane == 0) s_max[slot][half * 4 + lwave] = amax;
            __syncthreads();
            if (active) {
                const float* sm = s_max[slot] + half * 4;
                const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
                const float sc = tot * (1.0f / 448.0f);
                const float inv = (tot > 0.0f) ? (448.0f / tot) : 0.0f;
                if (ltid == 0) w18p_nt_st32(peer_sc + r, __float_as_uint(sc));
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const int ch = g * 128 + ltid;
                    if (ch < n8) w18p_nt_st64(d64 + ch, w18p_bf16x8_to_fp8x8(rv[g], inv));
                }
            }
        }
        return;
    }
    for (int r = r_beg; r < r_end; ++r) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(r) * cols);
        uint64_t* d64 = reinterpret_cast<uint64_t*>(peer_fp8 + static_cast<int64_t>(r) * cols);
        uint4 rv[3];
        float amax = 0.0f;
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int ch = g * 256 + tid;
            if (ch < n8) {
                rv[g] = s4[ch];
                amax = fmaxf(amax, w18p_bf16x8_amax(rv[g]));
            }
        }
        amax = w18p_wave_max(amax);
        const int slot = r & 1;
        if (lane == 0) s_max[slot][wave] = amax;
        __syncthreads();
        float tot = s_max[slot][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) tot = fmaxf(tot, s_max[slot][w]);
        const float sc = tot * (1.0f / 448.0f);
        const float inv = (tot > 0.0f) ? (448.0f / tot) : 0.0f;
        if (tid == 0) w18p_nt_st32(peer_sc + r, __float_as_uint(sc));
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int ch = g * 256 + tid;
            if (ch < n8) w18p_nt_st64(d64 + ch, w18p_bf16x8_to_fp8x8(rv[g], inv));
        }
    }
}

// System-coherent peer FP8 unpack + in-place BF16 sum (SCOPE_SYS bypasses stale L2 lines across prefill chunks).
__device__ __forceinline__ void w18p_add_fp8_inplace(
    uint16_t* __restrict__ dst, const uint8_t* __restrict__ loc_fp8, const float* __restrict__ loc_sc,
    int r_beg, int r_end, int cols) {
    const int tid = threadIdx.x, n8 = cols >> 3;
    for (int r = r_beg; r < r_end; ++r) {
        const float ps = w18p_sys_ldf32(loc_sc + r);
        uint4* d4 = reinterpret_cast<uint4*>(dst + static_cast<int64_t>(r) * cols);
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(loc_fp8 + static_cast<int64_t>(r) * cols);
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = d4[i];
            const uint64_t pk = w18p_sys_ld64(p64 + i);
            const uint32_t lo = static_cast<uint32_t>(pk), hi = static_cast<uint32_t>(pk >> 32);
            const w18p_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, false);
            const w18p_f2 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, true);
            const w18p_f2 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, false);
            const w18p_f2 f3 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, true);
            const uint32_t o0 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.x)) + f0.x * ps) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.x >> 16)) + f0.y * ps) << 16);
            const uint32_t o1 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.y)) + f1.x * ps) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.y >> 16)) + f1.y * ps) << 16);
            const uint32_t o2 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.z)) + f2.x * ps) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.z >> 16)) + f2.y * ps) << 16);
            const uint32_t o3 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.w)) + f3.x * ps) |
                (f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(v.w >> 16)) + f3.y * ps) << 16);
            d4[i] = make_uint4(o0, o1, o2, o3);
        }
    }
}

__device__ __forceinline__ void w18p_wres_ch8(
    int ch, int n8, float ps, const uint4* own4, const uint64_t* peer64, float* streams, int64_t sbase,
    int nres, int dim, bool do_read, float rw0, float ww0, float rf0, float rw1, float ww1, float rf1,
    float rw2, float ww2, float rf2, float rw3, float ww3, float rf3,
    const float* s_ret, const float* s_ww, const float* s_rf, uint32_t* mix_out, float& sum_sq) {
    if (ch >= n8) return;
    const uint4 v = own4[ch];
    const uint64_t pk = w18p_sys_ld64(peer64 + ch);
    const uint32_t lo = static_cast<uint32_t>(pk), hi = static_cast<uint32_t>(pk >> 32);
    const w18p_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, false);
    const w18p_f2 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, true);
    const w18p_f2 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, false);
    const w18p_f2 f3 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, true);
    const float u0 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.x)) + f0.x * ps);
    const float u1 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.x >> 16)) + f0.y * ps);
    const float u2 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.y)) + f1.x * ps);
    const float u3 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.y >> 16)) + f1.y * ps);
    const float u4 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.z)) + f2.x * ps);
    const float u5 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.z >> 16)) + f2.y * ps);
    const float u6 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.w)) + f3.x * ps);
    const float u7 = bf16r(bf16_to_f32(static_cast<uint16_t>(v.w >> 16)) + f3.y * ps);
    const int c0 = ch << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    auto step_s = [&](int s, float rw, float ww, float rf) {
        float4* sp = reinterpret_cast<float4*>(streams + sbase + static_cast<int64_t>(s) * dim + c0);
        float4 sa = sp[0], sb = sp[1];
        sa.x = fmaf(sa.x, rw, u0 * ww); sa.y = fmaf(sa.y, rw, u1 * ww);
        sa.z = fmaf(sa.z, rw, u2 * ww); sa.w = fmaf(sa.w, rw, u3 * ww);
        sb.x = fmaf(sb.x, rw, u4 * ww); sb.y = fmaf(sb.y, rw, u5 * ww);
        sb.z = fmaf(sb.z, rw, u6 * ww); sb.w = fmaf(sb.w, rw, u7 * ww);
        sp[0] = sa; sp[1] = sb;
        if (do_read) {
            a0 = fmaf(rf, sa.x, a0); a1 = fmaf(rf, sa.y, a1);
            a2 = fmaf(rf, sa.z, a2); a3 = fmaf(rf, sa.w, a3);
            a4 = fmaf(rf, sb.x, a4); a5 = fmaf(rf, sb.y, a5);
            a6 = fmaf(rf, sb.z, a6); a7 = fmaf(rf, sb.w, a7);
        }
    };
    if (nres == 3) {
        step_s(0, rw0, ww0, rf0); step_s(1, rw1, ww1, rf1); step_s(2, rw2, ww2, rf2);
    } else if (nres == 4) {
        step_s(0, rw0, ww0, rf0); step_s(1, rw1, ww1, rf1); step_s(2, rw2, ww2, rf2); step_s(3, rw3, ww3, rf3);
    } else {
        for (int s = 0; s < nres; ++s) step_s(s, s_ret[s], s_ww[s], do_read ? s_rf[s] : 0.0f);
    }
    if (do_read) {
        const float m0 = bf16r(a0), m1 = bf16r(a1), m2 = bf16r(a2), m3 = bf16r(a3);
        const float m4 = bf16r(a4), m5 = bf16r(a5), m6 = bf16r(a6), m7 = bf16r(a7);
        mix_out[0] = f32_to_bf16_rn(m0) | (f32_to_bf16_rn(m1) << 16);
        mix_out[1] = f32_to_bf16_rn(m2) | (f32_to_bf16_rn(m3) << 16);
        mix_out[2] = f32_to_bf16_rn(m4) | (f32_to_bf16_rn(m5) << 16);
        mix_out[3] = f32_to_bf16_rn(m6) | (f32_to_bf16_rn(m7) << 16);
        sum_sq += ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)) + ((m4 * m4 + m5 * m5) + (m6 * m6 + m7 * m7));
    }
}

__device__ __forceinline__ void w18p_emit_norm_ch8(
    int ch, int n8, float inv, const uint4* nw4, const uint32_t* mix_in, uint4* dst4) {
    if (ch >= n8) return;
    const uint4 nw = nw4[ch];
    const uint32_t m0 = mix_in[0], m1 = mix_in[1], m2 = mix_in[2], m3 = mix_in[3];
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

// L2-cached peer FP8 unpack + unrolled R=3/R=4 WideResidual + RMSNorm (2 rows/iter for dim<=3072).
__device__ __forceinline__ void w18p_fp8_wres_rows(
    const uint16_t* __restrict__ loc_buf, const uint8_t* __restrict__ loc_fp8, const float* __restrict__ loc_sc,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int r_beg, int r_end, int nres, int dim, float max_forget, float eps,
    float* s_ww, float* s_ret, float* s_rf, float (*wred)[8]) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr);
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        s_rf[tid] = do_read ? sigmoid_f32(bf16_to_f32(read_logit[tid])) : 0.0f;
    }
    __syncthreads();
    const float rw0 = s_ret[0], ww0 = s_ww[0], rf0 = do_read ? s_rf[0] : 0.0f;
    const float rw1 = (nres > 1) ? s_ret[1] : 0.0f, ww1 = (nres > 1) ? s_ww[1] : 0.0f, rf1 = (do_read && nres > 1) ? s_rf[1] : 0.0f;
    const float rw2 = (nres > 2) ? s_ret[2] : 0.0f, ww2 = (nres > 2) ? s_ww[2] : 0.0f, rf2 = (do_read && nres > 2) ? s_rf[2] : 0.0f;
    const float rw3 = (nres > 3) ? s_ret[3] : 0.0f, ww3 = (nres > 3) ? s_ww[3] : 0.0f, rf3 = (do_read && nres > 3) ? s_rf[3] : 0.0f;
    const int n8 = dim >> 3;
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    const bool two_row = (dim <= 3072);
    const int step = two_row ? 2 : 1;
    const int half = two_row ? (tid >> 7) : 0;
    const int ltid = two_row ? (tid & 127) : tid;
    const int stride = two_row ? 128 : 256;
    for (int rb = r_beg, it = 0; rb < r_end; rb += step, ++it) {
        const int r = rb + half;
        const bool active = (r < r_end);
        const int64_t roff = active ? static_cast<int64_t>(r) * dim : 0;
        const int64_t sbase = active ? static_cast<int64_t>(r) * nres * dim : 0;
        const float ps = active ? w18p_sys_ldf32(loc_sc + r) : 0.0f;
        const uint4* own4 = active ? reinterpret_cast<const uint4*>(loc_buf + roff) : nullptr;
        const uint64_t* peer64 = active ? reinterpret_cast<const uint64_t*>(loc_fp8 + roff) : nullptr;
        uint32_t mix_bf2[12];
        float sum_sq = 0.0f;
        if (active) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                w18p_wres_ch8(g * stride + ltid, n8, ps, own4, peer64, streams, sbase, nres, dim, do_read,
                              rw0, ww0, rf0, rw1, ww1, rf1, rw2, ww2, rf2, rw3, ww3, rf3,
                              s_ret, s_ww, s_rf, mix_bf2 + g * 4, sum_sq);
            }
        }
        if (!do_read) continue;
        sum_sq = wave_reduce_sum(sum_sq);
        const int slot = it & 1;
        if (lane == 0) wred[slot][warp] = sum_sq;
        __syncthreads();
        if (!active) continue;
        float tot = 0.0f;
        if (two_row) {
            const float* wr = wred[slot] + half * 4;
            tot = (wr[0] + wr[1]) + (wr[2] + wr[3]);
        } else {
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += wred[slot][w];
        }
        const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
        uint4* dst4 = reinterpret_cast<uint4*>(norm_out + roff);
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            w18p_emit_norm_ch8(g * stride + ltid, n8, inv, nw4, mix_bf2 + g * 4, dst4);
        }
    }
}

}  // namespace

extern "C" {

// 64-CU full-duplex FP8 P2P-VRAM Ring AllReduce + WideResidual + RMSNorm for prefill (dim <= 6144, (dim & 7) == 0).
__global__ void __launch_bounds__(256) tf_ml5_w18_p2p_fp8_ar_wres(
    const uint16_t* __restrict__ loc_buf, uint8_t* __restrict__ peer_fp8_pack, const uint8_t* __restrict__ loc_fp8_pack,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int bid = static_cast<int>(blockIdx.x), gdim = static_cast<int>(gridDim.x), tid = threadIdx.x;
    if (rows <= 0 || dim <= 0 || dim > 6144 || (dim & 7) != 0 || nres <= 0 || nres > 8) return;
    const int r_beg = (rows * bid) / gdim, r_end = (rows * (bid + 1)) / gdim;
    if (r_beg >= r_end) return;
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[2][8];
    const int64_t sc_off = (static_cast<int64_t>(rows) * dim + 15) & ~15LL;
    float* peer_sc = reinterpret_cast<float*>(peer_fp8_pack + sc_off);
    const float* loc_sc = reinterpret_cast<const float*>(loc_fp8_pack + sc_off);
    w18p_push_fp8_rows(loc_buf, peer_fp8_pack, peer_sc, r_beg, r_end, dim, wred);
    w18p_wait_stores();
    __syncthreads();
    if (tid == 0) w18p_p2p_barrier(remote_flag + bid, local_flag + bid, local_seq + bid);
    __syncthreads();
    w18p_fp8_wres_rows(loc_buf, loc_fp8_pack, loc_sc, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                       r_beg, r_end, nres, dim, max_forget, eps, s_ww, s_ret, s_rf, wred);
}

// 64-CU full-duplex FP8 P2P-VRAM Pair (mixer_out + latent_out) + WideResidual + RMSNorm for prefill.
__global__ void __launch_bounds__(256) tf_ml5_w18_p2p_fp8_ar_pair_wres(
    const uint16_t* __restrict__ buf_a, uint16_t* __restrict__ buf_b,
    uint8_t* __restrict__ peer_fp8_pack, const uint8_t* __restrict__ loc_fp8_pack,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t dim, int32_t lat, int32_t nres, float max_forget, float eps) {
    const int bid = static_cast<int>(blockIdx.x), gdim = static_cast<int>(gridDim.x), tid = threadIdx.x;
    if (rows <= 0 || dim <= 0 || dim > 6144 || (dim & 7) != 0 || lat < 0 || (lat & 7) != 0 || nres <= 0 || nres > 8) return;
    const int r_beg = (rows * bid) / gdim, r_end = (rows * (bid + 1)) / gdim;
    if (r_beg >= r_end) return;
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[2][8];
    const int64_t sc_a = (static_cast<int64_t>(rows) * dim + 15) & ~15LL;
    const int64_t base_b = (sc_a + static_cast<int64_t>(rows) * 4 + 15) & ~15LL;
    const int64_t sc_b = (base_b + static_cast<int64_t>(rows) * lat + 15) & ~15LL;
    w18p_push_fp8_rows(buf_a, peer_fp8_pack, reinterpret_cast<float*>(peer_fp8_pack + sc_a), r_beg, r_end, dim, wred);
    if (lat > 0) {
        __syncthreads();
        w18p_push_fp8_rows(buf_b, peer_fp8_pack + base_b, reinterpret_cast<float*>(peer_fp8_pack + sc_b), r_beg, r_end, lat, wred);
    }
    w18p_wait_stores();
    __syncthreads();
    if (tid == 0) w18p_p2p_barrier(remote_flag + bid, local_flag + bid, local_seq + bid);
    __syncthreads();
    if (lat > 0) {
        w18p_add_fp8_inplace(buf_b, loc_fp8_pack + base_b, reinterpret_cast<const float*>(loc_fp8_pack + sc_b), r_beg, r_end, lat);
    }
    w18p_fp8_wres_rows(buf_a, loc_fp8_pack, reinterpret_cast<const float*>(loc_fp8_pack + sc_a), streams,
                       write_logit, ret_logit, read_logit, norm_w, norm_out,
                       r_beg, r_end, nres, dim, max_forget, eps, s_ww, s_ret, s_rf, wred);
}

// 64-CU full-duplex FP8 P2P-VRAM BF16 AllReduce for prefill (in-place sum).
__global__ void __launch_bounds__(256) tf_ml5_w18_p2p_fp8_ar_bf16(
    uint16_t* __restrict__ buf, uint8_t* __restrict__ peer_fp8_pack, const uint8_t* __restrict__ loc_fp8_pack,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int32_t rows, int32_t cols) {
    const int bid = static_cast<int>(blockIdx.x), gdim = static_cast<int>(gridDim.x), tid = threadIdx.x;
    if (rows <= 0 || cols <= 0 || (cols & 7) != 0) return;
    const int r_beg = (rows * bid) / gdim, r_end = (rows * (bid + 1)) / gdim;
    if (r_beg >= r_end) return;
    __shared__ float s_max[2][8];
    const int64_t sc_off = (static_cast<int64_t>(rows) * cols + 15) & ~15LL;
    w18p_push_fp8_rows(buf, peer_fp8_pack, reinterpret_cast<float*>(peer_fp8_pack + sc_off), r_beg, r_end, cols, s_max);
    w18p_wait_stores();
    __syncthreads();
    if (tid == 0) w18p_p2p_barrier(remote_flag + bid, local_flag + bid, local_seq + bid);
    __syncthreads();
    w18p_add_fp8_inplace(buf, loc_fp8_pack, reinterpret_cast<const float*>(loc_fp8_pack + sc_off), r_beg, r_end, cols);
}

}  // extern "C"
