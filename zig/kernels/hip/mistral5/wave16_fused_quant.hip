// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 16/20A fused RMSNorm/Residual/P2P-AR -> FP8/INT8 quant.
#include "exl3_common.hpp"

namespace {

__device__ __forceinline__ void w16q_nt_st128(void* p, uint4 v) {
    uint64_t* d64 = reinterpret_cast<uint64_t*>(p);
    __hip_atomic_store(d64, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(d64 + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w16q_nt_st16(void* p, uint16_t v) { __hip_atomic_store(reinterpret_cast<uint16_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ uint4 w16q_sys_ld128(const void* p) {
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(p);
    const uint64_t a = __hip_atomic_load(p64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), b = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
}
__device__ __forceinline__ float w16q_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float w16q_grp4_max(float v) { v = fmaxf(v, __shfl_xor(v, 1, 32)); return fmaxf(v, __shfl_xor(v, 2, 32)); }
__device__ __forceinline__ float w16q_grp8_max(float v) { v = fmaxf(v, __shfl_xor(v, 1, 32)); v = fmaxf(v, __shfl_xor(v, 2, 32)); return fmaxf(v, __shfl_xor(v, 4, 32)); }
__device__ __forceinline__ float w16q_grp16_sum(float v) { v += __shfl_xor(v, 1, 32); v += __shfl_xor(v, 2, 32); v += __shfl_xor(v, 4, 32); return v + __shfl_xor(v, 8, 32); }
__device__ __forceinline__ uint32_t w16q_pack_fp8_4(float a, float b, float c, float d) {
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f),
        __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false), true);
}
__device__ __forceinline__ uint32_t w16q_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a * inv)))) | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(b * inv)))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(c * inv)))) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(d * inv)))) << 24);
}
typedef float w16q_f2 __attribute__((ext_vector_type(2)));
typedef float w16q_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t w16q_u2v __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void w16q_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ float4 w16q_nt_ld_f4(const void* p) { const w16q_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w16q_f4v*>(p)); return make_float4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ void w16q_nt_st_f4(void* p, float4 v) { __builtin_nontemporal_store(w16q_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w16q_f4v*>(p)); }
__device__ __forceinline__ uint2 w16q_nt_ld_u2(const void* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ uint32_t w16q_nt_ld_u32(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t w16q_add2_bf16(uint32_t a, uint32_t b) { return f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu)) | (f32_to_bf16_rn(bf16_to_f32(a >> 16) + bf16_to_f32(b >> 16)) << 16); }
__device__ __forceinline__ float w16q_block_fp8_inv(float amax, int tid, int lane, int warp, float* s_max, float* q_sc, int row) {
    amax = w16q_wave_max(amax); if (lane == 0) s_max[warp] = amax; w16q_lds_barrier();
    float atot = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_max[w]);
    if (tid == 0) q_sc[row] = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
    return (atot > 0.0f) ? (448.0f / atot) : 0.0f;
}
__device__ __forceinline__ void w16q_load_wres_params(int tid, int nres, bool do_read, const uint16_t* write_logit, const uint16_t* ret_logit, const uint16_t* read_logit, float max_forget, float* s_ww, float* s_ret, float* s_rf) {
    if (tid < nres) { s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid])); s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid])); s_rf[tid] = do_read ? sigmoid_f32(bf16_to_f32(read_logit[tid])) : 0.0f; }
}
__device__ __forceinline__ int32_t w16q_eff_rows(const int32_t* d_actual_rows, const int32_t* d_skip_flag, int32_t rows) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return 0;
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = static_cast<int32_t>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ float w16q_f4_amax(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }
__device__ __forceinline__ void w16q_p2p_copy_nt(uint16_t* dst, const uint16_t* src, int64_t n, int tid, int stride) {
    const int64_t n8 = n >> 3; const uint4* s4 = reinterpret_cast<const uint4*>(src); uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n8; i += stride) w16q_nt_st128(d4 + i, s4[i]);
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride) w16q_nt_st16(dst + i, src[i]);
}
__device__ __forceinline__ void w16q_sum_inplace_l2(uint16_t* dst, const uint16_t* peer, int64_t n, int tid, int stride) {
    const int64_t n8 = n >> 3; uint4* d4 = reinterpret_cast<uint4*>(dst); const uint4* p4 = reinterpret_cast<const uint4*>(peer);
    for (int64_t i = tid; i < n8; i += stride) { const uint4 a = d4[i], b = w16q_sys_ld128(p4 + i); d4[i] = make_uint4(w16q_add2_bf16(a.x, b.x), w16q_add2_bf16(a.y, b.y), w16q_add2_bf16(a.z, b.z), w16q_add2_bf16(a.w, b.w)); }
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride) dst[i] = f32_to_bf16_rn(bf16_to_f32(dst[i]) + bf16_to_f32(__hip_atomic_load(peer + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)));
}
__device__ __forceinline__ void w16q_p2p_barrier(uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {}
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Emit <=4096 BF16-rounded normalized values from registers to optional BF16 + FP8-row (1) or INT8-g32 (2).
__device__ __forceinline__ void w16q_emit_row4(
    const float4 (&nv)[4], uint16_t* bf16_row, uint8_t* q_row, float* q_sc,
    int row, int dim, int q_mode, int tid, int lane, int warp, float* s_max) {
    const int ng = dim >> 5;
    if (bf16_row != nullptr) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = (g * 256 + tid) * 4;
            if (base < dim) {
                const uint32_t o0 = f32_to_bf16_rn(nv[g].x) | (static_cast<uint32_t>(f32_to_bf16_rn(nv[g].y)) << 16);
                const uint32_t o1 = f32_to_bf16_rn(nv[g].z) | (static_cast<uint32_t>(f32_to_bf16_rn(nv[g].w)) << 16);
                *reinterpret_cast<uint2*>(bf16_row + base) = make_uint2(o0, o1);
            }
        }
    }
    if (q_row == nullptr || q_sc == nullptr || q_mode == 0) return;
    if (q_mode == 1) {
        float amax = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) if ((g * 256 + tid) * 4 < dim) amax = fmaxf(amax, w16q_f4_amax(nv[g]));
        const float inv = w16q_block_fp8_inv(amax, tid, lane, warp, s_max, q_sc, row);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = (g * 256 + tid) * 4;
            if (base < dim) *reinterpret_cast<uint32_t*>(q_row + base) = w16q_pack_fp8_4(nv[g].x * inv, nv[g].y * inv, nv[g].z * inv, nv[g].w * inv);
        }
    } else if (q_mode == 2) {
        const int sub = tid & 7;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = (g * 256 + tid) * 4;
            if (base < dim) {
                const float amax = w16q_grp8_max(w16q_f4_amax(nv[g]));
                const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f, inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                *reinterpret_cast<uint32_t*>(q_row + base) = w16q_pack_i8_4(nv[g].x, nv[g].y, nv[g].z, nv[g].w, inv);
                if (sub == 0) q_sc[static_cast<int64_t>(row) * ng + g * 32 + (tid >> 3)] = sc;
            }
        }
    }
}

__device__ __forceinline__ void w16q_norm_and_emit_row4(
    const float4 (&mix)[4], float sum_sq, const uint16_t* norm_w,
    uint16_t* out_bf16, uint8_t* q_out, float* q_sc, int q_mode,
    int r, int dim, float eps, int tid, int lane, int warp, float* wred) {
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    w16q_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float4 nv[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = (g * 256 + tid) * 4;
        nv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base < dim) {
            const uint2 nw = *reinterpret_cast<const uint2*>(norm_w + base);
            nv[g] = make_float4(bf16r(mix[g].x * inv * bf16_to_f32(nw.x & 0xffffu)), bf16r(mix[g].y * inv * bf16_to_f32(nw.x >> 16)),
                                bf16r(mix[g].z * inv * bf16_to_f32(nw.y & 0xffffu)), bf16r(mix[g].w * inv * bf16_to_f32(nw.y >> 16)));
        }
    }
    w16q_lds_barrier();
    const int64_t roff = static_cast<int64_t>(r) * dim;
    w16q_emit_row4(nv, out_bf16 ? (out_bf16 + roff) : nullptr, q_out ? (q_out + roff) : nullptr, q_sc, r, dim, q_mode, tid, lane, warp, wred);
}

__device__ __forceinline__ void w16q_wres_accum_4(
    float* sbase, int base, int nres, int dim, bool do_read,
    float u0, float u1, float u2, float u3, const float* s_ret, const float* s_ww, const float* s_rf,
    float& ax, float& ay, float& az, float& aw) {
    for (int s = 0; s < nres; ++s) {
        float4* sp = reinterpret_cast<float4*>(sbase + static_cast<int64_t>(s) * dim + base);
        float4 sv = *sp;
        const float rw = s_ret[s], ww = s_ww[s];
        sv.x = fmaf(sv.x, rw, u0 * ww); sv.y = fmaf(sv.y, rw, u1 * ww);
        sv.z = fmaf(sv.z, rw, u2 * ww); sv.w = fmaf(sv.w, rw, u3 * ww);
        *sp = sv;
        if (do_read) { const float rf = s_rf[s]; ax = fmaf(rf, sv.x, ax); ay = fmaf(rf, sv.y, ay); az = fmaf(rf, sv.z, az); aw = fmaf(rf, sv.w, aw); }
    }
}

// Wave 20A WideResidual + RMSNorm + zero-barrier INT8-g32 / 1-barrier FP8 quant body (512T M=1..8 or 256T M>=9).
__device__ __forceinline__ void w16q_wres_quant_body(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ local_in, float* __restrict__ streams,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    int q_mode, bool do_read, int r, int w0, int w1, int t_in_row, int ntrow, int nres, int dim, float eps,
    const float* s_ww, const float* s_ret, const float* s_rf, float* wred, float* wred2) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nch = dim >> 3, ng = dim >> 5;
    const int n_iter = (nch + ntrow - 1) / ntrow;
    const int64_t roff = static_cast<int64_t>(r) * dim, sbase = static_cast<int64_t>(r) * nres * dim;
    const uint4* own4 = reinterpret_cast<const uint4*>(buf + roff), *peer4 = reinterpret_cast<const uint4*>(local_in + roff);
    uint32_t mix_bf2[32];
    float sum_sq = 0.0f;
    for (int k = 0; k < n_iter; ++k) {
        const int ch = k * ntrow + t_in_row;
        if (ch < nch) {
            const uint4 a = own4[ch], b = w16q_sys_ld128(peer4 + ch);
            const uint32_t s0 = w16q_add2_bf16(a.x, b.x), s1 = w16q_add2_bf16(a.y, b.y);
            const uint32_t s2 = w16q_add2_bf16(a.z, b.z), s3 = w16q_add2_bf16(a.w, b.w);
            const int c0 = ch << 3;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            w16q_wres_accum_4(streams + sbase, c0, nres, dim, do_read,
                              bf16_to_f32(s0 & 0xffffu), bf16_to_f32(s0 >> 16), bf16_to_f32(s1 & 0xffffu), bf16_to_f32(s1 >> 16),
                              s_ret, s_ww, s_rf, r0, r1, r2, r3);
            w16q_wres_accum_4(streams + sbase, c0 + 4, nres, dim, do_read,
                              bf16_to_f32(s2 & 0xffffu), bf16_to_f32(s2 >> 16), bf16_to_f32(s3 & 0xffffu), bf16_to_f32(s3 >> 16),
                              s_ret, s_ww, s_rf, r4, r5, r6, r7);
            if (do_read) {
                const float m0 = bf16r(r0), m1 = bf16r(r1), m2 = bf16r(r2), m3 = bf16r(r3);
                const float m4 = bf16r(r4), m5 = bf16r(r5), m6 = bf16r(r6), m7 = bf16r(r7);
                mix_bf2[k * 4 + 0] = f32_to_bf16_rn(m0) | (f32_to_bf16_rn(m1) << 16);
                mix_bf2[k * 4 + 1] = f32_to_bf16_rn(m2) | (f32_to_bf16_rn(m3) << 16);
                mix_bf2[k * 4 + 2] = f32_to_bf16_rn(m4) | (f32_to_bf16_rn(m5) << 16);
                mix_bf2[k * 4 + 3] = f32_to_bf16_rn(m6) | (f32_to_bf16_rn(m7) << 16);
                sum_sq += ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)) + ((m4 * m4 + m5 * m5) + (m6 * m6 + m7 * m7));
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
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* dst4 = (norm_out != nullptr) ? reinterpret_cast<uint4*>(norm_out + roff) : nullptr;
    uint2* q2 = (q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + roff) : nullptr;
    const bool do_q = (q2 != nullptr && q_sc != nullptr && q_mode != 0);
    float row_amax = 0.0f;
    for (int k = 0; k < n_iter; ++k) {
        const int ch = k * ntrow + t_in_row;
        if (ch < nch) {
            const uint4 nw = nw4[ch];
            const uint32_t m0 = mix_bf2[k * 4 + 0], m1 = mix_bf2[k * 4 + 1], m2 = mix_bf2[k * 4 + 2], m3 = mix_bf2[k * 4 + 3];
            const float v0 = bf16r(bf16_to_f32(m0 & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu)), v1 = bf16r(bf16_to_f32(m0 >> 16) * inv * bf16_to_f32(nw.x >> 16));
            const float v2 = bf16r(bf16_to_f32(m1 & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu)), v3 = bf16r(bf16_to_f32(m1 >> 16) * inv * bf16_to_f32(nw.y >> 16));
            const float v4 = bf16r(bf16_to_f32(m2 & 0xffffu) * inv * bf16_to_f32(nw.z & 0xffffu)), v5 = bf16r(bf16_to_f32(m2 >> 16) * inv * bf16_to_f32(nw.z >> 16));
            const float v6 = bf16r(bf16_to_f32(m3 & 0xffffu) * inv * bf16_to_f32(nw.w & 0xffffu)), v7 = bf16r(bf16_to_f32(m3 >> 16) * inv * bf16_to_f32(nw.w >> 16));
            const uint32_t o0 = f32_to_bf16_rn(v0) | (f32_to_bf16_rn(v1) << 16), o1 = f32_to_bf16_rn(v2) | (f32_to_bf16_rn(v3) << 16);
            const uint32_t o2 = f32_to_bf16_rn(v4) | (f32_to_bf16_rn(v5) << 16), o3 = f32_to_bf16_rn(v6) | (f32_to_bf16_rn(v7) << 16);
            if (dst4 != nullptr) dst4[ch] = make_uint4(o0, o1, o2, o3);
            const float lmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))), fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            if (do_q && q_mode == 2) {
                const float gmax = w16q_grp4_max(lmax), sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f, qinv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
                q2[ch] = make_uint2(w16q_pack_i8_4(v0, v1, v2, v3, qinv), w16q_pack_i8_4(v4, v5, v6, v7, qinv));
                if ((lane & 3) == 0) q_sc[static_cast<int64_t>(r) * ng + (ch >> 2)] = sc;
            } else if (do_q && q_mode == 1) {
                mix_bf2[k * 4 + 0] = o0; mix_bf2[k * 4 + 1] = o1; mix_bf2[k * 4 + 2] = o2; mix_bf2[k * 4 + 3] = o3;
                row_amax = fmaxf(row_amax, lmax);
            }
        }
    }
    if (!do_q || q_mode != 1) return;
    row_amax = w16q_wave_max(row_amax);
    if (lane == 0) wred2[warp] = row_amax;
    __syncthreads();
    float atot = 0.0f;
    for (int w = w0; w < w1; ++w) atot = fmaxf(atot, wred2[w]);
    const float sc = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f, qinv = (atot > 0.0f) ? (448.0f / atot) : 0.0f;
    if (t_in_row == 0) q_sc[r] = sc;
    for (int k = 0; k < n_iter; ++k) {
        const int ch = k * ntrow + t_in_row;
        if (ch < nch) {
            const uint32_t m0 = mix_bf2[k * 4 + 0], m1 = mix_bf2[k * 4 + 1], m2 = mix_bf2[k * 4 + 2], m3 = mix_bf2[k * 4 + 3];
            q2[ch] = make_uint2(
                w16q_pack_fp8_4(bf16_to_f32(m0 & 0xffffu) * qinv, bf16_to_f32(m0 >> 16) * qinv, bf16_to_f32(m1 & 0xffffu) * qinv, bf16_to_f32(m1 >> 16) * qinv),
                w16q_pack_fp8_4(bf16_to_f32(m2 & 0xffffu) * qinv, bf16_to_f32(m2 >> 16) * qinv, bf16_to_f32(m3 & 0xffffu) * qinv, bf16_to_f32(m3 >> 16) * qinv));
        }
    }
}

__device__ __forceinline__ void w16q_dispatch_wres_quant(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ local_in, float* __restrict__ streams,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    int q_mode, bool do_read, bool fast_m8, int bx, int gx, int bdim, int lim, int nres, int dim, float eps,
    const float* s_ww, const float* s_ret, const float* s_rf, float* wred, float* wred2) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (fast_m8) {
        const int r = (warp * lim) >> 4, w0 = (16 * r + lim - 1) / lim, w1 = (16 * (r + 1) + lim - 1) / lim;
        w16q_wres_quant_body(buf, local_in, streams, norm_w, norm_out, q_out, q_sc, q_mode, do_read,
                             r, w0, w1, (warp - w0) * 32 + lane, (w1 - w0) * 32, nres, dim, eps, s_ww, s_ret, s_rf, wred, wred2);
        return;
    }
    for (int r = bx; r < lim; r += gx) {
        w16q_wres_quant_body(buf, local_in, streams, norm_w, norm_out, q_out, q_sc, q_mode, do_read, r, 0, bdim >> 5, tid, bdim, nres, dim, eps, s_ww, s_ret, s_rf, wred, wred2);
        if (r + gx < lim) __syncthreads();
    }
}
}  // namespace
extern "C" {
// Fused wide-residual read + RMSNorm -> optional BF16 + FP8-row (q_mode=1) or INT8-g32 (q_mode=2), exact rows.
__global__ void __launch_bounds__(256) tf_ml5_w16_wide_read_rms_norm_quant(
    const float* __restrict__ streams, const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out_bf16, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    const int32_t* __restrict__ d_actual_rows, int32_t q_mode, int32_t rows, int32_t nres, int32_t dim, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    const int eff = w16q_eff_rows(d_actual_rows, nullptr, rows);
    if (r >= eff || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float wred[8];
    float fac[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) fac[s] = (s < nres) ? sigmoid_f32(bf16_to_f32(read_logit[s])) : 0.0f;
    const float* sbase = streams + static_cast<int64_t>(r) * nres * dim;
    float4 mix[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = (g * 256 + tid) * 4;
        mix[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base < dim) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            if (nres == 4) {
#pragma unroll
                for (int s = 0; s < 4; ++s) { const float4 sv = w16q_nt_ld_f4(sbase + static_cast<int64_t>(s) * dim + base); const float rf = fac[s]; ax = fmaf(rf, sv.x, ax); ay = fmaf(rf, sv.y, ay); az = fmaf(rf, sv.z, az); aw = fmaf(rf, sv.w, aw); }
            } else {
                for (int s = 0; s < nres; ++s) { const float4 sv = w16q_nt_ld_f4(sbase + static_cast<int64_t>(s) * dim + base); const float rf = fac[s]; ax = fmaf(rf, sv.x, ax); ay = fmaf(rf, sv.y, ay); az = fmaf(rf, sv.z, az); aw = fmaf(rf, sv.w, aw); }
            }
            const float r0 = bf16r(ax), r1 = bf16r(ay), r2 = bf16r(az), r3 = bf16r(aw);
            mix[g] = make_float4(r0, r1, r2, r3);
            sum_sq += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
        }
    }
    w16q_norm_and_emit_row4(mix, sum_sq, norm_w, out_bf16, q_out, q_sc, q_mode, r, dim, eps, tid, lane, warp, wred);
}

// Fused RMSNorm -> optional BF16 + FP8-row (q_mode=1) or INT8-g32 (q_mode=2), exact rows & skip-flag aware.
__global__ void __launch_bounds__(256) tf_ml5_w16_rms_norm_quant(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out_bf16, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t q_mode, int32_t rows, int32_t dim, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    const int eff = w16q_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (r >= eff || (dim & 31) != 0 || dim > 4096) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float wred[8];
    const uint16_t* src = x + static_cast<int64_t>(r) * dim;
    float4 xv[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = (g * 256 + tid) * 4;
        xv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base < dim) {
            float v[4]; load_bf16_4(src + base, v);
            xv[g] = make_float4(v[0], v[1], v[2], v[3]);
            sum_sq += (v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]);
        }
    }
    w16q_norm_and_emit_row4(xv, sum_sq, w, out_bf16, q_out, q_sc, q_mode, r, dim, eps, tid, lane, warp, wred);
}

// Fused clamped_relu2 -> FP8-row (q_mode=1) or INT8-g32 (q_mode=2), exact rows aware.
__global__ void __launch_bounds__(256) tf_ml5_w16_clamped_relu2_quant(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    const int32_t* __restrict__ d_actual_rows,
    int32_t q_mode, int32_t rows, int32_t K, float clamp_scale, float inv_clamp_scale) {
    const int eff = w16q_eff_rows(d_actual_rows, nullptr, rows);
    if (q_mode == 2) {
        const int r = static_cast<int>(blockIdx.y), grp = static_cast<int>(blockIdx.x) * 32 + (threadIdx.x >> 3);
        const int sub = threadIdx.x & 7, ng = K >> 5;
        if (r >= eff || grp >= ng) return;
        const int col = grp * 32 + sub * 4;
        float v[4]; load_bf16_4(x + static_cast<int64_t>(r) * K + col, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = clamped_relu2(v[j], clamp_scale, inv_clamp_scale);
        const float amax = w16q_grp8_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f, inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        *reinterpret_cast<uint32_t*>(q_out + static_cast<int64_t>(r) * K + col) = w16q_pack_i8_4(v[0], v[1], v[2], v[3], inv);
        if (sub == 0) q_sc[static_cast<int64_t>(r) * ng + grp] = sc;
        return;
    }
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= eff) return;
    __shared__ float s_max[8];
    const uint16_t* src = x + static_cast<int64_t>(r) * K;
    uint8_t* dst = q_out + static_cast<int64_t>(r) * K;
    if (K <= 8192) {
        float4 rv[8]; float amax = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int col = (g * 256 + tid) * 4;
            rv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (col < K) {
                float v[4]; load_bf16_4(src + col, v);
                rv[g] = make_float4(clamped_relu2(v[0], clamp_scale, inv_clamp_scale), clamped_relu2(v[1], clamp_scale, inv_clamp_scale),
                                    clamped_relu2(v[2], clamp_scale, inv_clamp_scale), clamped_relu2(v[3], clamp_scale, inv_clamp_scale));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(rv[g].x), fabsf(rv[g].y)), fmaxf(fabsf(rv[g].z), fabsf(rv[g].w))));
            }
        }
        const float inv = w16q_block_fp8_inv(amax, tid, lane, warp, s_max, q_sc, r);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int col = (g * 256 + tid) * 4;
            if (col < K) *reinterpret_cast<uint32_t*>(dst + col) = w16q_pack_fp8_4(rv[g].x * inv, rv[g].y * inv, rv[g].z * inv, rv[g].w * inv);
        }
        return;
    }
    float amax = 0.0f;
    for (int col = tid * 4; col < K; col += 1024) {
        float v[4]; load_bf16_4(src + col, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(clamped_relu2(v[j], clamp_scale, inv_clamp_scale)));
    }
    const float inv = w16q_block_fp8_inv(amax, tid, lane, warp, s_max, q_sc, r);
    for (int col = tid * 4; col < K; col += 1024) {
        float v[4]; load_bf16_4(src + col, v);
        *reinterpret_cast<uint32_t*>(dst + col) = w16q_pack_fp8_4(
            clamped_relu2(v[0], clamp_scale, inv_clamp_scale) * inv, clamped_relu2(v[1], clamp_scale, inv_clamp_scale) * inv,
            clamped_relu2(v[2], clamp_scale, inv_clamp_scale) * inv, clamped_relu2(v[3], clamp_scale, inv_clamp_scale) * inv);
    }
}

// Fused GDP gated RMSNorm (group_size=64) -> FP8-row (q_mode=1) or INT8-g32 (q_mode=2), exact rows aware.
__global__ void __launch_bounds__(256) tf_ml5_w16_gdp_gated_rms_norm_quant(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ gate, const uint16_t* __restrict__ weight,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    const int32_t* __restrict__ d_actual_rows,
    int32_t q_mode, int32_t rows, int32_t n_groups, float eps) {
    const int r = static_cast<int>(blockIdx.x), dim = n_groups * 64;
    const int eff = w16q_eff_rows(d_actual_rows, nullptr, rows);
    if (r >= eff || dim > 4096) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float s_max[8];
    const int64_t roff = static_cast<int64_t>(r) * dim;
    const uint16_t* xrow = x + roff, *grow = gate + roff;
    float4 nv[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = (g * 256 + tid) * 4;
        nv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base < dim) {
            float xv[4], gv[4], wv[4];
            load_bf16_4(xrow + base, xv); load_bf16_4(grow + base, gv); load_bf16_4(weight + base, wv);
            const float v0 = xv[0] * silu_f32(gv[0]), v1 = xv[1] * silu_f32(gv[1]);
            const float v2 = xv[2] * silu_f32(gv[2]), v3 = xv[3] * silu_f32(gv[3]);
            const float inv_rms = rsqrtf(w16q_grp16_sum((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) * (1.0f / 64.0f) + eps);
            nv[g] = make_float4(bf16r(v0 * inv_rms * wv[0]), bf16r(v1 * inv_rms * wv[1]),
                                bf16r(v2 * inv_rms * wv[2]), bf16r(v3 * inv_rms * wv[3]));
        }
    }
    w16q_emit_row4(nv, nullptr, q_out + roff, q_sc, r, dim, q_mode, tid, lane, warp, s_max);
}

// Native v_cvt_pk_f32_fp8 + NT-streaming FP8 peer-add + wide-residual + RMSNorm -> BF16 + FP8/INT8 (0 LUT).
__global__ void __launch_bounds__(256, 2) tf_ml5_w16_fp8_peer_add_wres_read_norm_quant(
    const uint16_t* __restrict__ local_buf, const uint8_t* __restrict__ peer_fp8_pack,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= rows || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    __shared__ float wred[8];
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && (norm_out != nullptr || q_out != nullptr));
    float ww[8], ret[8], rf[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < nres) {
            ww[s] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[s]));
            ret[s] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[s]));
            rf[s] = do_read ? sigmoid_f32(bf16_to_f32(read_logit[s])) : 0.0f;
        } else { ww[s] = 0.0f; ret[s] = 1.0f; rf[s] = 0.0f; }
    }
    const int64_t scale_off = (static_cast<int64_t>(rows) * dim + 15) & ~15LL, roff = static_cast<int64_t>(r) * dim;
    const float ps = reinterpret_cast<const float*>(peer_fp8_pack + scale_off)[r];
    const uint16_t* loc = local_buf + roff; const uint8_t* peer = peer_fp8_pack + roff;
    float* sbase = streams + static_cast<int64_t>(r) * nres * dim;
    float4 mix[4]; float sum_sq = 0.0f;
    auto do_grp = [&](int base) -> float4 {
        const uint32_t pq = w16q_nt_ld_u32(peer + base); const uint2 lb = w16q_nt_ld_u2(loc + base);
        const w16q_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, false), f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, true);
        const float u0 = bf16r(fmaf(f0.x, ps, bf16_to_f32(static_cast<uint16_t>(lb.x)))), u1 = bf16r(fmaf(f0.y, ps, bf16_to_f32(static_cast<uint16_t>(lb.x >> 16))));
        const float u2 = bf16r(fmaf(f1.x, ps, bf16_to_f32(static_cast<uint16_t>(lb.y)))), u3 = bf16r(fmaf(f1.y, ps, bf16_to_f32(static_cast<uint16_t>(lb.y >> 16))));
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
        auto step = [&](int s) {
            float* sp = sbase + static_cast<int64_t>(s) * dim + base; float4 sv = w16q_nt_ld_f4(sp);
            const float rws = ret[s], wws = ww[s];
            sv.x = fmaf(sv.x, rws, u0 * wws); sv.y = fmaf(sv.y, rws, u1 * wws); sv.z = fmaf(sv.z, rws, u2 * wws); sv.w = fmaf(sv.w, rws, u3 * wws);
            w16q_nt_st_f4(sp, sv);
            if (do_read) { const float rfs = rf[s]; ax = fmaf(rfs, sv.x, ax); ay = fmaf(rfs, sv.y, ay); az = fmaf(rfs, sv.z, az); aw = fmaf(rfs, sv.w, aw); }
        };
        if (nres == 4) { step(0); step(1); step(2); step(3); } else if (nres == 3) { step(0); step(1); step(2); } else { for (int s = 0; s < nres; ++s) step(s); }
        if (!do_read) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float r0 = bf16r(ax), r1 = bf16r(ay), r2 = bf16r(az), r3 = bf16r(aw);
        sum_sq += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3); return make_float4(r0, r1, r2, r3);
    };
    if (dim == 3072) {
        mix[0] = do_grp(tid * 4); mix[1] = do_grp((256 + tid) * 4); mix[2] = do_grp((512 + tid) * 4); mix[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g) { const int base = (g * 256 + tid) * 4; mix[g] = (base < dim) ? do_grp(base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    }
    if (!do_read) return;
    w16q_norm_and_emit_row4(mix, sum_sq, norm_w, norm_out, q_out, q_sc, q_mode, r, dim, eps, tid, lane, warp, wred);
}

// Wave 20A P2P-VRAM Ring AR + WideResidual + RMSNorm -> BF16 + FP8/INT8 (512T parallel M=1..8, 256T multi-CU M=9..256).
__global__ void __launch_bounds__(512) tf_ml5_w16_p2p_ar_wres_exact_quant(
    const uint16_t* __restrict__ buf, uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode, const int32_t* __restrict__ d_actual_rows,
    int32_t max_rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int bx = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x), tid = threadIdx.x, bdim = static_cast<int>(blockDim.x);
    const int lim = min((d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows, max_rows);
    if (bx >= lim || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[16], wred2[16];
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && (norm_out != nullptr || q_out != nullptr));
    w16q_load_wres_params(tid, nres, do_read, write_logit, ret_logit, read_logit, max_forget, s_ww, s_ret, s_rf);
    const bool fast_m8 = (gx == 1 && lim <= 8 && bdim == 512);
    if (fast_m8) w16q_p2p_copy_nt(peer_in, buf, static_cast<int64_t>(lim) * dim, tid, 512);
    else for (int r = bx; r < lim; r += gx) w16q_p2p_copy_nt(peer_in + static_cast<int64_t>(r) * dim, buf + static_cast<int64_t>(r) * dim, dim, tid, bdim);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    const int foff = (bx + 1) * 16;
    if (tid == 0) w16q_p2p_barrier(remote_flag + foff, local_flag + foff, local_seq + foff);
    __syncthreads();
    w16q_dispatch_wres_quant(buf, local_in, streams, norm_w, norm_out, q_out, q_sc, q_mode, do_read,
                             fast_m8, bx, gx, bdim, lim, nres, dim, eps, s_ww, s_ret, s_rf, wred, wred2);
}

// Wave 20A P2P-VRAM Pair AR (mixer + MoE latent) + WideResidual + RMSNorm -> BF16 + FP8/INT8 (512T M=1..8).
__global__ void __launch_bounds__(512) tf_ml5_w16_p2p_ar_pair_wres_exact_quant(
    const uint16_t* __restrict__ buf_a, int32_t max_rows, int32_t dim, uint16_t* __restrict__ buf_b, int32_t lat,
    uint16_t* __restrict__ peer_in, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode, const int32_t* __restrict__ d_actual_rows,
    int32_t nres, float max_forget, float eps) {
    const int bx = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x), tid = threadIdx.x, bdim = static_cast<int>(blockDim.x);
    const int lim = min((d_actual_rows != nullptr) ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : max_rows, max_rows);
    if (bx >= lim || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[16], wred2[16];
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && (norm_out != nullptr || q_out != nullptr));
    w16q_load_wres_params(tid, nres, do_read, write_logit, ret_logit, read_logit, max_forget, s_ww, s_ret, s_rf);
    const int64_t base_b = static_cast<int64_t>(max_rows) * dim;
    const bool fast_m8 = (gx == 1 && lim <= 8 && bdim == 512);
    if (fast_m8) { w16q_p2p_copy_nt(peer_in, buf_a, static_cast<int64_t>(lim) * dim, tid, 512); w16q_p2p_copy_nt(peer_in + base_b, buf_b, static_cast<int64_t>(lim) * lat, tid, 512); }
    else for (int r = bx; r < lim; r += gx) { w16q_p2p_copy_nt(peer_in + static_cast<int64_t>(r) * dim, buf_a + static_cast<int64_t>(r) * dim, dim, tid, bdim); w16q_p2p_copy_nt(peer_in + base_b + static_cast<int64_t>(r) * lat, buf_b + static_cast<int64_t>(r) * lat, lat, tid, bdim); }
    asm volatile("s_wait_storecnt 0" ::: "memory"); __syncthreads();
    const int foff = (bx + 1) * 16;
    if (tid == 0) w16q_p2p_barrier(remote_flag + foff, local_flag + foff, local_seq + foff);
    __syncthreads();
    if (fast_m8) w16q_sum_inplace_l2(buf_b, local_in + base_b, static_cast<int64_t>(lim) * lat, tid, 512);
    else for (int r = bx; r < lim; r += gx) w16q_sum_inplace_l2(buf_b + static_cast<int64_t>(r) * lat, local_in + base_b + static_cast<int64_t>(r) * lat, lat, tid, bdim);
    w16q_dispatch_wres_quant(buf_a, local_in, streams, norm_w, norm_out, q_out, q_sc, q_mode, do_read, fast_m8, bx, gx, bdim, lim, nres, dim, eps, s_ww, s_ret, s_rf, wred, wred2);
}

}  // extern "C"
