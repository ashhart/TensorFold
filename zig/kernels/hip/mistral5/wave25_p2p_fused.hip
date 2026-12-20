// SPDX-License-Identifier: Apache-2.0 | Wave 35B single-handshake 128B-aligned b128 PCIe FP8 P2P AR + WideRes + Norm.
#include "exl3_common.hpp"

namespace {

typedef float w25_f2 __attribute__((ext_vector_type(2)));
typedef float w25_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t w25_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void w25_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ void w25_wait_stores() { asm volatile("s_wait_storecnt 0" ::: "memory"); }
__device__ __forceinline__ float4 w25_nt_ld_f4(const void* p) { const w25_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w25_f4v*>(p)); return make_float4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ void w25_nt_st_f4(void* p, float4 v) { __builtin_nontemporal_store(w25_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w25_f4v*>(p)); }
__device__ __forceinline__ void w25_sys_st32(void* p, uint32_t v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void w25_sys_st64(void* p, uint64_t v) { __hip_atomic_store(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void w25_sys_st128(void* p, uint4 v) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p); const w25_u4v vec = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(addr), "v"(vec) : "memory");
}
__device__ __forceinline__ uint32_t w25_sys_ld32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ uint64_t w25_sys_ld64(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint64_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ uint4 w25_sys_ld128(const void* p) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p); w25_u4v vec;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\ns_wait_loadcnt 0" : "=&v"(vec) : "v"(addr) : "memory");
    return make_uint4(vec[0], vec[1], vec[2], vec[3]);
}
__device__ __forceinline__ void w25_sys_ld128_pair(const void* pa, const void* pb, uint4& va, uint4& vb) {
    const uint64_t aa = reinterpret_cast<uint64_t>(pa), ab = reinterpret_cast<uint64_t>(pb); w25_u4v ra, rb;
    asm volatile("global_load_b128 %0, %2, off scope:SCOPE_SYS\nglobal_load_b128 %1, %3, off scope:SCOPE_SYS\ns_wait_loadcnt 0"
                 : "=&v"(ra), "=&v"(rb) : "v"(aa), "v"(ab) : "memory");
    va = make_uint4(ra[0], ra[1], ra[2], ra[3]); vb = make_uint4(rb[0], rb[1], rb[2], rb[3]);
}
__device__ __forceinline__ float w25_sys_ldf32(const void* p) { return __uint_as_float(w25_sys_ld32(p)); }
__device__ __forceinline__ float w25_rcpf(float x) { return __builtin_amdgcn_rcpf(x); }
__device__ __forceinline__ float w25_sigmoid_fast(float x) { return w25_rcpf(1.0f + __expf(-x)); }

// 1-cycle DPP / permlane Wave32 reductions (0 ds_bpermute, 0 LDS).
template <int CTRL> __device__ __forceinline__ float w25_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w25_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w25_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w25_wave_max(float v) {
    v = fmaxf(v, w25_dpp_f<0xb1>(v)); v = fmaxf(v, w25_dpp_f<0x4e>(v));
    v = fmaxf(v, w25_perm16_f(v, 0x32107654u, 0xba98fedcu)); v = fmaxf(v, w25_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w25_permx16_f(v));
}
__device__ __forceinline__ float w25_wave_sum(float v) {
    v += w25_dpp_f<0xb1>(v); v += w25_dpp_f<0x4e>(v);
    v += w25_perm16_f(v, 0x32107654u, 0xba98fedcu); v += w25_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w25_permx16_f(v);
}
__device__ __forceinline__ float w25_u2_bf16_amax(uint2 v) {
    return fmaxf(fmaxf(fabsf(bf16_to_f32(v.x & 0xffffu)), fabsf(bf16_to_f32(v.x >> 16))),
                 fmaxf(fabsf(bf16_to_f32(v.y & 0xffffu)), fabsf(bf16_to_f32(v.y >> 16))));
}
__device__ __forceinline__ float w25_u4_bf16_amax(uint4 v) { return fmaxf(w25_u2_bf16_amax(make_uint2(v.x, v.y)), w25_u2_bf16_amax(make_uint2(v.z, v.w))); }
__device__ __forceinline__ uint32_t w25_pack_fp8_4(float a, float b, float c, float d) {
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), lo, true);
}
__device__ __forceinline__ uint32_t w25_bf16x4_to_fp8x4(uint2 v, float inv) {
    return w25_pack_fp8_4(bf16_to_f32(v.x & 0xffffu) * inv, bf16_to_f32(v.x >> 16) * inv, bf16_to_f32(v.y & 0xffffu) * inv, bf16_to_f32(v.y >> 16) * inv);
}
__device__ __forceinline__ uint64_t w25_bf16x8_to_fp8x8(uint4 v, float inv) {
    return static_cast<uint64_t>(w25_bf16x4_to_fp8x4(make_uint2(v.x, v.y), inv)) | (static_cast<uint64_t>(w25_bf16x4_to_fp8x4(make_uint2(v.z, v.w), inv)) << 32);
}
__device__ __forceinline__ uint4 w25_bf16x16_to_fp8x16(uint4 a, uint4 b, float inv) {
    return make_uint4(w25_bf16x4_to_fp8x4(make_uint2(a.x, a.y), inv), w25_bf16x4_to_fp8x4(make_uint2(a.z, a.w), inv),
                      w25_bf16x4_to_fp8x4(make_uint2(b.x, b.y), inv), w25_bf16x4_to_fp8x4(make_uint2(b.z, b.w), inv));
}
__device__ __forceinline__ uint32_t w25_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a * inv)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(b * inv)))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(c * inv)))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(d * inv)))) << 24);
}
__device__ __forceinline__ uint2 w25_pack_bf16_4(float a, float b, float c, float d) {
    return make_uint2(f32_to_bf16_rn(a) | (f32_to_bf16_rn(b) << 16), f32_to_bf16_rn(c) | (f32_to_bf16_rn(d) << 16));
}
__device__ __forceinline__ uint2 w25_add_fp8_u2(uint2 lb, uint32_t pq, float ps) {
    const w25_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, false), f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, true);
    return w25_pack_bf16_4(fmaf(f0.x, ps, bf16_to_f32(lb.x & 0xffffu)), fmaf(f0.y, ps, bf16_to_f32(lb.x >> 16)),
                           fmaf(f1.x, ps, bf16_to_f32(lb.y & 0xffffu)), fmaf(f1.y, ps, bf16_to_f32(lb.y >> 16)));
}
__device__ __forceinline__ uint4 w25_add_fp8_u4(uint4 lb, uint32_t p0, uint32_t p1, float ps) {
    const uint2 a = w25_add_fp8_u2(make_uint2(lb.x, lb.y), p0, ps), b = w25_add_fp8_u2(make_uint2(lb.z, lb.w), p1, ps);
    return make_uint4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float w25_reduce_warps_max(const float* s, int nw) { float v = s[0]; for (int i = 1; i < nw; ++i) v = fmaxf(v, s[i]); return v; }
__device__ __forceinline__ float w25_reduce_warps_sum(const float* s, int nw) { float v = s[0]; for (int i = 1; i < nw; ++i) v += s[i]; return v; }
__device__ __forceinline__ int64_t w25_row_stride_128(int cols) { return (static_cast<int64_t>((cols + 15) & ~15) + 128) & ~static_cast<int64_t>(127); }

// Per-row deadlock-free PCIe barrier (foff=(r+1)*16 < p2p_fp8_flag_base=528; packed 64b pair scales -> 1 SCOPE_SYS ld).
__device__ __forceinline__ void w25_p2p_row_sync(
    int r, int tid, uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq,
    const uint8_t* loc_sc, float* s_ps_a, float* s_ps_b) {
    w25_wait_stores();
    w25_lds_barrier();
    const int foff = (r + 1) * 16;
    if (tid == 0) {
        const uint32_t next = __hip_atomic_load(local_seq + foff, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        __hip_atomic_store(local_seq + foff, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(remote_flag + foff, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (static_cast<int32_t>(__hip_atomic_load(local_flag + foff, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {}
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (s_ps_b != nullptr) {
            const uint64_t sc64 = w25_sys_ld64(loc_sc);
            *s_ps_a = __uint_as_float(static_cast<uint32_t>(sc64));
            *s_ps_b = __uint_as_float(static_cast<uint32_t>(sc64 >> 32));
        } else {
            *s_ps_a = w25_sys_ldf32(loc_sc);
        }
    }
    w25_lds_barrier();
}

__device__ __forceinline__ int w25_eff_rows_checked(
    const int32_t* d_skip_flag, const int32_t* d_actual_rows, int max_rows, int r) {
    if (d_skip_flag != nullptr &&
        __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return 0;
    int lim = (d_actual_rows != nullptr)
                  ? static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
                  : max_rows;
    if (lim > max_rows) lim = max_rows;
    return (r < lim) ? lim : 0;
}

__device__ __forceinline__ float w25_load_row_vgpr16(const uint4* src4, int n16, int n8, int tid, uint4 (&rv)[2]) {
    const int ch0 = tid * 2;
    if (tid < n16) { rv[0] = src4[ch0]; rv[1] = src4[ch0 + 1]; return fmaxf(w25_u4_bf16_amax(rv[0]), w25_u4_bf16_amax(rv[1])); }
    if (ch0 < n8) { rv[0] = src4[ch0]; rv[1] = make_uint4(0u, 0u, 0u, 0u); return w25_u4_bf16_amax(rv[0]); }
    rv[0] = make_uint4(0u, 0u, 0u, 0u); rv[1] = make_uint4(0u, 0u, 0u, 0u);
    return 0.0f;
}
__device__ __forceinline__ void w25_push_fp8_data(const uint4 (&rv)[2], int n16, int n8, int tid, float inv, uint8_t* peer_row) {
    if (tid < n16) w25_sys_st128(peer_row + tid * 16, w25_bf16x16_to_fp8x16(rv[0], rv[1], inv));
    else if (tid * 2 < n8) w25_sys_st64(peer_row + tid * 16, w25_bf16x8_to_fp8x8(rv[0], inv));
}
__device__ __forceinline__ void w25_push_fp8_vgpr16(
    const uint4 (&rv)[2], int n16, int n8, int tid, float atot, uint8_t* peer_row, int64_t sc_off) {
    const float sc = atot * (1.0f / 448.0f), inv = (atot > 0.0f) ? (448.0f * w25_rcpf(atot)) : 0.0f;
    if (tid == 0) w25_sys_st32(peer_row + sc_off, __float_as_uint(sc));
    w25_push_fp8_data(rv, n16, n8, tid, inv, peer_row);
}

__device__ __forceinline__ void w25_load_wres_lds(
    int tid, int nres, bool do_read, const uint16_t* write_logit, const uint16_t* ret_logit,
    const uint16_t* read_logit, float max_forget, float* s_ww, float* s_ret, float* s_rf) {
    if (tid < 8) {
        if (tid < nres) {
            s_ww[tid] = 2.0f * w25_sigmoid_fast(bf16_to_f32(write_logit[tid]));
            s_ret[tid] = 1.0f - max_forget * w25_sigmoid_fast(-bf16_to_f32(ret_logit[tid]));
            s_rf[tid] = do_read ? w25_sigmoid_fast(bf16_to_f32(read_logit[tid])) : 0.0f;
        } else {
            s_ww[tid] = 0.0f; s_ret[tid] = 1.0f; s_rf[tid] = 0.0f;
        }
    }
}

__device__ __forceinline__ float w25_wres_half8(
    uint4 lb, uint32_t pq0, uint32_t pq1, float ps, float* sbase, int base,
    int nres, int dim, const float* s_ww, const float* s_ret, const float* s_rf,
    bool do_read, uint4& out_mix) {
    const w25_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq0, false), f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq0, true);
    const w25_f2 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pq1, false), f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pq1, true);
    const float u0 = bf16r(fmaf(f0.x, ps, bf16_to_f32(lb.x & 0xffffu))), u1 = bf16r(fmaf(f0.y, ps, bf16_to_f32(lb.x >> 16)));
    const float u2 = bf16r(fmaf(f1.x, ps, bf16_to_f32(lb.y & 0xffffu))), u3 = bf16r(fmaf(f1.y, ps, bf16_to_f32(lb.y >> 16)));
    const float u4 = bf16r(fmaf(f2.x, ps, bf16_to_f32(lb.z & 0xffffu))), u5 = bf16r(fmaf(f2.y, ps, bf16_to_f32(lb.z >> 16)));
    const float u6 = bf16r(fmaf(f3.x, ps, bf16_to_f32(lb.w & 0xffffu))), u7 = bf16r(fmaf(f3.y, ps, bf16_to_f32(lb.w >> 16)));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    auto upd = [&](float* sp, float4& sa, float4& sb, float rw, float ww) {
        sa.x = fmaf(sa.x, rw, u0 * ww); sa.y = fmaf(sa.y, rw, u1 * ww); sa.z = fmaf(sa.z, rw, u2 * ww); sa.w = fmaf(sa.w, rw, u3 * ww);
        sb.x = fmaf(sb.x, rw, u4 * ww); sb.y = fmaf(sb.y, rw, u5 * ww); sb.z = fmaf(sb.z, rw, u6 * ww); sb.w = fmaf(sb.w, rw, u7 * ww);
        w25_nt_st_f4(sp, sa); w25_nt_st_f4(sp + 4, sb);
    };
    auto add_rf = [&](const float4& sa, const float4& sb, float rf) {
        a0 = fmaf(rf, sa.x, a0); a1 = fmaf(rf, sa.y, a1); a2 = fmaf(rf, sa.z, a2); a3 = fmaf(rf, sa.w, a3);
        a4 = fmaf(rf, sb.x, a4); a5 = fmaf(rf, sb.y, a5); a6 = fmaf(rf, sb.z, a6); a7 = fmaf(rf, sb.w, a7);
    };
    if (nres == 4) {
        // 2-stream pipeline: keep next stream NT loads in flight while updating+accumulating current stream.
        float *sp0 = sbase + base, *sp1 = sp0 + dim, *sp2 = sp1 + dim, *sp3 = sp2 + dim;
        float4 sa0 = w25_nt_ld_f4(sp0), sb0 = w25_nt_ld_f4(sp0 + 4);
        float4 sa1 = w25_nt_ld_f4(sp1), sb1 = w25_nt_ld_f4(sp1 + 4);
        upd(sp0, sa0, sb0, s_ret[0], s_ww[0]); if (do_read) add_rf(sa0, sb0, s_rf[0]);
        float4 sa2 = w25_nt_ld_f4(sp2), sb2 = w25_nt_ld_f4(sp2 + 4);
        upd(sp1, sa1, sb1, s_ret[1], s_ww[1]); if (do_read) add_rf(sa1, sb1, s_rf[1]);
        float4 sa3 = w25_nt_ld_f4(sp3), sb3 = w25_nt_ld_f4(sp3 + 4);
        upd(sp2, sa2, sb2, s_ret[2], s_ww[2]); if (do_read) add_rf(sa2, sb2, s_rf[2]);
        upd(sp3, sa3, sb3, s_ret[3], s_ww[3]); if (do_read) add_rf(sa3, sb3, s_rf[3]);
    } else {
        for (int s = 0; s < nres; ++s) {
            float* sp = sbase + static_cast<int64_t>(s) * dim + base;
            float4 sa = w25_nt_ld_f4(sp), sb = w25_nt_ld_f4(sp + 4);
            upd(sp, sa, sb, s_ret[s], s_ww[s]);
            if (do_read) add_rf(sa, sb, s_rf[s]);
        }
    }
    if (!do_read) return 0.0f;
    const float m0 = bf16r(a0), m1 = bf16r(a1), m2 = bf16r(a2), m3 = bf16r(a3);
    const float m4 = bf16r(a4), m5 = bf16r(a5), m6 = bf16r(a6), m7 = bf16r(a7);
    const uint2 lo = w25_pack_bf16_4(m0, m1, m2, m3), hi = w25_pack_bf16_4(m4, m5, m6, m7);
    out_mix = make_uint4(lo.x, lo.y, hi.x, hi.y);
    return ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)) + ((m4 * m4 + m5 * m5) + (m6 * m6 + m7 * m7));
}

// Fused 128-bit peer FP8 unpack + VGPR local_out add + NT WideResidual + RMSNorm + b128 INT8-g32/FP8 quant.
__device__ __forceinline__ void w25_wres_norm_quant_row(
    uint4 (&rv)[2], uint4 pq, float ps, float* sbase,
    const float* s_ww, const float* s_ret, const float* s_rf,
    const uint16_t* norm_w, uint16_t* norm_out, uint8_t* q_out, float* q_sc,
    int q_mode, bool do_read, int r, int nres, int dim, float eps,
    int tid, int lane, int warp, int nwarps, float* s_red) {
    const int n16 = dim >> 4, ng = dim >> 5;
    float sum_sq = 0.0f;
    if (tid < n16) {
        const int base = tid << 4;
        sum_sq = w25_wres_half8(rv[0], pq.x, pq.y, ps, sbase, base, nres, dim, s_ww, s_ret, s_rf, do_read, rv[0]);
        sum_sq += w25_wres_half8(rv[1], pq.z, pq.w, ps, sbase, base + 8, nres, dim, s_ww, s_ret, s_rf, do_read, rv[1]);
    }
    if (!do_read) return;

    sum_sq = w25_wave_sum(sum_sq);
    if (lane == 0) s_red[warp] = sum_sq;
    w25_lds_barrier();
    const float inv = rsqrtf(w25_reduce_warps_sum(s_red, nwarps) * w25_rcpf(static_cast<float>(dim)) + eps);

    const int64_t roff = static_cast<int64_t>(r) * dim;
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* dst4 = (norm_out != nullptr) ? reinterpret_cast<uint4*>(norm_out + roff) : nullptr;
    uint4* q4 = (q_out != nullptr) ? reinterpret_cast<uint4*>(q_out + roff) : nullptr;
    const bool do_q = (q4 != nullptr && q_sc != nullptr && q_mode != 0);
    float row_amax = 0.0f;
    if (tid < n16) {
        const uint4 nw0 = nw4[tid * 2], nw1 = nw4[tid * 2 + 1];
        float vf[16];
        float lmax = 0.0f;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint4 nw = (g == 0) ? nw0 : nw1, mv = rv[g];
            const float v0 = bf16r(bf16_to_f32(mv.x & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu));
            const float v1 = bf16r(bf16_to_f32(mv.x >> 16) * inv * bf16_to_f32(nw.x >> 16));
            const float v2 = bf16r(bf16_to_f32(mv.y & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu));
            const float v3 = bf16r(bf16_to_f32(mv.y >> 16) * inv * bf16_to_f32(nw.y >> 16));
            const float v4 = bf16r(bf16_to_f32(mv.z & 0xffffu) * inv * bf16_to_f32(nw.z & 0xffffu));
            const float v5 = bf16r(bf16_to_f32(mv.z >> 16) * inv * bf16_to_f32(nw.z >> 16));
            const float v6 = bf16r(bf16_to_f32(mv.w & 0xffffu) * inv * bf16_to_f32(nw.w & 0xffffu));
            const float v7 = bf16r(bf16_to_f32(mv.w >> 16) * inv * bf16_to_f32(nw.w >> 16));
            const uint2 olo = w25_pack_bf16_4(v0, v1, v2, v3), ohi = w25_pack_bf16_4(v4, v5, v6, v7);
            const uint4 ov = make_uint4(olo.x, olo.y, ohi.x, ohi.y);
            if (dst4 != nullptr) dst4[tid * 2 + g] = ov;
            const float hm = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                   fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            lmax = fmaxf(lmax, hm);
            if (do_q && q_mode == 2) {
                vf[g * 8 + 0] = v0; vf[g * 8 + 1] = v1; vf[g * 8 + 2] = v2; vf[g * 8 + 3] = v3;
                vf[g * 8 + 4] = v4; vf[g * 8 + 5] = v5; vf[g * 8 + 6] = v6; vf[g * 8 + 7] = v7;
            } else if (do_q && q_mode == 1) rv[g] = ov;
        }
        if (do_q && q_mode == 2) {
            const float gmax = fmaxf(lmax, w25_dpp_f<0xb1>(lmax));
            const float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (gmax > 0.0f) ? (127.0f * w25_rcpf(gmax)) : 0.0f;
            q4[tid] = make_uint4(w25_pack_i8_4(vf[0], vf[1], vf[2], vf[3], qinv), w25_pack_i8_4(vf[4], vf[5], vf[6], vf[7], qinv),
                                 w25_pack_i8_4(vf[8], vf[9], vf[10], vf[11], qinv), w25_pack_i8_4(vf[12], vf[13], vf[14], vf[15], qinv));
            if ((lane & 1) == 0) q_sc[static_cast<int64_t>(r) * ng + (tid >> 1)] = sc;
        } else if (do_q && q_mode == 1) row_amax = lmax;
    }
    if (!do_q || q_mode != 1) return;

    row_amax = w25_wave_max(row_amax);
    if (lane == 0) s_red[warp] = row_amax;
    w25_lds_barrier();
    const float atot = w25_reduce_warps_max(s_red, nwarps);
    const float qinv = (atot > 0.0f) ? (448.0f * w25_rcpf(atot)) : 0.0f;
    if (tid == 0) q_sc[r] = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
    if (tid < n16) q4[tid] = w25_bf16x16_to_fp8x16(rv[0], rv[1], qinv);
}

// Pair preload + Warp-0 single-warp buf_b early push + packed 64b (sc_a, sc_b) push.
__device__ __forceinline__ void w25_pair_load_and_push(
    const uint4* src_a, const uint4* src_b, int na16, int na8, int nb16, int nb8,
    int tid, int lane, int warp, int nwarps, float* s_red,
    uint8_t* peer_row, int64_t sc_off_a, int64_t stride_a, uint4 (&rv)[2], uint4 (&rvb)[2]) {
    rv[0] = make_uint4(0u, 0u, 0u, 0u); rv[1] = make_uint4(0u, 0u, 0u, 0u);
    rvb[0] = make_uint4(0u, 0u, 0u, 0u); rvb[1] = make_uint4(0u, 0u, 0u, 0u);
    const int ch0 = tid * 2;
    if (tid < na16) { rv[0] = src_a[ch0]; rv[1] = src_a[ch0 + 1]; }
    else if (ch0 < na8) { rv[0] = src_a[ch0]; }
    if (nb8 > 0) {
        if (tid < nb16) { rvb[0] = src_b[ch0]; rvb[1] = src_b[ch0 + 1]; }
        else if (ch0 < nb8) { rvb[0] = src_b[ch0]; }
    }
    const float amax_a = w25_wave_max(fmaxf(w25_u4_bf16_amax(rv[0]), w25_u4_bf16_amax(rv[1])));
    float atot_b = 0.0f;
    const bool b_single_warp = (nb8 > 0 && nb8 <= 64);
    if (b_single_warp) {
        if (warp == 0) {
            atot_b = w25_wave_max(fmaxf(w25_u4_bf16_amax(rvb[0]), w25_u4_bf16_amax(rvb[1])));
            w25_push_fp8_data(rvb, nb16, nb8, tid, (atot_b > 0.0f) ? (448.0f * w25_rcpf(atot_b)) : 0.0f, peer_row + stride_a);
        }
    } else if (nb8 > 0) {
        const float amax_b = w25_wave_max(fmaxf(w25_u4_bf16_amax(rvb[0]), w25_u4_bf16_amax(rvb[1])));
        if (lane == 0) s_red[8 + warp] = amax_b;
    }
    if (lane == 0) s_red[warp] = amax_a;
    w25_lds_barrier();
    const float atot_a = w25_reduce_warps_max(s_red, nwarps);
    if (nb8 > 0 && !b_single_warp) {
        atot_b = w25_reduce_warps_max(s_red + 8, nwarps);
        w25_push_fp8_data(rvb, nb16, nb8, tid, (atot_b > 0.0f) ? (448.0f * w25_rcpf(atot_b)) : 0.0f, peer_row + stride_a);
    }
    if (tid == 0) {
        const uint32_t sca = __float_as_uint(atot_a * (1.0f / 448.0f));
        if (nb8 > 0) {
            const uint32_t scb = __float_as_uint(atot_b * (1.0f / 448.0f));
            w25_sys_st64(peer_row + sc_off_a, static_cast<uint64_t>(sca) | (static_cast<uint64_t>(scb) << 32));
        } else w25_sys_st32(peer_row + sc_off_a, sca);
    }
    w25_push_fp8_data(rv, na16, na8, tid, (atot_a > 0.0f) ? (448.0f * w25_rcpf(atot_a)) : 0.0f, peer_row);
}

}  // namespace

extern "C" {

// Single-handshake 128B-aligned b128 FP8-wire P2P AR + WideResidual + RMSNorm + INT8-g32/FP8 quant (M=1..64).
__global__ void __launch_bounds__(256) tf_ml5_w25_p2p_fp8_ar_wres_quant(
    const uint16_t* __restrict__ buf, uint8_t* __restrict__ peer_in, const uint8_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t max_rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r < 0 || r >= max_rows || max_rows > 64 || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    const int eff = w25_eff_rows_checked(d_skip_flag, d_actual_rows, max_rows, r);
    if (eff <= 0) return;

    __shared__ float s_red[8], s_ww[8], s_ret[8], s_rf[8], s_ps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const int n16 = dim >> 4, n8 = dim >> 3;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && (norm_out != nullptr || q_out != nullptr));
    uint4 rv[2];
    float amax = w25_wave_max(w25_load_row_vgpr16(reinterpret_cast<const uint4*>(buf + static_cast<int64_t>(r) * dim), n16, n8, tid, rv));
    if (lane == 0) s_red[warp] = amax;
    w25_lds_barrier();

    const int64_t sc_off = static_cast<int64_t>((dim + 15) & ~15), stride = w25_row_stride_128(dim);
    uint8_t* peer_row = peer_in + static_cast<int64_t>(r) * stride;
    const uint8_t* loc_row = local_in + static_cast<int64_t>(r) * stride;
    w25_push_fp8_vgpr16(rv, n16, n8, tid, w25_reduce_warps_max(s_red, nwarps), peer_row, sc_off);
    w25_load_wres_lds(tid, nres, do_read, write_logit, ret_logit, read_logit, max_forget, s_ww, s_ret, s_rf);
    w25_p2p_row_sync(r, tid, remote_flag, local_flag, local_seq, loc_row + sc_off, &s_ps, nullptr);

    const uint4 pq = (tid < n16) ? w25_sys_ld128(loc_row + tid * 16) : make_uint4(0u, 0u, 0u, 0u);
    w25_wres_norm_quant_row(rv, pq, s_ps, streams + static_cast<int64_t>(r) * nres * dim,
                            s_ww, s_ret, s_rf, norm_w, norm_out, q_out, q_sc, q_mode, do_read, r, nres, dim, eps,
                            tid, lane, warp, nwarps, s_red);
}

// Single-handshake 128B b128 FP8 Pair P2P AR (mixer+latent) + WRes + Norm + quant (64b scales + dual b128).
__global__ void __launch_bounds__(256) tf_ml5_w25_p2p_fp8_ar_pair_wres_quant(
    const uint16_t* __restrict__ buf_a, int32_t max_rows, int32_t dim,
    uint16_t* __restrict__ buf_b, int32_t lat,
    uint8_t* __restrict__ peer_in, const uint8_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t nres, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r < 0 || r >= max_rows || max_rows > 64 || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096 ||
        lat < 0 || (lat & 7) != 0 || lat > 1024) return;
    const int eff = w25_eff_rows_checked(d_skip_flag, d_actual_rows, max_rows, r);
    if (eff <= 0) return;

    __shared__ float s_red[16], s_ww[8], s_ret[8], s_rf[8], s_ps_a, s_ps_b;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const int na16 = dim >> 4, na8 = dim >> 3, nb16 = lat >> 4, nb8 = lat >> 3;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && (norm_out != nullptr || q_out != nullptr));
    const int64_t sc_off_a = static_cast<int64_t>((dim + 15) & ~15), stride_a = w25_row_stride_128(dim);
    const int64_t stride_b = (nb8 > 0) ? w25_row_stride_128(lat) : 0;
    const int64_t stride = stride_a + stride_b;
    uint8_t* peer_row = peer_in + static_cast<int64_t>(r) * stride;
    const uint8_t* loc_row = local_in + static_cast<int64_t>(r) * stride;
    const uint4* src_a = reinterpret_cast<const uint4*>(buf_a + static_cast<int64_t>(r) * dim);
    uint4* dst_b = (nb8 > 0) ? reinterpret_cast<uint4*>(buf_b + static_cast<int64_t>(r) * lat) : nullptr;

    uint4 rv[2], rvb[2];
    w25_pair_load_and_push(src_a, dst_b, na16, na8, nb16, nb8, tid, lane, warp, nwarps, s_red,
                           peer_row, sc_off_a, stride_a, rv, rvb);
    // Hide logit DRAM loads + sigmoid exp/rcp behind in-flight PCIe payload stores.
    w25_load_wres_lds(tid, nres, do_read, write_logit, ret_logit, read_logit, max_forget, s_ww, s_ret, s_rf);
    w25_p2p_row_sync(r, tid, remote_flag, local_flag, local_seq, loc_row + sc_off_a, &s_ps_a, (nb8 > 0) ? &s_ps_b : nullptr);

    // Overlap loc_a + loc_b SCOPE_SYS b128 loads in 1 single waitcnt for Warp 0.
    const int ch0 = tid * 2;
    uint4 pq_a = make_uint4(0u, 0u, 0u, 0u);
    if (nb8 > 0 && tid < nb16 && tid < na16) {
        uint4 pq_b;
        w25_sys_ld128_pair(loc_row + tid * 16, loc_row + stride_a + tid * 16, pq_a, pq_b);
        const float ps_b = s_ps_b;
        dst_b[ch0] = w25_add_fp8_u4(rvb[0], pq_b.x, pq_b.y, ps_b);
        dst_b[ch0 + 1] = w25_add_fp8_u4(rvb[1], pq_b.z, pq_b.w, ps_b);
    } else {
        if (tid < na16) pq_a = w25_sys_ld128(loc_row + tid * 16);
        if (nb8 > 0) {
            const float ps_b = s_ps_b;
            if (tid < nb16) {
                const uint4 pq_b = w25_sys_ld128(loc_row + stride_a + tid * 16);
                dst_b[ch0] = w25_add_fp8_u4(rvb[0], pq_b.x, pq_b.y, ps_b);
                dst_b[ch0 + 1] = w25_add_fp8_u4(rvb[1], pq_b.z, pq_b.w, ps_b);
            } else if (ch0 < nb8) {
                const uint64_t pq64 = w25_sys_ld64(loc_row + stride_a + tid * 16);
                dst_b[ch0] = w25_add_fp8_u4(rvb[0], static_cast<uint32_t>(pq64), static_cast<uint32_t>(pq64 >> 32), ps_b);
            }
        }
    }
    w25_wres_norm_quant_row(rv, pq_a, s_ps_a, streams + static_cast<int64_t>(r) * nres * dim,
                            s_ww, s_ret, s_rf, norm_w, norm_out, q_out, q_sc, q_mode, do_read, r, nres, dim, eps,
                            tid, lane, warp, nwarps, s_red);
}

// Single-handshake 128B-aligned b128 FP8-wire P2P BF16 AllReduce (M=1..64, cols<=4096).
__global__ void __launch_bounds__(256) tf_ml5_w25_p2p_fp8_ar_bf16(
    uint16_t* __restrict__ buf, uint8_t* __restrict__ peer_in, const uint8_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t max_rows, int32_t cols) {
    const int r = static_cast<int>(blockIdx.x);
    if (r < 0 || r >= max_rows || max_rows > 64 || cols <= 0 || (cols & 7) != 0 || cols > 4096) return;
    const int eff = w25_eff_rows_checked(d_skip_flag, d_actual_rows, max_rows, r);
    if (eff <= 0) return;

    __shared__ float s_red[8], s_ps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const int n16 = cols >> 4, n8 = cols >> 3;
    uint4* row4 = reinterpret_cast<uint4*>(buf + static_cast<int64_t>(r) * cols);
    uint4 rv[2];
    float amax = w25_wave_max(w25_load_row_vgpr16(row4, n16, n8, tid, rv));
    if (lane == 0) s_red[warp] = amax;
    w25_lds_barrier();

    const int64_t sc_off = static_cast<int64_t>((cols + 15) & ~15), stride = w25_row_stride_128(cols);
    uint8_t* peer_row = peer_in + static_cast<int64_t>(r) * stride;
    const uint8_t* loc_row = local_in + static_cast<int64_t>(r) * stride;
    w25_push_fp8_vgpr16(rv, n16, n8, tid, w25_reduce_warps_max(s_red, nwarps), peer_row, sc_off);
    w25_p2p_row_sync(r, tid, remote_flag, local_flag, local_seq, loc_row + sc_off, &s_ps, nullptr);

    const float ps = s_ps;
    if (tid < n16) {
        const uint4 pq = w25_sys_ld128(loc_row + tid * 16);
        row4[tid * 2] = w25_add_fp8_u4(rv[0], pq.x, pq.y, ps);
        row4[tid * 2 + 1] = w25_add_fp8_u4(rv[1], pq.z, pq.w, ps);
    } else if (tid * 2 < n8) {
        const uint64_t pq64 = w25_sys_ld64(loc_row + tid * 16);
        row4[tid * 2] = w25_add_fp8_u4(rv[0], static_cast<uint32_t>(pq64), static_cast<uint32_t>(pq64 >> 32), ps);
    }
}

// Single-handshake 128B-aligned b128 FP8-wire Pair P2P BF16 AllReduce (M=1..64, packed 64b scales + dual b128).
__global__ void __launch_bounds__(256) tf_ml5_w25_p2p_fp8_ar_pair_bf16(
    uint16_t* __restrict__ buf_a, int32_t max_rows, int32_t cols_a,
    uint16_t* __restrict__ buf_b, int32_t cols_b,
    uint8_t* __restrict__ peer_in, const uint8_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag) {
    const int r = static_cast<int>(blockIdx.x);
    if (r < 0 || r >= max_rows || max_rows > 64 || cols_a <= 0 || (cols_a & 7) != 0 || cols_a > 4096 ||
        cols_b < 0 || (cols_b & 7) != 0 || cols_b > 1024) return;
    const int eff = w25_eff_rows_checked(d_skip_flag, d_actual_rows, max_rows, r);
    if (eff <= 0) return;

    __shared__ float s_red[16], s_ps_a, s_ps_b;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const int na16 = cols_a >> 4, na8 = cols_a >> 3, nb16 = cols_b >> 4, nb8 = cols_b >> 3;
    const int64_t sc_off_a = static_cast<int64_t>((cols_a + 15) & ~15), stride_a = w25_row_stride_128(cols_a);
    const int64_t stride_b = (nb8 > 0) ? w25_row_stride_128(cols_b) : 0;
    const int64_t stride = stride_a + stride_b;
    uint8_t* peer_row = peer_in + static_cast<int64_t>(r) * stride;
    const uint8_t* loc_row = local_in + static_cast<int64_t>(r) * stride;
    uint4* row_a = reinterpret_cast<uint4*>(buf_a + static_cast<int64_t>(r) * cols_a);
    uint4* row_b = (nb8 > 0) ? reinterpret_cast<uint4*>(buf_b + static_cast<int64_t>(r) * cols_b) : nullptr;
    uint4 rv[2], rvb[2];
    w25_pair_load_and_push(row_a, row_b, na16, na8, nb16, nb8, tid, lane, warp, nwarps, s_red,
                           peer_row, sc_off_a, stride_a, rv, rvb);
    w25_p2p_row_sync(r, tid, remote_flag, local_flag, local_seq, loc_row + sc_off_a, &s_ps_a, (nb8 > 0) ? &s_ps_b : nullptr);

    const int ch0 = tid * 2;
    const float ps_a = s_ps_a;
    if (nb8 > 0 && tid < nb16 && tid < na16) {
        uint4 pq_a, pq_b;
        w25_sys_ld128_pair(loc_row + tid * 16, loc_row + stride_a + tid * 16, pq_a, pq_b);
        const float ps_b = s_ps_b;
        row_a[ch0] = w25_add_fp8_u4(rv[0], pq_a.x, pq_a.y, ps_a);
        row_a[ch0 + 1] = w25_add_fp8_u4(rv[1], pq_a.z, pq_a.w, ps_a);
        row_b[ch0] = w25_add_fp8_u4(rvb[0], pq_b.x, pq_b.y, ps_b);
        row_b[ch0 + 1] = w25_add_fp8_u4(rvb[1], pq_b.z, pq_b.w, ps_b);
    } else {
        if (tid < na16) {
            const uint4 pq = w25_sys_ld128(loc_row + tid * 16);
            row_a[ch0] = w25_add_fp8_u4(rv[0], pq.x, pq.y, ps_a);
            row_a[ch0 + 1] = w25_add_fp8_u4(rv[1], pq.z, pq.w, ps_a);
        } else if (ch0 < na8) {
            const uint64_t pq64 = w25_sys_ld64(loc_row + tid * 16);
            row_a[ch0] = w25_add_fp8_u4(rv[0], static_cast<uint32_t>(pq64), static_cast<uint32_t>(pq64 >> 32), ps_a);
        }
        if (nb8 > 0) {
            const uint8_t* loc_b = loc_row + stride_a;
            const float ps_b = s_ps_b;
            if (tid < nb16) {
                const uint4 pq = w25_sys_ld128(loc_b + tid * 16);
                row_b[ch0] = w25_add_fp8_u4(rvb[0], pq.x, pq.y, ps_b);
                row_b[ch0 + 1] = w25_add_fp8_u4(rvb[1], pq.z, pq.w, ps_b);
            } else if (ch0 < nb8) {
                const uint64_t pq64 = w25_sys_ld64(loc_b + tid * 16);
                row_b[ch0] = w25_add_fp8_u4(rvb[0], static_cast<uint32_t>(pq64), static_cast<uint32_t>(pq64 >> 32), ps_b);
            }
        }
    }
}

}  // extern "C"
