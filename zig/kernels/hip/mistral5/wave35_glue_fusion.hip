// SPDX-License-Identifier: Apache-2.0 | Mistral 5 W44B: Dual-readout P2P AR+WRes & Roofline Router+Down+TopK+Bucket512.
#include "exl3_common.hpp"

namespace {
typedef float w35_f2 __attribute__((ext_vector_type(2)));
typedef float w35_f4v __attribute__((ext_vector_type(4)));
typedef float w35_f8v __attribute__((ext_vector_type(8)));
typedef uint32_t w35_u4v __attribute__((ext_vector_type(4)));
typedef __bf16 w35_bf2 __attribute__((ext_vector_type(2)));
typedef __bf16 w35_bf8 __attribute__((ext_vector_type(8)));
typedef const uint8_t __attribute__((address_space(1)))* w35_gptr;

__device__ __forceinline__ void w35_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w35_store_lds_barrier() { asm volatile("s_wait_storecnt_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w35_acq_dev_inv() { asm volatile("global_inv scope:SCOPE_DEV\ns_wait_loadcnt 0" ::: "memory"); }
__device__ __forceinline__ float w35_sigmoid_fast(float x) { return __builtin_amdgcn_rcpf(1.0f + exp2f(-x * 1.4426950408889634f)); }
__device__ __forceinline__ void w35_wait_stores() { asm volatile("s_wait_storecnt 0" ::: "memory"); }
__device__ __forceinline__ float w35_rcpf(float x) { return __builtin_amdgcn_rcpf(x); }
__device__ __forceinline__ float4 w35_nt_f4(const void* p) { const w35_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w35_f4v*>(p)); return make_float4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ void w35_nt_st_f4(void* p, float4 v) { __builtin_nontemporal_store(w35_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w35_f4v*>(p)); }
__device__ __forceinline__ void w35_sys_st32(void* p, uint32_t v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ uint32_t w35_sys_ld32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void w35_dev_st32(void* p, uint32_t v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ uint32_t w35_dev_ld32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ void w35_sys_st128(void* p, uint4 v) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p); const w35_u4v vec = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(addr), "v"(vec) : "memory");
}
__device__ __forceinline__ uint4 w35_sys_ld128(const void* p) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p); w35_u4v vec;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\ns_wait_loadcnt 0" : "=&v"(vec) : "v"(addr) : "memory");
    return make_uint4(vec[0], vec[1], vec[2], vec[3]);
}
__device__ __forceinline__ w35_gptr w35_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return reinterpret_cast<w35_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
__device__ __forceinline__ uint4 w35_nt_u4_b(w35_gptr b, uint32_t o) { const w35_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w35_u4v __attribute__((address_space(1)))*>(b + o)); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint4 w35_ld_u4_b(w35_gptr b, uint32_t o) { const w35_u4v v = *reinterpret_cast<const w35_u4v __attribute__((address_space(1)))*>(b + o); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ void w35_st128_swz(void* b, int r, int k, uint4 v) { *reinterpret_cast<uint4*>(static_cast<uint8_t*>(b) + r * 128 + (k ^ (r & 7)) * 16) = v; }
__device__ __forceinline__ uint4 w35_ld128_swz(const void* b, int r, int k) { return *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(b) + r * 128 + (k ^ (r & 7)) * 16); }
__device__ __forceinline__ bool w35_done_last(uint32_t* cnt, uint32_t target, uint32_t* s_prev, int tid) {
    w35_store_lds_barrier();
    if (tid == 0) *s_prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w35_lds_barrier();
    const uint32_t prev = *s_prev;
    w35_lds_barrier();
    if (prev != target) return false;
    w35_acq_dev_inv();
    if (tid == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return true;
}
template <int CTRL> __device__ __forceinline__ uint32_t w35_dpp_u(uint32_t u) { return __builtin_amdgcn_update_dpp(u, u, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w35_perm16_u(uint32_t u, uint32_t s0, uint32_t s1) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(u), static_cast<int>(u), s0, s1, false, false)); }
__device__ __forceinline__ uint32_t w35_permx16_u(uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(u), static_cast<int>(u), 0x76543210u, 0xfedcba98u, false, false)); }
__device__ __forceinline__ float w35_wave_max(float v) {
    v = fmaxf(v, __uint_as_float(w35_dpp_u<0xb1>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w35_dpp_u<0x4e>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w35_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w35_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, __uint_as_float(w35_permx16_u(__float_as_uint(v))));
}
__device__ __forceinline__ float w35_wave_sum(float v) {
    v += __uint_as_float(w35_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w35_dpp_u<0x4e>(__float_as_uint(v)));
    v += __uint_as_float(w35_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
    v += __uint_as_float(w35_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w35_permx16_u(__float_as_uint(v)));
}
// 0-bpermute Wave32 exclusive prefix scan using row_shr DPP + permlanex16 broadcast.
__device__ __forceinline__ int32_t w35_wave_excl_scan(int32_t v, int lane) {
    uint32_t x = static_cast<uint32_t>(v);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x118, 0xf, 0xf, true);
    const uint32_t hi15 = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(x), static_cast<int>(x), 0xffffffffu, 0xffffffffu, false, false));
    if (lane >= 16) x += hi15;
    return static_cast<int32_t>(x) - v;
}
__device__ __forceinline__ void w35_argmax_cmp(float& bv, int32_t& bi, float cv, int32_t ci) { if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; } }
__device__ __forceinline__ void w35_wave_argmax(float& bv, int32_t& bi) {
    w35_argmax_cmp(bv, bi, __uint_as_float(w35_dpp_u<0xb1>(__float_as_uint(bv))), static_cast<int32_t>(w35_dpp_u<0xb1>(static_cast<uint32_t>(bi))));
    w35_argmax_cmp(bv, bi, __uint_as_float(w35_dpp_u<0x4e>(__float_as_uint(bv))), static_cast<int32_t>(w35_dpp_u<0x4e>(static_cast<uint32_t>(bi))));
    w35_argmax_cmp(bv, bi, __uint_as_float(w35_perm16_u(__float_as_uint(bv), 0x32107654u, 0xba98fedcu)), static_cast<int32_t>(w35_perm16_u(static_cast<uint32_t>(bi), 0x32107654u, 0xba98fedcu)));
    w35_argmax_cmp(bv, bi, __uint_as_float(w35_perm16_u(__float_as_uint(bv), 0xfedcba98u, 0x76543210u)), static_cast<int32_t>(w35_perm16_u(static_cast<uint32_t>(bi), 0xfedcba98u, 0x76543210u)));
    w35_argmax_cmp(bv, bi, __uint_as_float(w35_permx16_u(__float_as_uint(bv))), static_cast<int32_t>(w35_permx16_u(static_cast<uint32_t>(bi))));
}
__device__ __forceinline__ float w35_bf16_dot2(uint32_t w, uint32_t x, float acc) { return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w35_bf2, w), __builtin_bit_cast(w35_bf2, x), acc, false); }
__device__ __forceinline__ float w35_bf16_dot8(uint4 wv, uint4 xv, float acc) { return w35_bf16_dot2(wv.w, xv.w, w35_bf16_dot2(wv.z, xv.z, w35_bf16_dot2(wv.y, xv.y, w35_bf16_dot2(wv.x, xv.x, acc)))); }
__device__ __forceinline__ uint2 w35_pack_bf16_4(float a, float b, float c, float d) { return make_uint2(f32_to_bf16_rn(a) | (f32_to_bf16_rn(b) << 16), f32_to_bf16_rn(c) | (f32_to_bf16_rn(d) << 16)); }
__device__ __forceinline__ uint32_t w35_i8b(float x) { return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(x)))); }
__device__ __forceinline__ uint32_t w35_pack_i8_4(float a, float b, float c, float d, float inv) {
    return w35_i8b(a * inv) | (w35_i8b(b * inv) << 8) | (w35_i8b(c * inv) << 16) | (w35_i8b(d * inv) << 24);
}
__device__ __forceinline__ uint32_t w35_pack_fp8_4(float a, float b, float c, float d) {
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), lo, true);
}
__device__ __forceinline__ uint64_t w35_bf16x8_to_fp8x8(uint4 v, float inv) {
    const uint32_t lo = w35_pack_fp8_4(bf16_to_f32(v.x & 0xffffu) * inv, bf16_to_f32(v.x >> 16) * inv, bf16_to_f32(v.y & 0xffffu) * inv, bf16_to_f32(v.y >> 16) * inv);
    const uint32_t hi = w35_pack_fp8_4(bf16_to_f32(v.z & 0xffffu) * inv, bf16_to_f32(v.z >> 16) * inv, bf16_to_f32(v.w & 0xffffu) * inv, bf16_to_f32(v.w >> 16) * inv);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}
__device__ __forceinline__ uint4 w35_bf16x16_to_fp8x16(uint4 a, uint4 b, float inv) {
    const uint64_t lo = w35_bf16x8_to_fp8x8(a, inv), hi = w35_bf16x8_to_fp8x8(b, inv);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32), static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32));
}
__device__ __forceinline__ float w35_u32_bf16_amax(uint32_t w) { return fmaxf(fabsf(bf16_to_f32(w & 0xffffu)), fabsf(bf16_to_f32(w >> 16))); }
__device__ __forceinline__ float w35_u4_bf16_amax(uint4 v) { return fmaxf(fmaxf(w35_u32_bf16_amax(v.x), w35_u32_bf16_amax(v.y)), fmaxf(w35_u32_bf16_amax(v.z), w35_u32_bf16_amax(v.w))); }
__device__ __forceinline__ float w35_red_warps_sum(const float* s, int nw) { float v = s[0]; for (int i = 1; i < nw; ++i) v += s[i]; return v; }
__device__ __forceinline__ float w35_red_warps_max(const float* s, int nw) { float v = s[0]; for (int i = 1; i < nw; ++i) v = fmaxf(v, s[i]); return v; }
__device__ __forceinline__ int64_t w35_row_stride_128(int cols) { return (static_cast<int64_t>((cols + 15) & ~15) + 128) & ~static_cast<int64_t>(127); }
__device__ __forceinline__ int32_t w35_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = static_cast<int32_t>(w35_dev_ld32(d_actual_rows));
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w35_is_skipped(const int32_t* d_skip_flag) { return (d_skip_flag != nullptr && w35_dev_ld32(d_skip_flag) != 0u); }
__device__ __forceinline__ void w35_p2p_row_sync(
    int r, int tid, uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq, const uint8_t* loc_sc, float* s_ps) {
    w35_wait_stores(); w35_lds_barrier();
    const int foff = (r + 1) * 16;
    if (tid == 0) {
        const uint32_t next = w35_dev_ld32(local_seq + foff) + 1u;
        w35_dev_st32(local_seq + foff, next);
        __hip_atomic_store(remote_flag + foff, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (static_cast<int32_t>(w35_sys_ld32(local_flag + foff) - next) < 0) {}
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        *s_ps = __uint_as_float(w35_sys_ld32(loc_sc));
    }
    w35_lds_barrier();
}

template <int RM>
__device__ __forceinline__ void w35_router_dot_pipe(
    const uint16_t* w_ptr, const uint16_t* x, int rem, int K, int v_beg, int v_end, int lane, float (&acc)[8]) {
    constexpr int RR = (RM > 0) ? RM : 8;
    const w35_gptr wb = w35_sgpr_ptr(w_ptr), xb = w35_sgpr_ptr(x);
    const uint32_t k_b = static_cast<uint32_t>(K) * 2u;
    int j = v_beg + lane;
    if (j >= v_end) return;
    uint4 wv = w35_nt_u4_b(wb, static_cast<uint32_t>(j) * 16u);
#pragma unroll 1
    for (; j < v_end; j += 32) {
        const uint4 nw = (j + 32 < v_end) ? w35_nt_u4_b(wb, static_cast<uint32_t>(j + 32) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t xo = static_cast<uint32_t>(j) * 16u;
#pragma unroll
        for (int r = 0; r < RR; ++r)
            if (RM > 0 || r < rem) acc[r] = w35_bf16_dot8(wv, w35_ld_u4_b(xb, static_cast<uint32_t>(r) * k_b + xo), acc[r]);
        wv = nw;
    }
}

// Exact 12,288 B union (10 w/SIMD on gfx1201): 1.0 wave at M=24 (320 CTAs), 2.0 waves at M=4 (640 CTAs).
union __align__(16) W35RouterSmem {
    struct { uint8_t w[2][16 * 128]; uint8_t x[2][32 * 128]; } wm;
    float part[2][256];
    float red[2][8];
    uint32_t prev;
    struct { int32_t sh_tids[32 * 16]; int32_t sh_cnt[512]; int32_t sh_off[512]; float s_top[4][16]; int32_t w_ctot[4]; int32_t w_atot[4]; } bkt;
};

__device__ __forceinline__ void w35_dual_wres_half8(
    uint4 lb, uint32_t pq0, uint32_t pq1, float ps, float* sbase, int base,
    int nres, int dim, const float* s_ww, const float* s_ret, const float* s_rf0, const float* s_rf1,
    uint4& out0, uint4& out1, float& ssq0, float& ssq1) {
    const w35_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq0, false), f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq0, true);
    const w35_f2 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pq1, false), f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pq1, true);
    const float u0 = bf16r(fmaf(f0.x, ps, bf16_to_f32(lb.x & 0xffffu))), u1 = bf16r(fmaf(f0.y, ps, bf16_to_f32(lb.x >> 16)));
    const float u2 = bf16r(fmaf(f1.x, ps, bf16_to_f32(lb.y & 0xffffu))), u3 = bf16r(fmaf(f1.y, ps, bf16_to_f32(lb.y >> 16)));
    const float u4 = bf16r(fmaf(f2.x, ps, bf16_to_f32(lb.z & 0xffffu))), u5 = bf16r(fmaf(f2.y, ps, bf16_to_f32(lb.z >> 16)));
    const float u6 = bf16r(fmaf(f3.x, ps, bf16_to_f32(lb.w & 0xffffu))), u7 = bf16r(fmaf(f3.y, ps, bf16_to_f32(lb.w >> 16)));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    float* sp = sbase + base;
    float4 sa = w35_nt_f4(sp), sb = w35_nt_f4(sp + 4);
    for (int s = 0; s < nres; ++s) {
        const float rw = s_ret[s], ww = s_ww[s], rf0 = s_rf0[s], rf1 = s_rf1[s];
        sa.x = fmaf(sa.x, rw, u0 * ww); sa.y = fmaf(sa.y, rw, u1 * ww); sa.z = fmaf(sa.z, rw, u2 * ww); sa.w = fmaf(sa.w, rw, u3 * ww);
        w35_nt_st_f4(sp, sa);
        a0 = fmaf(rf0, sa.x, a0); a1 = fmaf(rf0, sa.y, a1); a2 = fmaf(rf0, sa.z, a2); a3 = fmaf(rf0, sa.w, a3);
        b0 = fmaf(rf1, sa.x, b0); b1 = fmaf(rf1, sa.y, b1); b2 = fmaf(rf1, sa.z, b2); b3 = fmaf(rf1, sa.w, b3);
        float* sp_next = sp + dim;
        if (s + 1 < nres) sa = w35_nt_f4(sp_next);
        sb.x = fmaf(sb.x, rw, u4 * ww); sb.y = fmaf(sb.y, rw, u5 * ww); sb.z = fmaf(sb.z, rw, u6 * ww); sb.w = fmaf(sb.w, rw, u7 * ww);
        w35_nt_st_f4(sp + 4, sb);
        a4 = fmaf(rf0, sb.x, a4); a5 = fmaf(rf0, sb.y, a5); a6 = fmaf(rf0, sb.z, a6); a7 = fmaf(rf0, sb.w, a7);
        b4 = fmaf(rf1, sb.x, b4); b5 = fmaf(rf1, sb.y, b5); b6 = fmaf(rf1, sb.z, b6); b7 = fmaf(rf1, sb.w, b7);
        if (s + 1 < nres) sb = w35_nt_f4(sp_next + 4);
        sp = sp_next;
    }
    const float m0 = bf16r(a0), m1 = bf16r(a1), m2 = bf16r(a2), m3 = bf16r(a3), m4 = bf16r(a4), m5 = bf16r(a5), m6 = bf16r(a6), m7 = bf16r(a7);
    ssq0 += ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)) + ((m4 * m4 + m5 * m5) + (m6 * m6 + m7 * m7));
    const uint2 lo0 = w35_pack_bf16_4(m0, m1, m2, m3), hi0 = w35_pack_bf16_4(m4, m5, m6, m7);
    out0 = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
    const float n0 = bf16r(b0), n1 = bf16r(b1), n2 = bf16r(b2), n3 = bf16r(b3), n4 = bf16r(b4), n5 = bf16r(b5), n6 = bf16r(b6), n7 = bf16r(b7);
    ssq1 += ((n0 * n0 + n1 * n1) + (n2 * n2 + n3 * n3)) + ((n4 * n4 + n5 * n5) + (n6 * n6 + n7 * n7));
    const uint2 lo1 = w35_pack_bf16_4(n0, n1, n2, n3), hi1 = w35_pack_bf16_4(n4, n5, n6, n7);
    out1 = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
}
__device__ __forceinline__ void w35_norm_half8(uint4 mv, uint4 nw, float inv, float (&o)[8], uint4& ov, float& lmax) {
    const uint32_t m[4] = {mv.x, mv.y, mv.z, mv.w}, n[4] = {nw.x, nw.y, nw.z, nw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[i * 2] = bf16r(bf16_to_f32(m[i] & 0xffffu) * inv * bf16_to_f32(n[i] & 0xffffu));
        o[i * 2 + 1] = bf16r(bf16_to_f32(m[i] >> 16) * inv * bf16_to_f32(n[i] >> 16));
    }
    const uint2 lo = w35_pack_bf16_4(o[0], o[1], o[2], o[3]), hi = w35_pack_bf16_4(o[4], o[5], o[6], o[7]);
    ov = make_uint4(lo.x, lo.y, hi.x, hi.y);
    lmax = fmaxf(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3]))),
                 fmaxf(fmaxf(fabsf(o[4]), fabsf(o[5])), fmaxf(fabsf(o[6]), fabsf(o[7]))));
}
}  // namespace

extern "C" {

// Kernel 1: 192T/256T 128B-aligned b128 Dual-readout P2P FP8 AR+WRes -> shortcut_buf + norm_buf (+ i8_g32/fp8 quant).
__global__ void __launch_bounds__(256) tf_ml5_w35_p2p_fp8_ar_wres_dual_read_quant(
    const uint16_t* __restrict__ buf, uint8_t* __restrict__ peer_in, const uint8_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit0, const uint16_t* __restrict__ norm_w0, uint16_t* __restrict__ norm_out0,
    const uint16_t* __restrict__ read_logit1, const uint16_t* __restrict__ norm_w1, uint16_t* __restrict__ norm_out1,
    uint8_t* __restrict__ q_out1, float* __restrict__ q_sc1, int32_t q_mode1,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t max_rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r < 0 || r >= max_rows || max_rows > 64 || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    if (w35_is_skipped(d_skip_flag) || r >= w35_clamp_rows(d_actual_rows, max_rows)) return;

    __shared__ float s_red[16], s_ww[8], s_ret[8], s_rf0[8], s_rf1[8], s_ps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const int n16 = dim >> 4, ng = dim >> 5;
    const uint4* src4 = reinterpret_cast<const uint4*>(buf + static_cast<int64_t>(r) * dim);
    uint4 rv0[2], rv1[2];
    float amax = 0.0f;
    if (tid < n16) {
        rv0[0] = src4[tid * 2]; rv0[1] = src4[tid * 2 + 1];
        amax = fmaxf(w35_u4_bf16_amax(rv0[0]), w35_u4_bf16_amax(rv0[1]));
    } else { rv0[0] = make_uint4(0u, 0u, 0u, 0u); rv0[1] = make_uint4(0u, 0u, 0u, 0u); }
    amax = w35_wave_max(amax);
    if (lane == 0) s_red[warp] = amax;
    w35_lds_barrier();

    const int64_t sc_off = static_cast<int64_t>((dim + 15) & ~15), stride = w35_row_stride_128(dim);
    uint8_t* peer_row = peer_in + static_cast<int64_t>(r) * stride;
    const uint8_t* loc_row = local_in + static_cast<int64_t>(r) * stride;
    const float atot = w35_red_warps_max(s_red, nwarps), pinv = (atot > 0.0f) ? (448.0f * w35_rcpf(atot)) : 0.0f;
    if (tid == 0) w35_sys_st32(peer_row + sc_off, __float_as_uint(atot * (1.0f / 448.0f)));
    if (tid < n16) w35_sys_st128(peer_row + tid * 16, w35_bf16x16_to_fp8x16(rv0[0], rv0[1], pinv));
    if (tid < 8) {
        if (tid < nres) {
            s_ww[tid] = 2.0f * w35_sigmoid_fast(bf16_to_f32(write_logit[tid]));
            s_ret[tid] = 1.0f - max_forget * w35_sigmoid_fast(-bf16_to_f32(ret_logit[tid]));
            s_rf0[tid] = w35_sigmoid_fast(bf16_to_f32(read_logit0[tid]));
            s_rf1[tid] = w35_sigmoid_fast(bf16_to_f32(read_logit1[tid]));
        } else { s_ww[tid] = 0.0f; s_ret[tid] = 1.0f; s_rf0[tid] = 0.0f; s_rf1[tid] = 0.0f; }
    }
    w35_p2p_row_sync(r, tid, remote_flag, local_flag, local_seq, loc_row + sc_off, &s_ps);

    const float ps = s_ps;
    float* sbase = streams + static_cast<int64_t>(r) * nres * dim;
    float ssq0 = 0.0f, ssq1 = 0.0f;
    if (tid < n16) {
        const uint4 pq = w35_sys_ld128(loc_row + tid * 16);
        const int base = tid << 4;
        w35_dual_wres_half8(rv0[0], pq.x, pq.y, ps, sbase, base, nres, dim, s_ww, s_ret, s_rf0, s_rf1, rv0[0], rv1[0], ssq0, ssq1);
        w35_dual_wres_half8(rv0[1], pq.z, pq.w, ps, sbase, base + 8, nres, dim, s_ww, s_ret, s_rf0, s_rf1, rv0[1], rv1[1], ssq0, ssq1);
    }
    ssq0 = w35_wave_sum(ssq0); ssq1 = w35_wave_sum(ssq1);
    if (lane == 0) { s_red[warp] = ssq0; s_red[8 + warp] = ssq1; }
    w35_lds_barrier();
    const float inv_dim = w35_rcpf(static_cast<float>(dim));
    const float inv0 = rsqrtf(w35_red_warps_sum(s_red, nwarps) * inv_dim + eps);
    const float inv1 = rsqrtf(w35_red_warps_sum(s_red + 8, nwarps) * inv_dim + eps);

    const int64_t roff = static_cast<int64_t>(r) * dim;
    const uint4* nw0_4 = reinterpret_cast<const uint4*>(norm_w0);
    const uint4* nw1_4 = reinterpret_cast<const uint4*>(norm_w1);
    uint4* dst0 = reinterpret_cast<uint4*>(norm_out0 + roff);
    uint4* dst1 = (norm_out1 != nullptr) ? reinterpret_cast<uint4*>(norm_out1 + roff) : nullptr;
    uint4* q4 = (q_out1 != nullptr) ? reinterpret_cast<uint4*>(q_out1 + roff) : nullptr;
    const bool do_q = (q4 != nullptr && q_sc1 != nullptr && q_mode1 != 0);
    float row_amax = 0.0f;
    if (tid < n16) {
        float t0[8], t1[8], lm0, lm1; uint4 ov0, ov1;
        w35_norm_half8(rv0[0], nw0_4[tid * 2], inv0, t0, ov0, lm0);
        w35_norm_half8(rv0[1], nw0_4[tid * 2 + 1], inv0, t1, ov1, lm1);
        dst0[tid * 2] = ov0; dst0[tid * 2 + 1] = ov1;
        w35_norm_half8(rv1[0], nw1_4[tid * 2], inv1, t0, ov0, lm0);
        w35_norm_half8(rv1[1], nw1_4[tid * 2 + 1], inv1, t1, ov1, lm1);
        if (dst1 != nullptr) { dst1[tid * 2] = ov0; dst1[tid * 2 + 1] = ov1; }
        if (do_q) {
            const float lmax = fmaxf(lm0, lm1);
            if (q_mode1 == 2) {
                const float gmax = fmaxf(lmax, __uint_as_float(w35_dpp_u<0xb1>(__float_as_uint(lmax))));
                const float qinv = (gmax > 0.0f) ? (127.0f * w35_rcpf(gmax)) : 0.0f;
                q4[tid] = make_uint4(w35_pack_i8_4(t0[0], t0[1], t0[2], t0[3], qinv), w35_pack_i8_4(t0[4], t0[5], t0[6], t0[7], qinv),
                                     w35_pack_i8_4(t1[0], t1[1], t1[2], t1[3], qinv), w35_pack_i8_4(t1[4], t1[5], t1[6], t1[7], qinv));
                if ((lane & 1) == 0) q_sc1[static_cast<int64_t>(r) * ng + (tid >> 1)] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
            } else if (q_mode1 == 1) { rv1[0] = ov0; rv1[1] = ov1; row_amax = lmax; }
        }
    }
    if (!do_q || q_mode1 != 1) return;
    row_amax = w35_wave_max(row_amax);
    if (lane == 0) s_red[warp] = row_amax;
    w35_lds_barrier();
    const float qtot = w35_red_warps_max(s_red, nwarps), qinv = (qtot > 0.0f) ? (448.0f * w35_rcpf(qtot)) : 0.0f;
    if (tid == 0) q_sc1[r] = (qtot > 0.0f) ? (qtot * (1.0f / 448.0f)) : 0.0f;
    if (tid < n16) q4[tid] = w35_bf16x16_to_fp8x16(rv1[0], rv1[1], qinv);
}

// Kernel 2 (W44B): Roofline M=1..4 (640-CTA 2w pipe) & M=5..32 (320-CTA sk=4 BF16 WMMA) Router+Down+TopK+Bucket512.
__global__ void __launch_bounds__(128) tf_ml5_w35_router_down_topk_bucket_512(
    const uint16_t* __restrict__ w_gate, const uint16_t* __restrict__ x, const float* __restrict__ biases,
    float* __restrict__ router_logits, int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    float* __restrict__ part_f32, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    const uint16_t* __restrict__ w_down, uint16_t* __restrict__ y_down, int32_t N_down,
    const uint64_t* __restrict__ trellis_ptrs, int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ active_experts, int32_t* __restrict__ n_active,
    int32_t rows, int32_t E, int32_t K, int32_t topk, float routed_scale, int32_t bias_on_logits) {
    if (w35_is_skipped(d_skip_flag)) return;
    const int32_t eff_rows = w35_clamp_rows(d_actual_rows, rows);
    if (eff_rows <= 0 || eff_rows > 32 || E <= 0 || E > 512 || topk <= 0 || topk > 16 || (K & 7) != 0) return;

    const bool has_down = (w_down != nullptr && y_down != nullptr && N_down > 0);
    const int tid = threadIdx.x, warp = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int gx = static_cast<int>(gridDim.x), bi = static_cast<int>(blockIdx.x);
    const int gx4 = ((E + 3) >> 2) + (has_down ? ((N_down + 3) >> 2) : 0);
    const bool use_wmma = (gx < gx4);
    __shared__ W35RouterSmem smem;

    if (use_wmma) {
        const int nb_e = (E + 15) >> 4, nb_tot = nb_e + (has_down ? ((N_down + 15) >> 4) : 0);
        const bool is_gate = (bi < nb_e);
        if (is_gate) asm volatile("s_setprio 1" ::: "memory");
        else if (!has_down || bi >= nb_tot) return;
        const int loc_b = is_gate ? bi : (bi - nb_e), N_cur = is_gate ? E : N_down, n0 = loc_b * 16;
        if (n0 >= N_cur) return;
        const int sk = static_cast<int>(gridDim.y), ks = static_cast<int>(blockIdx.y);
        const int nsteps = K >> 6, s_beg = (nsteps * ks) / sk, s_end = (nsteps * (ks + 1)) / sk;
        const int lr = tid >> 3, lk = tid & 7, h = lane >> 4, mr = lane & 15;
        const int wm = warp & 1, wk = warp >> 1, n_rem = N_cur - 1 - n0;
        const w35_gptr wb = w35_sgpr_ptr((is_gate ? w_gate : w_down) + static_cast<int64_t>(n0) * K), xb = w35_sgpr_ptr(x);
        const uint32_t w_off = static_cast<uint32_t>(min(lr, n_rem) * K + lk * 8) * 2u;
        const uint32_t x_off0 = static_cast<uint32_t>(min(lr, eff_rows - 1) * K + lk * 8) * 2u;
        const uint32_t x_off1 = static_cast<uint32_t>(min(lr + 16, eff_rows - 1) * K + lk * 8) * 2u;
        const int x_row_m = min(wm * 16 + mr, eff_rows - 1);
        const bool do_c = (wm * 16 < eff_rows);
        w35_f8v acc = {0, 0, 0, 0, 0, 0, 0, 0};

        auto do_wmma = [&](int buf) {
            if (!do_c) return;
            const int c0 = wk * 4 + h, c1 = wk * 4 + 2 + h;
            const w35_bf8 b0 = __builtin_bit_cast(w35_bf8, w35_ld128_swz(smem.wm.w[buf], mr, c0));
            const w35_bf8 a0 = __builtin_bit_cast(w35_bf8, w35_ld128_swz(smem.wm.x[buf], x_row_m, c0));
            const w35_bf8 b1 = __builtin_bit_cast(w35_bf8, w35_ld128_swz(smem.wm.w[buf], mr, c1));
            const w35_bf8 a1 = __builtin_bit_cast(w35_bf8, w35_ld128_swz(smem.wm.x[buf], x_row_m, c1));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc);
        };
        if (s_beg < s_end) {
            const uint32_t kb0 = static_cast<uint32_t>(s_beg) * 128u;
            const uint4 wv0 = w35_nt_u4_b(wb, w_off + kb0);
            uint4 xv0, xv1;
            if (lr < eff_rows) xv0 = w35_ld_u4_b(xb, x_off0 + kb0);
            if (lr + 16 < eff_rows) xv1 = w35_ld_u4_b(xb, x_off1 + kb0);
            w35_st128_swz(smem.wm.w[0], lr, lk, wv0);
            if (lr < eff_rows) w35_st128_swz(smem.wm.x[0], lr, lk, xv0);
            if (lr + 16 < eff_rows) w35_st128_swz(smem.wm.x[0], lr + 16, lk, xv1);
            w35_lds_barrier();
#pragma nounroll
            for (int s = s_beg; s + 1 < s_end; ++s) {
                const int buf = (s - s_beg) & 1;
                const uint32_t kbn = static_cast<uint32_t>(s + 1) * 128u;
                const uint4 wvn = w35_nt_u4_b(wb, w_off + kbn);
                uint4 xvn0, xvn1;
                if (lr < eff_rows) xvn0 = w35_ld_u4_b(xb, x_off0 + kbn);
                if (lr + 16 < eff_rows) xvn1 = w35_ld_u4_b(xb, x_off1 + kbn);
                do_wmma(buf);
                w35_st128_swz(smem.wm.w[buf ^ 1], lr, lk, wvn);
                if (lr < eff_rows) w35_st128_swz(smem.wm.x[buf ^ 1], lr, lk, xvn0);
                if (lr + 16 < eff_rows) w35_st128_swz(smem.wm.x[buf ^ 1], lr + 16, lk, xvn1);
                w35_lds_barrier();
            }
            do_wmma((s_end - 1 - s_beg) & 1);
        }
        w35_lds_barrier();
        if (wk == 1 && do_c) { float* dst = smem.part[wm] + lane * 8; for (int e = 0; e < 8; ++e) dst[e] = acc[e]; }
        w35_lds_barrier();
        if (wk == 0 && do_c) {
            const float* src = smem.part[wm] + lane * 8;
            for (int e = 0; e < 8; ++e) acc[e] += src[e];
            const int gn = n0 + mr;
            if (gn < N_cur) {
                const int64_t pbase = (static_cast<int64_t>(bi) * sk + ks) * 512;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rr = wm * 16 + 8 * h + e;
                    if (rr < eff_rows) {
                        if (sk > 1) w35_dev_st32(part_f32 + pbase + rr * 16 + mr, __float_as_uint(acc[e]));
                        else if (is_gate) w35_dev_st32(router_logits + static_cast<int64_t>(rr) * N_cur + gn, __float_as_uint(acc[e]));
                        else y_down[static_cast<int64_t>(rr) * N_cur + gn] = f32_to_bf16_rn(acc[e]);
                    }
                }
            }
        }
        if (sk > 1) {
            if (!w35_done_last(&done_cnt[bi], static_cast<uint32_t>(sk - 1), &smem.prev, tid)) return;
            for (int idx = tid; idx < eff_rows * 16; idx += 128) {
                const int r = idx >> 4, c = idx & 15, gn = n0 + c;
                if (gn < N_cur) {
                    float sum = 0.0f;
                    for (int k = 0; k < sk; ++k) sum += __uint_as_float(w35_dev_ld32(part_f32 + ((static_cast<int64_t>(bi) * sk + k) * 32 + r) * 16 + c));
                    const int64_t oidx = static_cast<int64_t>(r) * N_cur + gn;
                    if (is_gate) w35_dev_st32(router_logits + oidx, __float_as_uint(sum));
                    else y_down[oidx] = f32_to_bf16_rn(sum);
                }
            }
        }
        if (!is_gate || !w35_done_last(&done_cnt[nb_tot], static_cast<uint32_t>(nb_e - 1), &smem.prev, tid)) return;
    } else {
        const bool use_2w = (gx > gx4);
        const int nb_e = use_2w ? ((E + 1) >> 1) : ((E + 3) >> 2);
        const bool is_gate = (bi < nb_e);
        if (is_gate) asm volatile("s_setprio 1" ::: "memory");
        else if (!has_down) return;
        const int loc_b = is_gate ? bi : (bi - nb_e), N_cur = is_gate ? E : N_down;
        const int row_in_cta = use_2w ? (warp >> 1) : warp, k_half = use_2w ? (warp & 1) : 0;
        const int n = loc_b * (use_2w ? 2 : 4) + row_in_cta, nvec = K >> 3, v_mid = nvec >> 1;
        const int v_beg = use_2w ? (k_half ? v_mid : 0) : 0, v_end = use_2w ? (k_half ? nvec : v_mid) : nvec;
        const uint16_t* w_ptr = (is_gate ? w_gate : w_down) + static_cast<int64_t>(n) * K;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (n < N_cur) {
            if (eff_rows == 4) w35_router_dot_pipe<4>(w_ptr, x, 4, K, v_beg, v_end, lane, acc);
            else if (eff_rows == 1) w35_router_dot_pipe<1>(w_ptr, x, 1, K, v_beg, v_end, lane, acc);
            else w35_router_dot_pipe<0>(w_ptr, x, eff_rows, K, v_beg, v_end, lane, acc);
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r < eff_rows) acc[r] = w35_wave_sum(acc[r]);
        }
        if (use_2w) {
            if (k_half == 1 && lane == 0 && n < N_cur) for (int r = 0; r < 8; ++r) if (r < eff_rows) smem.red[row_in_cta][r] = acc[r];
            w35_lds_barrier();
        }
        if ((!use_2w || k_half == 0) && lane == 0 && n < N_cur) {
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r < eff_rows) {
                const float v = use_2w ? (acc[r] + smem.red[row_in_cta][r]) : acc[r];
                const int64_t oidx = static_cast<int64_t>(r) * N_cur + n;
                if (is_gate) w35_dev_st32(router_logits + oidx, __float_as_uint(v));
                else y_down[oidx] = f32_to_bf16_rn(v);
            }
        }
        if (!is_gate || !w35_done_last(&done_cnt[0], static_cast<uint32_t>(nb_e - 1), &smem.prev, tid)) return;
    }

    // 4-wave parallel 0-barrier Wave32 register Top-K over ALL 0..eff_rows-1 (E <= 512, 4x float4 cached loads).
    const bool e_vec4 = ((E & 3) == 0);
    for (int row = warp; row < eff_rows; row += 4) {
        const float* lr = router_logits + static_cast<int64_t>(row) * E;
        float kk[16];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int ex0 = c * 128 + lane * 4;
            if (e_vec4 && ex0 + 3 < E) {
                const float4 lg4 = *reinterpret_cast<const float4*>(lr + ex0);
                const float4 b4 = (biases != nullptr) ? *reinterpret_cast<const float4*>(biases + ex0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float la[4] = {lg4.x, lg4.y, lg4.z, lg4.w}, ba[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) kk[c * 4 + j] = (bias_on_logits != 0) ? (la[j] + ba[j]) : (w35_sigmoid_fast(la[j]) + ba[j]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ex = ex0 + j;
                    if (ex < E) { const float lg = lr[ex], b = (biases != nullptr) ? biases[ex] : 0.0f; kk[c * 4 + j] = (bias_on_logits != 0) ? (lg + b) : (w35_sigmoid_fast(lg) + b); }
                    else kk[c * 4 + j] = -1e30f;
                }
            }
        }
        float denom = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float bk = -1e30f; int32_t be = 0x7fffffff;
#pragma unroll
            for (int c = 0; c < 4; ++c) for (int j = 0; j < 4; ++j) if (kk[c * 4 + j] > bk) { bk = kk[c * 4 + j]; be = c * 128 + lane * 4 + j; }
            w35_wave_argmax(bk, be);
            const int32_t we = __builtin_amdgcn_readfirstlane(be), wid_out = (we != 0x7fffffff) ? we : -1;
            if (lane == 0) {
                const int pidx = row * topk + k;
                top_ids[pidx] = wid_out; smem.bkt.sh_tids[pidx] = wid_out;
                const float gs = (wid_out >= 0) ? w35_sigmoid_fast(lr[wid_out]) : 0.0f;
                smem.bkt.s_top[warp][k] = gs; denom += gs;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) for (int j = 0; j < 4; ++j) if (c * 128 + lane * 4 + j == we) kk[c * 4 + j] = -1e30f;
        }
        if (lane == 0) {
            const float inv = (denom > 0.0f) ? (routed_scale * __builtin_amdgcn_rcpf(denom)) : 0.0f;
            for (int k = 0; k < topk; ++k) top_weights[static_cast<int64_t>(row) * topk + k] = smem.bkt.s_top[warp][k] * inv;
        }
    }

    if (trellis_ptrs == nullptr) return;
    w35_lds_barrier();
#pragma unroll
    for (int c = 0; c < 4; ++c) smem.bkt.sh_cnt[tid + c * 128] = 0;
    w35_lds_barrier();
    const int total_pairs = eff_rows * topk;
    for (int p = tid; p < total_pairs; p += 128) {
        const int32_t ex = smem.bkt.sh_tids[p];
        if (ex >= 0 && ex < E && trellis_ptrs[ex] != 0) atomicAdd(&smem.bkt.sh_cnt[ex], 1);
    }
    w35_lds_barrier();
    const int e0 = tid * 4;
    const int32_t c0 = (e0 + 0 < E) ? smem.bkt.sh_cnt[e0 + 0] : 0, c1 = (e0 + 1 < E) ? smem.bkt.sh_cnt[e0 + 1] : 0;
    const int32_t c2 = (e0 + 2 < E) ? smem.bkt.sh_cnt[e0 + 2] : 0, c3 = (e0 + 3 < E) ? smem.bkt.sh_cnt[e0 + 3] : 0;
    const int32_t cs = c0 + c1 + c2 + c3;
    const int32_t as = ((c0 > 0) ? 1 : 0) + ((c1 > 0) ? 1 : 0) + ((c2 > 0) ? 1 : 0) + ((c3 > 0) ? 1 : 0);
    const int32_t cw = w35_wave_excl_scan(cs, lane), aw = w35_wave_excl_scan(as, lane);
    if (lane == 31) { smem.bkt.w_ctot[warp] = cw + cs; smem.bkt.w_atot[warp] = aw + as; }
    w35_lds_barrier();
    int32_t coff = cw, aoff = aw;
    for (int k = 0; k < warp; ++k) { coff += smem.bkt.w_ctot[k]; aoff += smem.bkt.w_atot[k]; }
    const int32_t ca[4] = {c0, c1, c2, c3};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (e0 + j < E) {
            expert_counts[e0 + j] = ca[j]; expert_offsets[e0 + j] = coff; smem.bkt.sh_off[e0 + j] = coff;
            if (ca[j] > 0) { active_experts[aoff] = e0 + j; ++aoff; }
            coff += ca[j];
        }
    }
    if (tid == 0) *n_active = smem.bkt.w_atot[0] + smem.bkt.w_atot[1] + smem.bkt.w_atot[2] + smem.bkt.w_atot[3];
    w35_lds_barrier();
    for (int p = tid; p < total_pairs; p += 128) {
        const int32_t ex = smem.bkt.sh_tids[p];
        if (ex >= 0 && ex < E && trellis_ptrs[ex] != 0) sorted_pairs[atomicAdd(&smem.bkt.sh_off[ex], 1)] = p;
    }
}

}  // extern "C"
