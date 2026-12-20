// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 41C: Fused MQA KV-proj+LN+FP8-write & MTP P2P+Add+RMSNorm.
#include "exl3_common.hpp"

namespace {

typedef float w41p_f2 __attribute__((ext_vector_type(2)));
typedef uint32_t w41p_u4v __attribute__((ext_vector_type(4)));
typedef __bf16 w41p_bf2 __attribute__((ext_vector_type(2)));
typedef uint8_t __attribute__((address_space(1)))* w41p_gu8_ptr;
typedef float __attribute__((address_space(1)))* w41p_gf32_ptr;

__device__ __forceinline__ void w41p_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w41p_store_lds_barrier() { asm volatile("s_wait_storecnt_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w41p_acq_dev_inv() { asm volatile("global_inv scope:SCOPE_DEV\ns_wait_loadcnt 0" ::: "memory"); }
__device__ __forceinline__ void w41p_wait_stores() { asm volatile("s_wait_storecnt 0" ::: "memory"); }
__device__ __forceinline__ uint4 w41p_nt_u4(const void* p) { const w41p_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w41p_u4v*>(p)); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ void w41p_sys_st32(void* p, uint32_t v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void w41p_sys_st128(void* p, uint4 v) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p); const w41p_u4v vec = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(addr), "v"(vec) : "memory");
}
__device__ __forceinline__ uint32_t w41p_sys_ld32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ uint4 w41p_sys_ld128(const void* p) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p); w41p_u4v vec;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\ns_wait_loadcnt 0" : "=&v"(vec) : "v"(addr) : "memory");
    return make_uint4(vec[0], vec[1], vec[2], vec[3]);
}
__device__ __forceinline__ void w41p_dev_st32(void* p, uint32_t v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ uint32_t w41p_dev_ld32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }

template <int CTRL>
__device__ __forceinline__ uint32_t w41p_dpp_u(uint32_t u) { return __builtin_amdgcn_update_dpp(u, u, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w41p_perm16_u(uint32_t u, uint32_t s0, uint32_t s1) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(u), static_cast<int>(u), s0, s1, false, false)); }
__device__ __forceinline__ uint32_t w41p_permx16_u(uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(u), static_cast<int>(u), 0x76543210u, 0xfedcba98u, false, false)); }
__device__ __forceinline__ float w41p_grp4_max(float v) {
    v = fmaxf(v, __uint_as_float(w41p_dpp_u<0xb1>(__float_as_uint(v))));
    return fmaxf(v, __uint_as_float(w41p_dpp_u<0x4e>(__float_as_uint(v))));
}
__device__ __forceinline__ float w41p_wave_max(float v) {
    v = w41p_grp4_max(v);
    v = fmaxf(v, __uint_as_float(w41p_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w41p_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, __uint_as_float(w41p_permx16_u(__float_as_uint(v))));
}
__device__ __forceinline__ float w41p_wave_sum(float v) {
    v += __uint_as_float(w41p_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w41p_dpp_u<0x4e>(__float_as_uint(v)));
    v += __uint_as_float(w41p_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
    v += __uint_as_float(w41p_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w41p_permx16_u(__float_as_uint(v)));
}
__device__ __forceinline__ float w41p_bf16_dot2(uint32_t w, uint32_t x, float acc) { return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w41p_bf2, w), __builtin_bit_cast(w41p_bf2, x), acc, false); }
__device__ __forceinline__ float w41p_bf16_dot8(uint4 wv, uint4 xv, float acc) { return w41p_bf16_dot2(wv.w, xv.w, w41p_bf16_dot2(wv.z, xv.z, w41p_bf16_dot2(wv.y, xv.y, w41p_bf16_dot2(wv.x, xv.x, acc)))); }
__device__ __forceinline__ uint2 w41p_pack_bf16_4(float a, float b, float c, float d) { return make_uint2(f32_to_bf16_rn(a) | (f32_to_bf16_rn(b) << 16), f32_to_bf16_rn(c) | (f32_to_bf16_rn(d) << 16)); }
__device__ __forceinline__ uint32_t w41p_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a * inv)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(b * inv)))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(c * inv)))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(d * inv)))) << 24);
}
__device__ __forceinline__ uint32_t w41p_pack_fp8_4(float a, float b, float c, float d) {
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), lo, true);
}
__device__ __forceinline__ uint64_t w41p_bf16x8_to_fp8x8(uint4 v, float inv) {
    const uint32_t lo = w41p_pack_fp8_4(bf16_to_f32(v.x & 0xffffu) * inv, bf16_to_f32(v.x >> 16) * inv, bf16_to_f32(v.y & 0xffffu) * inv, bf16_to_f32(v.y >> 16) * inv);
    const uint32_t hi = w41p_pack_fp8_4(bf16_to_f32(v.z & 0xffffu) * inv, bf16_to_f32(v.z >> 16) * inv, bf16_to_f32(v.w & 0xffffu) * inv, bf16_to_f32(v.w >> 16) * inv);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}
__device__ __forceinline__ uint4 w41p_bf16x16_to_fp8x16(uint4 a, uint4 b, float inv) {
    const uint64_t lo = w41p_bf16x8_to_fp8x8(a, inv), hi = w41p_bf16x8_to_fp8x8(b, inv);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32), static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32));
}
__device__ __forceinline__ float w41p_u4_bf16_amax(uint4 v) {
    return fmaxf(fmaxf(fmaxf(fabsf(bf16_to_f32(v.x & 0xffffu)), fabsf(bf16_to_f32(v.x >> 16))), fmaxf(fabsf(bf16_to_f32(v.y & 0xffffu)), fabsf(bf16_to_f32(v.y >> 16)))),
                 fmaxf(fmaxf(fabsf(bf16_to_f32(v.z & 0xffffu)), fabsf(bf16_to_f32(v.z >> 16))), fmaxf(fabsf(bf16_to_f32(v.w & 0xffffu)), fabsf(bf16_to_f32(v.w >> 16)))));
}
__device__ __forceinline__ int64_t w41p_row_stride_128(int cols) { return (static_cast<int64_t>((cols + 15) & ~15) + 128) & ~static_cast<int64_t>(127); }
__device__ __forceinline__ int32_t w41p_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = static_cast<int32_t>(w41p_dev_ld32(d_actual_rows));
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w41p_is_skipped(const int32_t* d_skip_flag) { return (d_skip_flag != nullptr && w41p_dev_ld32(d_skip_flag) != 0u); }

template <bool NT, int RM>
__device__ __forceinline__ void w41p_bf16_dot_r8(
    const uint4* w4, const uint16_t* x, int r0, int rem, int K, int nvec, int lane, float (&acc)[8]) {
    constexpr int RR = RM > 0 ? RM : 8;
    if constexpr (RR <= 4) {
        int i = lane;
        for (; i + 32 < nvec; i += 64) {
            const uint4 wv0 = NT ? w41p_nt_u4(w4 + i) : w4[i], wv1 = NT ? w41p_nt_u4(w4 + i + 32) : w4[i + 32];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K);
                acc[r] = w41p_bf16_dot8(wv0, xr[i], acc[r]); acc[r] = w41p_bf16_dot8(wv1, xr[i + 32], acc[r]);
            }
        }
        if (i < nvec) {
            const uint4 wv = NT ? w41p_nt_u4(w4 + i) : w4[i];
#pragma unroll
            for (int r = 0; r < RR; ++r) acc[r] = w41p_bf16_dot8(wv, reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K)[i], acc[r]);
        }
    } else {
        for (int i = lane; i < nvec; i += 32) {
            const uint4 wv = NT ? w41p_nt_u4(w4 + i) : w4[i];
#pragma unroll 4
            for (int r = 0; r < RR; ++r)
                if (RM > 0 || r < rem) acc[r] = w41p_bf16_dot8(wv, reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K)[i], acc[r]);
        }
    }
}
__device__ __forceinline__ void w41p_dispatch_dot8(
    const uint4* w4, const uint16_t* x, int r0, int rem, int eff_rows, int K, int nvec, int lane, float (&acc)[8]) {
    if (eff_rows <= 8) {
        if (rem == 1) w41p_bf16_dot_r8<true, 1>(w4, x, r0, 1, K, nvec, lane, acc);
        else if (rem == 4) w41p_bf16_dot_r8<true, 4>(w4, x, r0, 4, K, nvec, lane, acc);
        else if (rem == 8) w41p_bf16_dot_r8<true, 8>(w4, x, r0, 8, K, nvec, lane, acc);
        else w41p_bf16_dot_r8<true, 0>(w4, x, r0, rem, K, nvec, lane, acc);
    } else {
        if (rem == 8) w41p_bf16_dot_r8<false, 8>(w4, x, r0, 8, K, nvec, lane, acc);
        else w41p_bf16_dot_r8<false, 0>(w4, x, r0, rem, K, nvec, lane, acc);
    }
}

__device__ __forceinline__ void w41p_kv_quant_256(const uint16_t* __restrict__ src, w41p_gu8_ptr dst_fp8, w41p_gf32_ptr dst_sc, int lane) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src + lane * 8);
    const float f0 = bf16_to_f32(raw.x & 0xffffu), f1 = bf16_to_f32(raw.x >> 16);
    const float f2 = bf16_to_f32(raw.y & 0xffffu), f3 = bf16_to_f32(raw.y >> 16);
    const float f4 = bf16_to_f32(raw.z & 0xffffu), f5 = bf16_to_f32(raw.z >> 16);
    const float f6 = bf16_to_f32(raw.w & 0xffffu), f7 = bf16_to_f32(raw.w >> 16);
    const float am = w41p_wave_max(fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                                         fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)))));
    const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
    const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    *reinterpret_cast<uint2 __attribute__((address_space(1)))*>(dst_fp8 + lane * 8) =
        make_uint2(w41p_pack_fp8_4(f0 * inv, f1 * inv, f2 * inv, f3 * inv), w41p_pack_fp8_4(f4 * inv, f5 * inv, f6 * inv, f7 * inv));
}

__device__ __forceinline__ void w41p_idx_ln_quant_128(
    const uint16_t* __restrict__ raw, const uint16_t* __restrict__ nw, const uint16_t* __restrict__ nb,
    w41p_gu8_ptr dst_fp8, w41p_gf32_ptr dst_sc, float eps, int lane) {
    const uint2 xr = *reinterpret_cast<const uint2*>(raw + lane * 4);
    const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
    const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
    const float mean = w41p_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
    const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
    const float inv_std = rsqrtf(w41p_wave_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * (1.0f / 128.0f) + eps);
    const uint2 wr = *reinterpret_cast<const uint2*>(nw + lane * 4), br = *reinterpret_cast<const uint2*>(nb + lane * 4);
    const float y0 = bf16r(fmaf(d0 * inv_std, bf16_to_f32(wr.x & 0xffffu), bf16_to_f32(br.x & 0xffffu)));
    const float y1 = bf16r(fmaf(d1 * inv_std, bf16_to_f32(wr.x >> 16), bf16_to_f32(br.x >> 16)));
    const float y2 = bf16r(fmaf(d2 * inv_std, bf16_to_f32(wr.y & 0xffffu), bf16_to_f32(br.y & 0xffffu)));
    const float y3 = bf16r(fmaf(d3 * inv_std, bf16_to_f32(wr.y >> 16), bf16_to_f32(br.y >> 16)));
    const float am = w41p_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
    const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    *reinterpret_cast<uint32_t __attribute__((address_space(1)))*>(dst_fp8 + lane * 4) =
        w41p_pack_fp8_4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
}

__device__ __forceinline__ int64_t w41p_row_pos(
    int r, const int32_t* pos_arr, const int32_t* d_meta, int32_t start_pos, int32_t indirect) {
    if (pos_arr != nullptr) return static_cast<int64_t>(pos_arr[r]);
    if (indirect != 0) {
        const int32_t base = d_meta[1];
        return (base < 0) ? -1 : static_cast<int64_t>(base + r);
    }
    return static_cast<int64_t>(start_pos + r);
}

__device__ __forceinline__ void w41p_p2p_sync(
    int r, int tid, uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    w41p_wait_stores();
    w41p_lds_barrier();
    const int foff = (r + 1) * 16;
    if (tid == 0) {
        const uint32_t next = w41p_dev_ld32(local_seq + foff) + 1u;
        w41p_dev_st32(local_seq + foff, next);
        __hip_atomic_store(remote_flag + foff, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (static_cast<int32_t>(w41p_sys_ld32(local_flag + foff) - next) < 0) {}
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    w41p_lds_barrier();
}

__device__ __forceinline__ uint4 w41p_bf16_add8_ssq(uint4 a, uint4 b, float& ssq) {
    const float x0 = bf16r(bf16_to_f32(a.x & 0xffffu) + bf16_to_f32(b.x & 0xffffu)), x1 = bf16r(bf16_to_f32(a.x >> 16) + bf16_to_f32(b.x >> 16));
    const float x2 = bf16r(bf16_to_f32(a.y & 0xffffu) + bf16_to_f32(b.y & 0xffffu)), x3 = bf16r(bf16_to_f32(a.y >> 16) + bf16_to_f32(b.y >> 16));
    const float x4 = bf16r(bf16_to_f32(a.z & 0xffffu) + bf16_to_f32(b.z & 0xffffu)), x5 = bf16r(bf16_to_f32(a.z >> 16) + bf16_to_f32(b.z >> 16));
    const float x6 = bf16r(bf16_to_f32(a.w & 0xffffu) + bf16_to_f32(b.w & 0xffffu)), x7 = bf16r(bf16_to_f32(a.w >> 16) + bf16_to_f32(b.w >> 16));
    ssq += ((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3)) + ((x4 * x4 + x5 * x5) + (x6 * x6 + x7 * x7));
    const uint2 lo = w41p_pack_bf16_4(x0, x1, x2, x3), hi = w41p_pack_bf16_4(x4, x5, x6, x7);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ uint4 w41p_fp8_add8_io_ssq(uint4 io_v, uint4 loc_v, uint32_t pq0, uint32_t pq1, float ps, float& ssq) {
    const w41p_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq0, false), f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq0, true);
    const w41p_f2 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pq1, false), f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pq1, true);
    const uint2 ulo = w41p_pack_bf16_4(fmaf(f0.x, ps, bf16_to_f32(loc_v.x & 0xffffu)), fmaf(f0.y, ps, bf16_to_f32(loc_v.x >> 16)),
                                       fmaf(f1.x, ps, bf16_to_f32(loc_v.y & 0xffffu)), fmaf(f1.y, ps, bf16_to_f32(loc_v.y >> 16)));
    const uint2 uhi = w41p_pack_bf16_4(fmaf(f2.x, ps, bf16_to_f32(loc_v.z & 0xffffu)), fmaf(f2.y, ps, bf16_to_f32(loc_v.z >> 16)),
                                       fmaf(f3.x, ps, bf16_to_f32(loc_v.w & 0xffffu)), fmaf(f3.y, ps, bf16_to_f32(loc_v.w >> 16)));
    return w41p_bf16_add8_ssq(io_v, make_uint4(ulo.x, ulo.y, uhi.x, uhi.y), ssq);
}

__device__ __forceinline__ float w41p_norm8_eval(uint4 rv, uint4 nw, float inv, float (&v)[8], uint4* dst4, int ch) {
    v[0] = bf16r(bf16_to_f32(rv.x & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu)); v[1] = bf16r(bf16_to_f32(rv.x >> 16) * inv * bf16_to_f32(nw.x >> 16));
    v[2] = bf16r(bf16_to_f32(rv.y & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu)); v[3] = bf16r(bf16_to_f32(rv.y >> 16) * inv * bf16_to_f32(nw.y >> 16));
    v[4] = bf16r(bf16_to_f32(rv.z & 0xffffu) * inv * bf16_to_f32(nw.z & 0xffffu)); v[5] = bf16r(bf16_to_f32(rv.z >> 16) * inv * bf16_to_f32(nw.z >> 16));
    v[6] = bf16r(bf16_to_f32(rv.w & 0xffffu) * inv * bf16_to_f32(nw.w & 0xffffu)); v[7] = bf16r(bf16_to_f32(rv.w >> 16) * inv * bf16_to_f32(nw.w >> 16));
    if (dst4 != nullptr) { const uint2 lo = w41p_pack_bf16_4(v[0], v[1], v[2], v[3]), hi = w41p_pack_bf16_4(v[4], v[5], v[6], v[7]); dst4[ch] = make_uint4(lo.x, lo.y, hi.x, hi.y); }
    return fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                 fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
}
__device__ __forceinline__ void w41p_norm_quant8(
    uint4 rv, uint4 nw, float inv, int ch, int r, int ng, int lane, uint4* dst4, uint2* q2, float* q_sc, bool do_q) {
    float v[8];
    const float lmax = w41p_norm8_eval(rv, nw, inv, v, dst4, ch);
    if (!do_q) return;
    const float gmax = w41p_grp4_max(lmax), qinv = (gmax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(gmax)) : 0.0f;
    q2[ch] = make_uint2(w41p_pack_i8_4(v[0], v[1], v[2], v[3], qinv), w41p_pack_i8_4(v[4], v[5], v[6], v[7], qinv));
    if ((lane & 3) == 0) q_sc[static_cast<int64_t>(r) * ng + (ch >> 2)] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
}
__device__ __forceinline__ void w41p_norm_quant16(
    uint4 rv0, uint4 rv1, uint4 nw0, uint4 nw1, float inv, int tid, int r, int ng, int lane,
    uint4* dst4, uint2* q2, float* q_sc, bool do_q) {
    float a[8], b[8];
    const float ma = w41p_norm8_eval(rv0, nw0, inv, a, dst4, tid * 2 + 0);
    const float mb = w41p_norm8_eval(rv1, nw1, inv, b, dst4, tid * 2 + 1);
    if (!do_q) return;
    const float lmax = fmaxf(ma, mb);
    const float gmax = fmaxf(lmax, __uint_as_float(w41p_dpp_u<0xb1>(__float_as_uint(lmax))));
    const float qinv = (gmax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(gmax)) : 0.0f;
    q2[tid * 2 + 0] = make_uint2(w41p_pack_i8_4(a[0], a[1], a[2], a[3], qinv), w41p_pack_i8_4(a[4], a[5], a[6], a[7], qinv));
    q2[tid * 2 + 1] = make_uint2(w41p_pack_i8_4(b[0], b[1], b[2], b[3], qinv), w41p_pack_i8_4(b[4], b[5], b[6], b[7], qinv));
    if ((lane & 1) == 0) q_sc[static_cast<int64_t>(r) * ng + (tid >> 1)] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
}

}  // namespace

extern "C" {

// Kernel 1: Fused MQA BF16 (wk, wv, idx_wk, idx_w) + idx_k LN + FP8 KV write + parallel idx_q LN+i8_g32 quant.
__global__ void __launch_bounds__(128) tf_ml5_w41_mqa_kv_proj_ln_write_fused(
    const uint16_t* __restrict__ norm_in,
    const uint16_t* __restrict__ wk, uint16_t* __restrict__ mqa_k,
    const uint16_t* __restrict__ wv, uint16_t* __restrict__ mqa_v,
    const uint16_t* __restrict__ idx_wk, uint16_t* __restrict__ idx_k_raw,
    const uint16_t* __restrict__ idx_w_proj, float* __restrict__ idx_weights,
    const uint16_t* __restrict__ idx_k_nw, const uint16_t* __restrict__ idx_k_nb,
    const uint16_t* __restrict__ idx_q_nw, const uint16_t* __restrict__ idx_q_nb,
    uint16_t* __restrict__ idx_q_out, int8_t* __restrict__ idx_q_xq, float* __restrict__ idx_q_xsc,
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache, float* __restrict__ v_scale,
    uint8_t* __restrict__ ki_cache, float* __restrict__ ki_scale,
    const uint64_t* __restrict__ cache_ptrs, const int32_t* __restrict__ pos_arr,
    uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_meta,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t dim, int32_t idx_h, float eps, int32_t indirect) {
    if (w41p_is_skipped(d_skip_flag)) return;
    if (indirect != 0 && d_meta != nullptr && d_meta[1] < 0) return;
    const int32_t eff_rows = w41p_clamp_rows(d_actual_rows, rows);
    const int rb = static_cast<int>(blockIdx.y), r0 = rb * 8, rem = min(8, eff_rows - r0);
    if (rem <= 0 || eff_rows > 32 || (dim & 31) != 0) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bi = static_cast<int>(blockIdx.x), nvec = dim >> 3;
    const int nb_k = 64, nb_v = 64, nb_ik = (idx_wk != nullptr) ? 32 : 0;
    const int nb_iw = (idx_w_proj != nullptr && idx_h > 0) ? ((idx_h + 3) >> 2) : 0;
    const int base_iq = nb_k + nb_v + nb_ik + nb_iw;

    // Parallel idx_q LayerNorm + i8_g32 quant CTAs (1 CTA per row in [r0, r0+rem), 0 barrier/atomic wait!).
    if (bi >= base_iq) {
        const int r = r0 + (bi - base_iq);
        if (r >= r0 + rem || idx_q_nw == nullptr || dim > 4096) return;
        const int n8 = dim >> 3, ng = dim >> 5;
        const int64_t roff = static_cast<int64_t>(r) * dim;
        const uint4* s4 = reinterpret_cast<const uint4*>(norm_in + roff);
        uint4 xv[4];
        float sum = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int ch = g * 128 + tid;
            if (ch < n8) {
                xv[g] = s4[ch];
                sum += (bf16_to_f32(xv[g].x & 0xffffu) + bf16_to_f32(xv[g].x >> 16)) +
                       (bf16_to_f32(xv[g].y & 0xffffu) + bf16_to_f32(xv[g].y >> 16)) +
                       (bf16_to_f32(xv[g].z & 0xffffu) + bf16_to_f32(xv[g].z >> 16)) +
                       (bf16_to_f32(xv[g].w & 0xffffu) + bf16_to_f32(xv[g].w >> 16));
            }
        }
        __shared__ float s_red[4];
        const float ws = w41p_wave_sum(sum);
        if (lane == 0) s_red[warp] = ws;
        w41p_lds_barrier();
        const float mean = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * __builtin_amdgcn_rcpf(static_cast<float>(dim));
        float vs = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int ch = g * 128 + tid;
            if (ch < n8) {
                const float d0 = bf16_to_f32(xv[g].x & 0xffffu) - mean, d1 = bf16_to_f32(xv[g].x >> 16) - mean;
                const float d2 = bf16_to_f32(xv[g].y & 0xffffu) - mean, d3 = bf16_to_f32(xv[g].y >> 16) - mean;
                const float d4 = bf16_to_f32(xv[g].z & 0xffffu) - mean, d5 = bf16_to_f32(xv[g].z >> 16) - mean;
                const float d6 = bf16_to_f32(xv[g].w & 0xffffu) - mean, d7 = bf16_to_f32(xv[g].w >> 16) - mean;
                vs += ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7));
            }
        }
        const float wvs = w41p_wave_sum(vs);
        if (lane == 0) s_red[warp] = wvs;
        w41p_lds_barrier();
        const float inv_std = rsqrtf(((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * __builtin_amdgcn_rcpf(static_cast<float>(dim)) + eps);
        const uint4* w4 = reinterpret_cast<const uint4*>(idx_q_nw);
        const uint4* b4 = reinterpret_cast<const uint4*>(idx_q_nb);
        uint4* d4 = (idx_q_out != nullptr) ? reinterpret_cast<uint4*>(idx_q_out + roff) : nullptr;
        uint2* q2 = (idx_q_xq != nullptr) ? reinterpret_cast<uint2*>(idx_q_xq + roff) : nullptr;
        const bool do_q = (q2 != nullptr && idx_q_xsc != nullptr);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int ch = g * 128 + tid;
            if (ch < n8) {
                const uint4 ww = w4[ch], bb = b4[ch];
                const float y0 = bf16r(fmaf((bf16_to_f32(xv[g].x & 0xffffu) - mean) * inv_std, bf16_to_f32(ww.x & 0xffffu), bf16_to_f32(bb.x & 0xffffu)));
                const float y1 = bf16r(fmaf((bf16_to_f32(xv[g].x >> 16) - mean) * inv_std, bf16_to_f32(ww.x >> 16), bf16_to_f32(bb.x >> 16)));
                const float y2 = bf16r(fmaf((bf16_to_f32(xv[g].y & 0xffffu) - mean) * inv_std, bf16_to_f32(ww.y & 0xffffu), bf16_to_f32(bb.y & 0xffffu)));
                const float y3 = bf16r(fmaf((bf16_to_f32(xv[g].y >> 16) - mean) * inv_std, bf16_to_f32(ww.y >> 16), bf16_to_f32(bb.y >> 16)));
                const float y4 = bf16r(fmaf((bf16_to_f32(xv[g].z & 0xffffu) - mean) * inv_std, bf16_to_f32(ww.z & 0xffffu), bf16_to_f32(bb.z & 0xffffu)));
                const float y5 = bf16r(fmaf((bf16_to_f32(xv[g].z >> 16) - mean) * inv_std, bf16_to_f32(ww.z >> 16), bf16_to_f32(bb.z >> 16)));
                const float y6 = bf16r(fmaf((bf16_to_f32(xv[g].w & 0xffffu) - mean) * inv_std, bf16_to_f32(ww.w & 0xffffu), bf16_to_f32(bb.w & 0xffffu)));
                const float y7 = bf16r(fmaf((bf16_to_f32(xv[g].w >> 16) - mean) * inv_std, bf16_to_f32(ww.w >> 16), bf16_to_f32(bb.w >> 16)));
                if (d4 != nullptr) {
                    const uint2 lo = w41p_pack_bf16_4(y0, y1, y2, y3), hi = w41p_pack_bf16_4(y4, y5, y6, y7);
                    d4[ch] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
                if (do_q) {
                    const float lmax = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                             fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
                    const float gmax = w41p_grp4_max(lmax);
                    const float qinv = (gmax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(gmax)) : 0.0f;
                    q2[ch] = make_uint2(w41p_pack_i8_4(y0, y1, y2, y3, qinv), w41p_pack_i8_4(y4, y5, y6, y7, qinv));
                    if ((lane & 3) == 0) idx_q_xsc[static_cast<int64_t>(r) * ng + (ch >> 2)] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
                }
            }
        }
        return;
    }

    int kind = 0, loc_b = bi, N = 256, n_grp = nb_k;
    const uint16_t* w = wk;
    void* y = mqa_k;
    if (bi >= nb_k && bi < nb_k + nb_v) { kind = 1; loc_b = bi - nb_k; N = 256; n_grp = nb_v; w = wv; y = mqa_v; }
    else if (bi >= nb_k + nb_v && bi < nb_k + nb_v + nb_ik) { kind = 2; loc_b = bi - nb_k - nb_v; N = 128; n_grp = nb_ik; w = idx_wk; y = idx_k_raw; }
    else if (bi >= nb_k + nb_v + nb_ik) { kind = 3; loc_b = bi - nb_k - nb_v - nb_ik; N = idx_h; n_grp = nb_iw; w = idx_w_proj; y = idx_weights; }

    const int n = loc_b * 4 + warp;
    if (n < N) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        w41p_dispatch_dot8(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * dim), norm_in, r0, rem, eff_rows, dim, nvec, lane, acc);
        for (int r = 0; r < rem; ++r) {
            const float v = w41p_wave_sum(acc[r]);
            if (lane == 0) {
                const int64_t oidx = static_cast<int64_t>(r0 + r) * N + n;
                if (kind == 3) static_cast<float*>(y)[oidx] = v;
                else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v);
            }
        }
    }
    if (kind == 3) return;

    // Per-group (K / V / idx_K) 0-fence last-CTA FP8 KV cache write (4 rows in parallel per CTA!).
    __shared__ uint32_t s_prev;
    const int d_slot = rb * 4 + kind;
    w41p_store_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[d_slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w41p_lds_barrier();
    if (s_prev != static_cast<uint32_t>(n_grp - 1)) return;
    w41p_acq_dev_inv();
    if (tid == 0) __hip_atomic_store(&done_cnt[d_slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    for (int rr = warp; rr < rem; rr += 4) {
        const int r = r0 + rr;
        const int64_t pos = w41p_row_pos(r, pos_arr, d_meta, start_pos, indirect);
        if (pos < 0) continue;
        if (kind == 0) {
            w41p_gu8_ptr kc = reinterpret_cast<w41p_gu8_ptr>((cache_ptrs != nullptr) ? cache_ptrs[r * 6 + 0] : reinterpret_cast<uint64_t>(k_cache));
            w41p_gf32_ptr ks = reinterpret_cast<w41p_gf32_ptr>((cache_ptrs != nullptr) ? cache_ptrs[r * 6 + 1] : reinterpret_cast<uint64_t>(k_scale));
            w41p_kv_quant_256(mqa_k + static_cast<int64_t>(r) * 256, kc + pos * 256, ks + pos, lane);
        } else if (kind == 1) {
            w41p_gu8_ptr vc = reinterpret_cast<w41p_gu8_ptr>((cache_ptrs != nullptr) ? cache_ptrs[r * 6 + 2] : reinterpret_cast<uint64_t>(v_cache));
            w41p_gf32_ptr vs = reinterpret_cast<w41p_gf32_ptr>((cache_ptrs != nullptr) ? cache_ptrs[r * 6 + 3] : reinterpret_cast<uint64_t>(v_scale));
            w41p_kv_quant_256(mqa_v + static_cast<int64_t>(r) * 256, vc + pos * 256, vs + pos, lane);
        } else {
            w41p_gu8_ptr kic = reinterpret_cast<w41p_gu8_ptr>((cache_ptrs != nullptr) ? cache_ptrs[r * 6 + 4] : reinterpret_cast<uint64_t>(ki_cache));
            w41p_gf32_ptr kis = reinterpret_cast<w41p_gf32_ptr>((cache_ptrs != nullptr) ? cache_ptrs[r * 6 + 5] : reinterpret_cast<uint64_t>(ki_scale));
            if (kic != nullptr && kis != nullptr)
                w41p_idx_ln_quant_128(idx_k_raw + static_cast<int64_t>(r) * 128, idx_k_nw, idx_k_nb, kic + pos * 128, kis + pos, eps, lane);
        }
    }
}

// Kernel 2: Fused MTP Draft P2P AllReduce (single or pair) + io += sum_a + RMSNorm + optional i8_g32 quant.
__global__ void __launch_bounds__(256) tf_ml5_w41_p2p_ar_add_rms_norm_quant(
    uint16_t* __restrict__ buf_a, uint16_t* __restrict__ buf_b,
    uint8_t* __restrict__ remote_in, const uint8_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    uint16_t* __restrict__ io, const uint16_t* __restrict__ nw, uint16_t* __restrict__ out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t cols_a, int32_t cols_b, int32_t use_fp8, int32_t do_q, float eps) {
    if (w41p_is_skipped(d_skip_flag)) return;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || cols_a <= 0 || cols_a > 4096 || (cols_a & 31) != 0) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_warps = static_cast<int>(blockDim.x) >> 5;
    const int n8_a = cols_a >> 3, n16_a = cols_a >> 4, ng_a = cols_a >> 5;
    const bool has_b = (buf_b != nullptr && cols_b > 0);
    const int n8_b = has_b ? (cols_b >> 3) : 0, n16_b = has_b ? (cols_b >> 4) : 0;
    uint4* a4 = reinterpret_cast<uint4*>(buf_a + static_cast<int64_t>(r) * cols_a);
    uint4* b4 = has_b ? reinterpret_cast<uint4*>(buf_b + static_cast<int64_t>(r) * cols_b) : nullptr;
    uint4* io4 = reinterpret_cast<uint4*>(io + static_cast<int64_t>(r) * cols_a);
    __shared__ float s_red[8], s_psa, s_psb;

    if (use_fp8 == 0) {
        // Exact BF16-wire P2P for rows <= 3 (zero FP8 quant noise on B=1 MTP drafter!).
        const int64_t str_a = (static_cast<int64_t>(cols_a) * 2 + 127) & ~static_cast<int64_t>(127);
        const int64_t str_b = has_b ? ((static_cast<int64_t>(cols_b) * 2 + 127) & ~static_cast<int64_t>(127)) : 0;
        const int64_t roff = static_cast<int64_t>(r) * (str_a + str_b);
        uint8_t* rem_a = remote_in + roff;
        const uint8_t* loc_a = local_in + roff;
        uint4 la[2];
        for (int g = 0; g < 2; ++g) {
            const int ch = g * static_cast<int>(blockDim.x) + tid;
            if (ch < n8_a) { la[g] = a4[ch]; w41p_sys_st128(rem_a + ch * 16, la[g]); }
        }
        uint4 lb = make_uint4(0u, 0u, 0u, 0u);
        if (has_b && tid < n8_b) { lb = b4[tid]; w41p_sys_st128(rem_a + str_a + tid * 16, lb); }
        w41p_p2p_sync(r, tid, remote_flag, local_flag, local_seq);

        if (has_b && tid < n8_b) {
            float dummy = 0.0f;
            b4[tid] = w41p_bf16_add8_ssq(lb, w41p_sys_ld128(loc_a + str_a + tid * 16), dummy);
        }
        float ssq = 0.0f;
        uint4 rv[2];
        for (int g = 0; g < 2; ++g) {
            const int ch = g * static_cast<int>(blockDim.x) + tid;
            if (ch < n8_a) {
                float dummy = 0.0f;
                const uint4 sum_a = w41p_bf16_add8_ssq(la[g], w41p_sys_ld128(loc_a + ch * 16), dummy);
                rv[g] = w41p_bf16_add8_ssq(io4[ch], sum_a, ssq);
                io4[ch] = rv[g];
            }
        }
        const float ws = w41p_wave_sum(ssq);
        if (lane == 0) s_red[warp] = ws;
        w41p_lds_barrier();
        float tot = s_red[0]; for (int i = 1; i < n_warps; ++i) tot += s_red[i];
        const float inv = rsqrtf(tot * __builtin_amdgcn_rcpf(static_cast<float>(cols_a)) + eps);
        const uint4* nw4 = reinterpret_cast<const uint4*>(nw);
        uint4* dst4 = (out != nullptr) ? reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * cols_a) : nullptr;
        uint2* q2 = (do_q != 0 && q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(r) * cols_a) : nullptr;
        const bool q_en = (q2 != nullptr && q_sc != nullptr);
        for (int g = 0; g < 2; ++g) {
            const int ch = g * static_cast<int>(blockDim.x) + tid;
            if (ch < n8_a) w41p_norm_quant8(rv[g], nw4[ch], inv, ch, r, ng_a, lane, dst4, q2, q_sc, q_en);
        }
        return;
    }

    // FP8-wire P2P for rows >= 4 (matches Wave 25B bandwidth & accuracy on x8 batched MTP draft!).
    const int64_t str_a = w41p_row_stride_128(cols_a), str_b = has_b ? w41p_row_stride_128(cols_b) : 0;
    const int64_t sc_a = static_cast<int64_t>((cols_a + 15) & ~15), sc_b = has_b ? static_cast<int64_t>((cols_b + 15) & ~15) : 0;
    uint8_t* rem_a = remote_in + static_cast<int64_t>(r) * (str_a + str_b);
    const uint8_t* loc_a = local_in + static_cast<int64_t>(r) * (str_a + str_b);
    uint4 la0 = make_uint4(0u, 0u, 0u, 0u), la1 = la0, lb0 = la0, lb1 = la0;
    float am_a = 0.0f, am_b = 0.0f;
    if (tid < n16_a) { la0 = a4[tid * 2]; la1 = a4[tid * 2 + 1]; am_a = fmaxf(w41p_u4_bf16_amax(la0), w41p_u4_bf16_amax(la1)); }
    if (has_b && tid < n16_b) { lb0 = b4[tid * 2]; lb1 = b4[tid * 2 + 1]; am_b = fmaxf(w41p_u4_bf16_amax(lb0), w41p_u4_bf16_amax(lb1)); }
    am_a = w41p_wave_max(am_a); am_b = w41p_wave_max(am_b);
    if (lane == 0) { s_red[warp] = am_a; }
    w41p_lds_barrier();
    float ta = s_red[0]; for (int i = 1; i < n_warps; ++i) ta = fmaxf(ta, s_red[i]);
    if (tid == 0) w41p_sys_st32(rem_a + sc_a, __float_as_uint((ta > 0.0f) ? (ta * (1.0f / 448.0f)) : 0.0f));
    const float inv_a = (ta > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(ta)) : 0.0f;
    if (tid < n16_a) w41p_sys_st128(rem_a + tid * 16, w41p_bf16x16_to_fp8x16(la0, la1, inv_a));
    if (has_b) {
        w41p_lds_barrier();
        if (lane == 0) s_red[warp] = am_b;
        w41p_lds_barrier();
        float tb = s_red[0]; for (int i = 1; i < n_warps; ++i) tb = fmaxf(tb, s_red[i]);
        if (tid == 0) w41p_sys_st32(rem_a + str_a + sc_b, __float_as_uint((tb > 0.0f) ? (tb * (1.0f / 448.0f)) : 0.0f));
        const float inv_b = (tb > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(tb)) : 0.0f;
        if (tid < n16_b) w41p_sys_st128(rem_a + str_a + tid * 16, w41p_bf16x16_to_fp8x16(lb0, lb1, inv_b));
    }

    w41p_p2p_sync(r, tid, remote_flag, local_flag, local_seq);
    if (tid == 0) {
        s_psa = __uint_as_float(w41p_sys_ld32(loc_a + sc_a));
        if (has_b) s_psb = __uint_as_float(w41p_sys_ld32(loc_a + str_a + sc_b));
    }
    w41p_lds_barrier();
    const float psa = s_psa, psb = has_b ? s_psb : 0.0f;

    if (has_b && tid < n16_b) {
        const uint4 pq = w41p_sys_ld128(loc_a + str_a + tid * 16);
        float d0 = 0.0f, d1 = 0.0f;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        b4[tid * 2 + 0] = w41p_fp8_add8_io_ssq(z, lb0, pq.x, pq.y, psb, d0);
        b4[tid * 2 + 1] = w41p_fp8_add8_io_ssq(z, lb1, pq.z, pq.w, psb, d1);
    }
    float ssq = 0.0f;
    uint4 rv0 = make_uint4(0u, 0u, 0u, 0u), rv1 = rv0;
    if (tid < n16_a) {
        const uint4 pq = w41p_sys_ld128(loc_a + tid * 16);
        rv0 = w41p_fp8_add8_io_ssq(io4[tid * 2 + 0], la0, pq.x, pq.y, psa, ssq);
        rv1 = w41p_fp8_add8_io_ssq(io4[tid * 2 + 1], la1, pq.z, pq.w, psa, ssq);
        io4[tid * 2 + 0] = rv0; io4[tid * 2 + 1] = rv1;
    }
    const float ws = w41p_wave_sum(ssq);
    if (lane == 0) s_red[warp] = ws;
    w41p_lds_barrier();
    float tot = s_red[0]; for (int i = 1; i < n_warps; ++i) tot += s_red[i];
    const float inv = rsqrtf(tot * __builtin_amdgcn_rcpf(static_cast<float>(cols_a)) + eps);
    const uint4* nw4 = reinterpret_cast<const uint4*>(nw);
    uint4* dst4 = (out != nullptr) ? reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * cols_a) : nullptr;
    uint2* q2 = (do_q != 0 && q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(r) * cols_a) : nullptr;
    const bool q_en = (q2 != nullptr && q_sc != nullptr);
    if (tid < n16_a) {
        w41p_norm_quant16(rv0, rv1, nw4[tid * 2 + 0], nw4[tid * 2 + 1], inv, tid, r, ng_a, lane, dst4, q2, q_sc, q_en);
    }
}

}  // extern "C"
