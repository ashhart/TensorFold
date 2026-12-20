// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 20C/35C: 95%-BW Q4-g32 M=1..8 GEMV, router+topK & BF16 GEMV.
#include "common.hpp"

namespace {

typedef uint32_t w20_u32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 w20_bf2 __attribute__((ext_vector_type(2)));
typedef _Float16 w20_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 w20_nt_u4(const void* p) {
    const w20_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w20_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
// L1-cached 2B scale load via SGPR base + 32-bit offset (never NT on 2B sub-cacheline scales on gfx1201).
__device__ __forceinline__ float w20_bf16_dot2(uint32_t w, uint32_t x, float a) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w20_bf2, w), __builtin_bit_cast(w20_bf2, x), a, false);
}
__device__ __forceinline__ float w20_bf16_dot8(uint4 wv, uint4 xv, float a) {
    return w20_bf16_dot2(wv.w, xv.w, w20_bf16_dot2(wv.z, xv.z, w20_bf16_dot2(wv.y, xv.y, w20_bf16_dot2(wv.x, xv.x, a))));
}
__device__ __forceinline__ float w20_f16_dot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(w20_f16x2, a), __builtin_bit_cast(w20_f16x2, b), acc, false);
}
__device__ __forceinline__ void w20_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w20_store_lds_barrier() { asm volatile("s_wait_storecnt_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w20_acq_dev_inv() { asm volatile("global_inv scope:SCOPE_DEV\ns_wait_loadcnt 0" ::: "memory"); }
__device__ __forceinline__ float w20_sigmoid_fast(float x) { return __builtin_amdgcn_rcpf(1.0f + expf(-x)); }
template <int CTRL> __device__ __forceinline__ uint32_t w20_dpp_u32(uint32_t u) { return __builtin_amdgcn_update_dpp(u, u, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w20_perm16_u32(uint32_t u, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(u), static_cast<int>(u), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w20_permx16_u32(uint32_t u) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(u), static_cast<int>(u), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float w20_sub8_sum(float v) {
    v += __uint_as_float(w20_dpp_u32<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w20_dpp_u32<0x4e>(__float_as_uint(v)));
    return v + __uint_as_float(w20_perm16_u32(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
}
__device__ __forceinline__ float w20_wave_sum(float v) {
    v = w20_sub8_sum(v);
    v += __uint_as_float(w20_perm16_u32(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w20_permx16_u32(__float_as_uint(v)));
}
__device__ __forceinline__ void w20_argmax_cmp(float& bk, int32_t& be, uint32_t ok_u, uint32_t oe_u) {
    const float ok = __uint_as_float(ok_u); const int32_t oe = static_cast<int32_t>(oe_u);
    if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
}
__device__ __forceinline__ void w20_wave_argmax(float& bk, int32_t& be) {
    w20_argmax_cmp(bk, be, w20_dpp_u32<0xb1>(__float_as_uint(bk)), w20_dpp_u32<0xb1>(static_cast<uint32_t>(be)));
    w20_argmax_cmp(bk, be, w20_dpp_u32<0x4e>(__float_as_uint(bk)), w20_dpp_u32<0x4e>(static_cast<uint32_t>(be)));
    w20_argmax_cmp(bk, be, w20_perm16_u32(__float_as_uint(bk), 0x32107654u, 0xba98fedcu), w20_perm16_u32(static_cast<uint32_t>(be), 0x32107654u, 0xba98fedcu));
    w20_argmax_cmp(bk, be, w20_perm16_u32(__float_as_uint(bk), 0xfedcba98u, 0x76543210u), w20_perm16_u32(static_cast<uint32_t>(be), 0xfedcba98u, 0x76543210u));
    w20_argmax_cmp(bk, be, w20_permx16_u32(__float_as_uint(bk)), w20_permx16_u32(static_cast<uint32_t>(be)));
}
__device__ __forceinline__ int32_t w20_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = __hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w20_skip(const int32_t* d_skip_flag) {
    return (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0);
}

typedef const uint8_t __attribute__((address_space(1)))* w20_gptr;
__device__ __forceinline__ w20_gptr w20_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return reinterpret_cast<w20_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
__device__ __forceinline__ uint4 w20_nt_u4_g(w20_gptr p) { const w20_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w20_u32x4 __attribute__((address_space(1)))*>(p)); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint4 w20_ld_u4_g(w20_gptr p) { const w20_u32x4 v = *reinterpret_cast<const w20_u32x4 __attribute__((address_space(1)))*>(p); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint16_t w20_ld_u16_g(w20_gptr p) { return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(p); }
__device__ __forceinline__ uint4 w20_bf16x8_to_fp16x8_p(uint4 raw) {
    return make_uint4(
        __builtin_bit_cast(uint32_t, __floats2half2_rn(bf16_to_f32(raw.x & 0xffffu), bf16_to_f32(raw.z & 0xffffu))),
        __builtin_bit_cast(uint32_t, __floats2half2_rn(bf16_to_f32(raw.x >> 16), bf16_to_f32(raw.z >> 16))),
        __builtin_bit_cast(uint32_t, __floats2half2_rn(bf16_to_f32(raw.y & 0xffffu), bf16_to_f32(raw.w & 0xffffu))),
        __builtin_bit_cast(uint32_t, __floats2half2_rn(bf16_to_f32(raw.y >> 16), bf16_to_f32(raw.w >> 16))));
}
__device__ __forceinline__ float w20_dot8_q4_u4(uint32_t w, uint4 xv, float a) {
    const __half2 bias = __float2half2_rn(1032.0f);
    const uint32_t h0 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, (w & 0x000f000fu) | 0x64006400u), bias));
    const uint32_t h1 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, ((w >> 4) & 0x000f000fu) | 0x64006400u), bias));
    const uint32_t h2 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, ((w >> 8) & 0x000f000fu) | 0x64006400u), bias));
    const uint32_t h3 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, ((w >> 12) & 0x000f000fu) | 0x64006400u), bias));
    return w20_f16_dot2(h3, xv.w, w20_f16_dot2(h2, xv.z, w20_f16_dot2(h1, xv.y, w20_f16_dot2(h0, xv.x, a))));
}
__device__ __forceinline__ float w20_q4_dot_group_1row_swz(uint4 pk, uint16_t sc_h, const uint4 (*sh_b)[8], int sub, float acc) {
    float g = w20_dot8_q4_u4(pk.x, sh_b[0][sub], 0.0f);
    g = w20_dot8_q4_u4(pk.y, sh_b[1][sub ^ 2], g);
    g = w20_dot8_q4_u4(pk.z, sh_b[2][sub ^ 4], g);
    g = w20_dot8_q4_u4(pk.w, sh_b[3][sub ^ 6], g);
    return fmaf(__half2float(__builtin_bit_cast(__half, sc_h)), g, acc);
}
// Bank-free ds_load_b128 Q4 group dot: unpacks 8 nibbles ONCE, reuses across REM rows (low VGPR for 16 w/SIMD).
template <int REM>
__device__ __forceinline__ void w20_q4_dot_group_swz(
    uint4 pk, uint16_t sc_h, const uint4 (*sh_m)[4][8], int sub, int rem, float (&acc)[8]) {
    constexpr int MM = (REM > 0) ? REM : 8;
    float gs[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) gs[m] = 0.0f;
    const uint32_t pks[4] = {pk.x, pk.y, pk.z, pk.w};
    const __half2 bias = __float2half2_rn(1032.0f);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t w = pks[u];
        const uint32_t h0 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, (w & 0x000f000fu) | 0x64006400u), bias));
        const uint32_t h1 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, ((w >> 4) & 0x000f000fu) | 0x64006400u), bias));
        const uint32_t h2 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, ((w >> 8) & 0x000f000fu) | 0x64006400u), bias));
        const uint32_t h3 = __builtin_bit_cast(uint32_t, __hsub2(__builtin_bit_cast(__half2, ((w >> 12) & 0x000f000fu) | 0x64006400u), bias));
        const int slot = sub ^ (u << 1);
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            if (REM > 0 || m < rem) {
                const uint4 xv = sh_m[m][u][slot];
                gs[m] = w20_f16_dot2(h3, xv.w, w20_f16_dot2(h2, xv.z, w20_f16_dot2(h1, xv.y, w20_f16_dot2(h0, xv.x, gs[m]))));
            }
        }
    }
    const float sc = __half2float(__builtin_bit_cast(__half, sc_h));
#pragma unroll
    for (int m = 0; m < MM; ++m) if (REM > 0 || m < rem) acc[m] = fmaf(sc, gs[m], acc[m]);
}

template <bool NT, int RM, int MAX_R>
__device__ __forceinline__ void w20_bf16_dot_range(
    const uint4* w4, const uint16_t* x, int r0, int rem, int K, int v_beg, int v_end, int lane, float (&acc)[MAX_R]) {
    constexpr int RR = RM > 0 ? RM : MAX_R;
    if constexpr (RR <= 8) {
        int i = v_beg + lane;
        for (; i + 32 < v_end; i += 64) {
            const uint4 wv0 = NT ? w20_nt_u4(w4 + i) : w4[i];
            const uint4 wv1 = NT ? w20_nt_u4(w4 + i + 32) : w4[i + 32];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                if (RM > 0 || r < rem) {
                    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K);
                    acc[r] = w20_bf16_dot8(wv0, xr[i], acc[r]);
                    acc[r] = w20_bf16_dot8(wv1, xr[i + 32], acc[r]);
                }
            }
        }
        if (i < v_end) {
            const uint4 wv = NT ? w20_nt_u4(w4 + i) : w4[i];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                if (RM > 0 || r < rem) {
                    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K)[i];
                    acc[r] = w20_bf16_dot8(wv, xv, acc[r]);
                }
            }
        }
    } else {
        for (int i = v_beg + lane; i < v_end; i += 32) {
            const uint4 wv = NT ? w20_nt_u4(w4 + i) : w4[i];
#pragma unroll 4
            for (int r = 0; r < RR; ++r) {
                if (RM > 0 || r < rem) {
                    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K)[i];
                    acc[r] = w20_bf16_dot8(wv, xv, acc[r]);
                }
            }
        }
    }
}

__device__ __forceinline__ void w20_dispatch_dot8(
    const uint4* w4, const uint16_t* x, int r0, int rem, int eff_rows, int K, int v_beg, int v_end, int lane, float (&acc)[8]) {
    if (eff_rows <= 8) {
        if (rem == 1) w20_bf16_dot_range<true, 1, 8>(w4, x, r0, 1, K, v_beg, v_end, lane, acc);
        else if (rem == 2) w20_bf16_dot_range<true, 2, 8>(w4, x, r0, 2, K, v_beg, v_end, lane, acc);
        else if (rem == 3) w20_bf16_dot_range<true, 3, 8>(w4, x, r0, 3, K, v_beg, v_end, lane, acc);
        else if (rem == 4) w20_bf16_dot_range<true, 4, 8>(w4, x, r0, 4, K, v_beg, v_end, lane, acc);
        else if (rem == 8) w20_bf16_dot_range<true, 8, 8>(w4, x, r0, 8, K, v_beg, v_end, lane, acc);
        else w20_bf16_dot_range<true, 0, 8>(w4, x, r0, rem, K, v_beg, v_end, lane, acc);
    } else {
        if (rem == 8) w20_bf16_dot_range<false, 8, 8>(w4, x, r0, 8, K, v_beg, v_end, lane, acc);
        else w20_bf16_dot_range<false, 0, 8>(w4, x, r0, rem, K, v_beg, v_end, lane, acc);
    }
}

// Wave 41B: Dedicated zero-LDS router+down BF16 dot2 helpers (leaves bf16_gemv_sk/multi 100% untouched).
template <int RM, int MAX_R>
__device__ __forceinline__ void w20_router_dot_pipe(
    const uint16_t* w_ptr, const uint16_t* x, int r0, int rem, int K, int v_beg, int v_end, int lane, float (&acc)[MAX_R]) {
    constexpr int RR = (RM > 0) ? RM : MAX_R;
    const w20_gptr wb = w20_sgpr_ptr(w_ptr), xb = w20_sgpr_ptr(x + static_cast<int64_t>(r0) * K);
    const uint32_t k_b = static_cast<uint32_t>(K) * 2u;
    int j = v_beg + lane;
    if (j >= v_end) return;
    uint4 wv = w20_nt_u4_g(wb + static_cast<uint32_t>(j) * 16u);
#pragma unroll 1
    for (; j < v_end; j += 32) {
        const uint4 nw = (j + 32 < v_end) ? w20_nt_u4_g(wb + static_cast<uint32_t>(j + 32) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t xo = static_cast<uint32_t>(j) * 16u;
#pragma unroll
        for (int b = 0; b < RR; b += 4) if (RM > 0 || b < rem) {
            const uint4 x0 = w20_ld_u4_g(xb + static_cast<uint32_t>(b) * k_b + xo);
            const uint4 x1 = (RM > 0 || b + 1 < rem) ? w20_ld_u4_g(xb + static_cast<uint32_t>(b + 1) * k_b + xo) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x2 = (RM > 0 || b + 2 < rem) ? w20_ld_u4_g(xb + static_cast<uint32_t>(b + 2) * k_b + xo) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x3 = (RM > 0 || b + 3 < rem) ? w20_ld_u4_g(xb + static_cast<uint32_t>(b + 3) * k_b + xo) : make_uint4(0u, 0u, 0u, 0u);
            acc[b] = w20_bf16_dot8(wv, x0, acc[b]);
            if (RM > 0 || b + 1 < rem) acc[b + 1] = w20_bf16_dot8(wv, x1, acc[b + 1]);
            if (RM > 0 || b + 2 < rem) acc[b + 2] = w20_bf16_dot8(wv, x2, acc[b + 2]);
            if (RM > 0 || b + 3 < rem) acc[b + 3] = w20_bf16_dot8(wv, x3, acc[b + 3]);
            asm volatile("" : "+v"(acc[b]), "+v"(acc[b + 1]), "+v"(acc[b + 2]), "+v"(acc[b + 3]));
        }
        wv = nw;
    }
}
template <int MAX_R>
__device__ __forceinline__ void w20_router_epilogue(
    float (&acc)[MAX_R], float (*s_red)[24], float* router_logits, uint16_t* y_down,
    bool use_2w, bool is_gate, int row_in_cta, int k_half, int lane, int r0, int rem, int n, int N_cur) {
    if (n < N_cur) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) if (r < rem) acc[r] = w20_wave_sum(acc[r]);
    }
    if (use_2w) {
        if (k_half == 1 && lane == 0 && n < N_cur) {
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) if (r < rem) s_red[row_in_cta][r] = acc[r];
        }
        w20_lds_barrier();
    }
    if ((!use_2w || k_half == 0) && lane == 0 && n < N_cur) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) if (r < rem) {
            const float v = use_2w ? (acc[r] + s_red[row_in_cta][r]) : acc[r];
            const int64_t oidx = static_cast<int64_t>(r0 + r) * N_cur + n;
            if (is_gate) __hip_atomic_store(reinterpret_cast<uint32_t*>(router_logits + oidx), __float_as_uint(v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            else y_down[oidx] = f32_to_bf16_rn(v);
        }
    }
}

}  // namespace

extern "C" {

// Wave 44F: Roofline 16-w/SIMD Q4-g32 GEMV (exact 8,192B swizzled ds_load_b128 DB LDS, 1-deep NT pipe, M=1..16+).
__global__ void __launch_bounds__(128, 8) tf_ml5_w20_q4g32_gemv_nt(
    const uint16_t* __restrict__ x, const uint4* __restrict__ w_codes, const uint16_t* __restrict__ w_scales,
    void* __restrict__ y, const int32_t* __restrict__ d_skip_flag,
    int32_t out_dtype, int32_t rows, int32_t N, int32_t K) {
    if (w20_skip(d_skip_flag)) return;
    const int r0 = static_cast<int>(blockIdx.y) * 8, rem = min(8, rows - r0);
    const int n0 = static_cast<int>(blockIdx.x) * 16, ng = K >> 5;
    if (rem <= 0 || n0 >= N || ng <= 0) return;

    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31, sub = lane & 7;
    const int row_loc = wave * 4 + (lane >> 3), n = n0 + row_loc, row_safe = min(row_loc, N - 1 - n0);
    const w20_gptr w_cta = w20_sgpr_ptr(w_codes + static_cast<int64_t>(n0) * ng);
    const w20_gptr sc_cta = w20_sgpr_ptr(w_scales + static_cast<int64_t>(n0) * ng);
    const uint32_t w_base_b = static_cast<uint32_t>(row_safe * ng + sub) * 16u;
    const uint32_t sc_base_b = static_cast<uint32_t>(row_safe * ng + sub) * 2u;

    // Exact 8,192 B swizzled LDS (16 w/SIMD = 3.0 exact waves on 1,536 CTAs, 0 bank conflicts on ds_load/store_b128).
    __shared__ uint4 sh_x[2][8][4][8];

    // M=1 fast path (K <= 4096, ng % 16 == 0): 1-shot 8 KiB swizzled LDS, 0 K-barriers, 1-deep 2x128B NT pipe.
    if (rem == 1 && ng <= 128 && (ng & 15) == 0) {
        uint4 (*sh_x1)[4][8] = reinterpret_cast<uint4 (*)[4][8]>(sh_x);
        const w20_gptr xb = w20_sgpr_ptr(x + static_cast<int64_t>(r0) * K);
        for (int idx = tid; idx < ng * 4; idx += 128) {
            const int u8 = idx & 3, g = idx >> 2, b8 = g >> 3, gl = g & 7;
            sh_x1[b8][u8][gl ^ (u8 << 1)] = w20_bf16x8_to_fp16x8_p(w20_ld_u4_g(xb + static_cast<uint32_t>(idx) * 16u));
        }
        w20_lds_barrier();
        float a0 = 0.0f;
        uint32_t wo = w_base_b, so = sc_base_b;
        uint4 pk0 = w20_nt_u4_g(w_cta + wo), pk1 = w20_nt_u4_g(w_cta + wo + 128u);
        uint16_t s0 = w20_ld_u16_g(sc_cta + so), s1 = w20_ld_u16_g(sc_cta + so + 16u);
#pragma unroll 1
        for (int b8 = 0; b8 < (ng >> 3) - 2; b8 += 2) {
            wo += 256u; so += 32u;
            const uint4 npk0 = w20_nt_u4_g(w_cta + wo), npk1 = w20_nt_u4_g(w_cta + wo + 128u);
            const uint16_t ns0 = w20_ld_u16_g(sc_cta + so), ns1 = w20_ld_u16_g(sc_cta + so + 16u);
            a0 = w20_q4_dot_group_1row_swz(pk0, s0, sh_x1[b8], sub, a0);
            a0 = w20_q4_dot_group_1row_swz(pk1, s1, sh_x1[b8 + 1], sub, a0);
            pk0 = npk0; pk1 = npk1; s0 = ns0; s1 = ns1;
        }
        const int b_last = (ng >> 3) - 2;
        a0 = w20_q4_dot_group_1row_swz(pk0, s0, sh_x1[b_last], sub, a0);
        a0 = w20_q4_dot_group_1row_swz(pk1, s1, sh_x1[b_last + 1], sub, a0);
        a0 = w20_sub8_sum(a0);
        if (sub == 0 && n < N) {
            const int64_t oidx = static_cast<int64_t>(r0) * N + n;
            if (out_dtype == 0) static_cast<float*>(y)[oidx] = a0; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(a0);
        }
        return;
    }

    // M=2..8 (and general K): double-buffered 8-group swizzled LDS, 1 barrier/iter, fully overlapped W(NT) + X(L2).
    const int u8 = lane & 3, gl = lane >> 2, slot_w = gl ^ (u8 << 1), m0 = wave, m1 = wave + 4;
    const bool do_m0 = (m0 < rem), do_m1 = (m1 < rem);
    const w20_gptr xb0 = w20_sgpr_ptr(x + static_cast<int64_t>(r0 + min(m0, rem - 1)) * K);
    const w20_gptr xb1 = w20_sgpr_ptr(x + static_cast<int64_t>(r0 + min(m1, rem - 1)) * K);
    const uint32_t x_lane_b = static_cast<uint32_t>(lane) * 16u;
    const int ng_main = ng & ~7, ng_tail = ng & 7;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto dot_stage = [&](uint4 pk, uint16_t sc_h, int buf) {
        if (rem == 8) w20_q4_dot_group_swz<8>(pk, sc_h, sh_x[buf], sub, 8, acc);
        else if (rem == 4) w20_q4_dot_group_swz<4>(pk, sc_h, sh_x[buf], sub, 4, acc);
        else w20_q4_dot_group_swz<0>(pk, sc_h, sh_x[buf], sub, rem, acc);
    };

    if (ng_main > 0) {
        uint4 pk = w20_nt_u4_g(w_cta + w_base_b);
        uint16_t sc = w20_ld_u16_g(sc_cta + sc_base_b);
        if (do_m0) sh_x[0][m0][u8][slot_w] = w20_bf16x8_to_fp16x8_p(w20_ld_u4_g(xb0 + x_lane_b));
        if (do_m1) sh_x[0][m1][u8][slot_w] = w20_bf16x8_to_fp16x8_p(w20_ld_u4_g(xb1 + x_lane_b));
        w20_lds_barrier();
        int buf = 0;
        uint32_t wo = w_base_b, so = sc_base_b, xo = x_lane_b;
#pragma nounroll
        for (int gs = 0; gs + 8 < ng_main; gs += 8) {
            wo += 128u; so += 16u; xo += 512u;
            const uint4 npk = w20_nt_u4_g(w_cta + wo);
            const uint16_t nsc = w20_ld_u16_g(sc_cta + so);
            uint4 rx0 = w20_ld_u4_g(xb0 + xo), rx1 = (rem > 4) ? w20_ld_u4_g(xb1 + xo) : make_uint4(0u, 0u, 0u, 0u);
            dot_stage(pk, sc, buf);
            asm volatile("" : "+v"(rx0.x), "+v"(rx1.x) : "v"(acc[0]) : "memory");
            const int nb = buf ^ 1;
            if (do_m0) sh_x[nb][m0][u8][slot_w] = w20_bf16x8_to_fp16x8_p(rx0);
            if (do_m1) sh_x[nb][m1][u8][slot_w] = w20_bf16x8_to_fp16x8_p(rx1);
            w20_lds_barrier();
            pk = npk; sc = nsc; buf = nb;
        }
        dot_stage(pk, sc, buf);
    }
    if (ng_tail > 0) {
        if (ng_main > 0) w20_lds_barrier();
        const uint32_t xo_t = static_cast<uint32_t>(ng_main) * 64u + x_lane_b;
        if (gl < ng_tail) {
            if (do_m0) sh_x[0][m0][u8][slot_w] = w20_bf16x8_to_fp16x8_p(w20_ld_u4_g(xb0 + xo_t));
            if (do_m1) sh_x[0][m1][u8][slot_w] = w20_bf16x8_to_fp16x8_p(w20_ld_u4_g(xb1 + xo_t));
        }
        w20_lds_barrier();
        if (sub < ng_tail) {
            dot_stage(w20_nt_u4_g(w_cta + w_base_b + static_cast<uint32_t>(ng_main) * 16u),
                      w20_ld_u16_g(sc_cta + sc_base_b + static_cast<uint32_t>(ng_main) * 2u), 0);
        }
    }

    if (n < N) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < rem) acc[m] = w20_sub8_sum(acc[m]);
        if (sub == 0) {
#pragma unroll
            for (int m = 0; m < 8; ++m) if (m < rem) {
                const int64_t oidx = static_cast<int64_t>(r0 + m) * N + n;
                if (out_dtype == 0) static_cast<float*>(y)[oidx] = acc[m]; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc[m]);
            }
        }
    }
}

// Wave 41B: Zero-LDS 2-warps/row (640 CTAs = 10/CU) single-pass M<=24 BF16 dot2 router+down+4w top-K.
__global__ void __launch_bounds__(128) tf_ml5_w20_router_gemv_topk(
    const uint16_t* __restrict__ w_gate, const uint16_t* __restrict__ x, const float* __restrict__ biases,
    float* __restrict__ router_logits, int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    const uint16_t* __restrict__ w_down, uint16_t* __restrict__ y_down, int32_t N_down,
    int32_t rows, int32_t E, int32_t K, int32_t topk, float routed_scale, int32_t bias_on_logits) {
    if (w20_skip(d_skip_flag)) return;
    const int32_t eff_rows = w20_clamp_rows(d_actual_rows, rows);
    if (eff_rows <= 0 || eff_rows > 64 || E <= 0 || E > 512 || topk <= 0 || topk > 16 || (K & 7) != 0) return;

    const bool has_down = (w_down != nullptr && y_down != nullptr && N_down > 0);
    const int gx = static_cast<int>(gridDim.x), bi = static_cast<int>(blockIdx.x), rb = static_cast<int>(blockIdx.y);
    const int gx4 = ((E + 3) >> 2) + (has_down ? ((N_down + 3) >> 2) : 0);
    const bool use_2w = (gx > gx4);
    const int r0 = rb * 8, rem = min(8, eff_rows - r0);
    if (rem <= 0) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb_e = use_2w ? ((E + 1) >> 1) : ((E + 3) >> 2);
    const bool is_gate = (bi < nb_e);
    if (is_gate) asm volatile("s_setprio 1" ::: "memory");
    else if (!has_down) return;
    const int loc_b = is_gate ? bi : (bi - nb_e), N_cur = is_gate ? E : N_down;
    const int row_in_cta = use_2w ? (warp >> 1) : warp, k_half = use_2w ? (warp & 1) : 0;
    const int n = loc_b * (use_2w ? 2 : 4) + row_in_cta, nvec = K >> 3, v_mid = nvec >> 1;
    const int v_beg = use_2w ? (k_half ? v_mid : 0) : 0, v_end = use_2w ? (k_half ? nvec : v_mid) : nvec;
    const uint16_t* w_ptr = (is_gate ? w_gate : w_down) + static_cast<int64_t>(n) * K;

    __shared__ uint32_t s_prev;
    __shared__ float s_top[4][16];
    float (*s_red)[24] = reinterpret_cast<float (*)[24]>(s_top);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (n < N_cur) {
        if (!use_2w) {
            w20_dispatch_dot8(reinterpret_cast<const uint4*>(w_ptr), x, r0, rem, eff_rows, K, v_beg, v_end, lane, acc);
        } else if (rem == 4) {
            w20_router_dot_pipe<4, 8>(w_ptr, x, r0, 4, K, v_beg, v_end, lane, acc);
        } else {
            w20_router_dot_pipe<0, 8>(w_ptr, x, r0, rem, K, v_beg, v_end, lane, acc);
        }
    }
    w20_router_epilogue<8>(acc, s_red, router_logits, y_down, use_2w, is_gate, row_in_cta, k_half, lane, r0, rem, n, N_cur);
    if (!is_gate) return;

    w20_store_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[rb], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w20_lds_barrier();
    if (s_prev != static_cast<uint32_t>(nb_e - 1)) return;
    w20_acq_dev_inv();
    if (tid == 0) __hip_atomic_store(&done_cnt[rb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    // 4-warp parallel zero-barrier top-K: each warp solves 1 row (16 experts/lane for E<=512, 0 CTA barriers).
    for (int rr = warp; rr < rem; rr += 4) {
        const int row = r0 + rr;
        const float* lr = router_logits + static_cast<int64_t>(row) * E;
        float kk[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int ex = lane + c * 32;
            kk[c] = (ex < E) ? (((bias_on_logits != 0) ? lr[ex] : w20_sigmoid_fast(lr[ex])) + ((biases != nullptr) ? biases[ex] : 0.0f)) : -1e30f;
        }
        float denom = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float bk = -1e30f; int32_t be = 0x7fffffff;
#pragma unroll
            for (int c = 0; c < 16; ++c) if (kk[c] > bk) { bk = kk[c]; be = lane + c * 32; }
            w20_wave_argmax(bk, be);
            if (lane == 0) {
                const float gs = (be != 0x7fffffff) ? w20_sigmoid_fast(lr[be]) : 0.0f;
                top_ids[static_cast<int64_t>(row) * topk + k] = (be != 0x7fffffff) ? be : -1;
                s_top[warp][k] = gs; denom += gs;
            }
#pragma unroll
            for (int c = 0; c < 16; ++c) if (be == lane + c * 32) kk[c] = -1e30f;
        }
        if (lane == 0) {
            const float inv = (denom > 0.0f) ? (routed_scale * __builtin_amdgcn_rcpf(denom)) : 0.0f;
            for (int k = 0; k < topk; ++k) top_weights[static_cast<int64_t>(row) * topk + k] = s_top[warp][k] * inv;
        }
    }
}

// Fused 2/3/4-way small BF16 GEMV sharing input x (M=1..64, grid.y=(rows+7)/8, per-output bf16/f32 mask).
__global__ void __launch_bounds__(128) tf_ml5_w20_bf16_multi_gemv_nt(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w0, void* __restrict__ y0, int32_t N0,
    const uint16_t* __restrict__ w1, void* __restrict__ y1, int32_t N1,
    const uint16_t* __restrict__ w2, void* __restrict__ y2, int32_t N2,
    const uint16_t* __restrict__ w3, void* __restrict__ y3, int32_t N3,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t f32_mask, int32_t rows, int32_t K) {
    if (w20_skip(d_skip_flag)) return;
    const int32_t eff_rows = w20_clamp_rows(d_actual_rows, rows);
    const int r0 = static_cast<int>(blockIdx.y) * 8, rem = min(8, eff_rows - r0);
    if (rem <= 0 || eff_rows > 64 || (K & 7) != 0) return;

    const int nb0 = (N0 + 3) >> 2, nb1 = (N1 + 3) >> 2, nb2 = (N2 + 3) >> 2, nb3 = (N3 + 3) >> 2;
    const int bi = static_cast<int>(blockIdx.x);
    const uint16_t* w; void* y; int N, loc_b, is_f32;
    if (bi < nb0) { w = w0; y = y0; N = N0; loc_b = bi; is_f32 = (f32_mask >> 0) & 1; }
    else if (bi < nb0 + nb1) { w = w1; y = y1; N = N1; loc_b = bi - nb0; is_f32 = (f32_mask >> 1) & 1; }
    else if (bi < nb0 + nb1 + nb2) { w = w2; y = y2; N = N2; loc_b = bi - nb0 - nb1; is_f32 = (f32_mask >> 2) & 1; }
    else if (bi < nb0 + nb1 + nb2 + nb3) { w = w3; y = y3; N = N3; loc_b = bi - nb0 - nb1 - nb2; is_f32 = (f32_mask >> 3) & 1; }
    else return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = loc_b * 4 + warp;
    if (n >= N) return;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    w20_dispatch_dot8(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K), x, r0, rem, eff_rows, K, 0, K >> 3, lane, acc);
    for (int r = 0; r < rem; ++r) {
        const float v = w20_wave_sum(acc[r]);
        if (lane == 0) {
            const int64_t oidx = static_cast<int64_t>(r0 + r) * N + n;
            if (is_f32) static_cast<float*>(y)[oidx] = v; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v);
        }
    }
}

// 64-CU Split-K BF16 GEMV for small N (N<=1536, rows=1..64, winner-only global_inv combine).
__global__ void __launch_bounds__(128) tf_ml5_w21_bf16_gemv_sk_nt(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, void* __restrict__ y,
    float* __restrict__ part_f32, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t is_f32, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    if (w20_skip(d_skip_flag)) return;
    const int32_t eff_rows = w20_clamp_rows(d_actual_rows, rows);
    const int r0 = static_cast<int>(blockIdx.z) * 8, rem = min(8, eff_rows - r0);
    if (rem <= 0 || eff_rows > 64 || (K & 7) != 0) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bi = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y), nb = (N + 3) >> 2, n = bi * 4 + warp;
    const int nvec = K >> 3, v_beg = (nvec * ks) / split_k, v_end = (nvec * (ks + 1)) / split_k;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (n < N) w20_dispatch_dot8(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K), x, r0, rem, eff_rows, K, v_beg, v_end, lane, acc);
    if (split_k <= 1) {
        if (n < N) {
            for (int r = 0; r < rem; ++r) {
                const float v = w20_wave_sum(acc[r]);
                if (lane == 0) {
                    const int64_t oidx = static_cast<int64_t>(r0 + r) * N + n;
                    if (is_f32) static_cast<float*>(y)[oidx] = v; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v);
                }
            }
        }
        return;
    }

    const int tile_idx = static_cast<int>(blockIdx.z) * nb + bi;
    float* pbase = part_f32 + static_cast<int64_t>(tile_idx) * split_k * 32;
    if (n < N) {
        for (int r = 0; r < rem; ++r) {
            const float v = w20_wave_sum(acc[r]);
            if (lane == 0) __hip_atomic_store(reinterpret_cast<uint32_t*>(pbase + ks * 32 + warp * 8 + r),
                                              __float_as_uint(v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __shared__ uint32_t s_prev;
    w20_store_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[tile_idx], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w20_lds_barrier();
    if (s_prev != static_cast<uint32_t>(split_k - 1)) return;
    w20_acq_dev_inv();
    if (tid == 0) __hip_atomic_store(&done_cnt[tile_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (tid < 32) {
        const int c = tid >> 3, r = tid & 7, gn = bi * 4 + c;
        if (gn < N && r < rem) {
            float sum = 0.0f;
            for (int s = 0; s < split_k; ++s) sum += pbase[s * 32 + c * 8 + r];
            const int64_t oidx = static_cast<int64_t>(r0 + r) * N + gn;
            if (is_f32) static_cast<float*>(y)[oidx] = sum; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(sum);
        }
    }
}

}  // extern "C"
