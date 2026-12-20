// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 45D: Roofline fused shared_w2 + expert_norm + BF16 up_proj add.
#include "exl3_common.hpp"

namespace {

typedef uint32_t w41s_u4v __attribute__((ext_vector_type(4)));
typedef int w41s_i32x2 __attribute__((ext_vector_type(2)));
typedef int w41s_i32x8 __attribute__((ext_vector_type(8)));
typedef float w41s_f32x8 __attribute__((ext_vector_type(8)));
typedef __bf16 w41s_bf2 __attribute__((ext_vector_type(2)));
typedef __bf16 w41s_bf8 __attribute__((ext_vector_type(8)));
typedef const uint8_t __attribute__((address_space(1)))* w41s_gptr;

__device__ __forceinline__ w41s_f32x8 w41s_zf() { return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; }
__device__ __forceinline__ w41s_i32x8 w41s_zi() { return {0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ void w41s_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ uint4 w41s_nt_u4_g(w41s_gptr p) { const w41s_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w41s_u4v __attribute__((address_space(1)))*>(p)); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint4 w41s_ld_u4_g(w41s_gptr p) { const w41s_u4v v = *reinterpret_cast<const w41s_u4v __attribute__((address_space(1)))*>(p); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint16_t w41s_ld_u16_g(w41s_gptr p) { return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(p); }
__device__ __forceinline__ float w41s_f16_to_f32(uint16_t u) { return __half2float(__builtin_bit_cast(__half, u)); }
__device__ __forceinline__ w41s_gptr w41s_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return reinterpret_cast<w41s_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
template <int CTRL> __device__ __forceinline__ uint32_t w41s_dpp_u(uint32_t u) { return __builtin_amdgcn_update_dpp(u, u, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w41s_perm16_u(uint32_t u, uint32_t s0, uint32_t s1) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(u), static_cast<int>(u), s0, s1, false, false)); }
__device__ __forceinline__ uint32_t w41s_permx16_u(uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(u), static_cast<int>(u), 0x76543210u, 0xfedcba98u, false, false)); }
__device__ __forceinline__ float w41s_wave_sum(float v) {
    v += __uint_as_float(w41s_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w41s_dpp_u<0x4e>(__float_as_uint(v)));
    v += __uint_as_float(w41s_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
    v += __uint_as_float(w41s_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w41s_permx16_u(__float_as_uint(v)));
}
__device__ __forceinline__ float w41s_bf16_dot2(uint32_t w, uint32_t x, float acc) { return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w41s_bf2, w), __builtin_bit_cast(w41s_bf2, x), acc, false); }
__device__ __forceinline__ float w41s_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w41s_bf16_dot2(wv.x, xv.x, acc); acc = w41s_bf16_dot2(wv.y, xv.y, acc);
    acc = w41s_bf16_dot2(wv.z, xv.z, acc); return w41s_bf16_dot2(wv.w, xv.w, acc);
}
__device__ __forceinline__ float w41s_u4_ssq(uint4 xv) { return w41s_bf16_dot8(xv, xv, 0.0f); }
__device__ __forceinline__ uint4 w41s_norm_u4_f(uint4 xv, const float (&nwf)[8], float inv) {
    const uint32_t p0 = f32_to_bf16_rn(bf16_to_f32(xv.x & 0xffffu) * inv * nwf[0]) | (f32_to_bf16_rn(bf16_to_f32(xv.x >> 16) * inv * nwf[1]) << 16);
    const uint32_t p1 = f32_to_bf16_rn(bf16_to_f32(xv.y & 0xffffu) * inv * nwf[2]) | (f32_to_bf16_rn(bf16_to_f32(xv.y >> 16) * inv * nwf[3]) << 16);
    const uint32_t p2 = f32_to_bf16_rn(bf16_to_f32(xv.z & 0xffffu) * inv * nwf[4]) | (f32_to_bf16_rn(bf16_to_f32(xv.z >> 16) * inv * nwf[5]) << 16);
    const uint32_t p3 = f32_to_bf16_rn(bf16_to_f32(xv.w & 0xffffu) * inv * nwf[6]) | (f32_to_bf16_rn(bf16_to_f32(xv.w >> 16) * inv * nwf[7]) << 16);
    return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void w41s_unpack_u4_f(uint4 nw, float (&nwf)[8]) {
    nwf[0] = bf16_to_f32(nw.x & 0xffffu); nwf[1] = bf16_to_f32(nw.x >> 16); nwf[2] = bf16_to_f32(nw.y & 0xffffu); nwf[3] = bf16_to_f32(nw.y >> 16);
    nwf[4] = bf16_to_f32(nw.z & 0xffffu); nwf[5] = bf16_to_f32(nw.z >> 16); nwf[6] = bf16_to_f32(nw.w & 0xffffu); nwf[7] = bf16_to_f32(nw.w >> 16);
}
__device__ __forceinline__ uint4 w41s_norm_u4(uint4 xv, uint4 nw, float inv) { float nwf[8]; w41s_unpack_u4_f(nw, nwf); return w41s_norm_u4_f(xv, nwf, inv); }
__device__ __forceinline__ int w41s_eff_rows(const int32_t* d_actual_rows, const int32_t* d_skip_flag, int rows) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return 0;
    if (d_actual_rows == nullptr) return rows;
    const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}

// Branchless L0-cached M=1..8 sudot4 dot16 slice [M_BEG, M_END) with uniform SGPR base pointers.
template <int M_BEG, int M_END, int MAX_M, bool USE_SM = (MAX_M <= 6)>
__device__ __forceinline__ void w41s_dot16_slice(
    uint4 wv, float wsc, const w41s_gptr (&xm)[MAX_M], const w41s_gptr (&sm)[MAX_M], w41s_gptr s_base,
    uint32_t s_row_b, int rows, uint32_t x_boff, uint32_t s_boff, float (&acc)[8]) {
#pragma unroll
    for (int m = M_BEG; m < M_END; ++m) {
        const w41s_u4v xv = *reinterpret_cast<const w41s_u4v __attribute__((address_space(1)))*>(xm[m] + x_boff);
        const float xsc = USE_SM
            ? *reinterpret_cast<const float __attribute__((address_space(1)))*>(sm[m] + s_boff)
            : *reinterpret_cast<const float __attribute__((address_space(1)))*>(
                  s_base + (s_boff + static_cast<uint32_t>((m < rows) ? m : 0) * s_row_b));
        int d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.x), true, static_cast<int>(xv[0]), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.y), true, static_cast<int>(xv[1]), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.z), true, static_cast<int>(xv[2]), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.w), true, static_cast<int>(xv[3]), d, false);
        acc[m] = fmaf(wsc * xsc, static_cast<float>(d), acc[m]);
    }
}
template <int M_BEG, int M_END, int MAX_M, bool USE_SM = (MAX_M <= 6)>
__device__ __forceinline__ void w41s_ld_x_slice(
    const w41s_gptr (&xm)[MAX_M], const w41s_gptr (&sm)[MAX_M], w41s_gptr s_base, uint32_t s_row_b, int rows,
    uint32_t x_boff, uint32_t s_boff, w41s_u4v (&xv)[M_END - M_BEG], float (&xsc)[M_END - M_BEG]) {
#pragma unroll
    for (int m = M_BEG; m < M_END; ++m) {
        xv[m - M_BEG] = *reinterpret_cast<const w41s_u4v __attribute__((address_space(1)))*>(xm[m] + x_boff);
        xsc[m - M_BEG] = USE_SM
            ? *reinterpret_cast<const float __attribute__((address_space(1)))*>(sm[m] + s_boff)
            : *reinterpret_cast<const float __attribute__((address_space(1)))*>(
                  s_base + (s_boff + static_cast<uint32_t>((m < rows) ? m : 0) * s_row_b));
    }
}
template <int M_BEG, int M_END>
__device__ __forceinline__ void w41s_mac_x_slice(
    uint4 wv, float wsc, const w41s_u4v (&xv)[M_END - M_BEG], const float (&xsc)[M_END - M_BEG], float (&acc)[8]) {
#pragma unroll
    for (int m = M_BEG; m < M_END; ++m) {
        const w41s_u4v x = xv[m - M_BEG];
        int d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.x), true, static_cast<int>(x[0]), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.y), true, static_cast<int>(x[1]), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.z), true, static_cast<int>(x[2]), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.w), true, static_cast<int>(x[3]), d, false);
        acc[m] = fmaf(wsc * xsc[m - M_BEG], static_cast<float>(d), acc[m]);
    }
}

// 2x2-deep (W46D x-before-NT) BN=1 M=1..8 shared_w2 loop: 0x0-free >=0x4 pipeline for M=1..4 & M=6, 0 tail on K=2048.
template <int MAX_M>
__device__ __forceinline__ void w41s_bn1_loop(
    const uint4* w4, const uint16_t* ws, const int8_t* x_i8, const float* x_sc,
    int lane, int K, int ng, int rows, float (&acc)[8]) {
    constexpr int G_STEP = 16;
    constexpr uint32_t X_STEP_B = 512u, S_STEP_B = 64u;
    constexpr bool USE_SM = (MAX_M <= 6);
    const int g_sub = lane >> 1;
    const w41s_gptr s_base = (!USE_SM) ? w41s_sgpr_ptr(x_sc) : nullptr;
    const uint32_t s_row_b = static_cast<uint32_t>(ng) * 4u;
    w41s_gptr xm[MAX_M], sm[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        const int mr = (m < rows) ? m : 0;
        xm[m] = w41s_sgpr_ptr(x_i8 + static_cast<int64_t>(mr) * K);
        sm[m] = USE_SM ? w41s_sgpr_ptr(x_sc + static_cast<int64_t>(mr) * ng) : nullptr;
    }
    const w41s_gptr w_base = w41s_sgpr_ptr(w4), ws_base = w41s_sgpr_ptr(ws);
    uint32_t x_boff = static_cast<uint32_t>(lane * 16), s_boff = static_cast<uint32_t>(g_sub * 4);
    auto dot_all = [&](uint4 wv, uint16_t h, uint32_t xo, uint32_t so) {
        const float wsc = w41s_f16_to_f32(h);
        w41s_dot16_slice<0, (MAX_M <= 4 ? MAX_M : 4), MAX_M, USE_SM>(wv, wsc, xm, sm, s_base, s_row_b, rows, xo, so, acc);
        if constexpr (MAX_M > 4) { __builtin_amdgcn_sched_barrier(0); w41s_dot16_slice<4, MAX_M, MAX_M, USE_SM>(wv, wsc, xm, sm, s_base, s_row_b, rows, xo, so, acc); }
    };
    int g = 0;
    if (2 * G_STEP <= ng) {
        uint4 wv0 = w41s_nt_u4_g(w_base + x_boff), wv1 = w41s_nt_u4_g(w_base + x_boff + X_STEP_B);
        uint16_t h0 = w41s_ld_u16_g(ws_base + (s_boff >> 1)), h1 = w41s_ld_u16_g(ws_base + (s_boff >> 1) + G_STEP * 2u);
        g += 2 * G_STEP;
        for (; g + 2 * G_STEP <= ng; g += 2 * G_STEP) {
            const uint32_t nx_off = x_boff + 2u * X_STEP_B, ns_off = s_boff + 2u * S_STEP_B;
            if constexpr (USE_SM) {
                w41s_u4v xv0[MAX_M], xv1[MAX_M]; float xs0[MAX_M], xs1[MAX_M];
                w41s_ld_x_slice<0, MAX_M, MAX_M, true>(xm, sm, s_base, s_row_b, rows, x_boff, s_boff, xv0, xs0);
                w41s_ld_x_slice<0, MAX_M, MAX_M, true>(xm, sm, s_base, s_row_b, rows, x_boff + X_STEP_B, s_boff + S_STEP_B, xv1, xs1);
                __builtin_amdgcn_sched_barrier(0);
                const uint4 nwv0 = w41s_nt_u4_g(w_base + nx_off), nwv1 = w41s_nt_u4_g(w_base + nx_off + X_STEP_B);
                const uint16_t nh0 = w41s_ld_u16_g(ws_base + (ns_off >> 1)), nh1 = w41s_ld_u16_g(ws_base + (ns_off >> 1) + G_STEP * 2u);
                __builtin_amdgcn_sched_barrier(0);
                w41s_mac_x_slice<0, MAX_M>(wv0, w41s_f16_to_f32(h0), xv0, xs0, acc);
                w41s_mac_x_slice<0, MAX_M>(wv1, w41s_f16_to_f32(h1), xv1, xs1, acc);
                wv0 = nwv0; wv1 = nwv1; h0 = nh0; h1 = nh1;
            } else {
                const float wsc0 = w41s_f16_to_f32(h0), wsc1 = w41s_f16_to_f32(h1);
                w41s_dot16_slice<0, 4, MAX_M, false>(wv0, wsc0, xm, sm, s_base, s_row_b, rows, x_boff, s_boff, acc);
                __builtin_amdgcn_sched_barrier(0);
                w41s_u4v xv0[MAX_M - 4]; float xs0[MAX_M - 4];
                w41s_ld_x_slice<4, MAX_M, MAX_M, false>(xm, sm, s_base, s_row_b, rows, x_boff, s_boff, xv0, xs0);
                __builtin_amdgcn_sched_barrier(0);
                const uint4 nwv0 = w41s_nt_u4_g(w_base + nx_off); const uint16_t nh0 = w41s_ld_u16_g(ws_base + (ns_off >> 1));
                __builtin_amdgcn_sched_barrier(0);
                w41s_mac_x_slice<4, MAX_M>(wv0, wsc0, xv0, xs0, acc);
                __builtin_amdgcn_sched_barrier(0);
                w41s_dot16_slice<0, 4, MAX_M, false>(wv1, wsc1, xm, sm, s_base, s_row_b, rows, x_boff + X_STEP_B, s_boff + S_STEP_B, acc);
                __builtin_amdgcn_sched_barrier(0);
                w41s_u4v xv1[MAX_M - 4]; float xs1[MAX_M - 4];
                w41s_ld_x_slice<4, MAX_M, MAX_M, false>(xm, sm, s_base, s_row_b, rows, x_boff + X_STEP_B, s_boff + S_STEP_B, xv1, xs1);
                __builtin_amdgcn_sched_barrier(0);
                const uint4 nwv1 = w41s_nt_u4_g(w_base + nx_off + X_STEP_B); const uint16_t nh1 = w41s_ld_u16_g(ws_base + (ns_off >> 1) + G_STEP * 2u);
                __builtin_amdgcn_sched_barrier(0);
                w41s_mac_x_slice<4, MAX_M>(wv1, wsc1, xv1, xs1, acc);
                wv0 = nwv0; wv1 = nwv1; h0 = nh0; h1 = nh1;
            }
            x_boff = nx_off; s_boff = ns_off;
        }
        if (g + G_STEP <= ng) {
            // Overlap trailing 16-group step (e.g. K=1536 ng=48) with final 32-group epilogue!
            const uint32_t tx_off = x_boff + 2u * X_STEP_B, ts_off = s_boff + 2u * S_STEP_B;
            const uint4 tw = w41s_nt_u4_g(w_base + tx_off);
            const uint16_t th = w41s_ld_u16_g(ws_base + (ts_off >> 1));
            dot_all(wv0, h0, x_boff, s_boff); dot_all(wv1, h1, x_boff + X_STEP_B, s_boff + S_STEP_B);
            dot_all(tw, th, tx_off, ts_off);
            x_boff = tx_off + X_STEP_B; s_boff = ts_off + S_STEP_B; g += G_STEP;
        } else {
            dot_all(wv0, h0, x_boff, s_boff); dot_all(wv1, h1, x_boff + X_STEP_B, s_boff + S_STEP_B);
            x_boff += 2u * X_STEP_B; s_boff += 2u * S_STEP_B;
        }
    }
    if (g + G_STEP < ng) {
        const uint4 wv0 = w41s_nt_u4_g(w_base + x_boff); const uint16_t h0 = w41s_ld_u16_g(ws_base + (s_boff >> 1));
        const bool has_t = (g + G_STEP + g_sub < ng);
        const uint4 wv1 = has_t ? w41s_nt_u4_g(w_base + x_boff + X_STEP_B) : make_uint4(0, 0, 0, 0);
        const uint16_t h1 = has_t ? w41s_ld_u16_g(ws_base + (s_boff >> 1) + G_STEP * 2u) : 0u;
        dot_all(wv0, h0, x_boff, s_boff);
        if (has_t) dot_all(wv1, h1, x_boff + X_STEP_B, s_boff + S_STEP_B);
    } else if (g + G_STEP <= ng || g + g_sub < ng) {
        dot_all(w41s_nt_u4_g(w_base + x_boff), w41s_ld_u16_g(ws_base + (s_boff >> 1)), x_boff, s_boff);
    }
}

__device__ __forceinline__ void w41s_st128(void* base, int row, int ch, uint4 v) {
    reinterpret_cast<uint4*>(base)[(row << 3) | (ch ^ (row & 7))] = v;
}
__device__ __forceinline__ uint4 w41s_ld128(const void* base, int row, int ch) {
    return reinterpret_cast<const uint4*>(base)[(row << 3) | (ch ^ (row & 7))];
}
__device__ __forceinline__ w41s_i32x8 w41s_wmma_i8(w41s_i32x2 a, w41s_i32x2 b, w41s_i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ void w41s_acc_g32(w41s_f32x8& acc, w41s_i32x8 t, const float* xsc8, float wsc) {
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(static_cast<float>(t[e]), xsc8[e] * wsc, acc[e]);
}

// 2-stage double-buffered BN=16 LDS union: 13.0 KiB (BM=32) / 8.5 KiB (BM=16) -> 4+ CTAs/CU on gfx1201!
template <int BM>
union __align__(16) W41SharedUpSmem {
    struct {
        int8_t w[2][16 * 128];   // 4 KiB
        int8_t x[2][BM * 128];   // 8 KiB (BM=32) or 4 KiB (BM=16)
        float xsc[2][4][BM];     // 1 KiB or 512 B
    } st;
    struct {
        uint16_t w[2][16 * 64];  // 4 KiB (2x 16 rows x 128 B swizzled)
        uint16_t x[2][BM * 64];  // 8 KiB or 4 KiB (2x BM rows x 128 B swizzled)
        float inv[32];           // 128 B
    } up;
    float part[3 * (BM / 16) * 256]; // 6 KiB or 3 KiB (wk=1..3 -> wk=0 reduction)
};

// Roofline BN=16 128T (4-way K-split, 192 CTAs = 3.00 waves on 64 CUs, LPT heavy-first, 2-stage DB LDS).
template <bool IS_M16>
__device__ __forceinline__ void w41s_shared_up_wmma_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const uint16_t* __restrict__ latent_out, const uint16_t* __restrict__ norm_w,
    const uint16_t* __restrict__ w_up, uint16_t* __restrict__ ffn_out,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t dim_sh, int32_t col_off, int32_t latent, float eps) {
    constexpr int BM = IS_M16 ? 16 : 32;
    const int eff = w41s_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > BM || (latent & 63) != 0 || latent <= 0 || latent > 1024) return;

    // LPT heavy-first CTA mapping: all heavy (has_up) CTAs launch first so the tail is short light CTAs only!
    const int bi = static_cast<int>(blockIdx.x), nb_half = dim_sh >> 4;
    const bool split_hl = (N == 2 * dim_sh && (dim_sh & 15) == 0 && (col_off == 0 || col_off == dim_sh));
    const int heavy_base = col_off >> 4, light_base = (dim_sh - col_off) >> 4;
    const int nb_local = split_hl ? ((bi < nb_half) ? (heavy_base + bi) : (light_base + (bi - nb_half))) : bi;
    const int n0 = nb_local * 16;
    if (n0 >= N) return;

    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, h = lane >> 4, mr = lane & 15;
    const int lr = tid >> 3, lk = tid & 7, ng = K >> 5, nsteps = (ng + 3) >> 2, s_full = K >> 7;

    const w41s_gptr w_base = w41s_sgpr_ptr(w + static_cast<int64_t>(n0) * K);
    const w41s_gptr x_base = w41s_sgpr_ptr(x_i8);
    const w41s_gptr ws_base = w41s_sgpr_ptr(w_scales_f16 + static_cast<int64_t>(n0) * ng);
    const w41s_gptr xsc_base = w41s_sgpr_ptr(x_sc_g32);
    const uint32_t w_roff = static_cast<uint32_t>(min(lr, N - 1 - n0) * K + lk * 16);
    const uint32_t x0_roff = static_cast<uint32_t>(min(lr, eff - 1) * K + lk * 16);
    const uint32_t x1_roff = (!IS_M16) ? static_cast<uint32_t>(min(lr + 16, eff - 1) * K + lk * 16) : x0_roff;
    const uint32_t ws_roff = static_cast<uint32_t>((min(mr, N - 1 - n0) * ng + wk) * 2);
    const int xr_sc = tid >> 2, xg_sc = tid & 3;
    const uint32_t xsc_roff = static_cast<uint32_t>((min(xr_sc, eff - 1) * ng + xg_sc) * 4);

    __shared__ W41SharedUpSmem<BM> smem;
    w41s_f32x8 acc0 = w41s_zf(), acc1 = w41s_zf();

    auto ld_step = [&](int step, bool full, uint4& w0, uint4& x0, uint4& x1, float& xsv, uint16_t& ws0) {
        const uint32_t kb = static_cast<uint32_t>(step * 128), gb = static_cast<uint32_t>(step * 4);
        if (full) {
            x0 = w41s_ld_u4_g(x_base + (x0_roff + kb));
            if constexpr (!IS_M16) x1 = w41s_ld_u4_g(x_base + (x1_roff + kb));
            xsv = *reinterpret_cast<const float __attribute__((address_space(1)))*>(xsc_base + (xsc_roff + gb * 4u));
            ws0 = w41s_ld_u16_g(ws_base + (ws_roff + gb * 2u));
            w0 = w41s_nt_u4_g(w_base + (w_roff + kb));
        } else {
            const int ko = step * 128 + lk * 16, g0 = step * 4;
            const bool ok = (ko < K);
            x0 = ok ? w41s_ld_u4_g(x_base + (x0_roff + kb)) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!IS_M16) x1 = ok ? w41s_ld_u4_g(x_base + (x1_roff + kb)) : make_uint4(0u, 0u, 0u, 0u);
            xsv = (g0 + xg_sc < ng) ? *reinterpret_cast<const float __attribute__((address_space(1)))*>(xsc_base + (xsc_roff + gb * 4u)) : 0.0f;
            ws0 = (g0 + wk < ng) ? w41s_ld_u16_g(ws_base + (ws_roff + gb * 2u)) : 0u;
            w0 = ok ? w41s_nt_u4_g(w_base + (w_roff + kb)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto st_step = [&](int buf, uint4 w0, uint4 x0, uint4 x1, float xsv) {
        w41s_st128(smem.st.x[buf], lr, lk, x0);
        if constexpr (!IS_M16) w41s_st128(smem.st.x[buf], lr + 16, lk, x1);
        if constexpr (BM < 32) { if (xr_sc < BM) smem.st.xsc[buf][xg_sc][xr_sc] = xsv; }
        else { smem.st.xsc[buf][xg_sc][xr_sc] = xsv; }
        w41s_st128(smem.st.w[buf], lr, lk, w0);
    };
    auto compute_step = [&](int buf, uint16_t ws0) {
        const int kl = wk * 2 + h;
        const float wsc = w41s_f16_to_f32(ws0);
        const uint4 wb = w41s_ld128(smem.st.w[buf], mr, kl);
        const w41s_i32x2 b0 = {static_cast<int>(wb.x), static_cast<int>(wb.y)};
        const w41s_i32x2 b1 = {static_cast<int>(wb.z), static_cast<int>(wb.w)};
        {
            const uint4 xa0 = w41s_ld128(smem.st.x[buf], mr, kl);
            const w41s_i32x2 a0 = {static_cast<int>(xa0.x), static_cast<int>(xa0.y)};
            const w41s_i32x2 a1 = {static_cast<int>(xa0.z), static_cast<int>(xa0.w)};
            w41s_i32x8 t0 = w41s_wmma_i8(a0, b0, w41s_zi());
            t0 = w41s_wmma_i8(a1, b1, t0);
            w41s_acc_g32(acc0, t0, &smem.st.xsc[buf][wk][8 * h], wsc);
        }
        if constexpr (!IS_M16) {
            __builtin_amdgcn_sched_barrier(0);
            const uint4 xa1 = w41s_ld128(smem.st.x[buf], 16 + mr, kl);
            const w41s_i32x2 a2 = {static_cast<int>(xa1.x), static_cast<int>(xa1.y)};
            const w41s_i32x2 a3 = {static_cast<int>(xa1.z), static_cast<int>(xa1.w)};
            w41s_i32x8 t1 = w41s_wmma_i8(a2, b0, w41s_zi());
            t1 = w41s_wmma_i8(a3, b1, t1);
            w41s_acc_g32(acc1, t1, &smem.st.xsc[buf][wk][16 + 8 * h], wsc);
        }
    };

    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), x0 = w0, x1 = w0;
    float xsv = 0.0f; uint16_t ws_c = 0u;
    if (nsteps > 0) { ld_step(0, 0 < s_full, w0, x0, x1, xsv, ws_c); st_step(0, w0, x0, x1, xsv); }
    w41s_lds_barrier();
    int s = 0;
#pragma nounroll
    for (; s + 1 < s_full; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        uint4 nw0, nx0, nx1; float nxsv = 0.0f; uint16_t ws_n = 0u;
        ld_step(s + 1, true, nw0, nx0, nx1, nxsv, ws_n);
        __builtin_amdgcn_sched_barrier(0);
        compute_step(cur, ws_c);
        __builtin_amdgcn_sched_barrier(0);
        st_step(nxt, nw0, nx0, nx1, nxsv);
        ws_c = ws_n;
        w41s_lds_barrier();
    }
    for (; s < nsteps; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        uint4 nw0, nx0, nx1; float nxsv = 0.0f; uint16_t ws_n = 0u;
        if (s + 1 < nsteps) ld_step(s + 1, s + 1 < s_full, nw0, nx0, nx1, nxsv, ws_n);
        __builtin_amdgcn_sched_barrier(0);
        compute_step(cur, ws_c);
        __builtin_amdgcn_sched_barrier(0);
        if (s + 1 < nsteps) { st_step(nxt, nw0, nx0, nx1, nxsv); ws_c = ws_n; w41s_lds_barrier(); }
    }

    // Reduce wk=1..3 -> wk=0 across shared_w2.
    w41s_lds_barrier();
    constexpr int W_STRIDE = IS_M16 ? 256 : 512;
    constexpr int L_STRIDE = IS_M16 ? 8 : 16;
    if (wk != 0) {
        float* dst = smem.part + (wk - 1) * W_STRIDE + lane * L_STRIDE;
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = acc0[e];
        if constexpr (!IS_M16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[8 + e] = acc1[e];
        }
    }
    w41s_lds_barrier();
    if (wk == 0) {
        const float* s1 = smem.part + lane * L_STRIDE;
        const float* s2 = s1 + W_STRIDE, *s3 = s2 + W_STRIDE;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc0[e] += (s1[e] + s2[e]) + s3[e];
        if constexpr (!IS_M16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc1[e] += (s1[8 + e] + s2[8 + e]) + s3[8 + e];
        }
    }

    const bool has_up = (w_up != nullptr && n0 >= col_off && n0 + 16 <= col_off + dim_sh);
    if (!has_up) {
        if (wk == 0) {
            const int col = n0 + mr;
            if (col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r0 = 8 * h + e;
                    if (r0 < eff) ffn_out[static_cast<int64_t>(r0) * N + col] = f32_to_bf16_rn(acc0[e]);
                    if constexpr (!IS_M16) {
                        const int r1 = 16 + 8 * h + e;
                        if (r1 < eff) ffn_out[static_cast<int64_t>(r1) * N + col] = f32_to_bf16_rn(acc1[e]);
                    }
                }
            }
        }
        return;
    }

    uint32_t sh_pk0[4], sh_pk1[4];
    if (wk == 0) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            sh_pk0[p] = static_cast<uint32_t>(f32_to_bf16_rn(acc0[p * 2])) |
                        (static_cast<uint32_t>(f32_to_bf16_rn(acc0[p * 2 + 1])) << 16);
            if constexpr (!IS_M16) {
                sh_pk1[p] = static_cast<uint32_t>(f32_to_bf16_rn(acc1[p * 2])) |
                            (static_cast<uint32_t>(f32_to_bf16_rn(acc1[p * 2 + 1])) << 16);
            }
        }
    }
    w41s_lds_barrier();

    // Fused expert_norm RMSNorm inv_rms (3-wide s_clause 0x2 for latent==768).
    const int nvec_l = latent >> 3;
    const float inv_lat = __builtin_amdgcn_rcpf(static_cast<float>(latent));
    for (int r = wk; r < eff; r += 4) {
        const uint4* lr4 = reinterpret_cast<const uint4*>(latent_out + static_cast<int64_t>(r) * latent);
        float ssq = 0.0f;
        if (nvec_l == 96) {
            const uint4 a = lr4[lane], b = lr4[lane + 32], c = lr4[lane + 64];
            ssq = (w41s_u4_ssq(a) + w41s_u4_ssq(b)) + w41s_u4_ssq(c);
        } else {
            for (int idx = lane; idx < nvec_l; idx += 32) ssq += w41s_u4_ssq(lr4[idx]);
        }
        const float inv = rsqrtf(w41s_wave_sum(ssq) * inv_lat + eps);
        if (lane == 0) smem.up.inv[r] = inv;
    }
    w41s_lds_barrier();

    // 2-stage double-buffered BF16 WMMA up_proj (0 v_add_co SGPR bases, branchless DB loop, shared nw unpack).
    const int u0 = n0 - col_off, u_steps = latent >> 6;
    const w41s_gptr wu_base = w41s_sgpr_ptr(w_up + static_cast<int64_t>(u0) * latent);
    const w41s_gptr nw_base = w41s_sgpr_ptr(norm_w);
    const w41s_gptr lx_base = w41s_sgpr_ptr(latent_out);
    const uint32_t wu_roff = static_cast<uint32_t>((lr * latent + lk * 8) * 2);
    const uint32_t nw_roff = static_cast<uint32_t>(lk * 16);
    const uint32_t lx0_roff = static_cast<uint32_t>((min(lr, eff - 1) * latent + lk * 8) * 2);
    const uint32_t lx1_roff = (!IS_M16) ? static_cast<uint32_t>((min(lr + 16, eff - 1) * latent + lk * 8) * 2) : lx0_roff;
    const float inv0 = (lr < eff) ? smem.up.inv[lr] : 0.0f;
    const float inv1 = (!IS_M16 && lr + 16 < eff) ? smem.up.inv[lr + 16] : 0.0f;

    auto ld_up = [&](uint32_t kb, uint4& wu, uint4& nw, uint4& lx0, uint4& lx1) {
        // Issue L1-cached nw/lx0/lx1 BEFORE GDDR6 NT wu so w41s_norm_u4_f runs while wu is still in flight!
        nw = w41s_ld_u4_g(nw_base + (nw_roff + kb));
        lx0 = w41s_ld_u4_g(lx_base + (lx0_roff + kb));
        if constexpr (!IS_M16) lx1 = w41s_ld_u4_g(lx_base + (lx1_roff + kb));
        wu = w41s_nt_u4_g(wu_base + (wu_roff + kb));
    };
    auto st_up = [&](int buf, uint4 wu, uint4 nw, uint4 lx0, uint4 lx1) {
        float nwf[8]; w41s_unpack_u4_f(nw, nwf);
        w41s_st128(smem.up.x[buf], lr, lk, w41s_norm_u4_f(lx0, nwf, inv0));
        if constexpr (!IS_M16) w41s_st128(smem.up.x[buf], lr + 16, lk, w41s_norm_u4_f(lx1, nwf, inv1));
        w41s_st128(smem.up.w[buf], lr, lk, wu);
    };

    w41s_f32x8 up0 = w41s_zf(), up1 = w41s_zf();
    uint4 uw = make_uint4(0u, 0u, 0u, 0u), unw = uw, ulx0 = uw, ulx1 = uw;
    ld_up(0u, uw, unw, ulx0, ulx1);
    st_up(0, uw, unw, ulx0, ulx1);
    w41s_lds_barrier();
    const int ch = wk * 2 + h;
    auto wmma_up = [&](int buf) {
        const w41s_bf8 b = __builtin_bit_cast(w41s_bf8, w41s_ld128(smem.up.w[buf], mr, ch));
        const w41s_bf8 a0 = __builtin_bit_cast(w41s_bf8, w41s_ld128(smem.up.x[buf], mr, ch));
        up0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b, up0);
        if constexpr (!IS_M16) {
            const w41s_bf8 a1 = __builtin_bit_cast(w41s_bf8, w41s_ld128(smem.up.x[buf], 16 + mr, ch));
            up1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b, up1);
        }
    };
#pragma nounroll
    for (int ks = 0; ks + 1 < u_steps; ++ks) {
        const int cur = ks & 1, nxt = cur ^ 1;
        uint4 nwu, nnw, nlx0, nlx1;
        ld_up(static_cast<uint32_t>((ks + 1) * 128), nwu, nnw, nlx0, nlx1);
        __builtin_amdgcn_sched_barrier(0);
        wmma_up(cur);
        __builtin_amdgcn_sched_barrier(0);
        st_up(nxt, nwu, nnw, nlx0, nlx1);
        w41s_lds_barrier();
    }
    wmma_up((u_steps - 1) & 1);

    w41s_lds_barrier();
    if (wk != 0) {
        float* dst = smem.part + (wk - 1) * W_STRIDE + lane * L_STRIDE;
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = up0[e];
        if constexpr (!IS_M16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[8 + e] = up1[e];
        }
    }
    w41s_lds_barrier();
    if (wk == 0) {
        const float* s1 = smem.part + lane * L_STRIDE;
        const float* s2 = s1 + W_STRIDE, *s3 = s2 + W_STRIDE;
        const int col = n0 + mr;
        if (col < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t s0_h = static_cast<uint16_t>((e & 1) ? (sh_pk0[e >> 1] >> 16) : (sh_pk0[e >> 1] & 0xffffu));
                const int r0 = 8 * h + e;
                if (r0 < eff) ffn_out[static_cast<int64_t>(r0) * N + col] = f32_to_bf16_rn(bf16_to_f32(s0_h) + bf16r(up0[e] + (s1[e] + s2[e]) + s3[e]));
                if constexpr (!IS_M16) {
                    const uint16_t s1_h = static_cast<uint16_t>((e & 1) ? (sh_pk1[e >> 1] >> 16) : (sh_pk1[e >> 1] & 0xffffu));
                    const int r1 = 16 + 8 * h + e;
                    if (r1 < eff) ffn_out[static_cast<int64_t>(r1) * N + col] = f32_to_bf16_rn(bf16_to_f32(s1_h) + bf16r(up1[e] + (s1[8 + e] + s2[8 + e]) + s3[8 + e]));
                }
            }
        }
    }
}

}  // namespace

extern "C" {

// Kernel 1 (W45D): Fused M=1..8 BN=1 shared_w2 (i8w32) + expert_norm + BF16 up_proj add (32T, 0 LDS, 16 w/SIMD).
__global__ void __launch_bounds__(32) tf_ml5_w41_shared_w2_up_add_m4_bn1_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const uint16_t* __restrict__ latent_out, const uint16_t* __restrict__ norm_w,
    const uint16_t* __restrict__ w_up, uint16_t* __restrict__ ffn_out,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t dim_sh, int32_t col_off, int32_t latent, float eps) {
    const int eff = w41s_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 8 || (latent != 512 && latent != 768)) return;
    // LPT heavy-first column mapping: heavy (has_up) waves launch first so the tail is short light waves only!
    const int bi = static_cast<int>(blockIdx.x);
    const bool split_hl = (N == 2 * dim_sh && (col_off == 0 || col_off == dim_sh));
    const int n = split_hl ? ((bi < dim_sh) ? (col_off + bi) : ((dim_sh - col_off) + (bi - dim_sh))) : bi;
    if (n >= N) return;

    const int lane = threadIdx.x, ng = K >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
    const uint16_t* ws = w_scales_f16 + static_cast<int64_t>(n) * ng;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (eff == 1) w41s_bn1_loop<1>(w4, ws, x_i8, x_sc_g32, lane, K, ng, 1, acc);
    else if (eff == 2) w41s_bn1_loop<2>(w4, ws, x_i8, x_sc_g32, lane, K, ng, 2, acc);
    else if (eff == 3) w41s_bn1_loop<3>(w4, ws, x_i8, x_sc_g32, lane, K, ng, 3, acc);
    else if (eff == 4) w41s_bn1_loop<4>(w4, ws, x_i8, x_sc_g32, lane, K, ng, 4, acc);
    else if (eff <= 6) w41s_bn1_loop<6>(w4, ws, x_i8, x_sc_g32, lane, K, ng, eff, acc);
    else w41s_bn1_loop<8>(w4, ws, x_i8, x_sc_g32, lane, K, ng, eff, acc);

    const bool has_up = (w_up != nullptr && n >= col_off && n < col_off + dim_sh);
    if (!has_up) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < eff) {
            const float s = w41s_wave_sum(acc[m]);
            if (lane == 0) ffn_out[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(s);
        }
        return;
    }

    // Issue w_up NT loads + norm_w BEFORE shared_w2 wave_sum reductions to hide DRAM latency (16 w/SIMD).
    const bool is768 = (latent == 768);
    const w41s_gptr wu_base = w41s_sgpr_ptr(w_up + static_cast<int64_t>(n - col_off) * latent);
    const w41s_gptr nw_base = w41s_sgpr_ptr(norm_w);
    const uint32_t bo0 = static_cast<uint32_t>(lane * 16), bo1 = bo0 + 512u, bo2 = bo0 + 1024u;
    const uint4 wu0 = w41s_nt_u4_g(wu_base + bo0), wu1 = w41s_nt_u4_g(wu_base + bo1);
    const uint4 wu2 = is768 ? w41s_nt_u4_g(wu_base + bo2) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 nw0 = w41s_ld_u4_g(nw_base + bo0), nw1 = w41s_ld_u4_g(nw_base + bo1);
    const uint4 nw2 = is768 ? w41s_ld_u4_g(nw_base + bo2) : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int m = 0; m < 8; ++m) if (m < eff) acc[m] = w41s_wave_sum(acc[m]);

    const float inv_lat = is768 ? (1.0f / 768.0f) : (1.0f / 512.0f);
    for (int m = 0; m < eff; ++m) {
        const w41s_gptr lr = w41s_sgpr_ptr(latent_out + static_cast<int64_t>(m) * latent);
        const uint4 xv0 = w41s_ld_u4_g(lr + bo0), xv1 = w41s_ld_u4_g(lr + bo1);
        const uint4 xv2 = is768 ? w41s_ld_u4_g(lr + bo2) : make_uint4(0u, 0u, 0u, 0u);
        float ssq = w41s_u4_ssq(xv0) + w41s_u4_ssq(xv1);
        if (is768) ssq += w41s_u4_ssq(xv2);
        const float inv = rsqrtf(w41s_wave_sum(ssq) * inv_lat + eps);
        float dot = w41s_bf16_dot8(wu0, w41s_norm_u4(xv0, nw0, inv), 0.0f);
        dot = w41s_bf16_dot8(wu1, w41s_norm_u4(xv1, nw1, inv), dot);
        if (is768) dot = w41s_bf16_dot8(wu2, w41s_norm_u4(xv2, nw2, inv), dot);
        const float up_v = w41s_wave_sum(dot);
        if (lane == 0) ffn_out[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(bf16r(acc[m]) + bf16r(up_v));
    }
}

// Kernel 2 (W45D): Fused M=9..16 BN=16 128T 2-stage DB i8w32+BF16 WMMA shared_w2+up_proj (192 CTAs = 3 waves).
__global__ void __launch_bounds__(128) tf_ml5_w41_shared_w2_up_add_wmma_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const uint16_t* __restrict__ latent_out, const uint16_t* __restrict__ norm_w,
    const uint16_t* __restrict__ w_up, uint16_t* __restrict__ ffn_out,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t dim_sh, int32_t col_off, int32_t latent, float eps) {
    w41s_shared_up_wmma_body<true>(w, w_scales_f16, x_i8, x_sc_g32, latent_out, norm_w, w_up, ffn_out,
                                   d_actual_rows, d_skip_flag, rows, N, K, dim_sh, col_off, latent, eps);
}

// Kernel 3 (W45D): Fused M=17..32 BN=16 128T 2-stage DB i8w32+BF16 WMMA shared_w2+up_proj (192 CTAs = 3 waves).
__global__ void __launch_bounds__(128) tf_ml5_w41_shared_w2_up_add_wmma_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const uint16_t* __restrict__ latent_out, const uint16_t* __restrict__ norm_w,
    const uint16_t* __restrict__ w_up, uint16_t* __restrict__ ffn_out,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t dim_sh, int32_t col_off, int32_t latent, float eps) {
    w41s_shared_up_wmma_body<false>(w, w_scales_f16, x_i8, x_sc_g32, latent_out, norm_w, w_up, ffn_out,
                                    d_actual_rows, d_skip_flag, rows, N, K, dim_sh, col_off, latent, eps);
}

}  // extern "C"
