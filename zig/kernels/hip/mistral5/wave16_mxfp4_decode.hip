// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 16C/19D/21B: M=1..64 MXFP4 MoE E2M1->FP16 fdot2 kernels.
#include "exl3_common.hpp"

namespace {
typedef uint32_t w16m_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w16m_nt_u4(const void* p) { const w16m_u32x4 v = __builtin_nontemporal_load(gl(reinterpret_cast<const w16m_u32x4*>(p))); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint32_t w16m_nt_u8(const uint8_t* p) { return static_cast<uint32_t>(*gl(p)); }
__device__ __forceinline__ void w16m_st_part(float* partials, int64_t idx, float v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(partials + idx), __float_as_uint(v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ float w16m_ld_part(const float* partials, int64_t idx) { return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(partials + idx), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); }
__device__ __forceinline__ void w16m_lds_barrier() { asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ float w16_clamped_relu2(float x, float cs, float ics) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (cs > 0.0f) { const float e = __expf(-2.0f * (x * ics)); v = cs * (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e); }
    v = bf16r(v);
    return (v > 0.0f) ? bf16r(v * v) : 0.0f;
}

// Native gfx1201 v_perm_b32 exact OCP MXFP4 E2M1 -> 4 IEEE FP16 pairs (low FP16 byte is always 0x00).
__device__ __forceinline__ void w16_e2m1_x8_to_f16(
    uint32_t packed, uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67) {
    constexpr uint32_t kLutLo = 0x3E3C3800u;
    constexpr uint32_t kLutHi = 0x46444240u;
    const uint32_t t0 = __builtin_amdgcn_perm(0u, packed, 0x01010000u);
    const uint32_t u0 = (t0 & 0x000f000fu) | ((t0 >> 4) & 0x0f000f00u);
    const uint32_t hi0 = __builtin_amdgcn_perm(kLutHi, kLutLo, u0 & 0x07070707u) | ((u0 & 0x08080808u) << 4);
    h01 = __builtin_amdgcn_perm(0u, hi0, 0x01040004u); h23 = __builtin_amdgcn_perm(0u, hi0, 0x03040204u);
    const uint32_t t1 = __builtin_amdgcn_perm(0u, packed, 0x03030202u);
    const uint32_t u1 = (t1 & 0x000f000fu) | ((t1 >> 4) & 0x0f000f00u);
    const uint32_t hi1 = __builtin_amdgcn_perm(kLutHi, kLutLo, u1 & 0x07070707u) | ((u1 & 0x08080808u) << 4);
    h45 = __builtin_amdgcn_perm(0u, hi1, 0x01040004u); h67 = __builtin_amdgcn_perm(0u, hi1, 0x03040204u);
}

__device__ __forceinline__ uint32_t w16_bf16x2_to_f16x2(uint32_t b2) { return __builtin_bit_cast(uint32_t, __floats2half2_rn(__uint_as_float((b2 & 0xffffu) << 16), __uint_as_float(b2 & 0xffff0000u))); }
__device__ __forceinline__ uint4 w16_bf16x8_to_f16x8(uint4 b8) { return make_uint4(w16_bf16x2_to_f16x2(b8.x), w16_bf16x2_to_f16x2(b8.y), w16_bf16x2_to_f16x2(b8.z), w16_bf16x2_to_f16x2(b8.w)); }
template <int CTRL> __device__ __forceinline__ uint32_t w16_dpp_u(uint32_t v) { return __builtin_amdgcn_update_dpp(v, v, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ float w16_sub8_sum(float v) {
    v += __uint_as_float(w16_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w16_dpp_u<0x4e>(__float_as_uint(v)));
    const int vi = static_cast<int>(__float_as_uint(v));
    return v + __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xba98fedcu, false, false)));
}

// Dual-row M=1 dot32: loads each FP16 activation uint4 ONCE from LDS and dots against both row0 & row1.
__device__ __forceinline__ void w16_mxfp4_dot32_r1x2(
    uint4 pk0, uint4 pk1, float sc0, float sc1, const uint4* sh_x, int g_loc, float& acc0, float& acc1) {
    float g0 = 0.0f, g1 = 0.0f;
    const uint32_t a[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
    const uint32_t b[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
    const uint4* gx = sh_x + g_loc * 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 xv = gx[q];
        uint32_t w0, w1, w2, w3;
        w16_e2m1_x8_to_f16(a[q], w0, w1, w2, w3);
        g0 = dot2(w3, xv.w, dot2(w2, xv.z, dot2(w1, xv.y, dot2(w0, xv.x, g0))));
        w16_e2m1_x8_to_f16(b[q], w0, w1, w2, w3);
        g1 = dot2(w3, xv.w, dot2(w2, xv.z, dot2(w1, xv.y, dot2(w0, xv.x, g1))));
        __builtin_amdgcn_sched_barrier(0);
    }
    acc0 = fmaf(sc0, g0, acc0);
    acc1 = fmaf(sc1, g1, acc1);
}

// Branchless software-pipelined 64T 2-row/sub8 M=1 MXFP4 GEMV (0 global_inv LDS barrier, 0 s_wait_loadcnt 0x0 in loop).
template <bool X_IS_BF16>
__device__ __forceinline__ void w16_mxfp4_r1_body(
    const uint16_t* __restrict__ x_row, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    uint4* sh_x, int tid, int row0, int N, int sub, int K, int ng, int g_beg, int g_end, float& acc0, float& acc1) {
    const int k_half = K >> 1, r1 = min(row0 + 1, N - 1);
    const bool ok0 = (row0 < N);
    const uint4* w16_0 = ok0 ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(row0) * k_half) : nullptr;
    const uint4* w16_1 = ok0 ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(r1) * k_half) : nullptr;
    const uint8_t* srow0 = ok0 ? (scales + static_cast<int64_t>(row0) * ng) : nullptr;
    const uint8_t* srow1 = ok0 ? (scales + static_cast<int64_t>(r1) * ng) : nullptr;
    for (int g_chunk = g_beg; g_chunk < g_end; g_chunk += 64) {
        const int g_cnt = min(64, g_end - g_chunk), n_vec8 = g_cnt * 4;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row + g_chunk * 32);
        for (int v = tid; v < n_vec8; v += 64) {
            const uint4 raw = x4[v];
            sh_x[v] = X_IS_BF16 ? w16_bf16x8_to_f16x8(raw) : raw;
        }
        w16m_lds_barrier();
        if (ok0) {
            const int g_main = g_cnt & ~7;
            int g_off = 0;
            if (g_main >= 16) {
                uint32_t s0a = w16m_nt_u8(srow0 + g_chunk + sub), s1a = w16m_nt_u8(srow1 + g_chunk + sub);
                uint4 p0a = w16m_nt_u4(w16_0 + g_chunk + sub), p1a = w16m_nt_u4(w16_1 + g_chunk + sub);
                uint4 p0b, p1b; uint32_t s0b, s1b;
                for (; g_off + 16 < g_main; g_off += 16) {
                    const int ga = g_chunk + g_off + 8, gb = ga + 8;
                    s0b = w16m_nt_u8(srow0 + ga + sub); s1b = w16m_nt_u8(srow1 + ga + sub);
                    p0b = w16m_nt_u4(w16_0 + ga + sub); p1b = w16m_nt_u4(w16_1 + ga + sub);
                    w16_mxfp4_dot32_r1x2(p0a, p1a, e8m0_to_f32(s0a), e8m0_to_f32(s1a), sh_x, g_off + sub, acc0, acc1);
                    s0a = w16m_nt_u8(srow0 + gb + sub); s1a = w16m_nt_u8(srow1 + gb + sub);
                    p0a = w16m_nt_u4(w16_0 + gb + sub); p1a = w16m_nt_u4(w16_1 + gb + sub);
                    w16_mxfp4_dot32_r1x2(p0b, p1b, e8m0_to_f32(s0b), e8m0_to_f32(s1b), sh_x, g_off + 8 + sub, acc0, acc1);
                }
                if (g_off + 8 < g_main) {
                    const int ga = g_chunk + g_off + 8;
                    s0b = w16m_nt_u8(srow0 + ga + sub); s1b = w16m_nt_u8(srow1 + ga + sub);
                    p0b = w16m_nt_u4(w16_0 + ga + sub); p1b = w16m_nt_u4(w16_1 + ga + sub);
                    w16_mxfp4_dot32_r1x2(p0a, p1a, e8m0_to_f32(s0a), e8m0_to_f32(s1a), sh_x, g_off + sub, acc0, acc1);
                    w16_mxfp4_dot32_r1x2(p0b, p1b, e8m0_to_f32(s0b), e8m0_to_f32(s1b), sh_x, g_off + 8 + sub, acc0, acc1);
                } else w16_mxfp4_dot32_r1x2(p0a, p1a, e8m0_to_f32(s0a), e8m0_to_f32(s1a), sh_x, g_off + sub, acc0, acc1);
                g_off = g_main;
            }
            for (; g_off < g_cnt; g_off += 8) if (g_off + sub < g_cnt) {
                const int ga = g_chunk + g_off;
                w16_mxfp4_dot32_r1x2(w16m_nt_u4(w16_0 + ga + sub), w16m_nt_u4(w16_1 + ga + sub),
                                     e8m0_to_f32(w16m_nt_u8(srow0 + ga + sub)), e8m0_to_f32(w16m_nt_u8(srow1 + ga + sub)),
                                     sh_x, g_off + sub, acc0, acc1);
            }
        }
        if (g_chunk + 64 < g_end) w16m_lds_barrier();
    }
}

// Zero-gacc conflict-free LDS dot32: exact power-of-2 E8M0 sc folds per-q (saves MAX_M VGPRs -> 16 w/SIMD).
template <int MAX_M>
__device__ __forceinline__ void w16_mxfp4_dot32_flat(
    uint4 pk, float sc, const uint4* sh_x, int g_loc, int g_stride, float (&acc)[8]) {
    uint32_t g_step_b = static_cast<uint32_t>(g_stride) * 16u;
    asm volatile("" : "+v"(g_step_b));
    const uint32_t m_step_b = g_step_b << 2;
    uint32_t q_off = static_cast<uint32_t>(g_loc) * 16u;
    const uint8_t* sh_b = reinterpret_cast<const uint8_t*>(sh_x);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t pkq = (q == 0) ? pk.x : (q == 1) ? pk.y : (q == 2) ? pk.z : pk.w;
        if (q > 0) asm volatile("" : "+v"(pkq), "+v"(q_off));
        uint32_t w0, w1, w2, w3;
        w16_e2m1_x8_to_f16(pkq, w0, w1, w2, w3);
        uint32_t m_off = q_off;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(sh_b + m_off);
            m_off += m_step_b;
            const float d = dot2(w3, xv.w, dot2(w2, xv.z, dot2(w1, xv.y, dot2(w0, xv.x, 0.0f))));
            acc[m] = fmaf(sc, d, acc[m]);
            asm volatile("" : "+v"(acc[m]));
        }
        q_off += g_step_b;
        __builtin_amdgcn_sched_barrier(0);
    }
}

// Zero-copy 2-buffer ping-pong 128B NT K-loop (pre-offset ptrs -> immediate offsets, 0 s_wait_loadcnt 0x0 in loop).
template <int MAX_M>
__device__ __forceinline__ void w16_mxfp4_pipe_accum(
    const uint4* __restrict__ w16, const uint8_t* __restrict__ srow,
    const uint4* sh_x, int sub, int g_beg, int g_cnt, float (&acc)[8]) {
    const int base_off = g_beg + sub, g_main = g_cnt & ~7;
    w16 += base_off; srow += base_off;
    int gl = 0;
    if (g_main >= 16) {
        uint32_t s0 = w16m_nt_u8(srow), s1;
        uint4 pk0 = w16m_nt_u4(w16), pk1;
        for (; gl + 16 < g_main; gl += 16) {
            s1 = w16m_nt_u8(srow + gl + 8); pk1 = w16m_nt_u4(w16 + gl + 8);
            w16_mxfp4_dot32_flat<MAX_M>(pk0, e8m0_to_f32(s0), sh_x, gl + sub, g_cnt, acc);
            s0 = w16m_nt_u8(srow + gl + 16); pk0 = w16m_nt_u4(w16 + gl + 16);
            w16_mxfp4_dot32_flat<MAX_M>(pk1, e8m0_to_f32(s1), sh_x, gl + 8 + sub, g_cnt, acc);
        }
        if (gl + 8 < g_main) {
            s1 = w16m_nt_u8(srow + gl + 8); pk1 = w16m_nt_u4(w16 + gl + 8);
            w16_mxfp4_dot32_flat<MAX_M>(pk0, e8m0_to_f32(s0), sh_x, gl + sub, g_cnt, acc);
            w16_mxfp4_dot32_flat<MAX_M>(pk1, e8m0_to_f32(s1), sh_x, gl + 8 + sub, g_cnt, acc);
        } else w16_mxfp4_dot32_flat<MAX_M>(pk0, e8m0_to_f32(s0), sh_x, gl + sub, g_cnt, acc);
        gl = g_main;
    }
    for (; gl < g_cnt; gl += 8) if (gl + sub < g_cnt)
        w16_mxfp4_dot32_flat<MAX_M>(w16m_nt_u4(w16 + gl), e8m0_to_f32(w16m_nt_u8(srow + gl)), sh_x, gl + sub, g_cnt, acc);
}

// Single-row continuous 4-deep NT ring for rem==1 (0 row-buffer thrash, 0 pipeline drains across g_cnt=64/128).
__device__ __forceinline__ void w16_mxfp4_r1_ring(
    const uint4* __restrict__ w16, const uint8_t* __restrict__ srow,
    const uint4* sh_x, int sub, int g_beg, int g_cnt, float (&acc)[8]) {
    const int base_off = g_beg + sub, g_main = g_cnt & ~7;
    w16 += base_off; srow += base_off;
    int gl = 0;
    if (g_main >= 32) {
        uint32_t s0 = w16m_nt_u8(srow), s1 = w16m_nt_u8(srow + 8), s2 = w16m_nt_u8(srow + 16), s3 = w16m_nt_u8(srow + 24);
        uint4 pk0 = w16m_nt_u4(w16), pk1 = w16m_nt_u4(w16 + 8), pk2 = w16m_nt_u4(w16 + 16), pk3 = w16m_nt_u4(w16 + 24);
        for (; gl + 64 <= g_main; gl += 32) {
            w16_mxfp4_dot32_flat<1>(pk0, e8m0_to_f32(s0), sh_x, gl + sub, g_cnt, acc);
            s0 = w16m_nt_u8(srow + gl + 32); pk0 = w16m_nt_u4(w16 + gl + 32);
            w16_mxfp4_dot32_flat<1>(pk1, e8m0_to_f32(s1), sh_x, gl + 8 + sub, g_cnt, acc);
            s1 = w16m_nt_u8(srow + gl + 40); pk1 = w16m_nt_u4(w16 + gl + 40);
            w16_mxfp4_dot32_flat<1>(pk2, e8m0_to_f32(s2), sh_x, gl + 16 + sub, g_cnt, acc);
            s2 = w16m_nt_u8(srow + gl + 48); pk2 = w16m_nt_u4(w16 + gl + 48);
            w16_mxfp4_dot32_flat<1>(pk3, e8m0_to_f32(s3), sh_x, gl + 24 + sub, g_cnt, acc);
            s3 = w16m_nt_u8(srow + gl + 56); pk3 = w16m_nt_u4(w16 + gl + 56);
        }
        w16_mxfp4_dot32_flat<1>(pk0, e8m0_to_f32(s0), sh_x, gl + sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<1>(pk1, e8m0_to_f32(s1), sh_x, gl + 8 + sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<1>(pk2, e8m0_to_f32(s2), sh_x, gl + 16 + sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<1>(pk3, e8m0_to_f32(s3), sh_x, gl + 24 + sub, g_cnt, acc);
        gl += 32;
    } else if (g_main == 24) {
        const uint32_t s0 = w16m_nt_u8(srow), s1 = w16m_nt_u8(srow + 8), s2 = w16m_nt_u8(srow + 16);
        const uint4 pk0 = w16m_nt_u4(w16), pk1 = w16m_nt_u4(w16 + 8), pk2 = w16m_nt_u4(w16 + 16);
        w16_mxfp4_dot32_flat<1>(pk0, e8m0_to_f32(s0), sh_x, sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<1>(pk1, e8m0_to_f32(s1), sh_x, 8 + sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<1>(pk2, e8m0_to_f32(s2), sh_x, 16 + sub, g_cnt, acc);
        gl = 24;
    }
    for (; gl + 16 <= g_cnt; gl += 16) {
        const uint4 pk0 = w16m_nt_u4(w16 + gl), pk1 = w16m_nt_u4(w16 + gl + 8);
        w16_mxfp4_dot32_flat<1>(pk0, e8m0_to_f32(w16m_nt_u8(srow + gl)), sh_x, gl + sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<1>(pk1, e8m0_to_f32(w16m_nt_u8(srow + gl + 8)), sh_x, gl + 8 + sub, g_cnt, acc);
    }
    for (; gl < g_cnt; gl += 8) if (gl + sub < g_cnt)
        w16_mxfp4_dot32_flat<1>(w16m_nt_u4(w16 + gl), e8m0_to_f32(w16m_nt_u8(srow + gl)), sh_x, gl + sub, g_cnt, acc);
}

template <bool USE_R1_RING = true>
__device__ __forceinline__ void w16_mxfp4_resident_accum(
    const uint4* __restrict__ w16, const uint8_t* __restrict__ srow,
    const uint4* sh_x, int sub, int g_beg, int g_cnt, int rem, float (&acc)[8]) {
    if (rem == 1) { if constexpr (USE_R1_RING) w16_mxfp4_r1_ring(w16, srow, sh_x, sub, g_beg, g_cnt, acc); else w16_mxfp4_pipe_accum<1>(w16, srow, sh_x, sub, g_beg, g_cnt, acc); }
    else if (rem == 2) w16_mxfp4_pipe_accum<2>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem == 3) w16_mxfp4_pipe_accum<3>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem == 4) w16_mxfp4_pipe_accum<4>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem <= 6) w16_mxfp4_pipe_accum<6>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else w16_mxfp4_pipe_accum<8>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
}

// Stage [g_beg, g_beg + g_cnt) into LDS with 4/3/2-wide overlapped b128 bursts (s_clause 0x3, imm ds_store offsets).
template <bool X_IS_BF16>
__device__ __forceinline__ void w16_mxfp4_stage_resident(
    const uint16_t* __restrict__ x_base, const int32_t* __restrict__ sorted_pairs,
    int off_m0, int topk, uint4* sh_x, int tid, int K, int g_beg, int g_cnt, int rem) {
    const int nv = g_cnt * 4, k_off = g_beg * 32, d_off = (tid & 3) * g_cnt + (tid >> 2);
    for (int m = 0; m < rem; ++m) {
        const int sidx = off_m0 + m;
        const int sr = (X_IS_BF16 && sorted_pairs != nullptr) ? (sorted_pairs[sidx] / topk) : sidx;
        const uint4* xm = reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(sr) * K + k_off);
        uint4* d = sh_x + m * nv + d_off;
        int v = tid;
        for (; v + 384 < nv; v += 512, d += 128) {
            const uint4 r0 = xm[v], r1 = xm[v + 128], r2 = xm[v + 256], r3 = xm[v + 384];
            d[0] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r0) : r0; d[32] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r1) : r1;
            d[64] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r2) : r2; d[96] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r3) : r3;
        }
        if (v + 256 < nv) {
            const uint4 r0 = xm[v], r1 = xm[v + 128], r2 = xm[v + 256];
            d[0] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r0) : r0; d[32] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r1) : r1;
            d[64] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r2) : r2; v += 384; d += 96;
        } else if (v + 128 < nv) {
            const uint4 r0 = xm[v], r1 = xm[v + 128];
            d[0] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r0) : r0; d[32] = X_IS_BF16 ? w16_bf16x8_to_f16x8(r1) : r1;
            v += 256; d += 64;
        }
        if (v < nv) { const uint4 raw = xm[v]; d[0] = X_IS_BF16 ? w16_bf16x8_to_f16x8(raw) : raw; }
    }
}
__device__ __forceinline__ int w16_rem_slot(int rem) { return (rem <= 4) ? rem : ((rem <= 6) ? 6 : 8); }
__device__ __forceinline__ void w16_split_k_bounds(int ng, int ks, int split_k, int& g_beg, int& g_end) {
    if ((ng & 7) == 0 && (ng >> 3) >= split_k) { const int n8 = ng >> 3; g_beg = ((n8 * ks) / split_k) << 3; g_end = ((n8 * (ks + 1)) / split_k) << 3; }
    else { g_beg = (ng * ks) / split_k; g_end = (ng * (ks + 1)) / split_k; }
}
__device__ __forceinline__ int32_t w16_wave_excl_scan(int32_t v, int lane) {
    uint32_t x = static_cast<uint32_t>(v);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xf, 0xf, true); x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xf, 0xf, true); x += __builtin_amdgcn_update_dpp(0u, x, 0x118, 0xf, 0xf, true);
    const uint32_t hi15 = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(x), static_cast<int>(x), 0xffffffffu, 0xffffffffu, false, false));
    if (lane >= 16) x += hi15;
    return static_cast<int32_t>(x) - v;
}
}  // namespace

extern "C" {

// Exact-rows MoE bucket sort (E<=512): clamps total_pairs to d_actual_rows[0]*topk, 0 global_inv, 0 bperm.
__global__ void __launch_bounds__(512) tf_ml5_w16_moe_bucket_sort_512_exact(
    const int32_t* __restrict__ top_ids, const uint64_t* __restrict__ trellis_ptrs,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ active_experts,
    int32_t* __restrict__ n_active, const int32_t* __restrict__ d_actual_rows,
    int32_t max_rows, int32_t topk, int32_t E) {
    if (E <= 0 || E > 512) return;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int eff = max_rows;
    if (d_actual_rows != nullptr) {
        const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        if (ar < eff) eff = ar;
    }
    const int total_pairs = (eff > 0) ? (eff * topk) : 0;
    __shared__ int32_t sh_cnt[512], sh_off[512], w_ctot[16], w_atot[16];
    sh_cnt[tid] = 0;
    w16m_lds_barrier();
    for (int p = tid; p < total_pairs; p += 512) {
        const int32_t e = top_ids[p];
        if (e >= 0 && e < E && trellis_ptrs[e] != 0) atomicAdd(&sh_cnt[e], 1);
    }
    w16m_lds_barrier();
    const int32_t c = (tid < E) ? sh_cnt[tid] : 0, act = (c > 0) ? 1 : 0;
    const int32_t c_w = w16_wave_excl_scan(c, lane), a_w = w16_wave_excl_scan(act, lane);
    if (lane == 31) { w_ctot[w] = c_w + c; w_atot[w] = a_w + act; }
    w16m_lds_barrier();
    int32_t c_base = 0, a_base = 0;
    for (int k = 0; k < w; ++k) { c_base += w_ctot[k]; a_base += w_atot[k]; }
    const int32_t off = c_base + c_w, aidx = a_base + a_w;
    if (tid < E) { expert_counts[tid] = c; expert_offsets[tid] = off; sh_off[tid] = off; if (c > 0) active_experts[aidx] = tid; }
    if (tid == 0) { int32_t na = 0; for (int k = 0; k < 16; ++k) na += w_atot[k]; *n_active = na; }
    w16m_lds_barrier();
    for (int p = tid; p < total_pairs; p += 512) {
        const int32_t e = top_ids[p];
        if (e >= 0 && e < E && trellis_ptrs[e] != 0) sorted_pairs[atomicAdd(&sh_off[e], 1)] = p;
    }
}

// Roofline M=1 MXFP4 MoE W1 GEMV: 64 threads (2 waves, 16 rows/block), 1 barrier, 4x NT prefetch, zero tail wave.
__global__ void __launch_bounds__(64) tf_ml5_w16_mxfp4_moe_w1_r1_nt(
    const uint16_t* __restrict__ x, const uint64_t* __restrict__ w1_codes_ptrs,
    const uint64_t* __restrict__ w1_scales_ptrs, const int32_t* __restrict__ top_ids,
    uint16_t* __restrict__ inter, const int32_t* __restrict__ d_skip_flag,
    int32_t topk, int32_t N, int32_t K,
    float clamp_scale, float inv_clamp_scale) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= topk) return;
    const int e = top_ids[slot];
    if (e < 0) return;
    const uint8_t* codes = reinterpret_cast<const uint8_t*>(w1_codes_ptrs[e]);
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(w1_scales_ptrs[e]);
    if (codes == nullptr || scales == nullptr) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sub = lane & 7;
    const int row0 = static_cast<int>(blockIdx.x) * 16 + wave * 8 + (lane >> 3) * 2, ng = K >> 5;
    __shared__ __align__(16) uint4 sh_x[256];
    float acc0 = 0.0f, acc1 = 0.0f;
    w16_mxfp4_r1_body<true>(x, codes, scales, sh_x, tid, row0, N, sub, K, ng, 0, ng, acc0, acc1);
    if (row0 < N) {
        const float s0 = w16_sub8_sum(acc0), s1 = (row0 + 1 < N) ? w16_sub8_sum(acc1) : 0.0f;
        if (sub == 0) {
            const int64_t base = static_cast<int64_t>(slot) * N + row0;
            const uint16_t h0 = __builtin_bit_cast(uint16_t, __float2half_rn(w16_clamped_relu2(s0, clamp_scale, inv_clamp_scale)));
            if (row0 + 1 < N) {
                const uint16_t h1 = __builtin_bit_cast(uint16_t, __float2half_rn(w16_clamped_relu2(s1, clamp_scale, inv_clamp_scale)));
                *reinterpret_cast<uint32_t*>(inter + base) = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            } else inter[base] = h0;
        }
    }
}

// Roofline M=1 MXFP4 MoE W2 split-K GEMV + optional fused reduce_f32_to_bf16 epilogue (64T, 4KB LDS, 16 w/SIMD).
__global__ void __launch_bounds__(64) tf_ml5_w16_mxfp4_moe_w2_r1_nt(
    const uint16_t* __restrict__ inter, const uint64_t* __restrict__ w2_codes_ptrs,
    const uint64_t* __restrict__ w2_scales_ptrs, const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights, float* __restrict__ partial_f32,
    uint16_t* __restrict__ out_bf16, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_skip_flag,
    int32_t topk, int32_t N, int32_t K, int32_t split_k) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return;
    const int bx = static_cast<int>(blockIdx.x), slot = static_cast<int>(blockIdx.y), ks = static_cast<int>(blockIdx.z);
    if (slot >= topk) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sub = lane & 7;
    const int row0 = bx * 16 + wave * 8 + (lane >> 3) * 2, e = top_ids[slot];
    const uint8_t* codes = (e >= 0) ? reinterpret_cast<const uint8_t*>(w2_codes_ptrs[e]) : nullptr;
    const uint8_t* scales = (e >= 0) ? reinterpret_cast<const uint8_t*>(w2_scales_ptrs[e]) : nullptr;
    const int64_t base = (static_cast<int64_t>(slot) * split_k + ks) * N + row0;
    __shared__ __align__(16) union { uint4 x[256]; uint32_t prev; } sh;
    if (codes == nullptr || scales == nullptr) {
        if (row0 < N && sub == 0) { w16m_st_part(partial_f32, base, 0.0f); if (row0 + 1 < N) w16m_st_part(partial_f32, base + 1, 0.0f); }
    } else {
        const int ng = K >> 5;
        int g_beg, g_end;
        w16_split_k_bounds(ng, ks, split_k, g_beg, g_end);
        float acc0 = 0.0f, acc1 = 0.0f;
        w16_mxfp4_r1_body<false>(inter + static_cast<int64_t>(slot) * K, codes, scales, sh.x, tid, row0, N, sub, K, ng, g_beg, g_end, acc0, acc1);
        if (row0 < N) {
            const float s0 = w16_sub8_sum(acc0), s1 = (row0 + 1 < N) ? w16_sub8_sum(acc1) : 0.0f;
            if (sub == 0) { const float wt = top_weights[slot]; w16m_st_part(partial_f32, base, wt * s0); if (row0 + 1 < N) w16m_st_part(partial_f32, base + 1, wt * s1); }
        }
    }
    if (out_bf16 == nullptr || done_cnt == nullptr) return;
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w16m_lds_barrier();
    if (tid == 0) sh.prev = __hip_atomic_fetch_add(&done_cnt[bx], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w16m_lds_barrier();
    const int n_parts = topk * split_k;
    if (sh.prev != static_cast<uint32_t>(n_parts - 1)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0) __hip_atomic_store(&done_cnt[bx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (tid < 16 && bx * 16 + tid < N) {
        const int col = bx * 16 + tid;
        float sum = 0.0f;
        for (int s = 0; s < n_parts; ++s) sum += w16m_ld_part(partial_f32, static_cast<int64_t>(s) * N + col);
        out_bf16[col] = f32_to_bf16_rn(sum);
    }
}

// Persistent compact-grid M=2..64 MXFP4 MoE W1 (full-K 8 KB LDS reuse, exact d_actual_rows, 16 waves/SIMD).
__global__ void __launch_bounds__(128) tf_ml5_w16_mxfp4_moe_w1_small_nt(
    const uint16_t* __restrict__ x_bf16, const uint64_t* __restrict__ w1_codes_ptrs,
    const uint64_t* __restrict__ w1_scales_ptrs, const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    uint16_t* __restrict__ inter_f16, const int32_t* __restrict__ d_actual_rows,
    int32_t max_rows, int32_t topk, int32_t N, int32_t K,
    float clamp_scale, float inv_clamp_scale) {
    if (d_actual_rows != nullptr &&
        min(max_rows, static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))) <= 0) return;
    const int na = static_cast<int>(__hip_atomic_load(n_active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    if (static_cast<int>(blockIdx.y) >= na) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, local_row = wave * 4 + (lane >> 3), sub = lane & 7;
    const int ng = K >> 5, k_half = K >> 1, r_step = static_cast<int>(gridDim.x) * 16;
    const int res_cap = (max_rows >= 16) ? 192 : 128;
    extern __shared__ __align__(16) uint4 sh_x[];
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint8_t* codes = reinterpret_cast<const uint8_t*>(w1_codes_ptrs[e]);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(w1_scales_ptrs[e]);
        if (codes == nullptr || scales == nullptr || cnt <= 0) continue;
        for (int m0 = 0; m0 < cnt; m0 += 8) {
            const int rem = min(8, cnt - m0), rslot = w16_rem_slot(rem);
            const bool resident = (rslot * ng <= res_cap);
            if (resident) { w16_mxfp4_stage_resident<true>(x_bf16, sorted_pairs, off + m0, topk, sh_x, tid, K, 0, ng, rem); w16m_lds_barrier(); }
            for (int rb = static_cast<int>(blockIdx.x) * 16; rb < N; rb += r_step) {
                const int row = rb + local_row;
                const uint4* w16 = (row < N) ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(row) * k_half) : nullptr;
                const uint8_t* srow = (row < N) ? (scales + static_cast<int64_t>(row) * ng) : nullptr;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (resident) {
                    if (row < N) w16_mxfp4_resident_accum(w16, srow, sh_x, sub, 0, ng, rem, acc);
                } else {
                    for (int gs = 0; gs < ng; gs += 16) {
                        const int g_rem = min(16, ng - gs);
                        w16_mxfp4_stage_resident<true>(x_bf16, sorted_pairs, off + m0, topk, sh_x, tid, K, gs, g_rem, rem);
                        w16m_lds_barrier();
                        if (row < N) w16_mxfp4_pipe_accum<8>(w16, srow, sh_x, sub, gs, g_rem, acc);
                        if (gs + 16 < ng) w16m_lds_barrier();
                    }
                }
                if (row < N) {
                    int64_t out_idx = static_cast<int64_t>(off + m0) * N + row;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < rem) {
                            const float sum = w16_sub8_sum(acc[m]);
                            if (sub == 0) inter_f16[out_idx] = __builtin_bit_cast(uint16_t, __float2half_rn(w16_clamped_relu2(sum, clamp_scale, inv_clamp_scale)));
                        }
                        out_idx += N;
                    }
                }
                if (!resident && rb + r_step < N) w16m_lds_barrier();
            }
            if (m0 + 8 < cnt || ai + static_cast<int>(gridDim.y) < na) w16m_lds_barrier();
        }
    }
}

// Persistent M=2..64 MXFP4 MoE W2 + fused reduce epilogue (gs-outer dynamic LDS, 128B-aligned split-K, 0 global_inv).
__global__ void __launch_bounds__(128) tf_ml5_w16_mxfp4_moe_w2_small_nt(
    const uint16_t* __restrict__ inter_f16, const uint64_t* __restrict__ w2_codes_ptrs,
    const uint64_t* __restrict__ w2_scales_ptrs, const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_weights, float* __restrict__ partial_f32,
    const int32_t* __restrict__ top_ids, uint16_t* __restrict__ out_bf16, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, int32_t max_rows,
    int32_t topk, int32_t E, int32_t N, int32_t K, int32_t split_k) {
    const int eff = (d_actual_rows != nullptr)
        ? min(max_rows, static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))) : max_rows;
    if (eff <= 0) return;
    const int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y), ks = static_cast<int>(blockIdx.z);
    const int tid = threadIdx.x, r_step = static_cast<int>(gridDim.x) * 16;
    const int na = static_cast<int>(__hip_atomic_load(n_active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    if (na <= 0) {
        if (out_bf16 != nullptr && by == 0 && ks == 0) {
            for (int rb = bx * 16; rb < N; rb += r_step)
                for (int idx = tid; idx < eff * 16; idx += 128)
                    if (rb + (idx & 15) < N) out_bf16[static_cast<int64_t>(idx >> 4) * N + rb + (idx & 15)] = 0u;
        }
        return;
    }
    if (by >= na) return;
    const int wave = tid >> 5, lane = tid & 31, local_row = wave * 4 + (lane >> 3), sub = lane & 7;
    const int ng = K >> 5, k_half = K >> 1, res_cap = (max_rows >= 16) ? 192 : 128;
    int g_beg, g_end;
    w16_split_k_bounds(ng, ks, split_k, g_beg, g_end);
    extern __shared__ __align__(16) uint4 sh_x[];
    for (int ai = by; ai < na; ai += static_cast<int>(gridDim.y)) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint8_t* codes = reinterpret_cast<const uint8_t*>(w2_codes_ptrs[e]);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(w2_scales_ptrs[e]);
        if (codes == nullptr || scales == nullptr || cnt <= 0) continue;
        for (int m0 = 0; m0 < cnt; m0 += 8) {
            const int rem = min(8, cnt - m0), rslot = w16_rem_slot(rem);
            const int g_step = max(8, (res_cap / rslot) & ~7), g_span = g_end - g_beg;
            const bool single_r1 = (rem == 1 && g_span <= res_cap);
            // Hybrid: single_r1 stages ONCE across rb; rem>=2 runs rb-outer/gs-inner (0 partial RMWs, 1 DRAM row open).
            if (single_r1) {
                w16_mxfp4_stage_resident<false>(inter_f16, sorted_pairs, off + m0, 1, sh_x, tid, K, g_beg, g_span, 1);
                w16m_lds_barrier();
            }
            for (int rb = bx * 16; rb < N; rb += r_step) {
                int row = rb + local_row;
                asm volatile("" : "+v"(row));
                const uint4* w16 = (row < N) ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(row) * k_half) : nullptr;
                const uint8_t* srow = (row < N) ? (scales + static_cast<int64_t>(row) * ng) : nullptr;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (single_r1) { if (row < N) w16_mxfp4_r1_ring(w16, srow, sh_x, sub, g_beg, g_span, acc); }
                else {
                    for (int gs = g_beg; gs < g_end; gs += g_step) {
                        const int g_rem = min(g_step, g_end - gs);
                        w16_mxfp4_stage_resident<false>(inter_f16, sorted_pairs, off + m0, 1, sh_x, tid, K, gs, g_rem, rem);
                        w16m_lds_barrier();
                        if (row < N) w16_mxfp4_resident_accum<false>(w16, srow, sh_x, sub, gs, g_rem, rem, acc);
                        if (gs + g_step < g_end || rb + r_step < N) w16m_lds_barrier();
                    }
                }
                if (row < N) {
                    int off_cur = off + m0;
                    asm volatile("" : "+v"(off_cur));
                    const int32_t* sp_m = sorted_pairs + off_cur;
#pragma unroll
                    for (int m = 0; m < 8; ++m) if (m < rem) {
                        const float sum = w16_sub8_sum(acc[m]);
                        if (sub == 0) {
                            const int pair = sp_m[m];
                            w16m_st_part(partial_f32, (static_cast<int64_t>(pair) * split_k + ks) * N + row, top_weights[pair] * sum);
                        }
                    }
                }
            }
            if (m0 + 8 < cnt || ai + static_cast<int>(gridDim.y) < na) w16m_lds_barrier();
        }
    }
    if (out_bf16 == nullptr || done_cnt == nullptr || top_ids == nullptr) return;
    const int total_ctas_x = min(na, static_cast<int>(gridDim.y)) * split_k;
    uint32_t* sh_prev = reinterpret_cast<uint32_t*>(sh_x + 508);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w16m_lds_barrier();
    if (tid == 0) sh_prev[0] = __hip_atomic_fetch_add(&done_cnt[bx], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w16m_lds_barrier();
    if (sh_prev[0] != static_cast<uint32_t>(total_ctas_x - 1)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0) __hip_atomic_store(&done_cnt[bx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    // Compact active pairs per row in LDS + 4-wide s_clause 0x3 overlapped SCOPE_DEV loads (split_k=1 & 2).
    uint16_t* sh_ap = reinterpret_cast<uint16_t*>(sh_x);
    uint8_t* sh_rc = reinterpret_cast<uint8_t*>(sh_x + 400);
    for (int r = tid; r < eff; r += 128) {
        int c = 0;
        const int rb0 = r * topk;
        for (int k = 0; k < topk; ++k) {
            const int e = top_ids[rb0 + k];
            if (e >= 0 && e < E && w2_codes_ptrs[e] != 0) sh_ap[rb0 + c++] = static_cast<uint16_t>(rb0 + k);
        }
        sh_rc[r] = static_cast<uint8_t>(c);
    }
    w16m_lds_barrier();
    for (int rb = bx * 16; rb < N; rb += r_step) {
        for (int idx = tid; idx < eff * 16; idx += 128) {
            const int r = idx >> 4, col = rb + (idx & 15);
            if (col >= N) continue;
            const int rc = static_cast<int>(sh_rc[r]);
            const uint16_t* rp = sh_ap + r * topk;
            float sum = 0.0f;
            if (split_k == 1) {
                int i = 0;
                for (; i + 4 <= rc; i += 4) {
                    const float v0 = w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i]) * N + col), v1 = w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i + 1]) * N + col);
                    const float v2 = w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i + 2]) * N + col), v3 = w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i + 3]) * N + col);
                    sum += (v0 + v1) + (v2 + v3);
                }
                if (i + 2 <= rc) { sum += w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i]) * N + col) + w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i + 1]) * N + col); i += 2; }
                if (i < rc) sum += w16m_ld_part(partial_f32, static_cast<int64_t>(rp[i]) * N + col);
            } else if (split_k == 2) {
                int i = 0;
                for (; i + 2 <= rc; i += 2) {
                    const int64_t p0 = static_cast<int64_t>(rp[i]) * 2, p1 = static_cast<int64_t>(rp[i + 1]) * 2;
                    const float v0 = w16m_ld_part(partial_f32, p0 * N + col), v1 = w16m_ld_part(partial_f32, (p0 + 1) * N + col);
                    const float v2 = w16m_ld_part(partial_f32, p1 * N + col), v3 = w16m_ld_part(partial_f32, (p1 + 1) * N + col);
                    sum += (v0 + v1) + (v2 + v3);
                }
                if (i < rc) { const int64_t p0 = static_cast<int64_t>(rp[i]) * 2; sum += w16m_ld_part(partial_f32, p0 * N + col) + w16m_ld_part(partial_f32, (p0 + 1) * N + col); }
            } else {
                for (int i = 0; i < rc; ++i) for (int s = 0; s < split_k; ++s) sum += w16m_ld_part(partial_f32, (static_cast<int64_t>(rp[i]) * split_k + s) * N + col);
            }
            out_bf16[static_cast<int64_t>(r) * N + col] = f32_to_bf16_rn(sum);
        }
    }
}

}  // extern "C"
