// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 16C/19D/21B: M=1..64 MXFP4 MoE E2M1->FP16 fdot2 kernels.
#include "exl3_common.hpp"

namespace {
typedef uint32_t w16m_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w16m_nt_u4(const void* p) { const w16m_u32x4 v = __builtin_nontemporal_load(gl(reinterpret_cast<const w16m_u32x4*>(p))); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint8_t w16m_nt_u8(const uint8_t* p) { return *gl(p); }
__device__ __forceinline__ float w16_e8m0_f32(uint8_t e) { const uint32_t e23 = static_cast<uint32_t>(e) << 23; return __uint_as_float(e23 ? e23 : 0x00400000u); }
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

// Overlapped-LDS conflict-free dot32: 1-ahead ds_load_b128 (8 VGPR cap); pure 32-bit u8 scale (0 d16 WAW hazard).
template <int MAX_M>
__device__ __forceinline__ void w16_mxfp4_dot32_flat(
    uint4 pk, uint8_t s_raw, const uint4* sh_x, int g_loc, int g_stride, float (&acc)[8]) {
    uint32_t g_step_b = static_cast<uint32_t>(g_stride) * 16u;
    asm volatile("" : "+s"(g_step_b));
    const uint32_t m_step_b = g_step_b << 2;
    uint32_t q_off = static_cast<uint32_t>(g_loc) * 16u;
    const uint8_t* sh_b = reinterpret_cast<const uint8_t*>(sh_x);
    const float sc = w16_e8m0_f32(s_raw);
    uint4 xv_cur = *reinterpret_cast<const uint4*>(sh_b + q_off);
    float g0 = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t pkq = (q == 0) ? pk.x : (q == 1) ? pk.y : (q == 2) ? pk.z : pk.w;
        if (q > 0) asm volatile("" : "+v"(pkq), "+v"(q_off));
        uint32_t w0, w1, w2, w3;
        w16_e2m1_x8_to_f16(pkq, w0, w1, w2, w3);
        uint32_t m_off = q_off;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            uint4 xv_nxt;
            if (m + 1 < MAX_M) { m_off += m_step_b; xv_nxt = *reinterpret_cast<const uint4*>(sh_b + m_off); }
            else if (q < 3) { xv_nxt = *reinterpret_cast<const uint4*>(sh_b + q_off + g_step_b); }
            if constexpr (MAX_M == 1) {
                g0 = dot2(w3, xv_cur.w, dot2(w2, xv_cur.z, dot2(w1, xv_cur.y, dot2(w0, xv_cur.x, g0))));
                asm volatile("" : "+v"(g0));
            } else {
                acc[m] = fmaf(sc, dot2(w3, xv_cur.w, dot2(w2, xv_cur.z, dot2(w1, xv_cur.y, dot2(w0, xv_cur.x, 0.0f)))), acc[m]);
                asm volatile("" : "+v"(acc[m]));
            }
            if (m + 1 < MAX_M || q < 3) xv_cur = xv_nxt;
        }
        q_off += g_step_b;
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (MAX_M == 1) { acc[0] = fmaf(sc, g0, acc[0]); asm volatile("" : "+v"(acc[0])); }
}
// Steady-state 4-deep continuous NT ring for rem=1..4 (FIFO-ordered prologue => 0x6 loadcnt, 0 drain, 0 bubble).
template <int MAX_M>
__device__ __forceinline__ void w16_mxfp4_ring4(
    const uint4* __restrict__ w16, const uint8_t* __restrict__ srow,
    const uint4* sh_x, int sub, int g_beg, int g_cnt, float (&acc)[8]) {
    const int base_off = g_beg + sub, g_main = g_cnt & ~7;
    w16 += base_off; srow += base_off;
    int gl = 0;
    if (g_main >= 32) {
        uint8_t s0 = w16m_nt_u8(srow); uint4 pk0 = w16m_nt_u4(w16); __builtin_amdgcn_sched_barrier(0);
        uint8_t s1 = w16m_nt_u8(srow + 8); uint4 pk1 = w16m_nt_u4(w16 + 8); __builtin_amdgcn_sched_barrier(0);
        uint8_t s2 = w16m_nt_u8(srow + 16); uint4 pk2 = w16m_nt_u4(w16 + 16); __builtin_amdgcn_sched_barrier(0);
        uint8_t s3 = w16m_nt_u8(srow + 24); uint4 pk3 = w16m_nt_u4(w16 + 24); __builtin_amdgcn_sched_barrier(0);
        for (; gl + 64 <= g_main; gl += 32) {
            w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, gl + sub, g_cnt, acc);
            s0 = w16m_nt_u8(srow + gl + 32); pk0 = w16m_nt_u4(w16 + gl + 32); __builtin_amdgcn_sched_barrier(0);
            w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, gl + 8 + sub, g_cnt, acc);
            s1 = w16m_nt_u8(srow + gl + 40); pk1 = w16m_nt_u4(w16 + gl + 40); __builtin_amdgcn_sched_barrier(0);
            w16_mxfp4_dot32_flat<MAX_M>(pk2, s2, sh_x, gl + 16 + sub, g_cnt, acc);
            s2 = w16m_nt_u8(srow + gl + 48); pk2 = w16m_nt_u4(w16 + gl + 48); __builtin_amdgcn_sched_barrier(0);
            w16_mxfp4_dot32_flat<MAX_M>(pk3, s3, sh_x, gl + 24 + sub, g_cnt, acc);
            s3 = w16m_nt_u8(srow + gl + 56); pk3 = w16m_nt_u4(w16 + gl + 56); __builtin_amdgcn_sched_barrier(0);
        }
        w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, gl + sub, g_cnt, acc);
        if (gl + 32 < g_main) { s0 = w16m_nt_u8(srow + gl + 32); pk0 = w16m_nt_u4(w16 + gl + 32); __builtin_amdgcn_sched_barrier(0); }
        w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, gl + 8 + sub, g_cnt, acc);
        if (gl + 40 < g_main) { s1 = w16m_nt_u8(srow + gl + 40); pk1 = w16m_nt_u4(w16 + gl + 40); __builtin_amdgcn_sched_barrier(0); }
        w16_mxfp4_dot32_flat<MAX_M>(pk2, s2, sh_x, gl + 16 + sub, g_cnt, acc);
        if (gl + 48 < g_main) { s2 = w16m_nt_u8(srow + gl + 48); pk2 = w16m_nt_u4(w16 + gl + 48); __builtin_amdgcn_sched_barrier(0); }
        w16_mxfp4_dot32_flat<MAX_M>(pk3, s3, sh_x, gl + 24 + sub, g_cnt, acc);
        if (gl + 32 < g_main) w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, gl + 32 + sub, g_cnt, acc);
        if (gl + 40 < g_main) w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, gl + 40 + sub, g_cnt, acc);
        if (gl + 48 < g_main) w16_mxfp4_dot32_flat<MAX_M>(pk2, s2, sh_x, gl + 48 + sub, g_cnt, acc);
        gl = g_main;
    } else if (g_main == 24) {
        const uint8_t s0 = w16m_nt_u8(srow), s1 = w16m_nt_u8(srow + 8), s2 = w16m_nt_u8(srow + 16);
        const uint4 pk0 = w16m_nt_u4(w16), pk1 = w16m_nt_u4(w16 + 8), pk2 = w16m_nt_u4(w16 + 16);
        __builtin_amdgcn_sched_barrier(0);
        w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, sub, g_cnt, acc); w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, 8 + sub, g_cnt, acc);
        w16_mxfp4_dot32_flat<MAX_M>(pk2, s2, sh_x, 16 + sub, g_cnt, acc); gl = 24;
    } else if (g_main == 16) {
        const uint8_t s0 = w16m_nt_u8(srow), s1 = w16m_nt_u8(srow + 8);
        const uint4 pk0 = w16m_nt_u4(w16), pk1 = w16m_nt_u4(w16 + 8);
        __builtin_amdgcn_sched_barrier(0);
        w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, sub, g_cnt, acc); w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, 8 + sub, g_cnt, acc); gl = 16;
    }
    for (; gl < g_cnt; gl += 8) if (gl + sub < g_cnt)
        w16_mxfp4_dot32_flat<MAX_M>(w16m_nt_u4(w16 + gl), w16m_nt_u8(srow + gl), sh_x, gl + sub, g_cnt, acc);
}
// Low-VGPR 2-deep NT ping-pong for rem=5..8 (g_cnt <= 32, 0x2 steady-state loadcnt, 16 w/SIMD).
template <int MAX_M>
__device__ __forceinline__ void w16_mxfp4_pipe2(
    const uint4* __restrict__ w16, const uint8_t* __restrict__ srow,
    const uint4* sh_x, int sub, int g_beg, int g_cnt, float (&acc)[8]) {
    const int base_off = g_beg + sub, g_main = g_cnt & ~7;
    w16 += base_off; srow += base_off;
    int gl = 0;
    if (g_main >= 16) {
        uint8_t s0 = w16m_nt_u8(srow); uint4 pk0 = w16m_nt_u4(w16); __builtin_amdgcn_sched_barrier(0);
        uint8_t s1 = w16m_nt_u8(srow + 8); uint4 pk1 = w16m_nt_u4(w16 + 8); __builtin_amdgcn_sched_barrier(0);
        for (; gl + 32 <= g_main; gl += 16) {
            w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, gl + sub, g_cnt, acc);
            s0 = w16m_nt_u8(srow + gl + 16); pk0 = w16m_nt_u4(w16 + gl + 16); __builtin_amdgcn_sched_barrier(0);
            w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, gl + 8 + sub, g_cnt, acc);
            s1 = w16m_nt_u8(srow + gl + 24); pk1 = w16m_nt_u4(w16 + gl + 24); __builtin_amdgcn_sched_barrier(0);
        }
        w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, gl + sub, g_cnt, acc);
        if (gl + 16 < g_main) { s0 = w16m_nt_u8(srow + gl + 16); pk0 = w16m_nt_u4(w16 + gl + 16); __builtin_amdgcn_sched_barrier(0); }
        w16_mxfp4_dot32_flat<MAX_M>(pk1, s1, sh_x, gl + 8 + sub, g_cnt, acc);
        if (gl + 16 < g_main) w16_mxfp4_dot32_flat<MAX_M>(pk0, s0, sh_x, gl + 16 + sub, g_cnt, acc);
        gl = g_main;
    }
    for (; gl < g_cnt; gl += 8) if (gl + sub < g_cnt)
        w16_mxfp4_dot32_flat<MAX_M>(w16m_nt_u4(w16 + gl), w16m_nt_u8(srow + gl), sh_x, gl + sub, g_cnt, acc);
}
__device__ __forceinline__ void w16_mxfp4_resident_accum(
    const uint4* __restrict__ w16, const uint8_t* __restrict__ srow,
    const uint4* sh_x, int sub, int g_beg, int g_cnt, int rem, float (&acc)[8]) {
    if (rem == 1) w16_mxfp4_ring4<1>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem == 2) w16_mxfp4_ring4<2>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem == 3) w16_mxfp4_ring4<3>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem == 4) w16_mxfp4_ring4<4>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else if (rem <= 6) w16_mxfp4_pipe2<6>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
    else w16_mxfp4_pipe2<8>(w16, srow, sh_x, sub, g_beg, g_cnt, acc);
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

// Persistent M=2..64 MXFP4 MoE W2 + fused reduce epilogue (gs-outer dynamic LDS, 128B-aligned split-K, 0 global_inv).
__global__ void __launch_bounds__(128) tf_ml5_w45f_mxfp4_moe_w2_small_nt(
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
            const int rem = min(8, cnt - m0), rslot = w16_rem_slot(rem), g_span = g_end - g_beg;
            const bool single_stage = (rslot * g_span <= res_cap);
            const int g_step = single_stage ? g_span : max(8, (res_cap / rslot) & ~7);
            // Single-stage when rslot*g_span<=res_cap (rem=1 @ M=24, rem=1..2 @ M=4); else rb-outer/gs-inner.
            if (single_stage) {
                w16_mxfp4_stage_resident<false>(inter_f16, sorted_pairs, off + m0, 1, sh_x, tid, K, g_beg, g_span, rem);
                w16m_lds_barrier();
            }
            for (int rb = bx * 16; rb < N; rb += r_step) {
                int row = rb + local_row;
                asm volatile("" : "+v"(row));
                const uint4* w16 = (row < N) ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(row) * k_half) : nullptr;
                const uint8_t* srow = (row < N) ? (scales + static_cast<int64_t>(row) * ng) : nullptr;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int gs = g_beg; gs < g_end; gs += g_step) {
                    const int g_rem = min(g_step, g_end - gs);
                    if (!single_stage) {
                        w16_mxfp4_stage_resident<false>(inter_f16, sorted_pairs, off + m0, 1, sh_x, tid, K, gs, g_rem, rem);
                        w16m_lds_barrier();
                    }
                    if (row < N) w16_mxfp4_resident_accum(w16, srow, sh_x, sub, gs, g_rem, rem, acc);
                    if (!single_stage && (gs + g_step < g_end || rb + r_step < N)) w16m_lds_barrier();
                }
                if (row < N) {
                    const int32_t* sp_m = sorted_pairs + (off + m0);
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
    // Parallel active-pair mask in LDS + 4-wide SCOPE_DEV partial loads (100% GL2-coherent, 0 global_inv).
    uint16_t* sh_ap = reinterpret_cast<uint16_t*>(sh_x);
    uint8_t* sh_rc = reinterpret_cast<uint8_t*>(sh_x + 320), *sh_ok = reinterpret_cast<uint8_t*>(sh_x + 360);
    for (int p = tid, tot_p = eff * topk; p < tot_p; p += 128) { const int e = top_ids[p]; sh_ok[p] = (e >= 0 && e < E && w2_codes_ptrs[e] != 0) ? 1u : 0u; }
    w16m_lds_barrier();
    for (int r = tid; r < eff; r += 128) {
        int c = 0; const int rb0 = r * topk;
        for (int k = 0; k < topk; ++k) if (sh_ok[rb0 + k]) sh_ap[rb0 + c++] = static_cast<uint16_t>(rb0 + k);
        sh_rc[r] = static_cast<uint8_t>(c);
    }
    w16m_lds_barrier();
    auto ld_p = [&](int64_t idx) -> float { return w16m_ld_part(partial_f32, idx); };
    for (int rb = bx * 16; rb < N; rb += r_step)
        for (int idx = tid; idx < eff * 16; idx += 128) {
            const int r = idx >> 4, col = rb + (idx & 15);
            if (col >= N) continue;
            const int rc = static_cast<int>(sh_rc[r]); const uint16_t* rp = sh_ap + r * topk;
            float sum = 0.0f;
            if (split_k == 1) {
                int i = 0;
                for (; i + 4 <= rc; i += 4)
                    sum += (ld_p(static_cast<int64_t>(rp[i]) * N + col) + ld_p(static_cast<int64_t>(rp[i + 1]) * N + col))
                         + (ld_p(static_cast<int64_t>(rp[i + 2]) * N + col) + ld_p(static_cast<int64_t>(rp[i + 3]) * N + col));
                if (i + 2 <= rc) { sum += ld_p(static_cast<int64_t>(rp[i]) * N + col) + ld_p(static_cast<int64_t>(rp[i + 1]) * N + col); i += 2; }
                if (i < rc) sum += ld_p(static_cast<int64_t>(rp[i]) * N + col);
            } else if (split_k == 2) {
                int i = 0;
                for (; i + 2 <= rc; i += 2) {
                    const int64_t p0 = static_cast<int64_t>(rp[i]) * 2, p1 = static_cast<int64_t>(rp[i + 1]) * 2;
                    sum += (ld_p(p0 * N + col) + ld_p((p0 + 1) * N + col)) + (ld_p(p1 * N + col) + ld_p((p1 + 1) * N + col));
                }
                if (i < rc) { const int64_t p0 = static_cast<int64_t>(rp[i]) * 2; sum += ld_p(p0 * N + col) + ld_p((p0 + 1) * N + col); }
            } else for (int i = 0; i < rc; ++i) for (int s = 0; s < split_k; ++s) sum += ld_p((static_cast<int64_t>(rp[i]) * split_k + s) * N + col);
            out_bf16[static_cast<int64_t>(r) * N + col] = f32_to_bf16_rn(sum);
        }
}

}  // extern "C"
