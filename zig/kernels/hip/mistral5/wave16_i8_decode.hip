// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 20B/21B/22B: hybrid M<=4 (32T) + M=5..8 (128T-LDS) i8w32.
#include "exl3_common.hpp"

namespace {
typedef uint32_t w16i_u32x4 __attribute__((ext_vector_type(4)));
typedef const uint8_t __attribute__((address_space(1)))* w16i_gptr;

__device__ __forceinline__ uint4 w16i_nt_u4(const void* p) { const w16i_u32x4 v = __builtin_nontemporal_load(gl(reinterpret_cast<const w16i_u32x4*>(p))); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint4 w16i_nt_u4_g(w16i_gptr p) { const w16i_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w16i_u32x4 __attribute__((address_space(1)))*>(p)); return make_uint4(v[0], v[1], v[2], v[3]); }
// L1-cached scale load (sub-16B NT loads bypass L1 on gfx1201 and throttle BW).
__device__ __forceinline__ uint16_t w16i_ld_u16(const uint16_t* p) { return *gl(p); }
__device__ __forceinline__ uint16_t w16i_ld_u16_g(w16i_gptr p) { return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(p); }
__device__ __forceinline__ float w16i_f16_to_f32(uint16_t u) { return __half2float(__builtin_bit_cast(__half, u)); }
__device__ __forceinline__ w16i_gptr w16i_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32)));
    return reinterpret_cast<w16i_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
template <int CTRL> __device__ __forceinline__ float w16i_dpp_f(float v) { return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false)); }
__device__ __forceinline__ float w16i_perm16_f(float v, uint32_t s0, uint32_t s1) { const int vi = static_cast<int>(__float_as_uint(v)); return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false))); }
__device__ __forceinline__ float w16i_permx16_f(float v) { const int vi = static_cast<int>(__float_as_uint(v)); return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false))); }
__device__ __forceinline__ float w16i_sub8_sum(float v) { v += w16i_dpp_f<0xb1>(v); v += w16i_dpp_f<0x4e>(v); return v + w16i_perm16_f(v, 0x32107654u, 0xba98fedcu); }
__device__ __forceinline__ float w16i_wave32_sum(float v) { v = w16i_sub8_sum(v); v += w16i_perm16_f(v, 0xfedcba98u, 0x76543210u); return v + w16i_permx16_f(v); }
__device__ __forceinline__ float w16i_wave_max(float v) {
    v = fmaxf(v, w16i_dpp_f<0xb1>(v)); v = fmaxf(v, w16i_dpp_f<0x4e>(v));
    v = fmaxf(v, w16i_perm16_f(v, 0x32107654u, 0xba98fedcu)); v = fmaxf(v, w16i_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w16i_permx16_f(v));
}
__device__ __forceinline__ float w16i_clamped_relu2(float x, float cs, float ics) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (cs > 0.0f) { const float e = __expf(-2.0f * (x * ics)); v = cs * (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e); }
    v = bf16r(v);
    return (v > 0.0f) ? bf16r(v * v) : 0.0f;
}
__device__ __forceinline__ void w16i_quant_store_g32(
    float v, int m, int n0, int lane, int N, int nb, int8_t* out_xq, float* out_xsc) {
    const float amax = w16i_wave_max(v);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
    if (n0 + lane < N) out_xq[static_cast<int64_t>(m) * N + n0 + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
    if (lane == 0) out_xsc[static_cast<int64_t>(m) * (N >> 5) + nb] = sc;
}
__device__ __forceinline__ void w16i_lds_barrier() { asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); }
// y_dtype: 1=BF16 overwrite, 2=FP32 overwrite, 3=BF16 add_dst (stride N), >=4=BF16 add_dst (stride y_dtype).
__device__ __forceinline__ void w16i_store_y(void* y, int y_dtype, int m, int N, int n, float v) {
    if (y_dtype == 2) static_cast<float*>(y)[static_cast<int64_t>(m) * N + n] = v;
    else if (y_dtype == 1) static_cast<uint16_t*>(y)[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(v);
    else { const int st = (y_dtype == 3) ? N : y_dtype; uint16_t* dst = static_cast<uint16_t*>(y) + static_cast<int64_t>(m) * st + n; *dst = f32_to_bf16_rn(bf16_to_f32(*dst) + bf16r(v)); }
}
__device__ __forceinline__ void w16i_st_part(float* partials, int64_t idx, float v) { __hip_atomic_store(reinterpret_cast<uint32_t*>(partials + idx), __float_as_uint(v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ float w16i_ld_part(const float* partials, int64_t idx) { return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(partials + idx), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); }
__device__ __forceinline__ int w16i_eff_rows(const int32_t* d_actual_rows, const int32_t* d_skip_flag, int rows) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return 0;
    if (d_actual_rows == nullptr) return rows;
    const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < rows) ? ar : rows;
}

// Branchless L0-cached M=1..8 sudot4 dot16 using uniform SGPR global row bases + 32-bit byte offsets.
template <int MAX_M, int ACC_N = 4>
__device__ __forceinline__ void w16i_dot16_sgpr(
    uint4 wv, float wsc, const w16i_gptr (&xm)[MAX_M], const w16i_gptr (&sm)[MAX_M], w16i_gptr s_base,
    uint32_t s_row_b, int rows, uint32_t x_boff, uint32_t s_boff, float (&acc)[ACC_N]) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        const w16i_u32x4 xv = *reinterpret_cast<const w16i_u32x4 __attribute__((address_space(1)))*>(xm[m] + x_boff);
        const float xsc = (MAX_M <= 4)
            ? *reinterpret_cast<const float __attribute__((address_space(1)))*>(sm[m] + s_boff)
            : *reinterpret_cast<const float __attribute__((address_space(1)))*>(
                  s_base + (s_boff + static_cast<uint32_t>((m < rows) ? m : 0) * s_row_b));
        int d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.x), true, static_cast<int>(xv[0]), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.y), true, static_cast<int>(xv[1]), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.z), true, static_cast<int>(xv[2]), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.w), true, static_cast<int>(xv[3]), d, false);
        acc[m] = fmaf(wsc * xsc, static_cast<float>(d), acc[m]);
        if constexpr (MAX_M > 4) if ((m & 3) == 3) __builtin_amdgcn_sched_barrier(0);
    }
}

// Wave 20B/28A/43B 32T (BN=4: SUB_LANES=8; BN=1: SUB_LANES=32, 512B NT bursts + SGPR w/ws bases) M=1..8 i8w32 GEMV.
template <int MAX_M, int SUB_LANES = 8, int ACC_N = 4>
__device__ __forceinline__ void w16i_m4_loop(
    const uint4* w4, const uint16_t* ws, const int8_t* x_i8, const float* x_sc,
    int sub, int K, int ng, int g_beg, int g_end, int rows, float (&acc)[ACC_N]) {
    constexpr int G_STEP = SUB_LANES >> 1;
    constexpr uint32_t X_STEP_B = static_cast<uint32_t>(SUB_LANES) * 16u;
    constexpr uint32_t S_STEP_B = static_cast<uint32_t>(G_STEP) * 4u;
    const int g_sub = sub >> 1;
    w16i_gptr xm[MAX_M];
    w16i_gptr sm[MAX_M];
    const w16i_gptr s_base = (MAX_M > 4) ? w16i_sgpr_ptr(x_sc) : nullptr;
    const uint32_t s_row_b = static_cast<uint32_t>(ng) * 4u;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        const int mr = (m < rows) ? m : 0;
        xm[m] = w16i_sgpr_ptr(x_i8 + static_cast<int64_t>(mr) * K);
        sm[m] = (MAX_M <= 4) ? w16i_sgpr_ptr(x_sc + static_cast<int64_t>(mr) * ng) : nullptr;
    }
    const w16i_gptr w_base = (SUB_LANES == 32) ? w16i_sgpr_ptr(w4) : nullptr;
    const w16i_gptr ws_base = (SUB_LANES == 32) ? w16i_sgpr_ptr(ws) : nullptr;
    const uint4* wp = w4 + g_beg * 2 + sub;
    const uint16_t* wsp = ws + g_beg + g_sub;
    uint32_t x_boff = static_cast<uint32_t>((g_beg * 2 + sub) * 16);
    uint32_t s_boff = static_cast<uint32_t>((g_beg + g_sub) * 4);
    auto ld_w = [&](int step_off, const uint4* p) -> uint4 {
        if constexpr (SUB_LANES == 32) return w16i_nt_u4_g(w_base + x_boff + static_cast<uint32_t>(step_off) * X_STEP_B);
        else return w16i_nt_u4(p + step_off * SUB_LANES);
    };
    auto ld_ws = [&](int step_off, const uint16_t* p) -> uint16_t {
        if constexpr (SUB_LANES == 32) return w16i_ld_u16_g(ws_base + (s_boff >> 1) + static_cast<uint32_t>(step_off) * (G_STEP * 2u));
        else return w16i_ld_u16(p + step_off * G_STEP);
    };
    int g = g_beg;
    if (g + 2 * G_STEP <= g_end) {
        uint4 wv0 = ld_w(0, wp), wv1 = ld_w(1, wp);
        uint16_t h0 = ld_ws(0, wsp), h1 = ld_ws(1, wsp);
        wp += 2 * SUB_LANES; wsp += 2 * G_STEP; g += 2 * G_STEP;
        for (; g + 2 * G_STEP <= g_end; g += 2 * G_STEP) {
            const uint32_t nx_off = x_boff + 2u * X_STEP_B, ns_off = s_boff + 2u * S_STEP_B;
            const uint4 nwv0 = (SUB_LANES == 32) ? w16i_nt_u4_g(w_base + nx_off) : w16i_nt_u4(wp);
            const uint4 nwv1 = (SUB_LANES == 32) ? w16i_nt_u4_g(w_base + nx_off + X_STEP_B) : w16i_nt_u4(wp + SUB_LANES);
            const uint16_t nh0 = (SUB_LANES == 32) ? w16i_ld_u16_g(ws_base + (ns_off >> 1)) : w16i_ld_u16(wsp);
            const uint16_t nh1 = (SUB_LANES == 32) ? w16i_ld_u16_g(ws_base + (ns_off >> 1) + G_STEP * 2u) : w16i_ld_u16(wsp + G_STEP);
            w16i_dot16_sgpr<MAX_M, ACC_N>(wv0, w16i_f16_to_f32(h0), xm, sm, s_base, s_row_b, rows, x_boff, s_boff, acc);
            w16i_dot16_sgpr<MAX_M, ACC_N>(wv1, w16i_f16_to_f32(h1), xm, sm, s_base, s_row_b, rows, x_boff + X_STEP_B, s_boff + S_STEP_B, acc);
            wv0 = nwv0; wv1 = nwv1; h0 = nh0; h1 = nh1;
            wp += 2 * SUB_LANES; wsp += 2 * G_STEP; x_boff = nx_off; s_boff = ns_off;
        }
        w16i_dot16_sgpr<MAX_M, ACC_N>(wv0, w16i_f16_to_f32(h0), xm, sm, s_base, s_row_b, rows, x_boff, s_boff, acc);
        w16i_dot16_sgpr<MAX_M, ACC_N>(wv1, w16i_f16_to_f32(h1), xm, sm, s_base, s_row_b, rows, x_boff + X_STEP_B, s_boff + S_STEP_B, acc);
        x_boff += 2u * X_STEP_B; s_boff += 2u * S_STEP_B;
    }
    for (; g + G_STEP <= g_end; g += G_STEP) {
        w16i_dot16_sgpr<MAX_M, ACC_N>(ld_w(0, wp), w16i_f16_to_f32(ld_ws(0, wsp)), xm, sm, s_base, s_row_b, rows, x_boff, s_boff, acc);
        wp += SUB_LANES; wsp += G_STEP; x_boff += X_STEP_B; s_boff += S_STEP_B;
    }
    if (g + g_sub < g_end) {
        w16i_dot16_sgpr<MAX_M, ACC_N>(ld_w(0, wp), w16i_f16_to_f32(ld_ws(0, wsp)), xm, sm, s_base, s_row_b, rows, x_boff, s_boff, acc);
    }
}

template <int SUB_LANES = 8>
__device__ __forceinline__ void w16i_m4_dispatch(
    const uint4* w4, const uint16_t* ws, const int8_t* x_i8, const float* x_sc,
    int sub, int K, int ng, int g_beg, int g_end, int rows, float (&acc)[4]) {
    if (rows == 1) w16i_m4_loop<1, SUB_LANES, 4>(w4, ws, x_i8, x_sc, sub, K, ng, g_beg, g_end, 1, acc);
    else if (rows == 2) w16i_m4_loop<2, SUB_LANES, 4>(w4, ws, x_i8, x_sc, sub, K, ng, g_beg, g_end, 2, acc);
    else if (rows == 3) w16i_m4_loop<3, SUB_LANES, 4>(w4, ws, x_i8, x_sc, sub, K, ng, g_beg, g_end, 3, acc);
    else w16i_m4_loop<4, SUB_LANES, 4>(w4, ws, x_i8, x_sc, sub, K, ng, g_beg, g_end, rows, acc);
}
// M=1..8 BN=1 (SUB_LANES=32) dispatch: bit-identical M<=4 fast path + 0B LDS 512B NT M=5..6 / M=7..8.
__device__ __forceinline__ void w16i_m8_bn1_dispatch(
    const uint4* w4, const uint16_t* ws, const int8_t* x_i8, const float* x_sc,
    int lane, int K, int ng, int g_beg, int g_end, int rows, float (&acc)[8]) {
    if (rows <= 4) {
        float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        w16i_m4_dispatch<32>(w4, ws, x_i8, x_sc, lane, K, ng, g_beg, g_end, rows, a4);
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[m] = a4[m];
    } else if (rows <= 6) {
        w16i_m4_loop<6, 32, 8>(w4, ws, x_i8, x_sc, lane, K, ng, g_beg, g_end, rows, acc);
    } else {
        w16i_m4_loop<8, 32, 8>(w4, ws, x_i8, x_sc, lane, K, ng, g_beg, g_end, rows, acc);
    }
}
template <int SUB_LANES = 8>
__device__ __forceinline__ void w16i_m4_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int rows, int N, int K, int split_k, int ks) {
    constexpr int BN = 32 / SUB_LANES;
    const int lane = threadIdx.x, row_in_wave = (SUB_LANES == 32) ? 0 : (lane >> 3), sub = (SUB_LANES == 32) ? lane : (lane & 7);
    const int n = nb_local * BN + row_in_wave, ng = K >> 5;
    const int g_beg = (ng * ks) / split_k, g_end = (ng * (ks + 1)) / split_k;
    const uint4* w4 = (n < N) ? reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K) : nullptr;
    const uint16_t* ws = (n < N) ? (w_scales_f16 + static_cast<int64_t>(n) * ng) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (n < N) {
        w16i_m4_dispatch<SUB_LANES>(w4, ws, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, rows, acc);
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m < rows) acc[m] = (SUB_LANES == 32) ? w16i_wave32_sum(acc[m]) : w16i_sub8_sum(acc[m]);
    }
    if (split_k == 1) {
        if (n < N && sub == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m < rows) w16i_store_y(y, y_dtype, m, N, n, acc[m]);
        }
        return;
    }
    if (n < N && sub == 0) {
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m < rows) w16i_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * rows + m) * BN + row_in_wave, acc[m]);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    const uint32_t prev = (lane == 0) ? __hip_atomic_fetch_add(&done_cnt[bi_done], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) : 0u;
    if (__builtin_amdgcn_readfirstlane(prev) != static_cast<uint32_t>(split_k - 1)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (lane == 0) __hip_atomic_store(&done_cnt[bi_done], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (n < N && sub == 0) {
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m < rows) {
            float sum = 0.0f;
            for (int s = 0; s < split_k; ++s) sum += w16i_ld_part(partials, ((static_cast<int64_t>(bi_done) * split_k + s) * rows + m) * BN + row_in_wave);
            w16i_store_y(y, y_dtype, m, N, n, sum);
        }
    }
}

// Wave 43B 32T (BN=1) M=1..8 int8_w32 NT GEMV (0B LDS, 512B contiguous NT bursts, bit-identical M<=4).
__device__ __forceinline__ void w16i_m8_bn1_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int rows, int N, int K, int split_k, int ks) {
    if (rows <= 4) {
        w16i_m4_body<32>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype, nb_local, bi_done, rows, N, K, split_k, ks);
        return;
    }
    const int lane = threadIdx.x, n = nb_local, ng = K >> 5;
    const int g_beg = (split_k == 1) ? 0 : ((ng * ks) / split_k), g_end = (split_k == 1) ? ng : ((ng * (ks + 1)) / split_k);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (n < N) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
        const uint16_t* ws = w_scales_f16 + static_cast<int64_t>(n) * ng;
        if (rows <= 6) w16i_m4_loop<6, 32, 8>(w4, ws, x_i8, x_sc_g32, lane, K, ng, g_beg, g_end, rows, acc);
        else w16i_m4_loop<8, 32, 8>(w4, ws, x_i8, x_sc_g32, lane, K, ng, g_beg, g_end, rows, acc);
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < rows) acc[m] = w16i_wave32_sum(acc[m]);
    }
    if (split_k == 1) {
        if (n < N && lane == 0) {
#pragma unroll
            for (int m = 0; m < 8; ++m) if (m < rows) w16i_store_y(y, y_dtype, m, N, n, acc[m]);
        }
        return;
    }
    if (n < N && lane == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < rows) w16i_st_part(partials, (static_cast<int64_t>(bi_done) * split_k + ks) * rows + m, acc[m]);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    const uint32_t prev = (lane == 0) ? __hip_atomic_fetch_add(&done_cnt[bi_done], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) : 0u;
    if (__builtin_amdgcn_readfirstlane(prev) != static_cast<uint32_t>(split_k - 1)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (lane == 0) __hip_atomic_store(&done_cnt[bi_done], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (n < N && lane == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < rows) {
            float sum = 0.0f;
            for (int s = 0; s < split_k; ++s) sum += w16i_ld_part(partials, (static_cast<int64_t>(bi_done) * split_k + s) * rows + m);
            w16i_store_y(y, y_dtype, m, N, n, sum);
        }
    }
}

template <int MAX_M, int ACC_N>
__device__ __forceinline__ void w16i_m8_lds_cols(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, int y_dtype,
    int bi_done, int n0, int col0, int lane, int rows, int N, int K, int ng, int g_beg, int g_end, int split_k, int ks) {
#pragma nounroll
    for (int c = 0; c < 4; ++c) {
        const int lr = col0 + c, n = n0 + lr;
        if (n >= N) continue;
        float acc[ACC_N];
#pragma unroll
        for (int m = 0; m < ACC_N; ++m) acc[m] = 0.0f;
        const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
        const uint16_t* ws = w_scales_f16 + static_cast<int64_t>(n) * ng;
        if constexpr (ACC_N == 4) w16i_m4_dispatch<32>(w4, ws, x_i8, x_sc_g32, lane, K, ng, g_beg, g_end, rows, acc);
        else w16i_m4_loop<MAX_M, 32, 8>(w4, ws, x_i8, x_sc_g32, lane, K, ng, g_beg, g_end, rows, acc);
#pragma unroll
        for (int m = 0; m < ACC_N; ++m) if (m < rows) {
            const float sum = w16i_wave32_sum(acc[m]);
            if (lane == 0) {
                if (split_k == 1) w16i_store_y(y, y_dtype, m, N, n, sum);
                else w16i_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * rows + m) * 16 + lr, sum);
            }
        }
    }
}

// Wave 43B 128T (BN=16) M=1..8 int8_w32 GEMV: 4 cols/wave x 512B contiguous NT bursts, 0 K-loop LDS barriers.
__device__ __forceinline__ void w16i_m8_lds_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int rows, int N, int K, int split_k, int ks) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col0 = wave * 4, n0 = nb_local * 16;
    const int ng = K >> 5;
    const int g_beg = (split_k == 1) ? 0 : ((ng * ks) / split_k), g_end = (split_k == 1) ? ng : ((ng * (ks + 1)) / split_k);
    __shared__ uint32_t s_prev;
    if (rows <= 4) w16i_m8_lds_cols<4, 4>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, y_dtype, bi_done, n0, col0, lane, rows, N, K, ng, g_beg, g_end, split_k, ks);
    else if (rows <= 6) w16i_m8_lds_cols<6, 8>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, y_dtype, bi_done, n0, col0, lane, rows, N, K, ng, g_beg, g_end, split_k, ks);
    else w16i_m8_lds_cols<8, 8>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, y_dtype, bi_done, n0, col0, lane, rows, N, K, ng, g_beg, g_end, split_k, ks);
    if (split_k == 1) return;
    asm volatile("s_wait_storecnt 0" ::: "memory");
    w16i_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[bi_done], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w16i_lds_barrier();
    if (s_prev != static_cast<uint32_t>(split_k - 1)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0) __hip_atomic_store(&done_cnt[bi_done], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (tid < 16 && n0 + tid < N) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < rows) {
            float sum = 0.0f;
            for (int s = 0; s < split_k; ++s) sum += w16i_ld_part(partials, ((static_cast<int64_t>(bi_done) * split_k + s) * rows + m) * 16 + tid);
            w16i_store_y(y, y_dtype, m, N, n0 + tid, sum);
        }
    }
}
__device__ __forceinline__ void w16i_pick4(
    int bi, int nb0, int nb1, int nb2, int nb3,
    const int8_t* w0, const uint16_t* s0, void* y0, const int8_t* w1, const uint16_t* s1, void* y1,
    const int8_t* w2, const uint16_t* s2, void* y2, const int8_t* w3, const uint16_t* s3, void* y3,
    const int8_t*& w, const uint16_t*& ws, void*& y, int& nb, int& nbp) {
    if (bi < nb0) { w = w0; ws = s0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; w = w1; ws = s1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; w = w2; ws = s2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; w = w3; ws = s3; y = y3; nbp = nb3; }
}
}  // namespace

extern "C" {

// Wave 20B/22B M=1..4 int8_w32 GEMV (32T, BN=4, 0B LDS, skip-aware & exact d_actual_rows).
__global__ void __launch_bounds__(32) tf_ml5_w16_i8w32_gemv_m8_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 4) return;
    w16i_m4_body<8>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype, blockIdx.x, blockIdx.x, eff, N, K, split_k, blockIdx.y);
}

// Wave 20B/22B fused 3/4-way int8_w32 M=1..4 GEMV (32T, BN=4, 0B LDS, skip-aware & exact d_actual_rows).
__global__ void __launch_bounds__(32) tf_ml5_w16_i8w32_multi4_m8_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > 4) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    w16i_pick4(bi, nb0, nb1, nb2, nb3, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3, w, ws, y, nb, nbp);
    w16i_m4_body<8>(w, ws, x_i8, x_sc_g32, y, partials, done_cnt, 1, nb, bi, eff, nbp * 4, K, split_k, blockIdx.y);
}

// Wave 21B/22B M=5..8 int8_w32 GEMV (128T, BN=16, 4.5 KB LDS, adaptive d_actual_rows<=4 fast path).
__global__ void __launch_bounds__(128) tf_ml5_w16_i8w32_gemv_m8_lds_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 8) return;
    w16i_m8_lds_body(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype, blockIdx.x, blockIdx.x, eff, N, K, split_k, blockIdx.y);
}

// Wave 21B/22B fused 3/4-way int8_w32 M=5..8 GEMV (128T, BN=16, 4.5 KB LDS, adaptive d_actual_rows<=4).
__global__ void __launch_bounds__(128) tf_ml5_w16_i8w32_multi4_m8_lds_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > 8) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    w16i_pick4(bi, nb0, nb1, nb2, nb3, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3, w, ws, y, nb, nbp);
    w16i_m8_lds_body(w, ws, x_i8, x_sc_g32, y, partials, done_cnt, 1, nb, bi, eff, nbp * 16, K, split_k, blockIdx.y);
}

// Wave 26A/43B fused int8_w32 GEMV + clamped_relu2 + INT8-g32 quant (256T, BN=32, 512B NT bursts, M=1..8).
__global__ void __launch_bounds__(256) tf_ml5_w16_i8w32_gemv_relu2_q8_m8_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    int8_t* __restrict__ out_xq, float* __restrict__ out_xsc,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t split_k, float clamp_scale, float inv_clamp_scale) {
    const int eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 8) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col0 = wave * 4;
    const int nb = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y), n0 = nb * 32, ng = K >> 5;
    const int g_beg = (split_k == 1) ? 0 : ((ng * ks) / split_k), g_end = (split_k == 1) ? ng : ((ng * (ks + 1)) / split_k);
    __shared__ __align__(16) union { float q[8][32]; uint32_t prev; } smem;
#pragma nounroll
    for (int c = 0; c < 4; ++c) {
        const int cn = n0 + col0 + c;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (cn < N) {
            w16i_m8_bn1_dispatch(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(cn) * K),
                                 w_scales_f16 + static_cast<int64_t>(cn) * ng, x_i8, x_sc_g32, lane, K, ng, g_beg, g_end, eff, acc);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < eff) {
            const float sum = (cn < N) ? w16i_wave32_sum(acc[m]) : 0.0f;
            if (lane == 0) {
                if (split_k > 1) {
                    if (cn < N) w16i_st_part(partials, ((static_cast<int64_t>(nb) * split_k + ks) * eff + m) * 32 + col0 + c, sum);
                } else {
                    smem.q[m][col0 + c] = (cn < N) ? w16i_clamped_relu2(sum, clamp_scale, inv_clamp_scale) : 0.0f;
                }
            }
        }
    }
    if (split_k > 1) {
        asm volatile("s_wait_storecnt 0" ::: "memory");
        w16i_lds_barrier();
        if (tid == 0) smem.prev = __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        w16i_lds_barrier();
        if (smem.prev != static_cast<uint32_t>(split_k - 1)) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (tid == 0) __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (wave < eff) {
            float sum = 0.0f;
            if (n0 + lane < N)
                for (int s = 0; s < split_k; ++s) sum += w16i_ld_part(partials, ((static_cast<int64_t>(nb) * split_k + s) * eff + wave) * 32 + lane);
            w16i_quant_store_g32((n0 + lane < N) ? w16i_clamped_relu2(sum, clamp_scale, inv_clamp_scale) : 0.0f,
                                 wave, n0, lane, N, nb, out_xq, out_xsc);
        }
        return;
    }
    w16i_lds_barrier();
    if (wave < eff) w16i_quant_store_g32(smem.q[wave][lane], wave, n0, lane, N, nb, out_xq, out_xsc);
}

// Wave 40B/43B M=1..8 BN=1 int8_w32 GEMV + clamped_relu2 + INT8-g32 quant (32T, 0B LDS, grid=(N,1,1)).
__global__ void __launch_bounds__(32) tf_ml5_w40_i8w32_relu2_q8_m4_bn1_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    int8_t* __restrict__ out_xq, float* __restrict__ out_xsc,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t split_k, float clamp_scale, float inv_clamp_scale) {
    (void)split_k;
    const int eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows), n = static_cast<int>(blockIdx.x);
    if (eff <= 0 || eff > 8 || n >= N) return;
    const int lane = threadIdx.x, nb = n >> 5, col = n & 31, n0 = nb << 5, ng = K >> 5;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    w16i_m8_bn1_dispatch(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K),
                         w_scales_f16 + static_cast<int64_t>(n) * ng, x_i8, x_sc_g32, lane, K, ng, 0, ng, eff, acc);
#pragma unroll
    for (int m = 0; m < 8; ++m) if (m < eff) {
        const float sum = w16i_wave32_sum(acc[m]);
        if (lane == 0) w16i_st_part(partials, (static_cast<int64_t>(nb) * eff + m) * 32 + col,
                                    w16i_clamped_relu2(sum, clamp_scale, inv_clamp_scale));
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    const uint32_t prev = (lane == 0) ? __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) : 0u;
    if (__builtin_amdgcn_readfirstlane(prev) != static_cast<uint32_t>(min(32, N - n0) - 1)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (lane == 0) __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
    for (int m = 0; m < 8; ++m) if (m < eff) {
        const float v = (n0 + lane < N) ? w16i_ld_part(partials, (static_cast<int64_t>(nb) * eff + m) * 32 + lane) : 0.0f;
        w16i_quant_store_g32(v, m, n0, lane, N, nb, out_xq, out_xsc);
    }
}

// Wave 28A/43B M=1..8 BN=1 int8_w32 GEMV (32T, 1 row/wave, 0B LDS, 512B NT bursts, bit-identical M<=4).
__global__ void __launch_bounds__(32) tf_ml5_w28_i8w32_gemv_m4_bn1_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 8) return;
    w16i_m8_bn1_body(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype, blockIdx.x, blockIdx.x, eff, N, K, split_k, blockIdx.y);
}

// Wave 28A/43B fused 2/3/4-way M=1..8 BN=1 int8_w32 GEMV (32T, 1 row/wave, 0B LDS, 512B NT bursts).
__global__ void __launch_bounds__(32) tf_ml5_w28_i8w32_multi4_m4_bn1_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), eff = w16i_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > 8) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    w16i_pick4(bi, nb0, nb1, nb2, nb3, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3, w, ws, y, nb, nbp);
    w16i_m8_bn1_body(w, ws, x_i8, x_sc_g32, y, partials, done_cnt, 1, nb, bi, eff, nbp, K, split_k, blockIdx.y);
}

}  // extern "C"
