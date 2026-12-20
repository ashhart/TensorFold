// SPDX-License-Identifier: Apache-2.0 | Wave 34B gfx1201 M=2..8 i8w32 0-LDS 0-barrier R-tiled roofline GEMV & lm_head.
#include "exl3_common.hpp"

namespace {

typedef uint32_t w34_u32x4 __attribute__((ext_vector_type(4)));
typedef const uint8_t __attribute__((address_space(1)))* w34_gptr;

__device__ __forceinline__ w34_gptr w34_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return reinterpret_cast<w34_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
__device__ __forceinline__ uint4 w34_nt_u4_g(w34_gptr base, uint32_t boff) {
    const w34_u32x4 v = __builtin_nontemporal_load(
        reinterpret_cast<const w34_u32x4 __attribute__((address_space(1)))*>(base + boff));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ w34_u32x4 w34_ld_u4_g(w34_gptr base, uint32_t boff) {
    return *reinterpret_cast<const w34_u32x4 __attribute__((address_space(1)))*>(base + boff);
}
__device__ __forceinline__ float w34_ld_f32_g(w34_gptr base, uint32_t boff) {
    return *reinterpret_cast<const float __attribute__((address_space(1)))*>(base + boff);
}
// L1-cached f16 scale load (never sub-16B NT on gfx1201!).
__device__ __forceinline__ float w34_ld_f16_g(w34_gptr base, uint32_t boff) {
    const uint16_t h = *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(base + boff);
    return __half2float(__builtin_bit_cast(__half, h));
}
template <int CTRL>
__device__ __forceinline__ float w34_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w34_perm16_lo8(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0x33221100u, 0x77665544u, false, false)));
}
__device__ __forceinline__ float w34_perm16_hi8(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0xbbaa9988u, 0xffeeddccu, false, false)));
}
// Zero-ds_bpermute 16-lane half-wave reduction via DPP + permlane16.
__device__ __forceinline__ float w34_sub16_sum(float v) {
    v += w34_dpp_f<0xb1>(v);
    v += w34_dpp_f<0x4e>(v);
    int vi = static_cast<int>(__float_as_uint(v));
    v += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xba98fedcu, false, false)));
    vi = static_cast<int>(__float_as_uint(v));
    return v + __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, 0xfedcba98u, 0x76543210u, false, false)));
}
__device__ __forceinline__ int w34_eff_rows(const int32_t* d_actual_rows, const int32_t* d_skip_flag, int rows) {
    if (d_skip_flag != nullptr &&
        __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return 0;
    if (d_actual_rows == nullptr) return rows;
    const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < rows) ? ar : rows;
}
__device__ __forceinline__ void w34_store_y(void* y, int y_dtype, int m, int N, int n, float v) {
    if (y_dtype == 2) static_cast<float*>(y)[static_cast<int64_t>(m) * N + n] = v;
    else if (y_dtype == 1) static_cast<uint16_t*>(y)[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(v);
    else {
        const int st = (y_dtype == 3) ? N : y_dtype;
        uint16_t* dst = static_cast<uint16_t*>(y) + static_cast<int64_t>(m) * st + n;
        *dst = f32_to_bf16_rn(bf16_to_f32(*dst) + bf16r(v));
    }
}
__device__ __forceinline__ void w34_st_part(float* partials, int64_t idx, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(partials + idx), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float w34_ld_part(const float* partials, int64_t idx) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(partials + idx),
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

// Dot 16 int8 elements across R rows of W against MAX_M rows of X (HI=0: lo8, HI=1: hi8, HI=-1: direct scale).
template <int R, int MAX_M, int ACC_M, int HI>
__device__ __forceinline__ void w34_dot_step(
    const uint4 (&wv)[R], const float (&ws_in)[R], const w34_gptr (&xm)[MAX_M],
    uint32_t x_boff, const float (&xs_in)[MAX_M], float (&acc)[R][ACC_M]) {
    float wsc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if constexpr (HI == 0) wsc[r] = w34_perm16_lo8(ws_in[r]);
        else if constexpr (HI == 1) wsc[r] = w34_perm16_hi8(ws_in[r]);
        else wsc[r] = ws_in[r];
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        const w34_u32x4 xv = w34_ld_u4_g(xm[m], x_boff);
        const float xsm = (HI == 0) ? w34_perm16_lo8(xs_in[m]) : ((HI == 1) ? w34_perm16_hi8(xs_in[m]) : xs_in[m]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv[r].x), true, static_cast<int>(xv[0]), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv[r].y), true, static_cast<int>(xv[1]), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv[r].z), true, static_cast<int>(xv[2]), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv[r].w), true, static_cast<int>(xv[3]), d, false);
            acc[r][m] = fmaf(wsc[r] * xsm, static_cast<float>(d), acc[r][m]);
        }
    }
}

// 0-LDS 0-barrier 16-lane-per-row R-tiled pipelined i8w32 GEMV loop (256B NT W bursts, 32B/64B coalesced scales).
template <int R, int MAX_M, int ACC_M>
__device__ __forceinline__ void w34_rtiled_loop(
    w34_gptr w_base, w34_gptr ws_base, const uint32_t (&w_row_b)[R], const uint32_t (&ws_row_b)[R],
    const int8_t* x_i8, const float* x_sc, int sub, int K, int ng, int g_beg, int g_end, int rows, float (&acc)[R][ACC_M]) {
    w34_gptr xm[MAX_M], sm[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        const int mr = (m < rows) ? m : 0;
        xm[m] = w34_sgpr_ptr(x_i8 + static_cast<int64_t>(mr) * K);
        sm[m] = w34_sgpr_ptr(x_sc + static_cast<int64_t>(mr) * ng);
    }
    uint32_t x_off = static_cast<uint32_t>((g_beg * 2 + sub) * 16);
    uint32_t s_off = static_cast<uint32_t>((g_beg + sub) * 4);
    uint32_t w_off[R], ws_off[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        w_off[r] = w_row_b[r] + x_off;
        ws_off[r] = ws_row_b[r] + static_cast<uint32_t>((g_beg + sub) * 2);
    }
    int g = g_beg;
    // Main 16-group (512B/row) software-pipelined loop: 1 ws & 1 x_sc load shared across 2x 256B W NT bursts!
    if (g + 16 <= g_end) {
        uint4 wv[R], nwv[R];
        float ws_raw[R], nws_raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = w34_nt_u4_g(w_base, w_off[r]);
            ws_raw[r] = w34_ld_f16_g(ws_base, ws_off[r]);
        }
        for (; g + 32 <= g_end; g += 16) {
            float xs_raw[MAX_M];
#pragma unroll
            for (int r = 0; r < R; ++r) nwv[r] = w34_nt_u4_g(w_base, w_off[r] + 256u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xs_raw[m] = w34_ld_f32_g(sm[m], s_off);
            w34_dot_step<R, MAX_M, ACC_M, 0>(wv, ws_raw, xm, x_off, xs_raw, acc);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w_off[r] += 512u;
                ws_off[r] += 32u;
                wv[r] = w34_nt_u4_g(w_base, w_off[r]);
                nws_raw[r] = w34_ld_f16_g(ws_base, ws_off[r]);
            }
            w34_dot_step<R, MAX_M, ACC_M, 1>(nwv, ws_raw, xm, x_off + 256u, xs_raw, acc);
#pragma unroll
            for (int r = 0; r < R; ++r) ws_raw[r] = nws_raw[r];
            x_off += 512u; s_off += 64u;
        }
        float xs_raw[MAX_M];
#pragma unroll
        for (int r = 0; r < R; ++r) nwv[r] = w34_nt_u4_g(w_base, w_off[r] + 256u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) xs_raw[m] = w34_ld_f32_g(sm[m], s_off);
        w34_dot_step<R, MAX_M, ACC_M, 0>(wv, ws_raw, xm, x_off, xs_raw, acc);
        w34_dot_step<R, MAX_M, ACC_M, 1>(nwv, ws_raw, xm, x_off + 256u, xs_raw, acc);
        x_off += 512u; s_off += 64u; g += 16;
#pragma unroll
        for (int r = 0; r < R; ++r) { w_off[r] += 512u; ws_off[r] += 32u; }
    }
    // Tail for remaining <16 groups (e.g. odd Split-K slices).
    if (g < g_end) {
        const int g_sub = sub >> 1;
        uint32_t ts_off = static_cast<uint32_t>((g + g_sub) * 4);
        uint32_t tws_off[R];
#pragma unroll
        for (int r = 0; r < R; ++r) tws_off[r] = ws_row_b[r] + static_cast<uint32_t>((g + g_sub) * 2);
        for (; g + g_sub < g_end; g += 8) {
            uint4 wv[R]; float wsc[R], xsc[MAX_M];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wv[r] = w34_nt_u4_g(w_base, w_off[r]);
                wsc[r] = w34_ld_f16_g(ws_base, tws_off[r]);
                w_off[r] += 256u; tws_off[r] += 16u;
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xsc[m] = w34_ld_f32_g(sm[m], ts_off);
            w34_dot_step<R, MAX_M, ACC_M, -1>(wv, wsc, xm, x_off, xsc, acc);
            x_off += 256u; ts_off += 32u;
        }
    }
}

template <int R, int CAP_M, bool ALLOW_SK>
__device__ __forceinline__ void w34_gemv_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int rows, int N, int K, int split_k, int ks) {
    constexpr int BN = 2 * R;
    const int n_wave0 = nb_local * BN;
    if (n_wave0 >= N) return;
    const int lane = threadIdx.x, half = lane >> 4, sub = lane & 15, ng = K >> 5;
    const int g_beg = ALLOW_SK ? ((ng * ks) / split_k) : 0;
    const int g_end = ALLOW_SK ? ((ng * (ks + 1)) / split_k) : ng;
    const w34_gptr w_base = w34_sgpr_ptr(w + static_cast<int64_t>(n_wave0) * K);
    const w34_gptr ws_base = w34_sgpr_ptr(w_scales_f16 + static_cast<int64_t>(n_wave0) * ng);
    const int max_dr = (N - 1) - n_wave0;
    uint32_t w_row_b[R], ws_row_b[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int dr = min(half * R + r, max_dr);
        w_row_b[r] = static_cast<uint32_t>(dr * K);
        ws_row_b[r] = static_cast<uint32_t>(dr * ng * 2);
    }
    float acc[R][CAP_M];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < CAP_M; ++m) acc[r][m] = 0.0f;
    }
    if constexpr (CAP_M == 4) {
        if (rows == 4) w34_rtiled_loop<R, 4, 4>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, 4, acc);
        else if (rows == 3) w34_rtiled_loop<R, 3, 4>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, 3, acc);
        else if (rows == 2) w34_rtiled_loop<R, 2, 4>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, 2, acc);
        else w34_rtiled_loop<R, 1, 4>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, 1, acc);
    } else {
        if (rows >= 7) w34_rtiled_loop<R, 8, 8>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, rows, acc);
        else if (rows >= 5) w34_rtiled_loop<R, 6, 8>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, rows, acc);
        else w34_rtiled_loop<R, 4, 8>(w_base, ws_base, w_row_b, ws_row_b, x_i8, x_sc_g32, sub, K, ng, g_beg, g_end, rows, acc);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < CAP_M; ++m) if (m < rows) acc[r][m] = w34_sub16_sum(acc[r][m]);
    }
    if (!ALLOW_SK || split_k == 1) {
        if (sub == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int n = n_wave0 + half * R + r;
                if (n < N) {
#pragma unroll
                    for (int m = 0; m < CAP_M; ++m) if (m < rows) w34_store_y(y, y_dtype, m, N, n, acc[r][m]);
                }
            }
        }
        return;
    }
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int lr = half * R + r;
            if (n_wave0 + lr < N) {
#pragma unroll
                for (int m = 0; m < CAP_M; ++m) if (m < rows) {
                    w34_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * rows + m) * BN + lr, acc[r][m]);
                }
            }
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    const uint32_t prev = (lane == 0) ? __hip_atomic_fetch_add(&done_cnt[bi_done], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) : 0u;
    if (__builtin_amdgcn_readfirstlane(prev) != static_cast<uint32_t>(split_k - 1)) return;
    if (lane == 0) __hip_atomic_store(&done_cnt[bi_done], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int lr = half * R + r, n = n_wave0 + lr;
            if (n < N) {
#pragma unroll
                for (int m = 0; m < CAP_M; ++m) if (m < rows) {
                    float sum = 0.0f;
                    for (int s = 0; s < split_k; ++s) {
                        sum += w34_ld_part(partials, ((static_cast<int64_t>(bi_done) * split_k + s) * rows + m) * BN + lr);
                    }
                    w34_store_y(y, y_dtype, m, N, n, sum);
                }
            }
        }
    }
}

__device__ __forceinline__ void w34_pick4(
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

// Kernel 1: Wave 34B M=1..4 i8w32 GEMV (32T, BN=4, R=2, 0B LDS, 0 barriers, 0 bperm, compact I-cache).
__global__ void __launch_bounds__(32) tf_ml5_w34_i8w32_gemv_m4_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w34_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 4) return;
    w34_gemv_body<2, 4, true>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype,
                              static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.x), eff, N, K, split_k, static_cast<int>(blockIdx.y));
}

// Kernel 2: Wave 34B fused 2/3/4-way M=1..4 i8w32 GEMV (32T, BN=4, R=2, 0B LDS, 0 barriers, 0 bperm).
__global__ void __launch_bounds__(32) tf_ml5_w34_i8w32_multi4_m4_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), eff = w34_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > 4) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    w34_pick4(bi, nb0, nb1, nb2, nb3, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3, w, ws, y, nb, nbp);
    w34_gemv_body<2, 4, true>(w, ws, x_i8, x_sc_g32, y, partials, done_cnt, 1, nb, bi, eff, nbp * 4, K, split_k, static_cast<int>(blockIdx.y));
}

// Kernel 3: Wave 34B M=5..8 (adaptive eff<=4) i8w32 GEMV (32T, BN=4, R=2, 0B LDS, 0 barriers, 0 bperm).
__global__ void __launch_bounds__(32) tf_ml5_w34_i8w32_gemv_m8_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w34_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 8) return;
    w34_gemv_body<2, 8, true>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype,
                              static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.x), eff, N, K, split_k, static_cast<int>(blockIdx.y));
}

// Kernel 4: Wave 34B fused 2/3/4-way M=5..8 i8w32 GEMV (32T, BN=4, R=2, 0B LDS, 0 barriers, 0 bperm).
__global__ void __launch_bounds__(32) tf_ml5_w34_i8w32_multi4_m8_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), eff = w34_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > 8) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    w34_pick4(bi, nb0, nb1, nb2, nb3, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3, w, ws, y, nb, nbp);
    w34_gemv_body<2, 8, true>(w, ws, x_i8, x_sc_g32, y, partials, done_cnt, 1, nb, bi, eff, nbp * 4, K, split_k, static_cast<int>(blockIdx.y));
}

// Kernel 5: Wave 34B M=5..8 (adaptive eff<=4) lm_head i8w32 GEMV (32T, BN=8, R=4, 0B LDS, 0 barriers, 0 Split-K).
__global__ void __launch_bounds__(32) tf_ml5_w34_lm_head_i8w32_m8_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int eff = w34_eff_rows(d_actual_rows, d_skip_flag, rows);
    if (eff <= 0 || eff > 8) return;
    w34_gemv_body<4, 8, false>(w, w_scales_f16, x_i8, x_sc_g32, y, nullptr, nullptr, y_dtype,
                               static_cast<int>(blockIdx.x), 0, eff, N, K, 1, 0);
}

}  // extern "C"
