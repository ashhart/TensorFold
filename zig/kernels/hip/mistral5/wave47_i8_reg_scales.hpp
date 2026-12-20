// SPDX-License-Identifier: Apache-2.0 | Wave 47A reg-scale DB X+W LDS i8w32 WMMA body (gemm_m32 & relu2_m32).
#pragma once
namespace {
typedef uint32_t w47_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t w47_u32x2 __attribute__((ext_vector_type(2)));
typedef float w47_f32x4 __attribute__((ext_vector_type(4)));
typedef float w47_f32x2 __attribute__((ext_vector_type(2)));
typedef const uint8_t __attribute__((address_space(1)))* w47_gptr;

// Safe unsigned-widened readfirstlane SGPR base pointer (prevents 32-to-64 sign extension).
__device__ __forceinline__ w47_gptr w47_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return reinterpret_cast<w47_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
__device__ __forceinline__ w47_u32x4 w47_nt_v4_b(w47_gptr b, uint32_t o) {
    return __builtin_nontemporal_load(reinterpret_cast<const w47_u32x4 __attribute__((address_space(1)))*>(b + o));
}
__device__ __forceinline__ w47_u32x4 w47_ld_v4_b(w47_gptr b, uint32_t o) {
    return *reinterpret_cast<const w47_u32x4 __attribute__((address_space(1)))*>(b + o);
}
__device__ __forceinline__ uint2 w47_ld_u2_b(w47_gptr b, uint32_t o) {
    const w47_u32x2 v = *reinterpret_cast<const w47_u32x2 __attribute__((address_space(1)))*>(b + o);
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint32_t w47_ld_u32_b(w47_gptr b, uint32_t o) {
    return *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(b + o);
}
__device__ __forceinline__ uint16_t w47_ld_u16_b(w47_gptr b, uint32_t o) {
    return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(b + o);
}
__device__ __forceinline__ float4 w47_ld_f4_b(w47_gptr b, uint32_t o) {
    const w47_f32x4 v = *reinterpret_cast<const w47_f32x4 __attribute__((address_space(1)))*>(b + o);
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float2 w47_ld_f2_b(w47_gptr b, uint32_t o) {
    const w47_f32x2 v = *reinterpret_cast<const w47_f32x2 __attribute__((address_space(1)))*>(b + o);
    return make_float2(v[0], v[1]);
}
__device__ __forceinline__ float w47_ld_f32_b(w47_gptr b, uint32_t o) {
    return *reinterpret_cast<const float __attribute__((address_space(1)))*>(b + o);
}
__device__ __forceinline__ void w47_lds_barrier() {
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ void w47_st_part(float* partials, int64_t idx, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(partials + idx), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float w47_ld_part(const float* partials, int64_t idx) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(partials + idx),
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}
__device__ __forceinline__ f32x8 w47_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w47_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w47_wmma_i8(i32x2 a, i32x2 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
// Commutative g32 swizzle: 0 swap8, 0 bank conflicts, 1x ds_load_b128/ds_store_b128 per 32-byte g32 group.
__device__ __forceinline__ void w47_st128_swz(void* base, int row, int kl, w47_u32x4 v) {
    *reinterpret_cast<w47_u32x4*>(static_cast<uint8_t*>(base) + row * 128 + (kl ^ (row & 7)) * 16) = v;
}
__device__ __forceinline__ w47_u32x4 w47_ld128_swz(const void* base, int row, int kl) {
    return *reinterpret_cast<const w47_u32x4*>(static_cast<const uint8_t*>(base) + row * 128 + (kl ^ (row & 7)) * 16);
}
__device__ __forceinline__ float w47_bcast16(uint32_t xu, uint32_t sel) {
    uint32_t out;
    asm("v_permlane16_b32 %0, %1, %2, %2" : "=v"(out) : "v"(xu), "s"(sel));
    return __uint_as_float(out);
}
// Zero-v_fma_mix register-scale accumulation: 1x v_cvt_f32_f16 + 0-copy permlane16 xsc + 4x dual_mul + 4x dual_fmac.
__device__ __forceinline__ void w47_acc_reg(f32x8& acc, i32x8 t, float xs_lane, uint16_t ws_h16) {
    float wsc = __half2float(__builtin_bit_cast(__half, ws_h16));
    asm volatile("" : "+v"(wsc));
    const uint32_t xu = __float_as_uint(xs_lane);
    const float s0 = w47_bcast16(xu, 0x00000000u) * wsc, s1 = w47_bcast16(xu, 0x11111111u) * wsc;
    acc[0] = fmaf(static_cast<float>(t[0]), s0, acc[0]); acc[1] = fmaf(static_cast<float>(t[1]), s1, acc[1]);
    const float s2 = w47_bcast16(xu, 0x22222222u) * wsc, s3 = w47_bcast16(xu, 0x33333333u) * wsc;
    acc[2] = fmaf(static_cast<float>(t[2]), s2, acc[2]); acc[3] = fmaf(static_cast<float>(t[3]), s3, acc[3]);
    const float s4 = w47_bcast16(xu, 0x44444444u) * wsc, s5 = w47_bcast16(xu, 0x55555555u) * wsc;
    acc[4] = fmaf(static_cast<float>(t[4]), s4, acc[4]); acc[5] = fmaf(static_cast<float>(t[5]), s5, acc[5]);
    const float s6 = w47_bcast16(xu, 0x66666666u) * wsc, s7 = w47_bcast16(xu, 0x77777777u) * wsc;
    acc[6] = fmaf(static_cast<float>(t[6]), s6, acc[6]); acc[7] = fmaf(static_cast<float>(t[7]), s7, acc[7]);
}
template <int CTRL> __device__ __forceinline__ float w47_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w47_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w47_wave_max(float v) {
    v = fmaxf(v, w47_dpp_f<0xb1>(v)); v = fmaxf(v, w47_dpp_f<0x4e>(v));
    v = fmaxf(v, w47_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w47_perm16_f(v, 0xfedcba98u, 0x76543210u));
    const int vi = static_cast<int>(__float_as_uint(v));
    return fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false))));
}
__device__ __forceinline__ uint4 w47_pack_bf16_8(const float* p) {
    const uint32_t w0 = f32_to_bf16_rn(p[0]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[1])) << 16);
    const uint32_t w1 = f32_to_bf16_rn(p[2]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[3])) << 16);
    const uint32_t w2 = f32_to_bf16_rn(p[4]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[5])) << 16);
    const uint32_t w3 = f32_to_bf16_rn(p[6]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[7])) << 16);
    return make_uint4(w0, w1, w2, w3);
}
// y_dtype: 1=BF16 overwrite, 2=FP32 overwrite, 3=BF16 add_dst (stride N), >=4=BF16 add_dst (stride y_dtype).
__device__ __forceinline__ void w47_store_y(void* y, int32_t y_dtype, int m, int N, int n, float v) {
    if (y_dtype == 2) static_cast<float*>(y)[static_cast<int64_t>(m) * N + n] = v;
    else if (y_dtype == 1) static_cast<uint16_t*>(y)[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(v);
    else {
        const int st = (y_dtype == 3) ? N : y_dtype;
        uint16_t* dst = static_cast<uint16_t*>(y) + static_cast<int64_t>(m) * st + n;
        *dst = f32_to_bf16_rn(bf16_to_f32(*dst) + bf16r(v));
    }
}
__device__ __forceinline__ int w47_eff_rows(const int32_t* d_actual_rows, int rows) {
    if (d_actual_rows == nullptr) return rows;
    const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < rows) ? ar : rows;
}
__device__ __forceinline__ void* w47_offset_y(void* y, int32_t y_dtype, int r0, int N, bool is_q8) {
    if (r0 == 0) return y;
    if (is_q8) return static_cast<int8_t*>(y) + static_cast<int64_t>(r0) * N;
    if (y_dtype == 2) return static_cast<float*>(y) + static_cast<int64_t>(r0) * N;
    const int st = (y_dtype >= 4) ? y_dtype : N;
    return static_cast<uint16_t*>(y) + static_cast<int64_t>(r0) * st;
}

// Pure DB W + DB X LDS union (0 B scale LDS): 16KiB (BN32/BM32->8w), 24KiB (BN64/BM32->10w), 12/20KiB (M16->10/12w).
template <int BN, int BM>
union __align__(16) W47TileSmem {
    struct {
        int8_t w[2][BN * 128];
        int8_t x[2][BM * 128];
    } st;
    float part[(BN / 16) * 256];
    float q[BM][BN];
    uint32_t prev;
};

// Wave 47A: Double-buffered X+W LDS (1-bar/K-step, BK=128B) + register ws/xsc + SGPR bases (0 v_fma_mix, 0 addco).
template <int BN, bool IS_M16, bool HAS_SPLITK = false, bool FUSE_RELU2_Q8 = false>
__device__ __forceinline__ void w47_i8_wmma_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ out_xsc, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int eff, int N, int K, int split_k, int ks,
    float clamp_scale = 0.0f, float inv_clamp_scale = 0.0f) {
    constexpr int BM = IS_M16 ? 16 : 32;
    constexpr int NT = (BN == 64) ? 256 : 128;
    constexpr int NX = (BN == 32 && !IS_M16) ? 2 : 1;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, lr = tid >> 3, lk = tid & 7;
    const int wn = wave >> 1, wm = IS_M16 ? 0 : (wave & 1), wk = IS_M16 ? (wave & 1) : 0;
    const int n0 = nb_local * BN, n_rem = N - 1 - n0;
    const int ng = K >> 5, nsteps = (ng + 3) >> 2;
    const int s_beg = HAS_SPLITK ? ((nsteps * ks) / split_k) : 0;
    const int s_end = HAS_SPLITK ? ((nsteps * (ks + 1)) / split_k) : nsteps;
    const int s_full = min(s_end, ng >> 2);

    // Uniform SGPR bases + 32-bit intra-tile byte offsets (eliminates all 64-bit v_add_co carry chains in K-loop).
    const w47_gptr w_base = w47_sgpr_ptr(w + static_cast<int64_t>(n0) * K);
    const w47_gptr x_base = w47_sgpr_ptr(x_i8);
    const w47_gptr ws_base = w47_sgpr_ptr(w_scales_f16 + static_cast<int64_t>(n0) * ng);
    const w47_gptr xs_base = w47_sgpr_ptr(x_sc_g32);
    const uint32_t w_off0 = static_cast<uint32_t>(min(lr, n_rem) * K + lk * 16);
    const uint32_t w_off1 = static_cast<uint32_t>(min((BN >> 1) + lr, n_rem) * K + lk * 16);
    const uint32_t x_off0 = static_cast<uint32_t>(min(lr, eff - 1) * K + lk * 16);
    const uint32_t x_off1 = (NX == 2) ? static_cast<uint32_t>(min(lr + 16, eff - 1) * K + lk * 16) : 0u;
    const int w_row_n = wn * 16 + mr, xsc_r = min(wm * 16 + 8 * h + (lane & 7), eff - 1);
    const uint32_t ws_off = static_cast<uint32_t>(min(w_row_n, n_rem) * ng) * 2u;
    const uint32_t xs_off = static_cast<uint32_t>(xsc_r * ng) * 4u;
    const bool wave_active = (IS_M16 || wm == 0 || eff > 16);

    __shared__ W47TileSmem<BN, BM> smem;
    f32x8 acc = w47_zf();

    auto ld_step_full = [&](int step, w47_u32x4 (&wv)[2], w47_u32x4 (&xv)[NX], uint2& ws_v, float4& xs_v) {
        const uint32_t kb = static_cast<uint32_t>(step) * 128u;
        wv[0] = w47_nt_v4_b(w_base, w_off0 + kb);
        wv[1] = w47_nt_v4_b(w_base, w_off1 + kb);
        if constexpr (BN == 64 && IS_M16) {
            if (lr < 16) xv[0] = w47_ld_v4_b(x_base, x_off0 + kb);
        } else {
            xv[0] = w47_ld_v4_b(x_base, x_off0 + kb);
            if constexpr (NX == 2) xv[1] = w47_ld_v4_b(x_base, x_off1 + kb);
        }
        const uint32_t g0 = static_cast<uint32_t>(step) * 4u;
        if constexpr (IS_M16) {
            const uint32_t gw = g0 + static_cast<uint32_t>(wk * 2);
            ws_v = make_uint2(w47_ld_u32_b(ws_base, ws_off + gw * 2u), 0u);
            const float2 f2 = w47_ld_f2_b(xs_base, xs_off + gw * 4u);
            xs_v = make_float4(f2.x, f2.y, 0.0f, 0.0f);
        } else {
            ws_v = w47_ld_u2_b(ws_base, ws_off + g0 * 2u);
            xs_v = w47_ld_f4_b(xs_base, xs_off + g0 * 4u);
        }
    };
    auto ld_step_tail = [&](int step, w47_u32x4 (&wv)[2], w47_u32x4 (&xv)[NX], uint2& ws_v, float4& xs_v) {
        const int ko = step * 128 + lk * 16;
        const bool k_ok = (ko < K);
        const uint32_t kb = static_cast<uint32_t>(step) * 128u;
        const w47_u32x4 z4 = {0u, 0u, 0u, 0u};
        wv[0] = k_ok ? w47_nt_v4_b(w_base, w_off0 + kb) : z4;
        wv[1] = k_ok ? w47_nt_v4_b(w_base, w_off1 + kb) : z4;
        if constexpr (BN == 64 && IS_M16) {
            if (lr < 16) xv[0] = k_ok ? w47_ld_v4_b(x_base, x_off0 + kb) : z4;
        } else {
            xv[0] = k_ok ? w47_ld_v4_b(x_base, x_off0 + kb) : z4;
            if constexpr (NX == 2) xv[1] = k_ok ? w47_ld_v4_b(x_base, x_off1 + kb) : z4;
        }
        const int g0 = step * 4 + (IS_M16 ? (wk * 2) : 0);
        const uint16_t h0 = (g0 < ng) ? w47_ld_u16_b(ws_base, ws_off + static_cast<uint32_t>(g0) * 2u) : 0u;
        const uint16_t h1 = (g0 + 1 < ng) ? w47_ld_u16_b(ws_base, ws_off + static_cast<uint32_t>(g0 + 1) * 2u) : 0u;
        const uint16_t h2 = (!IS_M16 && g0 + 2 < ng) ? w47_ld_u16_b(ws_base, ws_off + static_cast<uint32_t>(g0 + 2) * 2u) : 0u;
        const uint16_t h3 = (!IS_M16 && g0 + 3 < ng) ? w47_ld_u16_b(ws_base, ws_off + static_cast<uint32_t>(g0 + 3) * 2u) : 0u;
        ws_v = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                          static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        const float f0 = (g0 < ng) ? w47_ld_f32_b(xs_base, xs_off + static_cast<uint32_t>(g0) * 4u) : 0.0f;
        const float f1 = (g0 + 1 < ng) ? w47_ld_f32_b(xs_base, xs_off + static_cast<uint32_t>(g0 + 1) * 4u) : 0.0f;
        const float f2 = (!IS_M16 && g0 + 2 < ng) ? w47_ld_f32_b(xs_base, xs_off + static_cast<uint32_t>(g0 + 2) * 4u) : 0.0f;
        const float f3 = (!IS_M16 && g0 + 3 < ng) ? w47_ld_f32_b(xs_base, xs_off + static_cast<uint32_t>(g0 + 3) * 4u) : 0.0f;
        xs_v = make_float4(f0, f1, f2, f3);
    };
    auto st_wx = [&](int buf, const w47_u32x4 (&wv)[2], const w47_u32x4 (&xv)[NX]) {
        w47_st128_swz(smem.st.w[buf], lr, lk, wv[0]);
        w47_st128_swz(smem.st.w[buf], lr + (BN >> 1), lk, wv[1]);
        if constexpr (BN == 64 && IS_M16) {
            if (lr < 16) w47_st128_swz(smem.st.x[buf], lr, lk, xv[0]);
        } else {
            w47_st128_swz(smem.st.x[buf], lr, lk, xv[0]);
            if constexpr (NX == 2) w47_st128_swz(smem.st.x[buf], lr + 16, lk, xv[1]);
        }
    };
    auto compute_step = [&](int buf, uint2 ws_v, float4 xs_v) {
        if (!wave_active) return;
        const uint16_t wh[4] = {
            static_cast<uint16_t>(ws_v.x & 0xffffu), static_cast<uint16_t>(ws_v.x >> 16),
            static_cast<uint16_t>(ws_v.y & 0xffffu), static_cast<uint16_t>(ws_v.y >> 16),
        };
        const float xf[4] = {xs_v.x, xs_v.y, xs_v.z, xs_v.w};
        constexpr int NG_W = IS_M16 ? 2 : 4;
#pragma unroll
        for (int gi = 0; gi < NG_W; ++gi) {
            const int g_loc = IS_M16 ? (wk * 2 + gi) : gi;
            const w47_u32x4 bv = w47_ld128_swz(smem.st.w[buf], w_row_n, g_loc * 2 + h);
            const w47_u32x4 av = w47_ld128_swz(smem.st.x[buf], wm * 16 + mr, g_loc * 2 + h);
            i32x8 t = w47_wmma_i8(i32x2{static_cast<int>(av[0]), static_cast<int>(av[1])},
                                  i32x2{static_cast<int>(bv[0]), static_cast<int>(bv[1])}, w47_zi());
            t = w47_wmma_i8(i32x2{static_cast<int>(av[2]), static_cast<int>(av[3])},
                            i32x2{static_cast<int>(bv[2]), static_cast<int>(bv[3])}, t);
            w47_acc_reg(acc, t, xf[gi], wh[gi]);
        }
    };

    uint2 ws_cur = make_uint2(0u, 0u);
    float4 xs_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (s_beg < s_end) {
        w47_u32x4 wv0[2], xv0[NX];
        if (s_beg < s_full) ld_step_full(s_beg, wv0, xv0, ws_cur, xs_cur);
        else ld_step_tail(s_beg, wv0, xv0, ws_cur, xs_cur);
        st_wx(0, wv0, xv0);
    }
    w47_lds_barrier();
    int s = s_beg;
    // Hot branchless double-buffered 2-step loop (constant LDS buf 0/1, 1 barrier/K-step, 0 scale-reload branches).
#pragma nounroll
    for (; s + 2 < s_full; s += 2) {
        w47_u32x4 wv_n[2], xv_n[NX]; uint2 ws_n; float4 xs_n;
        ld_step_full(s + 1, wv_n, xv_n, ws_n, xs_n);
        compute_step(0, ws_cur, xs_cur);
        st_wx(1, wv_n, xv_n);
        w47_lds_barrier();
        ws_cur = ws_n; xs_cur = xs_n;
        ld_step_full(s + 2, wv_n, xv_n, ws_n, xs_n);
        compute_step(1, ws_cur, xs_cur);
        st_wx(0, wv_n, xv_n);
        w47_lds_barrier();
        ws_cur = ws_n; xs_cur = xs_n;
    }
    for (; s < s_end; ++s) {
        const int buf = (s - s_beg) & 1;
        w47_u32x4 wv_n[2], xv_n[NX]; uint2 ws_n = make_uint2(0u, 0u); float4 xs_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (s + 1 < s_end) {
            if (s + 1 < s_full) ld_step_full(s + 1, wv_n, xv_n, ws_n, xs_n);
            else ld_step_tail(s + 1, wv_n, xv_n, ws_n, xs_n);
        }
        compute_step(buf, ws_cur, xs_cur);
        if (s + 1 < s_end) {
            st_wx(buf ^ 1, wv_n, xv_n);
            w47_lds_barrier();
            ws_cur = ws_n; xs_cur = xs_n;
        }
    }

    if constexpr (IS_M16) {
        w47_lds_barrier();
        if (wk == 1) {
            float* dst = smem.part + wn * 256 + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = acc[e];
        }
        w47_lds_barrier();
        if (wk == 0) {
            const float* src = smem.part + wn * 256 + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += src[e];
        }
    }
    const bool is_writer = (!IS_M16 || wk == 0);
    if constexpr (HAS_SPLITK) {
        if (split_k > 1) {
            const int c = wn * 16 + mr, col = n0 + c;
            if (is_writer && col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rr = wm * 16 + 8 * h + e;
                    if (rr < eff) w47_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * BM + rr) * BN + c, acc[e]);
                }
            }
            __syncthreads();
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (tid == 0) smem.prev = __hip_atomic_fetch_add(&done_cnt[bi_done], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (smem.prev != static_cast<uint32_t>(split_k - 1)) return;
            if (tid == 0) __hip_atomic_store(&done_cnt[bi_done], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            for (int idx = tid; idx < eff * BN; idx += NT) {
                const int r = idx / BN, c_o = idx - r * BN, col_o = n0 + c_o;
                if (col_o < N) {
                    float sum = 0.0f;
                    for (int k = 0; k < split_k; ++k)
                        sum += w47_ld_part(partials, ((static_cast<int64_t>(bi_done) * split_k + k) * BM + r) * BN + c_o);
                    w47_store_y(y, y_dtype, r, N, col_o, sum);
                }
            }
            return;
        }
    }
    if constexpr (FUSE_RELU2_Q8) {
        const float cs = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(clamp_scale)));
        const float ics = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(inv_clamp_scale)));
        if constexpr (!IS_M16) w47_lds_barrier();
        if (is_writer) {
            const int c = wn * 16 + mr;
            const bool c_ok = (n0 + c < N);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = wm * 16 + 8 * h + e;
                if (rr < eff) smem.q[rr][c] = c_ok ? clamped_relu2(acc[e], cs, ics) : 0.0f;
            }
        }
        w47_lds_barrier();
        int8_t* xq = static_cast<int8_t*>(y);
        const int nb = static_cast<int>(blockIdx.x);
        for (int rr = wave; rr < eff; rr += 4) {
            const float v = smem.q[rr][lane];
            const float amax = w47_wave_max(v);
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
            if (n0 + lane < N) xq[static_cast<int64_t>(rr) * N + n0 + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
            if (lane == 0) out_xsc[static_cast<int64_t>(rr) * (N >> 5) + nb] = sc;
        }
    } else {
        // Vectorized 128B-coalesced b128 epilogue via smem.q for BF16/FP32 overwrite; scalar fallback for add_dst/tail.
        if constexpr (!IS_M16) w47_lds_barrier();
        if (is_writer) {
            const int c = wn * 16 + mr;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = wm * 16 + 8 * h + e;
                if (rr < eff) smem.q[rr][c] = acc[e];
            }
        }
        w47_lds_barrier();
        const bool vec_ok = (n0 + BN <= N) && ((N & 7) == 0);
        if (vec_ok && y_dtype == 1) {
            constexpr int T_ROW = BN >> 3;
            const int c8 = (tid & (T_ROW - 1)) * 8, rr = tid / T_ROW;
            if (rr < eff) *reinterpret_cast<uint4*>(static_cast<uint16_t*>(y) + static_cast<int64_t>(rr) * N + n0 + c8) = w47_pack_bf16_8(&smem.q[rr][c8]);
        } else if (vec_ok && y_dtype == 2) {
            constexpr int T_ROW = BN >> 2, R_STR = NT / T_ROW;
            const int c4 = (tid & (T_ROW - 1)) * 4, r0 = tid / T_ROW;
            for (int rr = r0; rr < eff; rr += R_STR)
                *reinterpret_cast<float4*>(static_cast<float*>(y) + static_cast<int64_t>(rr) * N + n0 + c4) = *reinterpret_cast<const float4*>(&smem.q[rr][c4]);
        } else {
            const int c_loc = tid & (BN - 1), r_stride = NT / BN, r_init = tid / BN, col = n0 + c_loc;
            if (col < N) {
                for (int rr = r_init; rr < eff; rr += r_stride) w47_store_y(y, y_dtype, rr, N, col, smem.q[rr][c_loc]);
            }
        }
    }
}

}  // namespace
