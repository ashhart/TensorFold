// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 28A: >=90% BW M=9..32 i8w32 WMMA (BN=32/64, coalesced scales).
#include "exl3_common.hpp"
#include "wave47_i8_reg_scales.hpp"

namespace {
typedef uint32_t w24_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t w24_u32x2 __attribute__((ext_vector_type(2)));
typedef float w24_f32x4 __attribute__((ext_vector_type(4)));
typedef float w24_f32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 w24_nt_u4(const void* p) {
    const w24_u32x4 v = __builtin_nontemporal_load(gl(reinterpret_cast<const w24_u32x4*>(p)));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint2 w24_ld_u2(const void* p) {
    const w24_u32x2 v = *gl(reinterpret_cast<const w24_u32x2*>(p));
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ float4 w24_ld_f4(const void* p) {
    const w24_f32x4 v = *gl(reinterpret_cast<const w24_f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float2 w24_ld_f2(const void* p) {
    const w24_f32x2 v = *gl(reinterpret_cast<const w24_f32x2*>(p));
    return make_float2(v[0], v[1]);
}
__device__ __forceinline__ void w24_lds_barrier() {
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ void w24_st_part(float* partials, int64_t idx, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(partials + idx), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float w24_ld_part(const float* partials, int64_t idx) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(partials + idx),
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}
__device__ __forceinline__ f32x8 w24_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w24_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w24_wmma_i8(i32x2 a, i32x2 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
// Commutative g32 swizzle: 0 swap8, 0 bank conflicts, 1x ds_load_b128 per 32-byte g32 group.
__device__ __forceinline__ void w24_st128_swz(void* base, int row, int kl, uint4 v) {
    *reinterpret_cast<uint4*>(static_cast<uint8_t*>(base) + row * 128 + (kl ^ (row & 7)) * 16) = v;
}
__device__ __forceinline__ uint4 w24_ld128_swz(const void* base, int row, int kl) {
    return *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(base) + row * 128 + (kl ^ (row & 7)) * 16);
}
__device__ __forceinline__ void w24_acc_f4(f32x8& acc, i32x8 t, const float* xsc_p, float wsc) {
    const float4 sa = *reinterpret_cast<const float4*>(xsc_p), sb = *reinterpret_cast<const float4*>(xsc_p + 4);
    acc[0] = fmaf(static_cast<float>(t[0]), sa.x * wsc, acc[0]); acc[1] = fmaf(static_cast<float>(t[1]), sa.y * wsc, acc[1]);
    acc[2] = fmaf(static_cast<float>(t[2]), sa.z * wsc, acc[2]); acc[3] = fmaf(static_cast<float>(t[3]), sa.w * wsc, acc[3]);
    acc[4] = fmaf(static_cast<float>(t[4]), sb.x * wsc, acc[4]); acc[5] = fmaf(static_cast<float>(t[5]), sb.y * wsc, acc[5]);
    acc[6] = fmaf(static_cast<float>(t[6]), sb.z * wsc, acc[6]); acc[7] = fmaf(static_cast<float>(t[7]), sb.w * wsc, acc[7]);
}
template <int CTRL> __device__ __forceinline__ float w24_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w24_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w24_wave_max(float v) {
    v = fmaxf(v, w24_dpp_f<0xb1>(v)); v = fmaxf(v, w24_dpp_f<0x4e>(v));
    v = fmaxf(v, w24_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w24_perm16_f(v, 0xfedcba98u, 0x76543210u));
    const int vi = static_cast<int>(__float_as_uint(v));
    return fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false))));
}
__device__ __forceinline__ uint4 w24_pack_bf16_8(const float* p) {
    const uint32_t w0 = f32_to_bf16_rn(p[0]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[1])) << 16);
    const uint32_t w1 = f32_to_bf16_rn(p[2]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[3])) << 16);
    const uint32_t w2 = f32_to_bf16_rn(p[4]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[5])) << 16);
    const uint32_t w3 = f32_to_bf16_rn(p[6]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[7])) << 16);
    return make_uint4(w0, w1, w2, w3);
}
// y_dtype: 1=BF16 overwrite, 2=FP32 overwrite, 3=BF16 add_dst (stride N), >=4=BF16 add_dst (stride y_dtype).
__device__ __forceinline__ void w24_store_y(void* y, int32_t y_dtype, int m, int N, int n, float v) {
    if (y_dtype == 2) static_cast<float*>(y)[static_cast<int64_t>(m) * N + n] = v;
    else if (y_dtype == 1) static_cast<uint16_t*>(y)[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(v);
    else {
        const int st = (y_dtype == 3) ? N : y_dtype;
        uint16_t* dst = static_cast<uint16_t*>(y) + static_cast<int64_t>(m) * st + n;
        *dst = f32_to_bf16_rn(bf16_to_f32(*dst) + bf16r(v));
    }
}
__device__ __forceinline__ int w24_eff_rows(const int32_t* d_actual_rows, int rows) {
    if (d_actual_rows == nullptr) return rows;
    const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < rows) ? ar : rows;
}
__device__ __forceinline__ void* w24_offset_y(void* y, int32_t y_dtype, int r0, int N, bool is_q8) {
    if (r0 == 0) return y;
    if (is_q8) return static_cast<int8_t*>(y) + static_cast<int64_t>(r0) * N;
    if (y_dtype == 2) return static_cast<float*>(y) + static_cast<int64_t>(r0) * N;
    const int st = (y_dtype >= 4) ? y_dtype : N;
    return static_cast<uint16_t*>(y) + static_cast<int64_t>(r0) * st;
}

template <int BN, int BM>
union __align__(16) W28TileSmem {
    struct {
        int8_t w[2][BN * 128];
        int8_t x[2][BM * 128];
        uint16_t ws[BN][16];
        float xsc[16][BM];
    } st;
    float part[(BN / 16) * 256];
    float q[BM][BN];
    uint32_t prev;
};

// Wave 28A double-buffered 1-bar BN=32/64 INT8 WMMA (coalesced 16-group scales, 0 execz, 0 K-loop global_inv).
template <int BN, bool IS_M16, bool HAS_SPLITK = false, bool FUSE_RELU2_Q8 = false>
__device__ __forceinline__ void w28_i8_wmma_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ out_xsc, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int eff, int N, int K, int split_k, int ks,
    float clamp_scale = 0.0f, float inv_clamp_scale = 0.0f) {
    constexpr int BM = IS_M16 ? 16 : 32;
    constexpr int NT = (BN == 64) ? 256 : 128;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = lane >> 4, mr = lane & 15;
    const int lr = tid >> 3, lk = tid & 7;
    const int wn = wave >> 1, wm = IS_M16 ? 0 : (wave & 1), wk = IS_M16 ? (wave & 1) : 0;
    const int n0 = nb_local * BN;
    const int ng = K >> 5, nsteps = (ng + 3) >> 2;
    const int s_beg = HAS_SPLITK ? ((nsteps * ks) / split_k) : 0;
    const int s_end = HAS_SPLITK ? ((nsteps * (ks + 1)) / split_k) : nsteps;
    const int s_full = min(s_end, ng >> 2);
    const int s_hot_end = (s_full >= s_beg + 8) ? (s_beg + ((s_full - 4 - s_beg) & ~3)) : s_beg;
    const int8_t* w_r0 = w + static_cast<int64_t>(min(n0 + lr, N - 1)) * K;
    const int8_t* w_r1 = w + static_cast<int64_t>(min(n0 + (BN >> 1) + lr, N - 1)) * K;
    const int8_t* x_r0 = x_i8 + static_cast<int64_t>(min(lr, eff - 1)) * K;
    const int8_t* x_r1 = (BN == 32 && !IS_M16) ? (x_i8 + static_cast<int64_t>(min(lr + 16, eff - 1)) * K) : x_r0;
    // Coalesced 16-group scale loaders: ws (4 lanes/row x 8B = 32B/row), xsc (4 or 8 lanes/row = 64B/row).
    const int ws_r = tid >> 2, ws_g = (tid & 3) * 4;
    const uint16_t* ws_row = w_scales_f16 + static_cast<int64_t>(min(n0 + ws_r, N - 1)) * ng;
    const int xs_r = (BN == 64 || IS_M16) ? (tid >> 3) : (tid >> 2);
    const int xs_g = (BN == 64 || IS_M16) ? ((tid & 7) * 2) : ((tid & 3) * 4);
    const float* xsc_row = x_sc_g32 + static_cast<int64_t>(min(xs_r, eff - 1)) * ng;
    __shared__ W28TileSmem<BN, BM> smem;
    f32x8 acc = w24_zf();

    auto ld_scales_full = [&](int g_chunk, uint2& ws_v, float4& xs_v) {
        ws_v = w24_ld_u2(ws_row + g_chunk + ws_g);
        if constexpr (BN == 64 && !IS_M16) {
            const float2 f2 = w24_ld_f2(xsc_row + g_chunk + xs_g);
            xs_v = make_float4(f2.x, f2.y, 0.0f, 0.0f);
        } else if constexpr (IS_M16) {
            const float2 f2 = (xs_r < BM) ? w24_ld_f2(xsc_row + g_chunk + xs_g) : make_float2(0.0f, 0.0f);
            xs_v = make_float4(f2.x, f2.y, 0.0f, 0.0f);
        } else {
            xs_v = w24_ld_f4(xsc_row + g_chunk + xs_g);
        }
    };
    auto ld_scales_tail = [&](int g_chunk, uint2& ws_v, float4& xs_v) {
        uint16_t tmp[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) tmp[i] = (g_chunk + ws_g + i < ng) ? *gl(ws_row + g_chunk + ws_g + i) : 0u;
        ws_v = make_uint2(static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
                          static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16));
        if constexpr (BN == 64 || IS_M16) {
            const float a = (xs_r < BM && g_chunk + xs_g < ng) ? *gl(xsc_row + g_chunk + xs_g) : 0.0f;
            const float b = (xs_r < BM && g_chunk + xs_g + 1 < ng) ? *gl(xsc_row + g_chunk + xs_g + 1) : 0.0f;
            xs_v = make_float4(a, b, 0.0f, 0.0f);
        } else {
            const float a = (g_chunk + xs_g < ng) ? *gl(xsc_row + g_chunk + xs_g) : 0.0f;
            const float b = (g_chunk + xs_g + 1 < ng) ? *gl(xsc_row + g_chunk + xs_g + 1) : 0.0f;
            const float c = (g_chunk + xs_g + 2 < ng) ? *gl(xsc_row + g_chunk + xs_g + 2) : 0.0f;
            const float d = (g_chunk + xs_g + 3 < ng) ? *gl(xsc_row + g_chunk + xs_g + 3) : 0.0f;
            xs_v = make_float4(a, b, c, d);
        }
    };
    auto st_scales = [&](uint2 ws_v, float4 xs_v) {
        *reinterpret_cast<uint2*>(&smem.st.ws[ws_r][ws_g]) = ws_v;
        if constexpr (BN == 64 && !IS_M16) {
            smem.st.xsc[xs_g][xs_r] = xs_v.x; smem.st.xsc[xs_g + 1][xs_r] = xs_v.y;
        } else if constexpr (IS_M16) {
            if (xs_r < BM) { smem.st.xsc[xs_g][xs_r] = xs_v.x; smem.st.xsc[xs_g + 1][xs_r] = xs_v.y; }
        } else {
            smem.st.xsc[xs_g][xs_r] = xs_v.x; smem.st.xsc[xs_g + 1][xs_r] = xs_v.y;
            smem.st.xsc[xs_g + 2][xs_r] = xs_v.z; smem.st.xsc[xs_g + 3][xs_r] = xs_v.w;
        }
    };
    auto ld_wx = [&](int step, uint4 (&wv)[2], uint4 (&xv)[(BN == 32 && !IS_M16) ? 2 : 1], bool full_k) {
        const int ko = step * 128 + lk * 16;
        if (full_k) {
            wv[0] = w24_nt_u4(w_r0 + ko);
            wv[1] = w24_nt_u4(w_r1 + ko);
            if constexpr (BN == 64 && IS_M16) {
                if (lr < 16) xv[0] = *reinterpret_cast<const uint4*>(x_r0 + ko);
            } else {
                xv[0] = *reinterpret_cast<const uint4*>(x_r0 + ko);
                if constexpr (BN == 32 && !IS_M16) xv[1] = *reinterpret_cast<const uint4*>(x_r1 + ko);
            }
        } else {
            const bool k_ok = (ko < K);
            wv[0] = k_ok ? w24_nt_u4(w_r0 + ko) : make_uint4(0u, 0u, 0u, 0u);
            wv[1] = k_ok ? w24_nt_u4(w_r1 + ko) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BN == 64 && IS_M16) {
                if (lr < 16) xv[0] = k_ok ? *reinterpret_cast<const uint4*>(x_r0 + ko) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                xv[0] = k_ok ? *reinterpret_cast<const uint4*>(x_r0 + ko) : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (BN == 32 && !IS_M16) xv[1] = k_ok ? *reinterpret_cast<const uint4*>(x_r1 + ko) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto st_wx = [&](int buf, const uint4 (&wv)[2], const uint4 (&xv)[(BN == 32 && !IS_M16) ? 2 : 1]) {
        w24_st128_swz(smem.st.w[buf], lr, lk, wv[0]);
        w24_st128_swz(smem.st.w[buf], lr + (BN >> 1), lk, wv[1]);
        if constexpr (BN == 64 && IS_M16) {
            if (lr < 16) w24_st128_swz(smem.st.x[buf], lr, lk, xv[0]);
        } else {
            w24_st128_swz(smem.st.x[buf], lr, lk, xv[0]);
            if constexpr (BN == 32 && !IS_M16) w24_st128_swz(smem.st.x[buf], lr + 16, lk, xv[1]);
        }
    };
    auto compute_step = [&](int buf, int sub_step) {
        constexpr int NG_W = IS_M16 ? 2 : 4;
        const int g_base = sub_step * 4 + (IS_M16 ? (wk * 2) : 0);
        const int w_row_n = wn * 16 + mr;
#pragma unroll
        for (int gi = 0; gi < NG_W; ++gi) {
            const int g_loc = IS_M16 ? (wk * 2 + gi) : gi;
            const uint4 bv = w24_ld128_swz(smem.st.w[buf], w_row_n, g_loc * 2 + h);
            const uint4 av = w24_ld128_swz(smem.st.x[buf], wm * 16 + mr, g_loc * 2 + h);
            i32x8 t = w24_wmma_i8(i32x2{static_cast<int>(av.x), static_cast<int>(av.y)},
                                  i32x2{static_cast<int>(bv.x), static_cast<int>(bv.y)}, w24_zi());
            t = w24_wmma_i8(i32x2{static_cast<int>(av.z), static_cast<int>(av.w)},
                            i32x2{static_cast<int>(bv.z), static_cast<int>(bv.w)}, t);
            const float wsc = __half2float(__builtin_bit_cast(__half, smem.st.ws[w_row_n][g_base + gi]));
            w24_acc_f4(acc, t, &smem.st.xsc[g_base + gi][wm * 16 + 8 * h], wsc);
            asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                              "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]));
        }
    };

    if (s_beg < s_end) {
        uint4 wv0[2], xv0[(BN == 32 && !IS_M16) ? 2 : 1];
        uint2 ws0; float4 xs0;
        ld_wx(s_beg, wv0, xv0, s_beg < s_full);
        if (s_beg + 4 <= s_full) ld_scales_full(s_beg * 4, ws0, xs0);
        else ld_scales_tail(s_beg * 4, ws0, xs0);
        st_wx(0, wv0, xv0);
        st_scales(ws0, xs0);
    }
    w24_lds_barrier();
    int s = s_beg;
    // Hot branchless double-buffered loop: 1 barrier/step, coalesced scales reloaded once per 4 steps (scalar branch).
#pragma nounroll
    for (; s < s_hot_end; ++s) {
        const int rel = s - s_beg, buf = rel & 1, sub = rel & 3;
        uint4 wv_n[2], xv_n[(BN == 32 && !IS_M16) ? 2 : 1];
        uint2 ws_n; float4 xs_n;
        ld_wx(s + 1, wv_n, xv_n, true);
        if (sub == 3) ld_scales_full((s + 1) * 4, ws_n, xs_n);
        compute_step(buf, sub);
        st_wx(buf ^ 1, wv_n, xv_n);
        if (sub == 3) st_scales(ws_n, xs_n);
        w24_lds_barrier();
    }
    // Tail steps (at most 4 remaining steps): clean chunk-aligned scale staging.
    int chunk_base = s;
    for (; s < s_end; ++s) {
        const int buf = (s - s_beg) & 1;
        const int sub = s - chunk_base;
        const bool next_chunk = (sub == 3 && s + 1 < s_end);
        uint4 wv_n[2], xv_n[(BN == 32 && !IS_M16) ? 2 : 1];
        uint2 ws_n; float4 xs_n;
        if (s + 1 < s_end) ld_wx(s + 1, wv_n, xv_n, s + 1 < s_full);
        if (next_chunk) {
            if (s + 5 <= s_full) ld_scales_full((s + 1) * 4, ws_n, xs_n);
            else ld_scales_tail((s + 1) * 4, ws_n, xs_n);
        }
        compute_step(buf, sub);
        if (s + 1 < s_end) {
            st_wx(buf ^ 1, wv_n, xv_n);
            if (next_chunk) { st_scales(ws_n, xs_n); chunk_base = s + 1; }
            w24_lds_barrier();
        }
    }

    if constexpr (IS_M16) {
        w24_lds_barrier();
        if (wk == 1) {
            float* dst = smem.part + wn * 256 + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = acc[e];
        }
        w24_lds_barrier();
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
                    if (rr < eff) w24_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * BM + rr) * BN + c, acc[e]);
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
                        sum += w24_ld_part(partials, ((static_cast<int64_t>(bi_done) * split_k + k) * BM + r) * BN + c_o);
                    w24_store_y(y, y_dtype, r, N, col_o, sum);
                }
            }
            return;
        }
    }
    if constexpr (FUSE_RELU2_Q8) {
        const float cs = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(clamp_scale)));
        const float ics = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(inv_clamp_scale)));
        if constexpr (!IS_M16) w24_lds_barrier();
        if (is_writer) {
            const int c = wn * 16 + mr;
            const bool c_ok = (n0 + c < N);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = wm * 16 + 8 * h + e;
                if (rr < eff) smem.q[rr][c] = c_ok ? clamped_relu2(acc[e], cs, ics) : 0.0f;
            }
        }
        w24_lds_barrier();
        int8_t* xq = static_cast<int8_t*>(y);
        const int nb = static_cast<int>(blockIdx.x);
        for (int rr = wave; rr < eff; rr += 4) {
            const float v = smem.q[rr][lane];
            const float amax = w24_wave_max(v);
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (n0 + lane < N) xq[static_cast<int64_t>(rr) * N + n0 + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
            if (lane == 0) out_xsc[static_cast<int64_t>(rr) * (N >> 5) + nb] = sc;
        }
    } else {
        // Vectorized 128B-coalesced b128 epilogue via smem.q for BF16/FP32 overwrite; scalar fallback for add_dst/tail.
        if constexpr (!IS_M16) w24_lds_barrier();
        if (is_writer) {
            const int c = wn * 16 + mr;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = wm * 16 + 8 * h + e;
                if (rr < eff) smem.q[rr][c] = acc[e];
            }
        }
        w24_lds_barrier();
        const bool vec_ok = (n0 + BN <= N) && ((N & 7) == 0);
        if (vec_ok && y_dtype == 1) {
            constexpr int T_ROW = BN >> 3;
            const int c8 = (tid & (T_ROW - 1)) * 8, rr = tid / T_ROW;
            if (rr < eff) *reinterpret_cast<uint4*>(static_cast<uint16_t*>(y) + static_cast<int64_t>(rr) * N + n0 + c8) = w24_pack_bf16_8(&smem.q[rr][c8]);
        } else if (vec_ok && y_dtype == 2) {
            constexpr int T_ROW = BN >> 2, R_STR = NT / T_ROW;
            const int c4 = (tid & (T_ROW - 1)) * 4, r0 = tid / T_ROW;
            for (int rr = r0; rr < eff; rr += R_STR)
                *reinterpret_cast<float4*>(static_cast<float*>(y) + static_cast<int64_t>(rr) * N + n0 + c4) = *reinterpret_cast<const float4*>(&smem.q[rr][c4]);
        } else {
            const int c_loc = tid & (BN - 1), r_stride = NT / BN, r_init = tid / BN, col = n0 + c_loc;
            if (col < N) {
                for (int rr = r_init; rr < eff; rr += r_stride) w24_store_y(y, y_dtype, rr, N, col, smem.q[rr][c_loc]);
            }
        }
    }
}

template <bool IS_M16>
__device__ __forceinline__ void w28_i8_multi4_dispatch(
    const int8_t* x_i8, const float* x_sc_g32,
    const int8_t* w0, const uint16_t* s0, void* y0, const int8_t* w1, const uint16_t* s1, void* y1,
    const int8_t* w2, const uint16_t* s2, void* y2, const int8_t* w3, const uint16_t* s3, void* y3,
    float* partials, uint32_t* done_cnt, const int32_t* d_actual_rows,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y), rb = IS_M16 ? 0 : static_cast<int>(blockIdx.z);
    const int eff = w24_eff_rows(d_actual_rows, rows);
    constexpr int MAX_R = IS_M16 ? 16 : 64;
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > MAX_R) return;
    const int r0 = rb * 32, rem = min(32, eff - r0);
    if (rem <= 0) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    if (bi < nb0) { w = w0; ws = s0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; w = w1; ws = s1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; w = w2; ws = s2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; w = w3; ws = s3; y = y3; nbp = nb3; }
    const int n_out = nbp * 32, bi_done = rb * static_cast<int>(gridDim.x) + bi;
    w28_i8_wmma_body<32, IS_M16, true, false>(
        w, ws, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w24_offset_y(y, 1, r0, n_out, false), nullptr, partials, done_cnt, 1, nb, bi_done, rem, n_out, K, split_k, ks);
}
}  // namespace

extern "C" {

// Wave 28A M=9..16 int8_w32 WMMA GEMM (128T, BN=32, double-buffered 1-bar, coalesced scales).
__global__ void __launch_bounds__(128) tf_ml5_w24_i8w32_gemm_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w24_eff_rows(d_actual_rows, rows);
    if (eff <= 0 || eff > 16) return;
    const int nb = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y);
    w28_i8_wmma_body<32, true, true, false>(w, w_scales_f16, x_i8, x_sc_g32, y, nullptr, partials, done_cnt, y_dtype, nb, nb, eff, N, K, split_k, ks);
}

// Wave 28A M=9..16 fused 2/3/4-way int8_w32 WMMA multi-proj (128T, BN=32, coalesced scales).
__global__ void __launch_bounds__(128) tf_ml5_w24_i8w32_multi4_m16_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_actual_rows,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    w28_i8_multi4_dispatch<true>(x_i8, x_sc_g32, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3,
                                 partials, done_cnt, d_actual_rows, nb0, nb1, nb2, nb3, rows, K, split_k);
}

// Wave 28A/37D M=17..64 int8_w32 WMMA GEMM (128T, BN=32, blockIdx.z 32-row tiling, double-buffered 1-bar).
__global__ void __launch_bounds__(128) tf_ml5_w24_i8w32_gemm_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w24_eff_rows(d_actual_rows, rows);
    const int rb = static_cast<int>(blockIdx.z), r0 = rb * 32, rem = min(32, eff - r0);
    if (eff <= 0 || eff > 64 || rem <= 0) return;
    const int nb = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y);
    const int bi_done = rb * static_cast<int>(gridDim.x) + nb;
    w47_i8_wmma_body<32, false, true, false>(
        w, w_scales_f16, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w24_offset_y(y, y_dtype, r0, N, false), nullptr, partials, done_cnt, y_dtype, nb, bi_done, rem, N, K, split_k, ks);
}

// Wave 28A/37D M=17..64 fused 2/3/4-way int8_w32 WMMA multi-proj (128T, BN=32, blockIdx.z 32-row tiling).
__global__ void __launch_bounds__(128) tf_ml5_w24_i8w32_multi4_m32_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_actual_rows,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    w28_i8_multi4_dispatch<false>(x_i8, x_sc_g32, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3,
                                  partials, done_cnt, d_actual_rows, nb0, nb1, nb2, nb3, rows, K, split_k);
}

// Wave 28A M=9..16 lm_head int8_w32 WMMA (256T, BN=64, 23KB double-buffered 1-bar/8KB, coalesced scales).
__global__ void __launch_bounds__(256) tf_ml5_w25_lm_head_i8w32_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int eff = w24_eff_rows(d_actual_rows, rows);
    if (eff <= 0 || eff > 16) return;
    const int nb = static_cast<int>(blockIdx.x);
    w28_i8_wmma_body<64, true, false, false>(w, w_scales_f16, x_i8, x_sc_g32, y, nullptr, nullptr, nullptr, y_dtype, nb, nb, eff, N, K, 1, 0);
}

// Wave 28A/37D M=17..64 lm_head int8_w32 WMMA (256T, BN=64, blockIdx.z 32-row tiling, 28KB double-buffered).
__global__ void __launch_bounds__(256) tf_ml5_w25_lm_head_i8w32_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int eff = w24_eff_rows(d_actual_rows, rows);
    const int rb = static_cast<int>(blockIdx.z), r0 = rb * 32, rem = min(32, eff - r0);
    if (eff <= 0 || eff > 64 || rem <= 0) return;
    const int nb = static_cast<int>(blockIdx.x);
    w28_i8_wmma_body<64, false, false, false>(
        w, w_scales_f16, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w24_offset_y(y, y_dtype, r0, N, false), nullptr, nullptr, nullptr, y_dtype, nb, nb, rem, N, K, 1, 0);
}

// Wave 28A M=9..16 fused int8_w32 WMMA + clamped_relu2 + INT8-g32 quant (128T, BN=32, coalesced scales).
__global__ void __launch_bounds__(128) tf_ml5_w26_i8w32_relu2_q8_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    int8_t* __restrict__ out_xq, float* __restrict__ out_xsc, const int32_t* __restrict__ d_actual_rows,
    int32_t rows, int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    const int eff = w24_eff_rows(d_actual_rows, rows);
    if (eff <= 0 || eff > 16) return;
    const int nb = static_cast<int>(blockIdx.x);
    w28_i8_wmma_body<32, true, false, true>(w, w_scales_f16, x_i8, x_sc_g32, out_xq, out_xsc, nullptr, nullptr, 1, nb, nb, eff, N, K, 1, 0, clamp_scale, inv_clamp_scale);
}

// Wave 28A/37D M=17..64 fused int8_w32 WMMA + clamped_relu2 + INT8-g32 quant (128T, BN=32, blockIdx.z 32-row tiling).
__global__ void __launch_bounds__(128) tf_ml5_w26_i8w32_relu2_q8_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    int8_t* __restrict__ out_xq, float* __restrict__ out_xsc, const int32_t* __restrict__ d_actual_rows,
    int32_t rows, int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    const int eff = w24_eff_rows(d_actual_rows, rows);
    const int rb = static_cast<int>(blockIdx.z), r0 = rb * 32, rem = min(32, eff - r0);
    if (eff <= 0 || eff > 64 || rem <= 0) return;
    const int nb = static_cast<int>(blockIdx.x);
    w47_i8_wmma_body<32, false, false, true>(
        w, w_scales_f16, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w24_offset_y(out_xq, 1, r0, N, true), out_xsc + static_cast<int64_t>(r0) * (N >> 5),
        nullptr, nullptr, 1, nb, nb, rem, N, K, 1, 0, clamp_scale, inv_clamp_scale);
}

}  // extern "C"
