// SPDX-License-Identifier: Apache-2.0 | Wave 31B 64K_HOT prefill roofline kernels (gfx1201, 0 spills, 0 global_inv).
#include "exl3_common.hpp"

namespace {

typedef __bf16 w31_bf8 __attribute__((ext_vector_type(8)));
typedef float w31_f2 __attribute__((ext_vector_type(2)));
typedef float w31_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t w31_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void w31_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ f32x8 w31_z() { return f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ int w31_swiz(int row, int ch) { return (row * 4 + (ch ^ ((row >> 1) & 3))) * 8; }
__device__ __forceinline__ uint4 w31_nt_ld_u4(const void* p) {
    const w31_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w31_u4v*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float4 w31_nt_ld_f4(const void* p) {
    const w31_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w31_f4v*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w31_nt_st_f4(void* p, float4 v) {
    __builtin_nontemporal_store(w31_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w31_f4v*>(p));
}

template <int CTRL>
__device__ __forceinline__ uint32_t w31_dpp_u32(uint32_t v) {
    return __builtin_amdgcn_update_dpp(v, v, CTRL, 0xf, 0xf, false);
}
template <int CTRL>
__device__ __forceinline__ float w31_dpp_f(float v) { return __uint_as_float(w31_dpp_u32<CTRL>(__float_as_uint(v))); }
__device__ __forceinline__ float w31_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w31_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w31_grp4_max(float v) { v = fmaxf(v, w31_dpp_f<0xb1>(v)); return fmaxf(v, w31_dpp_f<0x4e>(v)); }
__device__ __forceinline__ float w31_grp8_max(float v) { v = w31_grp4_max(v); return fmaxf(v, w31_perm16_f(v, 0x32107654u, 0xba98fedcu)); }
__device__ __forceinline__ float w31_wave_max(float v) {
    v = w31_grp4_max(v);
    v = fmaxf(v, w31_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w31_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w31_permx16_f(v));
}
__device__ __forceinline__ float w31_wave_sum(float v) {
    v += w31_dpp_f<0xb1>(v); v += w31_dpp_f<0x4e>(v);
    v += w31_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w31_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w31_permx16_f(v);
}
__device__ __forceinline__ void w31_wave_argmax3(float& bk, int32_t& be, float& bs) {
    auto step = [&](float ok, int32_t oe, float os) { if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; bs = os; } };
    step(__uint_as_float(w31_dpp_u32<0xb1>(__float_as_uint(bk))), static_cast<int32_t>(w31_dpp_u32<0xb1>(static_cast<uint32_t>(be))), __uint_as_float(w31_dpp_u32<0xb1>(__float_as_uint(bs))));
    step(__uint_as_float(w31_dpp_u32<0x4e>(__float_as_uint(bk))), static_cast<int32_t>(w31_dpp_u32<0x4e>(static_cast<uint32_t>(be))), __uint_as_float(w31_dpp_u32<0x4e>(__float_as_uint(bs))));
    auto p16 = [&](uint32_t s0, uint32_t s1) {
        const int ki = static_cast<int>(__float_as_uint(bk)), si = static_cast<int>(__float_as_uint(bs));
        step(__uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(ki, ki, s0, s1, false, false))),
             __builtin_amdgcn_permlane16(be, be, s0, s1, false, false),
             __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(si, si, s0, s1, false, false))));
    };
    p16(0x32107654u, 0xba98fedcu);
    p16(0xfedcba98u, 0x76543210u);
    const int ki = static_cast<int>(__float_as_uint(bk)), si = static_cast<int>(__float_as_uint(bs));
    step(__uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ki, ki, 0x76543210u, 0xfedcba98u, false, false))),
         __builtin_amdgcn_permlanex16(be, be, 0x76543210u, 0xfedcba98u, false, false),
         __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(si, si, 0x76543210u, 0xfedcba98u, false, false))));
}
__device__ __forceinline__ uint32_t w31_pack_fp8_4(float a, float b, float c, float d) {
    return __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f),
        __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false), true);
}
__device__ __forceinline__ uint32_t w31_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a * inv)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(b * inv)))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(c * inv)))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(d * inv)))) << 24);
}

// Shared 64x64x32 2-stage VGPR-prefetched XOR-swizzled BF16 WMMA K-loop (16KB LDS, 0 global_inv).
template <typename LdW>
__device__ __forceinline__ void w31_bf16_64x64_loop(
    const uint16_t* __restrict__ X, bool nt_x, int m0, int rows, int K, LdW ld_w,
    int tid, int lane, int wave, f32x8& acc0, f32x8& acc1) {
    const int wm = wave >> 1, wn = wave & 1, mr = lane & 15, kh = lane >> 4;
    const int lr = tid >> 2, lch = tid & 3, lsw = w31_swiz(lr, lch);
    const bool x_ok = (m0 + lr < rows);
    __shared__ __align__(16) uint16_t sh_x[2][64 * 32], sh_w[2][64 * 32];
    const int nks = (K + 31) >> 5;
    auto ld_x = [&](int kbase) -> uint4 {
        const int kc = kbase + lch * 8;
        if (!x_ok || kc >= K) return make_uint4(0u, 0u, 0u, 0u);
        const void* p = X + static_cast<int64_t>(m0 + lr) * K + kc;
        return nt_x ? w31_nt_ld_u4(p) : *reinterpret_cast<const uint4*>(p);
    };
    if (nks > 0) {
        *reinterpret_cast<uint4*>(sh_x[0] + lsw) = ld_x(0);
        *reinterpret_cast<uint4*>(sh_w[0] + lsw) = ld_w(0);
    }
    w31_lds_barrier();
    const int arow = wm * 16 + mr, brow0 = wn * 32 + mr, brow1 = brow0 + 16;
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1;
        uint4 px = make_uint4(0u, 0u, 0u, 0u), pw = px;
        if (ks + 1 < nks) { px = ld_x((ks + 1) * 32); pw = ld_w((ks + 1) * 32); }
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const int ch = k16 * 2 + kh;
            const w31_bf8 a8 = __builtin_bit_cast(w31_bf8, *reinterpret_cast<const uint4*>(sh_x[buf] + w31_swiz(arow, ch)));
            const w31_bf8 b0 = __builtin_bit_cast(w31_bf8, *reinterpret_cast<const uint4*>(sh_w[buf] + w31_swiz(brow0, ch)));
            const w31_bf8 b1 = __builtin_bit_cast(w31_bf8, *reinterpret_cast<const uint4*>(sh_w[buf] + w31_swiz(brow1, ch)));
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a8, b0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a8, b1, acc1);
        }
        if (ks + 1 < nks) {
            *reinterpret_cast<uint4*>(sh_x[buf ^ 1] + lsw) = px;
            *reinterpret_cast<uint4*>(sh_w[buf ^ 1] + lsw) = pw;
            w31_lds_barrier();
        }
    }
}

template <bool NT_ST>
__device__ __forceinline__ void w31_wres_accum4(
    float* sbase, int base, int nres, int dim, bool do_read,
    float u0, float u1, float u2, float u3,
    float rw0, float ww0, float rf0, float rw1, float ww1, float rf1,
    float rw2, float ww2, float rf2, float rw3, float ww3, float rf3,
    const float* s_ret, const float* s_ww, const float* s_rf,
    float& ax, float& ay, float& az, float& aw) {
    auto upd = [&](float4& sv, float rw, float ww, float rf) {
        sv.x = fmaf(sv.x, rw, u0 * ww); sv.y = fmaf(sv.y, rw, u1 * ww);
        sv.z = fmaf(sv.z, rw, u2 * ww); sv.w = fmaf(sv.w, rw, u3 * ww);
        if (do_read) { ax = fmaf(rf, sv.x, ax); ay = fmaf(rf, sv.y, ay); az = fmaf(rf, sv.z, az); aw = fmaf(rf, sv.w, aw); }
    };
    if (nres == 4) {
        float4* p0 = reinterpret_cast<float4*>(sbase + base); float4* p1 = reinterpret_cast<float4*>(sbase + dim + base);
        float4* p2 = reinterpret_cast<float4*>(sbase + 2 * dim + base); float4* p3 = reinterpret_cast<float4*>(sbase + 3 * dim + base);
        float4 v0 = NT_ST ? w31_nt_ld_f4(p0) : *p0, v1 = NT_ST ? w31_nt_ld_f4(p1) : *p1, v2 = NT_ST ? w31_nt_ld_f4(p2) : *p2, v3 = NT_ST ? w31_nt_ld_f4(p3) : *p3;
        upd(v0, rw0, ww0, rf0); upd(v1, rw1, ww1, rf1); upd(v2, rw2, ww2, rf2); upd(v3, rw3, ww3, rf3);
        if (NT_ST) { w31_nt_st_f4(p0, v0); w31_nt_st_f4(p1, v1); w31_nt_st_f4(p2, v2); w31_nt_st_f4(p3, v3); } else { *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3; }
        return;
    }
    for (int s = 0; s < nres; ++s) {
        float4* sp = reinterpret_cast<float4*>(sbase + static_cast<int64_t>(s) * dim + base);
        float4 sv = NT_ST ? w31_nt_ld_f4(sp) : *sp;
        upd(sv, s_ret[s], s_ww[s], do_read ? s_rf[s] : 0.0f);
        if (NT_ST) w31_nt_st_f4(sp, sv); else *sp = sv;
    }
}

}  // namespace

extern "C" {

// 1) 64x64x32 2-stage VGPR-prefetched BF16 WMMA (16KB LDS, 0 global_inv, 64 CTAs even at N<=64).
__global__ void __launch_bounds__(256, 4) tf_ml5_w31_bf16_gemm_wmma_64x64(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int lr = tid >> 2, lch = tid & 3;
    const bool w_ok = (n0 + lr < N);
    auto ld_w = [&](int kbase) -> uint4 {
        const int kc = kbase + lch * 8;
        return (w_ok && kc < K) ? *reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n0 + lr) * K + kc) : make_uint4(0u, 0u, 0u, 0u);
    };
    f32x8 acc0 = w31_z(), acc1 = w31_z();
    w31_bf16_64x64_loop(X, N <= 128, m0, rows, K, ld_w, tid, lane, wave, acc0, acc1);
    const int c0 = n0 + (wave & 1) * 32 + (lane & 15), c1 = c0 + 16, rbase = m0 + (wave >> 1) * 16 + (lane >> 4) * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = rbase + e;
        if (row >= rows) continue;
        const int64_t rb = static_cast<int64_t>(row) * N;
        if (c0 < N) { if (y_dtype == 1) reinterpret_cast<uint16_t*>(Y)[rb + c0] = f32_to_bf16_rn(acc0[e]); else reinterpret_cast<float*>(Y)[rb + c0] = acc0[e]; }
        if (c1 < N) { if (y_dtype == 1) reinterpret_cast<uint16_t*>(Y)[rb + c1] = f32_to_bf16_rn(acc1[e]); else reinterpret_cast<float*>(Y)[rb + c1] = acc1[e]; }
    }
}

// 2) 128x128x32 2-stage VGPR-prefetched BF16 WMMA (16 WMMAs/K-step, 0 global_inv, for up_proj N>=512).
__global__ void __launch_bounds__(256, 2) tf_ml5_w31_bf16_gemm_wmma_128x128(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int n0 = blockIdx.x * 128, m0 = blockIdx.y * 128, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave >> 1, wn = wave & 1, mr = lane & 15, kh = lane >> 4;
    const int lr0 = tid >> 2, lr1 = lr0 + 64, lch = tid & 3, sw0 = w31_swiz(lr0, lch), sw1 = w31_swiz(lr1, lch);
    __shared__ __align__(16) uint16_t sh_x[2][128 * 32], sh_w[2][128 * 32];
    const int nks = (K + 31) >> 5;
    auto ld_t = [&](const uint16_t* base, int row, int lim, int kbase) -> uint4 {
        const int kc = kbase + lch * 8;
        return (row < lim && kc < K) ? *reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row) * K + kc) : make_uint4(0u, 0u, 0u, 0u);
    };
    f32x8 acc[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) for (int n = 0; n < 4; ++n) acc[m][n] = w31_z();
    if (nks > 0) {
        *reinterpret_cast<uint4*>(sh_x[0] + sw0) = ld_t(X, m0 + lr0, rows, 0); *reinterpret_cast<uint4*>(sh_x[0] + sw1) = ld_t(X, m0 + lr1, rows, 0);
        *reinterpret_cast<uint4*>(sh_w[0] + sw0) = ld_t(W, n0 + lr0, N, 0); *reinterpret_cast<uint4*>(sh_w[0] + sw1) = ld_t(W, n0 + lr1, N, 0);
    }
    w31_lds_barrier();
    const int ar0 = wm * 32 + mr, ar1 = ar0 + 16, br0 = wn * 64 + mr;
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1;
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0, w0 = x0, w1 = x0;
        if (ks + 1 < nks) {
            const int nk = (ks + 1) * 32;
            x0 = ld_t(X, m0 + lr0, rows, nk); x1 = ld_t(X, m0 + lr1, rows, nk);
            w0 = ld_t(W, n0 + lr0, N, nk); w1 = ld_t(W, n0 + lr1, N, nk);
        }
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const int ch = k16 * 2 + kh;
            const w31_bf8 a0 = __builtin_bit_cast(w31_bf8, *reinterpret_cast<const uint4*>(sh_x[buf] + w31_swiz(ar0, ch)));
            const w31_bf8 a1 = __builtin_bit_cast(w31_bf8, *reinterpret_cast<const uint4*>(sh_x[buf] + w31_swiz(ar1, ch)));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const w31_bf8 bv = __builtin_bit_cast(w31_bf8, *reinterpret_cast<const uint4*>(sh_w[buf] + w31_swiz(br0 + nt * 16, ch)));
                acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bv, acc[0][nt]);
                acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bv, acc[1][nt]);
            }
        }
        if (ks + 1 < nks) {
            *reinterpret_cast<uint4*>(sh_x[buf ^ 1] + sw0) = x0; *reinterpret_cast<uint4*>(sh_x[buf ^ 1] + sw1) = x1;
            *reinterpret_cast<uint4*>(sh_w[buf ^ 1] + sw0) = w0; *reinterpret_cast<uint4*>(sh_w[buf ^ 1] + sw1) = w1;
            w31_lds_barrier();
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int rbase = m0 + (wm * 2 + mt) * 16 + kh * 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = n0 + wn * 64 + nt * 16 + mr;
            if (col >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + e;
                if (row >= rows) continue;
                const int64_t idx = static_cast<int64_t>(row) * N + col;
                if (y_dtype == 1) reinterpret_cast<uint16_t*>(Y)[idx] = f32_to_bf16_rn(acc[mt][nt][e]);
                else reinterpret_cast<float*>(Y)[idx] = acc[mt][nt][e];
            }
        }
    }
}

// 3) Fused GDP w_decay + w_beta + log_decay prefill WMMA (reads 25.2MB X ONCE, kills 64 launches/chk).
__global__ void __launch_bounds__(256, 4) tf_ml5_w31_gdp_ab_prefill_wmma(
    const uint16_t* __restrict__ W_dec, const uint16_t* __restrict__ W_beta, const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
    float* __restrict__ g_out, uint16_t* __restrict__ beta_out,
    int32_t rows, int32_t nh, int32_t nb, int32_t K, float lower_bound) {
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64, N_tot = nh + nb, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int gcol = n0 + (tid >> 2), lch = tid & 3;
    const uint16_t* wrow = (gcol < nh) ? (W_dec + static_cast<int64_t>(gcol) * K)
                         : ((gcol < N_tot) ? (W_beta + static_cast<int64_t>(gcol - nh) * K) : nullptr);
    auto ld_w = [&](int kbase) -> uint4 {
        const int kc = kbase + lch * 8;
        return (wrow != nullptr && kc < K) ? *reinterpret_cast<const uint4*>(wrow + kc) : make_uint4(0u, 0u, 0u, 0u);
    };
    f32x8 acc0 = w31_z(), acc1 = w31_z();
    w31_bf16_64x64_loop(X, true, m0, rows, K, ld_w, tid, lane, wave, acc0, acc1);
    const int c0 = n0 + (wave & 1) * 32 + (lane & 15), c1 = c0 + 16, rbase = m0 + (wave >> 1) * 16 + (lane >> 4) * 8;
    const float dt0 = (c0 < nh) ? bf16_to_f32(dt_bias[c0]) : 0.0f, al0 = (c0 < nh) ? -expf(bf16_to_f32(a_log[c0])) : 0.0f;
    const float dt1 = (c1 < nh) ? bf16_to_f32(dt_bias[c1]) : 0.0f, al1 = (c1 < nh) ? -expf(bf16_to_f32(a_log[c1])) : 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = rbase + e;
        if (row >= rows) continue;
        if (c0 < nh) { const float x = bf16_to_f32(f32_to_bf16_rn(acc0[e])) + dt0; g_out[static_cast<int64_t>(row) * nh + c0] = fmaxf(al0 * ((x <= 20.0f) ? log1pf(expf(x)) : x), lower_bound); }
        else if (c0 < N_tot) beta_out[static_cast<int64_t>(row) * nb + (c0 - nh)] = f32_to_bf16_rn(acc0[e]);
        if (c1 < nh) { const float x = bf16_to_f32(f32_to_bf16_rn(acc1[e])) + dt1; g_out[static_cast<int64_t>(row) * nh + c1] = fmaxf(al1 * ((x <= 20.0f) ? log1pf(expf(x)) : x), lower_bound); }
        else if (c1 < N_tot) beta_out[static_cast<int64_t>(row) * nb + (c1 - nh)] = f32_to_bf16_rn(acc1[e]);
    }
}

// 4) Coalesced 16B/lane (512B/wave) b128 NT streams + v_cvt_pk_f32_fp8 peer_add_wres_read_norm[_quant] (0 global_inv).
__global__ void __launch_bounds__(256, 4) tf_ml5_w31_fp8_peer_add_wres_read_norm_quant(
    const uint16_t* __restrict__ local_buf, const uint8_t* __restrict__ peer_fp8_pack,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= rows || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[8];
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && (norm_out != nullptr || q_out != nullptr));
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid])); s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        s_rf[tid] = do_read ? sigmoid_f32(bf16_to_f32(read_logit[tid])) : 0.0f;
    }
    w31_lds_barrier();
    const float rw0 = s_ret[0], ww0 = s_ww[0], rf0 = do_read ? s_rf[0] : 0.0f;
    const float rw1 = (nres > 1) ? s_ret[1] : 0.0f, ww1 = (nres > 1) ? s_ww[1] : 0.0f, rf1 = (do_read && nres > 1) ? s_rf[1] : 0.0f;
    const float rw2 = (nres > 2) ? s_ret[2] : 0.0f, ww2 = (nres > 2) ? s_ww[2] : 0.0f, rf2 = (do_read && nres > 2) ? s_rf[2] : 0.0f;
    const float rw3 = (nres > 3) ? s_ret[3] : 0.0f, ww3 = (nres > 3) ? s_ww[3] : 0.0f, rf3 = (do_read && nres > 3) ? s_rf[3] : 0.0f;
    const int64_t scale_off = (static_cast<int64_t>(rows) * dim + 15) & ~15LL, roff = static_cast<int64_t>(r) * dim;
    const float ps = reinterpret_cast<const float*>(peer_fp8_pack + scale_off)[r];
    const uint2* loc2 = reinterpret_cast<const uint2*>(local_buf + roff);
    const uint32_t* peer1 = reinterpret_cast<const uint32_t*>(peer_fp8_pack + roff);
    float* sbase = streams + static_cast<int64_t>(r) * nres * dim;
    const int n4 = dim >> 2, ng = dim >> 5;
    const bool use_nt = (rows >= 256);
    uint32_t mb[4][2];
    float sum_sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g * 256 >= n4) break;
        const int c4 = g * 256 + tid;
        if (c4 < n4) {
            const uint2 lb = loc2[c4];
            const uint32_t pq = peer1[c4];
            const w31_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, false), f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, true);
            const float u0 = bf16r(fmaf(f0.x, ps, bf16_to_f32(lb.x & 0xffffu))), u1 = bf16r(fmaf(f0.y, ps, bf16_to_f32(lb.x >> 16)));
            const float u2 = bf16r(fmaf(f1.x, ps, bf16_to_f32(lb.y & 0xffffu))), u3 = bf16r(fmaf(f1.y, ps, bf16_to_f32(lb.y >> 16)));
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (use_nt) w31_wres_accum4<true>(sbase, c4 << 2, nres, dim, do_read, u0, u1, u2, u3, rw0, ww0, rf0, rw1, ww1, rf1, rw2, ww2, rf2, rw3, ww3, rf3, s_ret, s_ww, s_rf, a0, a1, a2, a3);
            else w31_wres_accum4<false>(sbase, c4 << 2, nres, dim, do_read, u0, u1, u2, u3, rw0, ww0, rf0, rw1, ww1, rf1, rw2, ww2, rf2, rw3, ww3, rf3, s_ret, s_ww, s_rf, a0, a1, a2, a3);
            if (do_read) {
                const float r0 = bf16r(a0), r1 = bf16r(a1), r2 = bf16r(a2), r3 = bf16r(a3);
                mb[g][0] = f32_to_bf16_rn(r0) | (f32_to_bf16_rn(r1) << 16); mb[g][1] = f32_to_bf16_rn(r2) | (f32_to_bf16_rn(r3) << 16);
                sum_sq += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
            }
        }
    }
    if (!do_read) return;
    sum_sq = w31_wave_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    w31_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
    uint2* dst2 = (norm_out != nullptr) ? reinterpret_cast<uint2*>(norm_out + roff) : nullptr;
    uint32_t* q1 = (q_out != nullptr && q_sc != nullptr && q_mode != 0) ? reinterpret_cast<uint32_t*>(q_out + roff) : nullptr;
    float row_amax = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g * 256 >= n4) break;
        const int c4 = g * 256 + tid;
        if (c4 < n4) {
            const uint2 nw = nw2[c4];
            const float v0 = bf16r(bf16_to_f32(mb[g][0] & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu)), v1 = bf16r(bf16_to_f32(mb[g][0] >> 16) * inv * bf16_to_f32(nw.x >> 16));
            const float v2 = bf16r(bf16_to_f32(mb[g][1] & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu)), v3 = bf16r(bf16_to_f32(mb[g][1] >> 16) * inv * bf16_to_f32(nw.y >> 16));
            const uint32_t o0 = f32_to_bf16_rn(v0) | (f32_to_bf16_rn(v1) << 16), o1 = f32_to_bf16_rn(v2) | (f32_to_bf16_rn(v3) << 16);
            if (dst2 != nullptr) dst2[c4] = make_uint2(o0, o1);
            if (q1 != nullptr) {
                const float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                if (q_mode == 2) {
                    const float gmax = w31_grp8_max(lmax), sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f, qinv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
                    q1[c4] = w31_pack_i8_4(v0, v1, v2, v3, qinv);
                    if ((lane & 7) == 0) q_sc[static_cast<int64_t>(r) * ng + (c4 >> 3)] = sc;
                } else { mb[g][0] = o0; mb[g][1] = o1; row_amax = fmaxf(row_amax, lmax); }
            }
        }
    }
    if (q1 == nullptr || q_mode != 1) return;
    row_amax = w31_wave_max(row_amax); if (lane == 0) wred[warp] = row_amax;
    w31_lds_barrier();
    float atot = wred[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, wred[w]);
    if (tid == 0) q_sc[r] = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
    const float qinv = (atot > 0.0f) ? (448.0f / atot) : 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g * 256 >= n4) break;
        const int c4 = g * 256 + tid;
        if (c4 < n4) q1[c4] = w31_pack_fp8_4(bf16_to_f32(mb[g][0] & 0xffffu) * qinv, bf16_to_f32(mb[g][0] >> 16) * qinv, bf16_to_f32(mb[g][1] & 0xffffu) * qinv, bf16_to_f32(mb[g][1] >> 16) * qinv);
    }
}

// 5) 256-thread parallel suffix-scan + warp-ballot coalesced 12b radix top-K (0 global_inv, 0 sh_eq, 0 Pass 3).
__global__ void __launch_bounds__(256) tf_ml5_w31_dsa_indexer_topk_bf16(
    const uint16_t* __restrict__ scores_bf16, int32_t* __restrict__ topk_out, int32_t start_pos, int32_t rows,
    int32_t score_stride, int32_t topk) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, seq_len = start_pos + r + 1;
    if (r >= rows || topk <= 0) return;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) { for (int i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1; return; }
    __shared__ __align__(16) uint32_t sh_hist[4096], sh_tsum[256], sh_wsum[8];
    __shared__ uint32_t s_c12, s_gt, s_out_cnt, s_eq_cnt;
    uint4* h4 = reinterpret_cast<uint4*>(sh_hist);
    for (int i = tid; i < 1024; i += 256) h4[i] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0) { s_out_cnt = 0u; s_eq_cnt = 0u; }
    w31_lds_barrier();
    const uint16_t* row = scores_bf16 + static_cast<int64_t>(r) * score_stride;
    const bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    auto key12 = [](uint16_t u) -> uint32_t { return ((u & 0x8000u) ? static_cast<uint32_t>(static_cast<uint16_t>(~u)) : static_cast<uint32_t>(u ^ 0x8000u)) >> 4; };
    if (aligned) {
        const int lim = (seq_len + 2047) & ~2047;
        for (int b0 = 0; b0 < lim; b0 += 2048) {
            const int base = b0 + tid * 8;
            if (base + 7 < seq_len) {
                const uint4 v = *reinterpret_cast<const uint4*>(row + base);
                atomicAdd(&sh_hist[key12(v.x & 0xffffu)], 1u); atomicAdd(&sh_hist[key12(v.x >> 16)], 1u);
                atomicAdd(&sh_hist[key12(v.y & 0xffffu)], 1u); atomicAdd(&sh_hist[key12(v.y >> 16)], 1u);
                atomicAdd(&sh_hist[key12(v.z & 0xffffu)], 1u); atomicAdd(&sh_hist[key12(v.z >> 16)], 1u);
                atomicAdd(&sh_hist[key12(v.w & 0xffffu)], 1u); atomicAdd(&sh_hist[key12(v.w >> 16)], 1u);
            } else for (int p = base; p < seq_len && p < base + 8; ++p) atomicAdd(&sh_hist[key12(row[p])], 1u);
        }
    } else for (int p = tid; p < seq_len; p += 256) atomicAdd(&sh_hist[key12(row[p])], 1u);
    w31_lds_barrier();
    const uint4 c0 = h4[tid * 4], c1 = h4[tid * 4 + 1], c2 = h4[tid * 4 + 2], c3 = h4[tid * 4 + 3];
    const uint32_t tsum = ((c0.x + c0.y) + (c0.z + c0.w)) + ((c1.x + c1.y) + (c1.z + c1.w)) +
                          ((c2.x + c2.y) + (c2.z + c2.w)) + ((c3.x + c3.y) + (c3.z + c3.w));
    sh_tsum[tid] = tsum;
    w31_lds_barrier();
    uint32_t after = 0u;
    for (int i = lane + 1; i < 32; ++i) after += sh_tsum[warp * 32 + i];
    if (lane == 0) sh_wsum[warp] = after + tsum;
    w31_lds_barrier();
    for (int w = warp + 1; w < 8; ++w) after += sh_wsum[w];
    if (after < static_cast<uint32_t>(topk) && after + tsum >= static_cast<uint32_t>(topk)) {
        uint32_t cum = after;
        for (int b = tid * 16 + 15; b >= tid * 16; --b) {
            const uint32_t h = sh_hist[b];
            if (cum + h >= static_cast<uint32_t>(topk)) { s_c12 = static_cast<uint32_t>(b); s_gt = cum; break; }
            cum += h;
        }
    } else if (tid == 0 && after + tsum < static_cast<uint32_t>(topk)) { s_c12 = 0u; s_gt = after + tsum; }
    w31_lds_barrier();
    const uint32_t c12 = s_c12, gt = s_gt, need = static_cast<uint32_t>(topk) - gt;
    auto emit_wave = [&](bool valid, int32_t p, uint16_t sc) {
        const uint32_t b = valid ? key12(sc) : 0u;
        const bool is_gt = valid && (b > c12), is_eq = valid && (b == c12);
        const uint32_t m_gt = __ballot(is_gt);
        if (is_gt) {
            uint32_t base = 0u;
            if (lane == __ffs(m_gt) - 1) base = atomicAdd(&s_out_cnt, __popc(m_gt));
            base = __builtin_amdgcn_readfirstlane(base);
            const uint32_t oi = base + __popc(m_gt & ((1u << lane) - 1u));
            if (oi < gt) out_idx[oi] = p;
        }
        const uint32_t m_eq = __ballot(is_eq);
        if (is_eq) {
            uint32_t base = 0u;
            if (lane == __ffs(m_eq) - 1) base = atomicAdd(&s_eq_cnt, __popc(m_eq));
            base = __builtin_amdgcn_readfirstlane(base);
            const uint32_t ei = base + __popc(m_eq & ((1u << lane) - 1u));
            if (ei < need) out_idx[gt + ei] = p;
        }
    };
    if (aligned) {
        const int lim = (seq_len + 2047) & ~2047;
        for (int b0 = 0; b0 < lim; b0 += 2048) {
            const int base = b0 + tid * 8;
            uint32_t wv[4] = {0u, 0u, 0u, 0u};
            const bool full = (base + 7 < seq_len);
            if (full) { const uint4 v = *reinterpret_cast<const uint4*>(row + base); wv[0] = v.x; wv[1] = v.y; wv[2] = v.z; wv[3] = v.w; }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p0 = base + 2 * j, p1 = p0 + 1;
                emit_wave(p0 < seq_len, p0, full ? static_cast<uint16_t>(wv[j] & 0xffffu) : (p0 < seq_len ? row[p0] : 0u));
                emit_wave(p1 < seq_len, p1, full ? static_cast<uint16_t>(wv[j] >> 16) : (p1 < seq_len ? row[p1] : 0u));
            }
        }
    } else {
        const int lim = (seq_len + 255) & ~255;
        for (int p0 = 0; p0 < lim; p0 += 256) { const int p = p0 + tid; emit_wave(p < seq_len, p, p < seq_len ? row[p] : 0u); }
    }
}

// 6) 1-Wave32-per-row (8 rows/CTA) zero-LDS zero-barrier DPP/permlane router top-K (E<=512 in VGPRs, 0 global_inv).
__global__ void __launch_bounds__(256, 2) tf_ml5_w31_router_topk_fast(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    int32_t rows, int32_t E, int32_t topk, float routed_scale, int32_t bias_on_logits) {
    const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
    if (topk <= 0 || topk > 16 || row >= rows) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float* lr = logits + static_cast<int64_t>(row) * E;
    int32_t my_e = -1;
    float my_s = 0.0f, denom = 0.0f;
    if (E <= 512) {
        float kv[16], sv[16];
        const bool vec4 = ((E & 3) == 0);
        auto fast_sig = [](float x) -> float { return __frcp_rn(1.0f + __expf(-x)); };
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int base = c * 128 + lane * 4;
            if (vec4 && base + 3 < E) {
                const float4 l = *reinterpret_cast<const float4*>(lr + base), b = biases ? *reinterpret_cast<const float4*>(biases + base) : make_float4(0, 0, 0, 0);
                const float lg[4] = {l.x, l.y, l.z, l.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v = (bias_on_logits != 0) ? lg[j] : fast_sig(lg[j]);
                    sv[c * 4 + j] = v; kv[c * 4 + j] = v + bv[j];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int e = base + j;
                    if (e < E) {
                        const float lg = lr[e], v = (bias_on_logits != 0) ? lg : fast_sig(lg);
                        sv[c * 4 + j] = v; kv[c * 4 + j] = v + (biases ? biases[e] : 0.0f);
                    } else { sv[c * 4 + j] = 0.0f; kv[c * 4 + j] = -1e30f; }
                }
            }
        }
        for (int r = 0; r < topk; ++r) {
            float bk = -1e30f, bs = 0.0f; int32_t be = 0x7fffffff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int base = c * 128 + lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) { const float k = kv[c * 4 + j]; if (k > bk) { bk = k; bs = sv[c * 4 + j]; be = base + j; } }
            }
            w31_wave_argmax3(bk, be, bs);
            if (be == 0x7fffffff) { if (lane == r) { my_e = -1; my_s = 0.0f; } continue; }
            const float ws = (bias_on_logits != 0) ? sigmoid_f32(bs) : bs;
            denom += ws;
            if (lane == r) { my_e = be; my_s = ws; }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int base = c * 128 + lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) { if (be == base + j) kv[c * 4 + j] = -1e30f; }
            }
        }
    } else {
        int32_t chosen[16];
        for (int r = 0; r < topk; ++r) {
            float bk = -1e30f, bs = 0.0f; int32_t be = 0x7fffffff;
            for (int e = lane; e < E; e += 32) {
                bool used = false; for (int p = 0; p < r; ++p) if (chosen[p] == e) used = true;
                if (used) continue;
                const float lg = lr[e], s = sigmoid_f32(lg), k = (bias_on_logits ? lg : s) + (biases ? biases[e] : 0.0f);
                if (k > bk) { bk = k; bs = s; be = e; }
            }
            w31_wave_argmax3(bk, be, bs); chosen[r] = be;
            if (be == 0x7fffffff) { if (lane == r) { my_e = -1; my_s = 0.0f; } continue; }
            denom += bs; if (lane == r) { my_e = be; my_s = bs; }
        }
    }
    if (lane < topk) {
        const float inv = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        top_ids[static_cast<int64_t>(row) * topk + lane] = my_e;
        top_weights[static_cast<int64_t>(row) * topk + lane] = my_s * inv;
    }
}

}  // extern "C"
