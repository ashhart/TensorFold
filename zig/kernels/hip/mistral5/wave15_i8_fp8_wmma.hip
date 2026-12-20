// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 22A native gfx1201 INT8/FP8 (768 TOPS) WMMA + i8w32->FP8.
#include "exl3_common.hpp"
namespace {
typedef uint32_t w15m_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w15m_nt_u4(const void* p) {
    const w15m_u32x4 v = __builtin_nontemporal_load(gl(reinterpret_cast<const w15m_u32x4*>(p))); return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint16_t w15m_ld_u16(const uint16_t* p) { return *gl(p); }
__device__ __forceinline__ f32x8 w15m_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w15m_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w15m_wmma_i8_ss(i32x2 a, i32x2 b, i32x8 c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false); }
__device__ __forceinline__ f32x8 w15m_wmma_fp8(i32x2 a, i32x2 b, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); }
template <int CTRL> __device__ __forceinline__ float w15m_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w15m_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w15m_grp8_max(float v) {
    v = fmaxf(v, w15m_dpp_f<0xb1>(v)); v = fmaxf(v, w15m_dpp_f<0x4e>(v));
    return fmaxf(v, w15m_perm16_f(v, 0x32107654u, 0xba98fedcu));
}
__device__ __forceinline__ float w15m_wave_max(float v) {
    v = w15m_grp8_max(v); v = fmaxf(v, w15m_perm16_f(v, 0xfedcba98u, 0x76543210u));
    const int vi = static_cast<int>(__float_as_uint(v));
    return fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false))));
}
__device__ __forceinline__ uint32_t w15m_pack_fp8_4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false), true);
}
__device__ __forceinline__ uint32_t w20_i8x4_to_fp8(uint32_t u, float sg) {
    return w15m_pack_fp8_4(static_cast<float>(static_cast<int8_t>(u)) * sg, static_cast<float>(static_cast<int8_t>(u >> 8)) * sg,
                           static_cast<float>(static_cast<int8_t>(u >> 16)) * sg, static_cast<float>(static_cast<int8_t>(u >> 24)) * sg);
}
__device__ __forceinline__ void w16_st64_swz(void* base, int row, int kl, uint4 v) {
    const int sr = (row >> 1) & 7, kl_s = kl ^ (sr >> 1);
    *reinterpret_cast<uint4*>(static_cast<uint8_t*>(base) + row * 64 + kl_s * 16) = (sr & 1) ? make_uint4(v.z, v.w, v.x, v.y) : v;
}
__device__ __forceinline__ i32x2 w16_ld64_swz(const void* base, int row, int c8) {
    const uint2 r = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(base) + row * 64 + (c8 ^ ((row >> 1) & 7)) * 8);
    return i32x2{static_cast<int>(r.x), static_cast<int>(r.y)};
}
__device__ __forceinline__ void w22_lds_barrier() { asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ int w21_opaque_i32(int x) { asm volatile("" : "+v"(x)); return x; }
// Commutative g32 swizzle: 1x ds_store_b128 + 1x ds_load_b128 per g32 group, 0 bank conflicts.
__device__ __forceinline__ void w19_st128_swz(void* base, int row, int kl, uint4 v) {
    *reinterpret_cast<uint4*>(static_cast<uint8_t*>(base) + row * 128 + (kl ^ (row & 7)) * 16) = v;
}
__device__ __forceinline__ uint4 w19_ld128_swz(const void* base, int row, int kl) {
    return *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(base) + row * 128 + (kl ^ (row & 7)) * 16);
}
// L1-cached 8B scale loader (zero sub-16B NT loads on gfx1201).
__device__ __forceinline__ float4 w19_ld_wsc4(const uint16_t* ws, int g0, int ng, bool ok) {
    if (!ok) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (((ng & 3) == 0) && g0 + 4 <= ng) {
        const uint2 u = *gl(reinterpret_cast<const uint2*>(ws + g0));
        return make_float4(__half2float(__builtin_bit_cast(__half, static_cast<uint16_t>(u.x & 0xffffu))), __half2float(__builtin_bit_cast(__half, static_cast<uint16_t>(u.x >> 16))),
                           __half2float(__builtin_bit_cast(__half, static_cast<uint16_t>(u.y & 0xffffu))), __half2float(__builtin_bit_cast(__half, static_cast<uint16_t>(u.y >> 16))));
    }
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 4; ++i) if (g0 + i < ng) s[i] = __half2float(__builtin_bit_cast(__half, *gl(ws + g0 + i)));
    return make_float4(s[0], s[1], s[2], s[3]);
}
__device__ __forceinline__ float w19_f4_at(float4 v, int g) { return (g == 0) ? v.x : ((g == 1) ? v.y : ((g == 2) ? v.z : v.w)); }
__device__ __forceinline__ void w19_acc_f4(f32x8& acc, i32x8 t, const float* xsc_p, float wsc) {
    const float4 sa = *reinterpret_cast<const float4*>(xsc_p), sb = *reinterpret_cast<const float4*>(xsc_p + 4);
    acc[0] = fmaf(static_cast<float>(t[0]), sa.x * wsc, acc[0]); acc[1] = fmaf(static_cast<float>(t[1]), sa.y * wsc, acc[1]);
    acc[2] = fmaf(static_cast<float>(t[2]), sa.z * wsc, acc[2]); acc[3] = fmaf(static_cast<float>(t[3]), sa.w * wsc, acc[3]);
    acc[4] = fmaf(static_cast<float>(t[4]), sb.x * wsc, acc[4]); acc[5] = fmaf(static_cast<float>(t[5]), sb.y * wsc, acc[5]);
    acc[6] = fmaf(static_cast<float>(t[6]), sb.z * wsc, acc[6]); acc[7] = fmaf(static_cast<float>(t[7]), sb.w * wsc, acc[7]);
}
__device__ __forceinline__ void w16_swizzle_cta(int& nb, int& mb, int gw = 8) {
    const int nN = static_cast<int>(gridDim.x), nM = static_cast<int>(gridDim.y);
    const int lid = static_cast<int>(blockIdx.y) * nN + static_cast<int>(blockIdx.x), grp_sz = gw * nM;
    const int grp_id = lid / grp_sz, in_grp = lid - grp_id * grp_sz, nb_base = grp_id * gw, grp_w = min(gw, nN - nb_base);
    nb = nb_base + (in_grp % grp_w); mb = in_grp / grp_w;
}
__device__ __forceinline__ void w16_store_y(void* y, int32_t y_dtype, int64_t oidx, float v) {
    if (y_dtype == 2) static_cast<float*>(y)[oidx] = v; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v);
}
__device__ __forceinline__ int w19_sudot4_u4(uint4 a, uint4 b) {
    int d = __builtin_amdgcn_sudot4(true, static_cast<int>(a.x), true, static_cast<int>(b.x), 0, false);
    d = __builtin_amdgcn_sudot4(true, static_cast<int>(a.y), true, static_cast<int>(b.y), d, false);
    d = __builtin_amdgcn_sudot4(true, static_cast<int>(a.z), true, static_cast<int>(b.z), d, false);
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a.w), true, static_cast<int>(b.w), d, false);
}
__device__ __forceinline__ int w16_mtile(int wm, int m) { return (m & 1) + (wm << 1) + ((m >> 1) << 2); }
__device__ __forceinline__ i32x2 w22_u2i(uint2 v) { return i32x2{static_cast<int>(v.x), static_cast<int>(v.y)}; }

union __align__(16) W19I8Smem {
    struct { int8_t w[8][16 * 128]; int8_t x[64 * 128]; float xsc[4][64]; } sm;
    struct { int8_t a[128 * 128]; int8_t b[128 * 128]; } lg;
    union { uint16_t bf16[64 * 128]; float f32[32 * 128]; } epi;
    float part[4 * 2 * 256];
};

// Shared BK=128 coalesced 128B/row NT weight-streaming body: M=9..32 (KS=true, BN=64), M=33..64 (BN=128).
template <bool KS>
__device__ __forceinline__ void w19_i8_small_body(
    W19I8Smem& smem, const int8_t* w, const uint16_t* w_scales_f16, const int8_t* x_i8, const float* x_sc_g32,
    void* y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int tid, int wave, int lane, int h, int mr) {
    constexpr int MT = KS ? 2 : 4, BN = KS ? 64 : 128;
    const int ng = K >> 5, nsteps = (ng + 3) >> 2, row_w = lane >> 3, sub = lane & 7;
    const int ks = KS ? (wave & 1) : 0, n0 = static_cast<int>(blockIdx.x) * BN;
    const int nbase = KS ? (n0 + (wave >> 1) * 16) : (n0 + wave * 16);
    const int shalf = nsteps >> 1, s0 = KS ? (ks * shalf) : 0, s1 = (KS && ks == 0) ? shalf : nsteps;
    const int ltid = KS ? ((wave >> 1) * 32 + lane) : tid;
    const int xr0 = ltid >> 3, xkl = ltid & 7, xbase = KS ? (ks * 32) : 0, gn_mr = nbase + mr;
    const bool gn_mr_ok = (gn_mr < N);
    f32x8 acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = w15m_zf();
    auto ld_step = [&](int step, uint4 (&wv)[4], uint4 (&xv)[2], float4& ws4) {
        const int g0 = step * 4, ko = g0 * 32 + sub * 16, xko = g0 * 32 + xkl * 16;
        const bool k_ok = (ko < K), xk_ok = (xko < K);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gn = nbase + ri * 4 + row_w;
            wv[ri] = (k_ok && gn < N) ? w15m_nt_u4(w + static_cast<int64_t>(gn) * K + ko) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int rr = xr0 + ri * (KS ? 16 : 32);
            xv[ri] = (xk_ok && rr < rows) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(rr) * K + xko) : make_uint4(0u, 0u, 0u, 0u);
        }
        ws4 = w19_ld_wsc4(w_scales_f16 + static_cast<int64_t>(gn_mr) * ng, g0, ng, gn_mr_ok);
    };
    auto st_step = [&](int step, const uint4 (&wv)[4], const uint4 (&xv)[2]) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) w19_st128_swz(smem.sm.w[wave], ri * 4 + row_w, sub, wv[ri]);
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) w19_st128_swz(smem.sm.x, xbase + xr0 + ri * (KS ? 16 : 32), xkl, xv[ri]);
        const int gl = ltid >> (KS ? 5 : 6), rr = ltid & (KS ? 31 : 63), gg = step * 4 + gl;
        smem.sm.xsc[gl][xbase + rr] = (rr < rows && gg < ng) ? x_sc_g32[static_cast<int64_t>(rr) * ng + gg] : 0.0f;
    };
    float4 ws4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (s0 < s1) { uint4 w0[4], x0[2]; ld_step(s0, w0, x0, ws4); st_step(s0, w0, x0); }
    w22_lds_barrier();
    for (int s = s0; s < s1; ++s) {
        uint4 wv_n[4], xv_n[2]; float4 ws4_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (s + 1 < s1) ld_step(s + 1, wv_n, xv_n, ws4_n);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const float wsc = w19_f4_at(ws4, g);
            const uint4 bv = w19_ld128_swz(smem.sm.w[wave], mr, g * 2 + h);
            const i32x2 b0{static_cast<int>(bv.x), static_cast<int>(bv.y)}, b1{static_cast<int>(bv.z), static_cast<int>(bv.w)};
#pragma unroll
            for (int m = 0; m < MT; m += 2) {
                const uint4 a0v = w19_ld128_swz(smem.sm.x, xbase + m * 16 + mr, g * 2 + h);
                const uint4 a1v = w19_ld128_swz(smem.sm.x, xbase + (m + 1) * 16 + mr, g * 2 + h);
                i32x8 t0 = w15m_wmma_i8_ss(i32x2{static_cast<int>(a0v.z), static_cast<int>(a0v.w)}, b1,
                                           w15m_wmma_i8_ss(i32x2{static_cast<int>(a0v.x), static_cast<int>(a0v.y)}, b0, w15m_zi()));
                i32x8 t1 = w15m_wmma_i8_ss(i32x2{static_cast<int>(a1v.z), static_cast<int>(a1v.w)}, b1,
                                           w15m_wmma_i8_ss(i32x2{static_cast<int>(a1v.x), static_cast<int>(a1v.y)}, b0, w15m_zi()));
                w19_acc_f4(acc[m], t0, &smem.sm.xsc[g][xbase + m * 16 + 8 * h], wsc);
                w19_acc_f4(acc[m + 1], t1, &smem.sm.xsc[g][xbase + (m + 1) * 16 + 8 * h], wsc);
            }
        }
        if (s + 1 < s1) { w22_lds_barrier(); st_step(s + 1, wv_n, xv_n); ws4 = ws4_n; w22_lds_barrier(); }
    }
    if constexpr (KS) {
        w22_lds_barrier();
        if (ks == 1) { float* dst = smem.part + (wave >> 1) * 512 + lane * 8; for (int e = 0; e < 8; ++e) { dst[e] = acc[0][e]; dst[256 + e] = acc[1][e]; } }
        w22_lds_barrier();
        if (ks == 0) { const float* src = smem.part + (wave >> 1) * 512 + lane * 8; for (int e = 0; e < 8; ++e) { acc[0][e] += src[e]; acc[1][e] += src[256 + e]; } }
    }
    w22_lds_barrier();
    const bool vec_out = (n0 + BN <= N) && ((N & 7) == 0), wr = (!KS || ks == 0);
    const int c_loc = (KS ? (wave >> 1) : wave) * 16 + mr;
    if (y_dtype != 2) {
        if (wr) for (int m = 0; m < MT; ++m) for (int e = 0; e < 8; ++e) smem.epi.bf16[(m * 16 + 8 * h + e) * BN + c_loc] = f32_to_bf16_rn(acc[m][e]);
        w22_lds_barrier();
        constexpr int T8 = BN >> 3, RS = 256 / T8;
        const int c8 = (tid & (T8 - 1)) * 8, r0 = tid / T8;
        for (int rr = r0; rr < rows; rr += RS) {
            uint16_t* dst = static_cast<uint16_t*>(y) + static_cast<int64_t>(rr) * N + n0 + c8;
            const uint16_t* src = smem.epi.bf16 + rr * BN + c8;
            if (vec_out) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            else for (int j = 0; j < 8; ++j) if (n0 + c8 + j < N) dst[j] = src[j];
        }
    } else {
        constexpr int NP = KS ? 1 : 2, T4 = BN >> 2, RS = 256 / T4;
        const int c4 = (tid & (T4 - 1)) * 4, r0 = tid / T4;
        for (int p = 0; p < NP; ++p) {
            if (wr) for (int ms = 0; ms < 2; ++ms) for (int e = 0; e < 8; ++e) smem.epi.f32[(ms * 16 + 8 * h + e) * BN + c_loc] = acc[p * 2 + ms][e];
            w22_lds_barrier();
            for (int sm_r = r0; sm_r < 32; sm_r += RS) {
                const int rr = p * 32 + sm_r; if (rr >= rows) continue;
                float* dst = static_cast<float*>(y) + static_cast<int64_t>(rr) * N + n0 + c4;
                const float* src = smem.epi.f32 + sm_r * BN + c4;
                if (vec_out) *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
                else for (int j = 0; j < 4; ++j) if (n0 + c4 + j < N) dst[j] = src[j];
            }
            if (p + 1 < NP) w22_lds_barrier();
        }
    }
}
}  // namespace
extern "C" {
// Vectorized per-32-group BF16 -> INT8 + f32 scale (8 lanes per 32-group, 32 groups per 256-thread block).
__global__ void __launch_bounds__(256) tf_ml5_w15_quant_bf16_to_i8_g32(
    const uint16_t* __restrict__ x, int8_t* __restrict__ x_i8, float* __restrict__ x_sc, int32_t rows, int32_t K) {
    const int r = blockIdx.y, grp = static_cast<int>(blockIdx.x) * 32 + (threadIdx.x >> 3), sub = threadIdx.x & 7, ng = K >> 5;
    if (r >= rows || grp >= ng) return;
    const int col = grp * 32 + sub * 4; float v[4]; load_bf16_4(x + static_cast<int64_t>(r) * K + col, v);
    const float amax = w15m_grp8_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    *reinterpret_cast<uint32_t*>(x_i8 + static_cast<int64_t>(r) * K + col) =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v[0] * inv)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v[1] * inv)))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v[2] * inv)))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v[3] * inv)))) << 24);
    if (sub == 0) x_sc[static_cast<int64_t>(r) * ng + grp] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
}
// Vectorized per-32-group BF16 -> OCP FP8 E4M3 + f32 scale (compact rows or sorted_pairs indexed).
__global__ void __launch_bounds__(256) tf_ml5_w15_quant_bf16_to_fp8_g32(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ sorted_pairs, const int32_t* __restrict__ n_active,
    uint8_t* __restrict__ x_fp8, float* __restrict__ x_sc, int32_t rows, int32_t topk, int32_t K) {
    const int sidx = blockIdx.y, limit = (n_active != nullptr) ? n_active[1] : rows;
    const int grp = static_cast<int>(blockIdx.x) * 32 + (threadIdx.x >> 3), sub = threadIdx.x & 7, ng = K >> 5;
    if (sidx >= limit || grp >= ng) return;
    const int src_row = (sorted_pairs != nullptr) ? (sorted_pairs[sidx] / topk) : sidx, col = grp * 32 + sub * 4;
    float v[4]; load_bf16_4(x + static_cast<int64_t>(src_row) * K + col, v);
    const float amax = w15m_grp8_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<int64_t>(sidx) * K + col) = w15m_pack_fp8_4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    if (sub == 0) x_sc[static_cast<int64_t>(sidx) * ng + grp] = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
}

// Per-row BF16 -> OCP FP8 E4M3 + f32 row scale for per-row FP8 dense WMMA (768 TOPS).
__global__ void __launch_bounds__(256) tf_ml5_w15_quant_bf16_to_fp8_row(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ x_fp8, float* __restrict__ x_sc, int32_t rows, int32_t K) {
    const int r = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (r >= rows) return;
    __shared__ float s_max[8];
    const uint16_t* src = x + static_cast<int64_t>(r) * K; uint8_t* dst = x_fp8 + static_cast<int64_t>(r) * K;
    float amax = 0.0f;
    for (int col = tid * 4; col < K; col += 1024) {
        float v[4]; load_bf16_4(src + col, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    if (lane == 0) s_max[wave] = w15m_wave_max(amax);
    w22_lds_barrier();
    float atot = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_max[w]);
    const float inv = (atot > 0.0f) ? (448.0f / atot) : 0.0f;
    if (tid == 0) x_sc[r] = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
    for (int col = tid * 4; col < K; col += 1024) {
        float v[4]; load_bf16_4(src + col, v);
        *reinterpret_cast<uint32_t*>(dst + col) = w15m_pack_fp8_4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    }
}
// Wave 22A 1-pass pipelined int8_w32 -> per-row OCP FP8 E4M3 + f32 row scale (L3-hot store for 768-TOPS GEMM).
__global__ void __launch_bounds__(128) tf_ml5_w20_i8w32_dequant_to_fp8(
    const int8_t* __restrict__ w_i8, const uint16_t* __restrict__ w_scales_f16,
    uint8_t* __restrict__ w_fp8, float* __restrict__ w_row_sc, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;
    const int ng = K >> 5, half = lane & 1, g0 = lane >> 1;
    const uint16_t* ws = w_scales_f16 + static_cast<int64_t>(n) * ng;
    float max_sc = 0.0f;
    for (int g = lane; g < ng; g += 32) max_sc = fmaxf(max_sc, fabsf(__half2float(__builtin_bit_cast(__half, ws[g]))));
    max_sc = w15m_wave_max(max_sc);
    const float inv_row = (max_sc > 0.0f) ? (448.0f / (127.0f * max_sc)) : 0.0f;
    if (lane == 0) w_row_sc[n] = max_sc * (127.0f / 448.0f);
    const uint4* src = reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(n) * K);
    uint4* dst = reinterpret_cast<uint4*>(w_fp8 + static_cast<int64_t>(n) * K);
    if (g0 < ng) {
        float sg = __half2float(__builtin_bit_cast(__half, ws[g0])) * inv_row; uint4 v = w15m_nt_u4(src + g0 * 2 + half);
        for (int g = g0; g < ng; g += 16) {
            const int gn = g + 16; float sgn = 0.0f; uint4 vn = make_uint4(0u, 0u, 0u, 0u);
            if (gn < ng) { sgn = __half2float(__builtin_bit_cast(__half, ws[gn])) * inv_row; vn = w15m_nt_u4(src + gn * 2 + half); }
            dst[g * 2 + half] = make_uint4(w20_i8x4_to_fp8(v.x, sg), w20_i8x4_to_fp8(v.y, sg),
                                           w20_i8x4_to_fp8(v.z, sg), w20_i8x4_to_fp8(v.w, sg));
            sg = sgn; v = vn;
        }
    }
}
// High-bandwidth M=1 int8_w32 GEMV using uint4 NT loads + native gfx1201 v_dot4_i32_iu8 (sudot4).
__global__ void __launch_bounds__(128) tf_ml5_w15_i8w32_gemv_r1_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16, const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc_g32, void* __restrict__ y, int32_t y_dtype, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;
    const int ng = K >> 5, half = lane & 1, g0 = lane >> 1;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K), *x4 = reinterpret_cast<const uint4*>(x_i8);
    const uint16_t* ws = w_scales_f16 + static_cast<int64_t>(n) * ng;
    float acc = 0.0f;
    for (int g = g0; g < ng; g += 16)
        acc = fmaf(__half2float(__builtin_bit_cast(__half, w15m_ld_u16(ws + g))) * x_sc_g32[g],
                   static_cast<float>(w19_sudot4_u4(w15m_nt_u4(w4 + g * 2 + half), x4[g * 2 + half])), acc);
    acc = wave_reduce_sum(acc);
    if (lane == 0) w16_store_y(y, y_dtype, n, acc);
}
// M=1..8 int8_w32 GEMV reading weights ONCE across all rows via uint4 NT loads + sudot4.
__global__ void __launch_bounds__(128) tf_ml5_w15_i8w32_gemv_mr_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16, const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc_g32, void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N || rows <= 0 || rows > 8) return;
    const int ng = K >> 5, half = lane & 1, g0 = lane >> 1, k4 = K >> 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K), *x4 = reinterpret_cast<const uint4*>(x_i8);
    const uint16_t* ws = w_scales_f16 + static_cast<int64_t>(n) * ng;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = g0; g < ng; g += 16) {
        const uint4 wv = w15m_nt_u4(w4 + g * 2 + half);
        const float wsc = __half2float(__builtin_bit_cast(__half, w15m_ld_u16(ws + g))); const int xoff = g * 2 + half;
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r < rows)
            acc[r] = fmaf(wsc * x_sc_g32[static_cast<int64_t>(r) * ng + g], static_cast<float>(w19_sudot4_u4(wv, x4[static_cast<int64_t>(r) * k4 + xoff])), acc[r]);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) if (r < rows) {
        const float v = wave_reduce_sum(acc[r]); if (lane == 0) w16_store_y(y, y_dtype, static_cast<int64_t>(r) * N + n, v);
    }
}

// Wave 19C/37B BK=128 coalesced INT8 WMMA GEMM: M<=32 (BN=64 2xKS), M<=64 (BN=128, 2 CTA/CU), M>64 (BM=128 BN=128).
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8))) tf_ml5_w15_i8w32_wmma_gemm(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16, const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc_g32, void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = lane >> 4, mr = lane & 15;
    __shared__ W19I8Smem smem;
    if (rows <= 32) { w19_i8_small_body<true>(smem, w, w_scales_f16, x_i8, x_sc_g32, y, y_dtype, rows, N, K, tid, wave, lane, h, mr); return; }
    if (rows <= 64) { w19_i8_small_body<false>(smem, w, w_scales_f16, x_i8, x_sc_g32, y, y_dtype, rows, N, K, tid, wave, lane, h, mr); return; }
        const int ng = K >> 5, nsteps = (ng + 3) >> 2;
    int nb, mb; w16_swizzle_cta(nb, mb);
    const int n0 = nb * 128, m0 = mb * 128, wm = wave >> 2, wn = wave & 3, r0 = tid >> 3, kl = tid & 7;
    const int n_r0 = wn * 32 + mr, n_r1 = n_r0 + 16, col0 = n0 + n_r0, col1 = n0 + n_r1;
    const bool col0_ok = (col0 < N), col1_ok = (col1 < N), has_hi_m = (m0 + 64 < rows);
    f32x8 acc[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m) { acc[m][0] = w15m_zf(); acc[m][1] = w15m_zf(); }
    for (int s = 0; s < nsteps; ++s) {
        const int g0 = s * 4, ko = g0 * 32 + kl * 16; const bool k_ok = (ko < K);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gra = m0 + ri * 32 + r0, grb = n0 + ri * 32 + r0;
            w19_st128_swz(smem.lg.a, ri * 32 + r0, kl, (k_ok && gra < rows) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(gra) * K + ko) : make_uint4(0u, 0u, 0u, 0u));
            w19_st128_swz(smem.lg.b, ri * 32 + r0, kl, (k_ok && grb < N) ? *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(grb) * K + ko) : make_uint4(0u, 0u, 0u, 0u));
        }
        w22_lds_barrier();
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gg = g0 + g;
            const float wsc0 = (col0_ok && gg < ng) ? __half2float(__builtin_bit_cast(__half, w15m_ld_u16(w_scales_f16 + static_cast<int64_t>(col0) * ng + gg))) : 0.0f;
            const float wsc1 = (col1_ok && gg < ng) ? __half2float(__builtin_bit_cast(__half, w15m_ld_u16(w_scales_f16 + static_cast<int64_t>(col1) * ng + gg))) : 0.0f;
            const uint4 bv0 = w19_ld128_swz(smem.lg.b, n_r0, g * 2 + h), bv1 = w19_ld128_swz(smem.lg.b, n_r1, g * 2 + h);
            const i32x2 b0_0{static_cast<int>(bv0.x), static_cast<int>(bv0.y)}, b1_0{static_cast<int>(bv0.z), static_cast<int>(bv0.w)};
            const i32x2 b0_1{static_cast<int>(bv1.x), static_cast<int>(bv1.y)}, b1_1{static_cast<int>(bv1.z), static_cast<int>(bv1.w)};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= 2 && !has_hi_m) continue;
                const int mt = w16_mtile(wm, m), asc_r = m0 + mt * 16 + 8 * h + mr;
                const float asc_l = (mr < 8 && asc_r < rows && gg < ng) ? x_sc_g32[static_cast<int64_t>(asc_r) * ng + gg] : 0.0f;
                const uint4 av = w19_ld128_swz(smem.lg.a, mt * 16 + mr, g * 2 + h);
                const i32x2 a0{static_cast<int>(av.x), static_cast<int>(av.y)}, a1{static_cast<int>(av.z), static_cast<int>(av.w)};
                i32x8 t0 = w15m_wmma_i8_ss(a1, b1_0, w15m_wmma_i8_ss(a0, b0_0, w15m_zi()));
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int e = 0; e < 8; ++e) { const uint32_t sel = 0x11111111u * static_cast<uint32_t>(e); acc[m][0][e] = fmaf(static_cast<float>(t0[e]), w15m_perm16_f(asc_l, sel, sel) * wsc0, acc[m][0][e]); }
                i32x8 t1 = w15m_wmma_i8_ss(a1, b1_1, w15m_wmma_i8_ss(a0, b0_1, w15m_zi()));
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int e = 0; e < 8; ++e) { const uint32_t sel = 0x11111111u * static_cast<uint32_t>(e); acc[m][1][e] = fmaf(static_cast<float>(t1[e]), w15m_perm16_f(asc_l, sel, sel) * wsc1, acc[m][1][e]); }
            }
        }
        if (s + 1 < nsteps) w22_lds_barrier();
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int mt = w16_mtile(wm, m);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rr = m0 + mt * 16 + 8 * h + e; if (rr >= rows) continue;
            const int64_t rbase = static_cast<int64_t>(rr) * N;
            if (col0_ok) w16_store_y(y, y_dtype, rbase + col0, acc[m][0][e]);
            if (col1_ok) w16_store_y(y, y_dtype, rbase + col1, acc[m][1][e]);
        }
    }
}
// Wave 31A BM=128 BN=256 BK=64 double-buffered 48KB LDS, 1-barrier, ds_store_b128, 4x4 WMMA + uint4 epilogue.
__global__ void __launch_bounds__(256, 1) tf_ml5_w15_fp8_wmma_gemm(
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scales, const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scales, void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = lane >> 4, mr = lane & 15;
    __shared__ __align__(16) union {
        struct { uint8_t w[2][8][16 * 64]; } sm; float part[4 * 2 * 256];
        struct { uint8_t a[128 * 64]; uint8_t b[256 * 64]; } lg[2];
        struct { union { uint16_t bf16[64 * 256]; float f32[32 * 256]; } buf; float xsc[128]; } epi;
    } smem;
    if (rows <= 32) {
        const int nks = (K + 63) >> 6, ntile = static_cast<int>(blockIdx.x) * 4 + (wave >> 1), ks_w = wave & 1;
        const int nbase = ntile * 16, khalf = nks >> 1, k0 = ks_w * khalf, k1 = (ks_w == 0) ? khalf : nks;
        const int wr = lane >> 1, wh = lane & 1, gn = nbase + wr;
        const bool two_m = (rows > 16), gn_ok = (gn < N);
        f32x8 acc0 = w15m_zf(), acc1 = w15m_zf();
        auto ld_w2 = [&](int ks_i, uint4& v0, uint4& v1) {
            const int kb = ks_i * 64 + wh * 16;
            v0 = (gn_ok && kb < K) ? w15m_nt_u4(w_fp8 + static_cast<int64_t>(gn) * K + kb) : make_uint4(0u, 0u, 0u, 0u);
            v1 = (gn_ok && kb + 32 < K) ? w15m_nt_u4(w_fp8 + static_cast<int64_t>(gn) * K + kb + 32) : make_uint4(0u, 0u, 0u, 0u);
        };
        if (k0 < k1) {
            uint4 w0, w1; ld_w2(k0, w0, w1); w16_st64_swz(smem.sm.w[0][wave], wr, wh, w0); w16_st64_swz(smem.sm.w[0][wave], wr, wh + 2, w1); lds_fence();
            for (int ks_i = k0; ks_i < k1; ++ks_i) {
                const int buf = (ks_i - k0) & 1, kb = ks_i * 64; uint4 wn0 = make_uint4(0u, 0u, 0u, 0u), wn1 = wn0;
                if (ks_i + 1 < k1) ld_w2(ks_i + 1, wn0, wn1);
                for (int kt = 0; kt < 4; ++kt) {
                    const int ko = kb + kt * 16 + h * 8; const i32x2 bf = w16_ld64_swz(smem.sm.w[buf][wave], mr, kt * 2 + h);
                    const uint2 a0r = (mr < rows && ko < K) ? *reinterpret_cast<const uint2*>(x_fp8 + static_cast<size_t>(mr) * K + ko) : make_uint2(0u, 0u);
                    acc0 = w15m_wmma_fp8(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, bf, acc0);
                    if (two_m) {
                        const uint2 a1r = (16 + mr < rows && ko < K) ? *reinterpret_cast<const uint2*>(x_fp8 + static_cast<size_t>(16 + mr) * K + ko) : make_uint2(0u, 0u);
                        acc1 = w15m_wmma_fp8(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, bf, acc1);
                    }
                }
                if (ks_i + 1 < k1) { w16_st64_swz(smem.sm.w[buf ^ 1][wave], wr, wh, wn0); w16_st64_swz(smem.sm.w[buf ^ 1][wave], wr, wh + 2, wn1); lds_fence(); }
            }
        }
        w22_lds_barrier();
        if (ks_w == 1) { float* dst = smem.part + (wave >> 1) * 512 + lane * 8; for (int e = 0; e < 8; ++e) { dst[e] = acc0[e]; if (two_m) dst[256 + e] = acc1[e]; } }
        w22_lds_barrier();
        if (ks_w == 0 && nbase + mr < N) {
            const int col = nbase + mr; const float wsc = w_scales[col], *src = smem.part + (wave >> 1) * 512 + lane * 8;
            for (int e = 0; e < 8; ++e) {
                const int rr0 = 8 * h + e, rr1 = 16 + rr0;
                if (rr0 < rows) w16_store_y(y, y_dtype, static_cast<int64_t>(rr0) * N + col, (acc0[e] + src[e]) * wsc * x_scales[rr0]);
                if (two_m && rr1 < rows) w16_store_y(y, y_dtype, static_cast<int64_t>(rr1) * N + col, (acc1[e] + src[256 + e]) * wsc * x_scales[rr1]);
            }
        }
        return;
    }
    int nb, mb; w16_swizzle_cta(nb, mb, 4);
    const int n0 = nb * 256, m0 = mb * 128, wm = wave >> 2, wn = wave & 3, r0 = tid >> 2, kl = tid & 3, nsteps = (K + 63) >> 6;
    const bool full_a = (m0 + 128 <= rows), full_b = (n0 + 256 <= N), full_k = ((K & 63) == 0), full_tile = full_a && full_b && full_k;
    const bool vec_out = full_b && ((N & 7) == 0);
    const uint32_t st_off = static_cast<uint32_t>(r0 * 64 + (kl ^ ((r0 >> 1) & 3)) * 16);
    const int st_swap = __builtin_amdgcn_readfirstlane(wave & 1);
    const uint32_t a_rb = static_cast<uint32_t>((wm * 64 + mr) * 64), b_rb = static_cast<uint32_t>((wn * 64 + mr) * 64);
    const uint32_t mr_q = static_cast<uint32_t>((mr >> 1) & 3), h_sw = static_cast<uint32_t>(h ^ (mr >> 3)) * 8u;
    f32x8 acc[4][4]; for (int m = 0; m < 4; ++m) for (int n = 0; n < 4; ++n) acc[m][n] = w15m_zf();
    auto st_a = [&](int b, const uint4 (&ga)[2]) {
        uint8_t* p = smem.lg[b].a + st_off;
        if (!st_swap) { *reinterpret_cast<uint4*>(p) = ga[0]; *reinterpret_cast<uint4*>(p + 4096) = ga[1]; }
        else { *reinterpret_cast<uint4*>(p) = make_uint4(ga[0].z, ga[0].w, ga[0].x, ga[0].y); *reinterpret_cast<uint4*>(p + 4096) = make_uint4(ga[1].z, ga[1].w, ga[1].x, ga[1].y); }
    };
    auto st_b = [&](int b, const uint4 (&gb)[4]) {
        uint8_t* p = smem.lg[b].b + st_off;
        if (!st_swap) { for (int ri = 0; ri < 4; ++ri) *reinterpret_cast<uint4*>(p + ri * 4096) = gb[ri]; }
        else { for (int ri = 0; ri < 4; ++ri) *reinterpret_cast<uint4*>(p + ri * 4096) = make_uint4(gb[ri].z, gb[ri].w, gb[ri].x, gb[ri].y); }
    };
    auto ld_k = [&](int b, int k, i32x2 (&a)[4], i32x2 (&bv)[4]) {
        const uint32_t co = ((static_cast<uint32_t>(k) ^ mr_q) << 4) + h_sw;
        const uint8_t* pa = smem.lg[b].a + a_rb + co; const uint8_t* pb = smem.lg[b].b + b_rb + co;
        a[0] = w22_u2i(*reinterpret_cast<const uint2*>(pa)); a[1] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 1024));
        a[2] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 2048)); a[3] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 3072));
        bv[0] = w22_u2i(*reinterpret_cast<const uint2*>(pb)); bv[1] = w22_u2i(*reinterpret_cast<const uint2*>(pb + 1024));
        bv[2] = w22_u2i(*reinterpret_cast<const uint2*>(pb + 2048)); bv[3] = w22_u2i(*reinterpret_cast<const uint2*>(pb + 3072));
    };
    auto mma16 = [&](const i32x2 (&a)[4], const i32x2 (&bv)[4]) {
        for (int m = 0; m < 4; ++m) for (int n = 0; n < 4; ++n) acc[m][n] = w15m_wmma_fp8(a[m], bv[n], acc[m][n]);
    };
    auto mma_tail = [&](int b) {
        i32x2 a0[4], b0[4], a1[4], b1[4]; ld_k(b, 0, a0, b0); ld_k(b, 1, a1, b1); mma16(a0, b0);
        ld_k(b, 2, a0, b0); mma16(a1, b1); ld_k(b, 3, a1, b1); mma16(a0, b0); mma16(a1, b1);
    };
    if (full_tile) {
        const uint8_t* xa_p[2] = { x_fp8 + static_cast<size_t>(m0) * K, x_fp8 + static_cast<size_t>(m0 + 64) * K };
        const uint8_t* wb_p[4]; for (int ri = 0; ri < 4; ++ri) wb_p[ri] = w_fp8 + static_cast<size_t>(n0 + ri * 64) * K;
        uint32_t voff = static_cast<uint32_t>(r0) * static_cast<uint32_t>(K) + static_cast<uint32_t>(kl * 16);
        auto ld_fast = [&](uint32_t vo, uint4 (&ga)[2], uint4 (&gb)[4]) {
            ga[0] = *reinterpret_cast<const uint4*>(xa_p[0] + vo); ga[1] = *reinterpret_cast<const uint4*>(xa_p[1] + vo);
            for (int ri = 0; ri < 4; ++ri) gb[ri] = *reinterpret_cast<const uint4*>(wb_p[ri] + vo);
        };
        if (nsteps > 0) { uint4 ga0[2], gb0[4]; ld_fast(voff, ga0, gb0); st_a(0, ga0); st_b(0, gb0); }
        w22_lds_barrier();
        for (int s = 0; s + 1 < nsteps; ++s) {
            const int cur = s & 1, nxt = cur ^ 1; uint4 ga_n[2], gb_n[4]; voff += 64u; ld_fast(voff, ga_n, gb_n);
            i32x2 a0[4], b0[4], a1[4], b1[4]; ld_k(cur, 0, a0, b0); ld_k(cur, 1, a1, b1);
            __builtin_amdgcn_s_setprio(1);
            mma16(a0, b0); ld_k(cur, 2, a0, b0); mma16(a1, b1); ld_k(cur, 3, a1, b1);
            mma16(a0, b0); st_a(nxt, ga_n); mma16(a1, b1); __builtin_amdgcn_s_setprio(0); st_b(nxt, gb_n);
            w22_lds_barrier();
        }
        if (nsteps > 0) mma_tail((nsteps - 1) & 1);
    } else {
        auto ld_edge = [&](int s, uint4 (&ga)[2], uint4 (&gb)[4]) {
            const int ko_raw = s * 64 + kl * 16, ko = full_k ? ko_raw : min(ko_raw, K - 16);
            for (int ri = 0; ri < 2; ++ri) ga[ri] = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(full_a ? (m0 + ri * 64 + r0) : min(m0 + ri * 64 + r0, rows - 1)) * K + ko);
            for (int ri = 0; ri < 4; ++ri) gb[ri] = *reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(full_b ? (n0 + ri * 64 + r0) : min(n0 + ri * 64 + r0, N - 1)) * K + ko);
        };
        auto mask_st = [&](int b, int s, uint4 (&ga)[2], uint4 (&gb)[4]) {
            const bool k_ok = full_k || (s * 64 + kl * 16 < K);
            for (int ri = 0; ri < 2; ++ri) if (!k_ok || (!full_a && m0 + ri * 64 + r0 >= rows)) ga[ri] = make_uint4(0u, 0u, 0u, 0u);
            for (int ri = 0; ri < 4; ++ri) if (!k_ok || (!full_b && n0 + ri * 64 + r0 >= N)) gb[ri] = make_uint4(0u, 0u, 0u, 0u);
            st_a(b, ga); st_b(b, gb);
        };
        if (nsteps > 0) { uint4 ga0[2], gb0[4]; ld_edge(0, ga0, gb0); mask_st(0, 0, ga0, gb0); }
        w22_lds_barrier();
        for (int s = 0; s + 1 < nsteps; ++s) { uint4 ga_n[2], gb_n[4]; ld_edge(s + 1, ga_n, gb_n); mma_tail(s & 1); mask_st((s & 1) ^ 1, s + 1, ga_n, gb_n); w22_lds_barrier(); }
        if (nsteps > 0) mma_tail((nsteps - 1) & 1);
    }
    w22_lds_barrier();
    if (tid < 128) smem.epi.xsc[tid] = (m0 + tid < rows) ? x_scales[m0 + tid] : 0.0f;
    float wsc[4]; for (int n = 0; n < 4; ++n) { const int c = n0 + wn * 64 + n * 16 + mr; wsc[n] = (c < N) ? w_scales[c] : 0.0f; }
    w22_lds_barrier();
    if (y_dtype != 2) {
        uint16_t* y16 = static_cast<uint16_t*>(y);
        for (int p = 0; p < 2; ++p) {
            for (int ms = 0; ms < 2; ++ms) for (int e = 0; e < 8; ++e) {
                const float xsc = smem.epi.xsc[wm * 64 + (2 * p + ms) * 16 + 8 * h + e]; const int sm_r = wm * 32 + ms * 16 + 8 * h + e;
                for (int n = 0; n < 4; ++n) smem.epi.buf.bf16[sm_r * 256 + wn * 64 + n * 16 + mr] = f32_to_bf16_rn(acc[2 * p + ms][n][e] * wsc[n] * xsc);
            }
            w22_lds_barrier();
            for (int ri = 0; ri < 8; ++ri) {
                const int sm_r = ri * 8 + wave, grow = m0 + ((sm_r < 32) ? (p * 32 + sm_r) : (32 + p * 32 + sm_r));
                if (grow >= rows) continue;
                uint16_t* dst = y16 + static_cast<int64_t>(grow) * N + n0 + lane * 8; const uint16_t* src = smem.epi.buf.bf16 + sm_r * 256 + lane * 8;
                if (vec_out) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                else for (int j = 0; j < 8; ++j) if (n0 + lane * 8 + j < N) dst[j] = src[j];
            }
            if (p == 0) w22_lds_barrier();
        }
    } else {
        float* yf = static_cast<float*>(y); const int col4 = (tid & 63) * 4, r_grp = tid >> 6;
        for (int m = 0; m < 4; ++m) {
            for (int e = 0; e < 8; ++e) {
                const float xsc = smem.epi.xsc[wm * 64 + m * 16 + 8 * h + e]; const int sm_r = wm * 16 + 8 * h + e;
                for (int n = 0; n < 4; ++n) smem.epi.buf.f32[sm_r * 256 + wn * 64 + n * 16 + mr] = acc[m][n][e] * wsc[n] * xsc;
            }
            w22_lds_barrier();
            for (int ri = 0; ri < 8; ++ri) {
                const int sm_r = ri * 4 + r_grp, grow = m0 + ((sm_r < 16) ? (m * 16 + sm_r) : (48 + m * 16 + sm_r));
                if (grow >= rows) continue;
                float* dst = yf + static_cast<int64_t>(grow) * N + n0 + col4; const float* src = smem.epi.buf.f32 + sm_r * 256 + col4;
                if (vec_out) *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
                else for (int j = 0; j < 4; ++j) if (n0 + col4 + j < N) dst[j] = src[j];
            }
            if (m < 3) w22_lds_barrier();
        }
    }
}
}  // extern "C"
