// SPDX-License-Identifier: Apache-2.0 | Wave 16A/27B/37F Q2-g32 Lloyd-Max + 128B NT uint4 sudot4 GEMV/MoE.
#include "common.hpp"

namespace {

using w16_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using w16_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
typedef const w16_u32x2 __attribute__((address_space(1)))* w16_gcu2_ptr;
typedef const w16_u32x4 __attribute__((address_space(1)))* w16_gcu4_ptr;
typedef const uint8_t __attribute__((address_space(1)))* w16_gcu8_ptr;
typedef const uint16_t __attribute__((address_space(1)))* w16_gcu16_ptr;

__device__ __forceinline__ void w16_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ w16_u32x4 w16_nt_ld_gu4(w16_gcu4_ptr p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ float w16_e5m3_to_f32(uint8_t s) { return __half2float(__builtin_bit_cast(__half, static_cast<uint16_t>(static_cast<uint16_t>(s) << 7))); }
__device__ __forceinline__ uint8_t w16_f32_to_e5m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v > 65504.0f) v = 65504.0f;
    uint32_t bits = (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(v))) & 0x7fffu) + 0x40u;
    return static_cast<uint8_t>((bits > 0x7b80u ? 0x7b80u : bits) >> 7);
}
template <int CTRL> __device__ __forceinline__ float w16_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w16_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w16_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w16_grp8_max(float v) { v = fmaxf(v, w16_dpp_f<0xb1>(v)); v = fmaxf(v, w16_dpp_f<0x4e>(v)); return fmaxf(v, w16_perm16_f(v, 0x32107654u, 0xba98fedcu)); }
__device__ __forceinline__ float w16_grp8_sum(float v) { v += w16_dpp_f<0xb1>(v); v += w16_dpp_f<0x4e>(v); return v + w16_perm16_f(v, 0x32107654u, 0xba98fedcu); }
__device__ __forceinline__ float w16_sub16_sum(float v) { v = w16_grp8_sum(v); return v + w16_perm16_f(v, 0xfedcba98u, 0x76543210u); }
__device__ __forceinline__ float w16_wave_sum(float v) { const float s16 = w16_sub16_sum(v); return s16 + w16_permx16_f(s16); }

__device__ __forceinline__ int w16_sudot4_q2_g32(
    uint32_t pk0, uint32_t pk1, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    uint32_t x4, uint32_t x5, uint32_t x6, uint32_t x7) {
    int d = __builtin_amdgcn_sudot4(false, static_cast<int>(pk0 & 0x03030303u), true, static_cast<int>(x0), 0, false);
    d = __builtin_amdgcn_sudot4(false, static_cast<int>((pk0 >> 2) & 0x03030303u), true, static_cast<int>(x1), d, false);
    d = __builtin_amdgcn_sudot4(false, static_cast<int>((pk0 >> 4) & 0x03030303u), true, static_cast<int>(x2), d, false);
    d = __builtin_amdgcn_sudot4(false, static_cast<int>((pk0 >> 6) & 0x03030303u), true, static_cast<int>(x3), d, false);
    d = __builtin_amdgcn_sudot4(false, static_cast<int>(pk1 & 0x03030303u), true, static_cast<int>(x4), d, false);
    d = __builtin_amdgcn_sudot4(false, static_cast<int>((pk1 >> 2) & 0x03030303u), true, static_cast<int>(x5), d, false);
    d = __builtin_amdgcn_sudot4(false, static_cast<int>((pk1 >> 4) & 0x03030303u), true, static_cast<int>(x6), d, false);
    return __builtin_amdgcn_sudot4(false, static_cast<int>((pk1 >> 6) & 0x03030303u), true, static_cast<int>(x7), d, false);
}
template <int BLOCK_THREADS, int STRIDE>
__device__ __forceinline__ void w16_load_quant_x_tile(
    const uint16_t* __restrict__ xr, int g0, int g_rem, int tid, uint32_t (*sh_x_u32)[STRIDE], float* sh_x_sc, float* sh_x_sum) {
    constexpr int GRPS_PER_STEP = BLOCK_THREADS / 8;
    const int sub = tid & 7, half_idx = sub >> 2, bpos = sub & 3, grp_base = tid >> 3;
    for (int lg = grp_base; lg < g_rem; lg += GRPS_PER_STEP) {
        const uint2 raw = *reinterpret_cast<const uint2*>(xr + ((g0 + lg) << 5) + (sub << 2));
        const float v0 = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xffffu)), v1 = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        const float v2 = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xffffu)), v3 = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        const float amax = w16_grp8_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float gsum = w16_grp8_sum((v0 + v1) + (v2 + v3));
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f, inv = (amax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
        const int bw = half_idx << 2;
        reinterpret_cast<uint8_t*>(&sh_x_u32[bw + 0][lg])[bpos] = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv)));
        reinterpret_cast<uint8_t*>(&sh_x_u32[bw + 1][lg])[bpos] = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv)));
        reinterpret_cast<uint8_t*>(&sh_x_u32[bw + 2][lg])[bpos] = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv)));
        reinterpret_cast<uint8_t*>(&sh_x_u32[bw + 3][lg])[bpos] = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv)));
        if (sub == 0) { sh_x_sc[lg] = sc; sh_x_sum[lg] = gsum; }
    }
}

typedef const uint8_t __attribute__((address_space(1)))* w16_gptr;
__device__ __forceinline__ w16_gptr w16_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return reinterpret_cast<w16_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
__device__ __forceinline__ w16_u32x4 w16_nt_u4_g(w16_gptr p) { return __builtin_nontemporal_load(reinterpret_cast<w16_gcu4_ptr>(p)); }
__device__ __forceinline__ uint4 w16_ld_u4_g(w16_gptr p) { const w16_u32x4 v = *reinterpret_cast<w16_gcu4_ptr>(p); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint2 w16_ld_u2_g(w16_gptr p) { const w16_u32x2 v = *reinterpret_cast<w16_gcu2_ptr>(p); return make_uint2(v[0], v[1]); }
__device__ __forceinline__ uint32_t w16_ld_u32_g(w16_gptr p) { return *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(p); }
__device__ __forceinline__ uint32_t w16_dpp_u32(uint32_t u) { return __builtin_amdgcn_update_dpp(u, u, 0xb1, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w16_i8b(float x) { return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(x)))); }
__device__ __forceinline__ uint32_t w16_pack_i8_4(float a, float b, float c, float d, float inv) {
    return w16_i8b(a * inv) | (w16_i8b(b * inv) << 8) | (w16_i8b(c * inv) << 16) | (w16_i8b(d * inv) << 24);
}
// 4-lane int8-g32 quant + 4x4 v_perm_b32 transpose -> ds_store_b128 + ds_store_b64 (0 ds_store_b8, 0 v_div).
__device__ __forceinline__ void w16_quant_store_g(uint4 raw, int t, uint4* dst_h0, uint4* dst_h1, float2* dst_ss) {
    const float v0 = bf16_to_f32(raw.x & 0xffffu), v1 = bf16_to_f32(raw.x >> 16);
    const float v2 = bf16_to_f32(raw.y & 0xffffu), v3 = bf16_to_f32(raw.y >> 16);
    const float v4 = bf16_to_f32(raw.z & 0xffffu), v5 = bf16_to_f32(raw.z >> 16);
    const float v6 = bf16_to_f32(raw.w & 0xffffu), v7 = bf16_to_f32(raw.w >> 16);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    float gsum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    amax = fmaxf(amax, w16_dpp_f<0xb1>(amax)); amax = fmaxf(amax, w16_dpp_f<0x4e>(amax));
    gsum += w16_dpp_f<0xb1>(gsum); gsum += w16_dpp_f<0x4e>(gsum);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
    const uint32_t a = w16_pack_i8_4(v0, v1, v2, v3, inv), b = w16_pack_i8_4(v4, v5, v6, v7, inv);
    const uint32_t c = w16_dpp_u32(a), d = w16_dpp_u32(b);
    if ((t & 1) == 0) {
        const uint32_t t0 = __builtin_amdgcn_perm(b, a, 0x05010400u), t1 = __builtin_amdgcn_perm(d, c, 0x05010400u);
        const uint32_t t2 = __builtin_amdgcn_perm(b, a, 0x07030602u), t3 = __builtin_amdgcn_perm(d, c, 0x07030602u);
        const uint4 out = make_uint4(__builtin_amdgcn_perm(t1, t0, 0x05040100u), __builtin_amdgcn_perm(t1, t0, 0x07060302u),
                                     __builtin_amdgcn_perm(t3, t2, 0x05040100u), __builtin_amdgcn_perm(t3, t2, 0x07060302u));
        if (t == 0) *dst_h0 = out; else *dst_h1 = out;
    } else if (t == 1) { *dst_ss = make_float2(sc, gsum); }
}
union __align__(16) W16Q2Smem {
    struct { uint4 x[2][8][2][8]; float2 ss[2][8][8]; } db;
    struct { uint4 x[8][2][2][8]; float2 ss[8][2][8]; } one;
};
__device__ __forceinline__ float w16_q2_dot_1row_u4(
    uint32_t pk0, uint32_t pk1, uint32_t sz_bits, const uint4 (*sh_p)[8], const float2* sh_ss, int sub, float acc) {
    const __half2 sz = __builtin_bit_cast(__half2, sz_bits);
    const uint4 x0 = sh_p[0][sub], x1 = sh_p[1][sub];
    const float2 ss = sh_ss[sub];
    const int dq = w16_sudot4_q2_g32(pk0, pk1, x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
    return fmaf(__low2float(sz) * ss.x, static_cast<float>(dq), fmaf(__high2float(sz), ss.y, acc));
}
// Unpacks q2 codes + half2(sc, zp) ONCE, reuses across REM rows via bank-free ds_load_b128 + ds_load_b64 (0B scratch).
template <int REM>
__device__ __forceinline__ void w16_q2_dot_multi_u4(
    uint32_t pk0, uint32_t pk1, uint32_t sz_bits, const uint4 (*sh_x)[2][8],
    const float2 (*sh_ss)[8], int sub, int rem, float (&acc)[8]) {
    const __half2 sz = __builtin_bit_cast(__half2, sz_bits);
    const float wsc = __low2float(sz), wzp = __high2float(sz);
    const int q0 = static_cast<int>(pk0 & 0x03030303u), q1 = static_cast<int>((pk0 >> 2) & 0x03030303u);
    const int q2 = static_cast<int>((pk0 >> 4) & 0x03030303u), q3 = static_cast<int>((pk0 >> 6) & 0x03030303u);
    const int q4 = static_cast<int>(pk1 & 0x03030303u), q5 = static_cast<int>((pk1 >> 2) & 0x03030303u);
    const int q6 = static_cast<int>((pk1 >> 4) & 0x03030303u), q7 = static_cast<int>((pk1 >> 6) & 0x03030303u);
#pragma unroll
    for (int m = 0; m < ((REM > 0) ? REM : 8); ++m) {
        if (REM > 0 || m < rem) {
            const uint4 x0 = sh_x[m][0][sub], x1 = sh_x[m][1][sub];
            const float2 ss = sh_ss[m][sub];
            int d = __builtin_amdgcn_sudot4(false, q0, true, static_cast<int>(x0.x), 0, false);
            d = __builtin_amdgcn_sudot4(false, q1, true, static_cast<int>(x0.y), d, false);
            d = __builtin_amdgcn_sudot4(false, q2, true, static_cast<int>(x0.z), d, false);
            d = __builtin_amdgcn_sudot4(false, q3, true, static_cast<int>(x0.w), d, false);
            d = __builtin_amdgcn_sudot4(false, q4, true, static_cast<int>(x1.x), d, false);
            d = __builtin_amdgcn_sudot4(false, q5, true, static_cast<int>(x1.y), d, false);
            d = __builtin_amdgcn_sudot4(false, q6, true, static_cast<int>(x1.z), d, false);
            d = __builtin_amdgcn_sudot4(false, q7, true, static_cast<int>(x1.w), d, false);
            acc[m] = fmaf(wsc * ss.x, static_cast<float>(d), fmaf(wzp, ss.y, acc[m]));
        }
    }
}

__device__ __forceinline__ float w16_q2_sym_dot_group(
    uint32_t pk0, uint32_t pk1, uint8_t sc_u8, const uint32_t (*sh_x_u32)[128],
    const float* sh_x_sc, const float* sh_x_sum, int idx, float acc) {
    const float sc = w16_e5m3_to_f32(sc_u8);
    const int dq = w16_sudot4_q2_g32(
        pk0, pk1, sh_x_u32[0][idx], sh_x_u32[1][idx], sh_x_u32[2][idx], sh_x_u32[3][idx],
        sh_x_u32[4][idx], sh_x_u32[5][idx], sh_x_u32[6][idx], sh_x_u32[7][idx]);
    return fmaf(sc, fmaf(2.0f * sh_x_sc[idx], static_cast<float>(dq), -3.0f * sh_x_sum[idx]), acc);
}

}  // namespace

extern "C" {

// Load-time GPU quantizer: MXFP4 [N, K/2] + E8M0 [N, K/32] -> symmetric q2_g32 [N, K/4] + E5M3 [N, K/32] (9 B/32).
__global__ void __launch_bounds__(256) tf_ml5_w16_quant_mxfp4_to_q2g32(
    const uint8_t* __restrict__ src_codes, const uint8_t* __restrict__ src_scales,
    uint8_t* __restrict__ dst_codes, uint8_t* __restrict__ dst_scales, int32_t N, int32_t K) {
    const int ng = K >> 5;
    const int64_t total_g = static_cast<int64_t>(N) * ng, gi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gi >= total_g) return;
    const float esc = e8m0_to_f32(src_scales[gi]);
    const uint4 pk4 = *reinterpret_cast<const uint4*>(src_codes + gi * 16);
    const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
    float vals[32], sum_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = words[w];
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float v = fp4_e2m1((u >> (4 * j)) & 0xfu) * esc; vals[w * 8 + j] = v; sum_sq += v * v; }
    }
    float sc = sqrtf(sum_sq * (1.0f / 32.0f)) * 0.50f;
    if (sc <= 0.0f) { *reinterpret_cast<uint2*>(dst_codes + gi * 8) = make_uint2(0u, 0u); dst_scales[gi] = 0u; return; }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const float inv = 0.5f / sc; float num = 0.0f, den = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float lvl = static_cast<float>(2 * min(3, max(0, __float2int_rn(vals[i] * inv + 1.5f))) - 3);
            num += vals[i] * lvl; den += lvl * lvl;
        }
        if (den > 0.0f && num > 0.0f) sc = num / den;
    }
    const uint8_t sc_u8 = w16_f32_to_e5m3(sc);
    const float sc_q = w16_e5m3_to_f32(sc_u8), inv_q = (sc_q > 0.0f) ? (0.5f / sc_q) : 0.0f;
    uint32_t out0 = 0u, out1 = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out0 |= static_cast<uint32_t>(min(3, max(0, __float2int_rn(vals[i] * inv_q + 1.5f)))) << (2 * i);
        out1 |= static_cast<uint32_t>(min(3, max(0, __float2int_rn(vals[16 + i] * inv_q + 1.5f)))) << (2 * i);
    }
    *reinterpret_cast<uint2*>(dst_codes + gi * 8) = make_uint2(out0, out1); dst_scales[gi] = sc_u8;
}

// Load-time GPU quantizer: BF16 [N, K] -> 2-step MSE-optimal Lloyd-Max affine q2_g32 + half2(sc, zp).
__global__ void __launch_bounds__(256) tf_ml5_w16_quant_bf16_to_q2g32(
    const uint16_t* __restrict__ src_bf16, uint8_t* __restrict__ dst_codes,
    uint32_t* __restrict__ dst_sz_h2, int32_t N, int32_t K) {
    const int ng = K >> 5;
    const int64_t total_g = static_cast<int64_t>(N) * ng, gi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gi >= total_g) return;
    const uint16_t* sp = src_bf16 + gi * 32;
    float vals[32], vmin = 1e30f, vmax = -1e30f, sum_v = 0.0f, sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = bf16_to_f32(sp[i]); vals[i] = v;
        if (v < vmin) vmin = v; if (v > vmax) vmax = v;
        sum_v += v; sum_sq += v * v;
    }
    const float span = vmax - vmin;
    if (span <= 1e-12f) {
        dst_sz_h2[gi] = __builtin_bit_cast(uint32_t, __floats2half2_rn(0.0f, vmin));
        *reinterpret_cast<uint2*>(dst_codes + gi * 8) = make_uint2(0u, 0u);
        return;
    }
    const float mu = sum_v * (1.0f / 32.0f), sig = sqrtf(fmaxf(sum_sq * (1.0f / 32.0f) - mu * mu, 0.0f));
    float sc = (sig > 1e-12f) ? fminf(sig * 0.9956f, span * (1.0f / 3.0f)) : (span * (1.0f / 3.0f)), zp = mu - 1.5f * sc;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f; float sq = 0.0f, sq2 = 0.0f, sqv = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float q = static_cast<float>(min(3, max(0, __float2int_rn((vals[i] - zp) * inv))));
            sq += q; sq2 += q * q; sqv += q * vals[i];
        }
        const float det = 32.0f * sq2 - sq * sq;
        if (det > 1e-6f) { const float nsc = (32.0f * sqv - sq * sum_v) / det; if (nsc > 1e-12f) { sc = nsc; zp = (sum_v - sc * sq) * (1.0f / 32.0f); } }
    }
    const __half2 sz_h = __floats2half2_rn(sc, zp); dst_sz_h2[gi] = __builtin_bit_cast(uint32_t, sz_h);
    const float sc_q = __low2float(sz_h), zp_q = __high2float(sz_h), inv_q = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    uint32_t out0 = 0u, out1 = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out0 |= static_cast<uint32_t>(min(3, max(0, __float2int_rn((vals[i] - zp_q) * inv_q)))) << (2 * i);
        out1 |= static_cast<uint32_t>(min(3, max(0, __float2int_rn((vals[16 + i] - zp_q) * inv_q)))) << (2 * i);
    }
    *reinterpret_cast<uint2*>(dst_codes + gi * 8) = make_uint2(out0, out1);
}

// Wave 45C: Roofline 16-w/SIMD sudot4 NT GEMV for affine q2_g32 (5,120B DB b128 LDS, 0 ds_store_b8, 0 v_div, M=1..16+).
__global__ void __launch_bounds__(128, 16) tf_ml5_w16_q2g32_gemv_nt(
    const uint16_t* __restrict__ x, const uint2* __restrict__ w_codes, const uint32_t* __restrict__ w_sz_h2,
    void* __restrict__ y, const int32_t* __restrict__ d_skip_flag,
    int32_t out_dtype, int32_t rows, int32_t N, int32_t K) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int r0 = static_cast<int>(blockIdx.y) * 8, rem = min(8, rows - r0);
    const int n0 = static_cast<int>(blockIdx.x) * 16, ng = K >> 5;
    if (rem <= 0 || n0 >= N || ng <= 0) return;

    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31, sub = lane & 7;
    const int row_loc = wave * 4 + (lane >> 3), n = n0 + row_loc, row_safe = min(row_loc, N - 1 - n0);
    const w16_gptr w_cta = w16_sgpr_ptr(w_codes + static_cast<int64_t>(n0) * ng);
    const w16_gptr sz_cta = w16_sgpr_ptr(w_sz_h2 + static_cast<int64_t>(n0) * ng);
    const uint32_t w_base_b = static_cast<uint32_t>(row_safe * ng + (sub << 1)) * 8u;
    const uint32_t sz_base_b = static_cast<uint32_t>(row_safe * ng + (sub << 1)) * 4u;
    __shared__ W16Q2Smem smem;

    // M=1 fast path (K <= 4096, ng % 32 == 0): 1-shot 5 KiB b128 LDS, 0 K-barriers, 1-deep 2x128B NT pipe.
    if (rem == 1 && ng <= 128 && (ng & 31) == 0) {
        const w16_gptr xb = w16_sgpr_ptr(x + static_cast<int64_t>(r0) * K);
        const int t = tid & 3;
        for (int g = tid >> 2; g < ng; g += 32) {
            const int b16 = g >> 4, par = g & 1, s8 = (g >> 1) & 7;
            w16_quant_store_g(w16_ld_u4_g(xb + static_cast<uint32_t>(g * 64 + t * 16)), t,
                              &smem.one.x[b16][par][0][s8], &smem.one.x[b16][par][1][s8], &smem.one.ss[b16][par][s8]);
        }
        w16_lds_barrier();
        float acc = 0.0f;
        uint32_t wo = w_base_b, so = sz_base_b;
        w16_u32x4 pk0 = w16_nt_u4_g(w_cta + wo), pk1 = w16_nt_u4_g(w_cta + wo + 128u);
        uint2 s0 = w16_ld_u2_g(sz_cta + so), s1 = w16_ld_u2_g(sz_cta + so + 64u);
#pragma unroll 1
        for (int b16 = 0; b16 < (ng >> 4) - 2; b16 += 2) {
            wo += 256u; so += 128u;
            const w16_u32x4 npk0 = w16_nt_u4_g(w_cta + wo), npk1 = w16_nt_u4_g(w_cta + wo + 128u);
            const uint2 ns0 = w16_ld_u2_g(sz_cta + so), ns1 = w16_ld_u2_g(sz_cta + so + 64u);
            acc = w16_q2_dot_1row_u4(pk0[0], pk0[1], s0.x, smem.one.x[b16][0], smem.one.ss[b16][0], sub, acc);
            acc = w16_q2_dot_1row_u4(pk0[2], pk0[3], s0.y, smem.one.x[b16][1], smem.one.ss[b16][1], sub, acc);
            acc = w16_q2_dot_1row_u4(pk1[0], pk1[1], s1.x, smem.one.x[b16 + 1][0], smem.one.ss[b16 + 1][0], sub, acc);
            acc = w16_q2_dot_1row_u4(pk1[2], pk1[3], s1.y, smem.one.x[b16 + 1][1], smem.one.ss[b16 + 1][1], sub, acc);
            pk0 = npk0; pk1 = npk1; s0 = ns0; s1 = ns1;
        }
        const int bl = (ng >> 4) - 2;
        acc = w16_q2_dot_1row_u4(pk0[0], pk0[1], s0.x, smem.one.x[bl][0], smem.one.ss[bl][0], sub, acc);
        acc = w16_q2_dot_1row_u4(pk0[2], pk0[3], s0.y, smem.one.x[bl][1], smem.one.ss[bl][1], sub, acc);
        acc = w16_q2_dot_1row_u4(pk1[0], pk1[1], s1.x, smem.one.x[bl + 1][0], smem.one.ss[bl + 1][0], sub, acc);
        acc = w16_q2_dot_1row_u4(pk1[2], pk1[3], s1.y, smem.one.x[bl + 1][1], smem.one.ss[bl + 1][1], sub, acc);
        acc = w16_grp8_sum(acc);
        if (sub == 0 && n < N) {
            const int64_t oidx = static_cast<int64_t>(r0) * N + n;
            if (out_dtype == 0) static_cast<float*>(y)[oidx] = acc; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc);
        }
        return;
    }

    // M=2..8 (and general K): peeled double-buffered even/odd 8-group b128 LDS, fully overlapped W+sz+X.
    const int t = lane & 3, gl = lane >> 2, m0 = wave, m1 = wave + 4;
    const bool do_m0 = (m0 < rem), do_m1 = (m1 < rem);
    const w16_gptr xb0 = w16_sgpr_ptr(x + static_cast<int64_t>(r0 + min(m0, rem - 1)) * K);
    const w16_gptr xb1 = w16_sgpr_ptr(x + static_cast<int64_t>(r0 + min(m1, rem - 1)) * K);
    const uint32_t x_even_b = static_cast<uint32_t>(gl * 128 + t * 16);
    const int ng_main = ng & ~15, ng_tail = ng & 15;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto dot_stage = [&](uint32_t p0, uint32_t p1, uint32_t szb, int buf) {
        if (rem == 8) w16_q2_dot_multi_u4<8>(p0, p1, szb, smem.db.x[buf], smem.db.ss[buf], sub, 8, acc);
        else w16_q2_dot_multi_u4<0>(p0, p1, szb, smem.db.x[buf], smem.db.ss[buf], sub, rem, acc);
    };
    auto store_pair = [&](int buf, uint4 r0v, uint4 r1v) {
        if (do_m0) w16_quant_store_g(r0v, t, &smem.db.x[buf][m0][0][gl], &smem.db.x[buf][m0][1][gl], &smem.db.ss[buf][m0][gl]);
        if (do_m1) w16_quant_store_g(r1v, t, &smem.db.x[buf][m1][0][gl], &smem.db.x[buf][m1][1][gl], &smem.db.ss[buf][m1][gl]);
    };

    if (ng_main > 0) {
        w16_u32x4 pk = w16_nt_u4_g(w_cta + w_base_b);
        uint2 sz = w16_ld_u2_g(sz_cta + sz_base_b);
        store_pair(0, w16_ld_u4_g(xb0 + x_even_b), (rem > 4) ? w16_ld_u4_g(xb1 + x_even_b) : make_uint4(0u, 0u, 0u, 0u));
        w16_lds_barrier();
        uint32_t wo = w_base_b, so = sz_base_b, xo = x_even_b;
#pragma nounroll
        for (int gs = 0; gs + 16 < ng_main; gs += 16) {
            uint4 ox0 = w16_ld_u4_g(xb0 + xo + 64u);
            uint4 ox1 = (rem > 4) ? w16_ld_u4_g(xb1 + xo + 64u) : make_uint4(0u, 0u, 0u, 0u);
            dot_stage(pk[0], pk[1], sz.x, 0);
            asm volatile("" : "+v"(ox0.x), "+v"(ox1.x) : "v"(acc[0]));
            store_pair(1, ox0, ox1);
            w16_lds_barrier();
            wo += 128u; so += 64u; xo += 1024u;
            const w16_u32x4 npk = w16_nt_u4_g(w_cta + wo);
            const uint2 nsz = w16_ld_u2_g(sz_cta + so);
            uint4 ex0 = w16_ld_u4_g(xb0 + xo);
            uint4 ex1 = (rem > 4) ? w16_ld_u4_g(xb1 + xo) : make_uint4(0u, 0u, 0u, 0u);
            dot_stage(pk[2], pk[3], sz.y, 1);
            asm volatile("" : "+v"(ex0.x), "+v"(ex1.x) : "v"(acc[0]));
            store_pair(0, ex0, ex1);
            w16_lds_barrier();
            pk = npk; sz = nsz;
        }
        uint4 ox0 = w16_ld_u4_g(xb0 + xo + 64u);
        uint4 ox1 = (rem > 4) ? w16_ld_u4_g(xb1 + xo + 64u) : make_uint4(0u, 0u, 0u, 0u);
        dot_stage(pk[0], pk[1], sz.x, 0);
        asm volatile("" : "+v"(ox0.x), "+v"(ox1.x) : "v"(acc[0]));
        store_pair(1, ox0, ox1);
        w16_lds_barrier();
        dot_stage(pk[2], pk[3], sz.y, 1);
    }
    if (ng_tail > 0) {
        if (ng_main > 0) w16_lds_barrier();
        for (int gt = 0; gt < ng_tail; gt += 8) {
            const int g_rem = min(8, ng_tail - gt);
            const uint32_t x_t = static_cast<uint32_t>((ng_main + gt + gl) * 64 + t * 16);
            if (gl < g_rem) store_pair(0, w16_ld_u4_g(xb0 + x_t), (rem > 4) ? w16_ld_u4_g(xb1 + x_t) : make_uint4(0u, 0u, 0u, 0u));
            w16_lds_barrier();
            if (sub < g_rem) {
                const uint32_t g_idx = static_cast<uint32_t>(row_safe * ng + ng_main + gt + sub);
                const uint2 pk2 = w16_ld_u2_g(w_cta + g_idx * 8u);
                dot_stage(pk2.x, pk2.y, w16_ld_u32_g(sz_cta + g_idx * 4u), 0);
            }
            w16_lds_barrier();
        }
    }
    if (n < N) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < rem) {
            const float tot = w16_grp8_sum(acc[m]);
            if (sub == 0) {
                const int64_t oidx = static_cast<int64_t>(r0 + m) * N + n;
                if (out_dtype == 0) static_cast<float*>(y)[oidx] = tot; else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(tot);
            }
        }
    }
}

// Coalesced 128B NT uint4 sudot4 q2_g32 routed MoE W1 GEMV + clamped_relu2 (0 flat, 0 bperm, 0 sub16B_NT).
__global__ void __launch_bounds__(256) tf_ml5_w16_q2g32_moe_w1_nt(
    const uint16_t* __restrict__ x, const uint64_t* __restrict__ w1_codes_ptrs,
    const uint64_t* __restrict__ w1_scales_ptrs, const int32_t* __restrict__ top_ids,
    uint16_t* __restrict__ inter, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t topk, int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int pair = static_cast<int>(blockIdx.y);
    if (pair >= rows * topk) return;
    const int e = top_ids[pair];
    if (e < 0) return;
    w16_gcu2_ptr codes = reinterpret_cast<w16_gcu2_ptr>(w1_codes_ptrs[e]);
    w16_gcu8_ptr scales = reinterpret_cast<w16_gcu8_ptr>(w1_scales_ptrs[e]);
    if (codes == nullptr || scales == nullptr) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 8 + wave;
    const int ng = K >> 5, src_row = pair / topk;
    __shared__ uint32_t sh_x_u32[8][128];
    __shared__ float sh_x_sc[128], sh_x_sum[128];
    const uint16_t* xr = x + static_cast<int64_t>(src_row) * K;
    w16_gcu2_ptr w_row = (n < N) ? (codes + static_cast<int64_t>(n) * ng) : nullptr;
    w16_gcu8_ptr sc_row = (n < N) ? (scales + static_cast<int64_t>(n) * ng) : nullptr;
    const bool even_ng = ((ng & 1) == 0);
    float acc = 0.0f;
    if (ng <= 128) {
        w16_load_quant_x_tile<256, 128>(xr, 0, ng, tid, sh_x_u32, sh_x_sc, sh_x_sum);
        w16_lds_barrier();
        if (n < N) {
            if (even_ng) {
                w16_gcu4_ptr w_row4 = reinterpret_cast<w16_gcu4_ptr>(w_row);
                w16_gcu16_ptr sc_row2 = reinterpret_cast<w16_gcu16_ptr>(sc_row);
                for (int g2 = lane; g2 < (ng >> 1); g2 += 32) {
                    const w16_u32x4 pk = w16_nt_ld_gu4(w_row4 + g2);
                    const uint16_t sc2 = sc_row2[g2];
                    acc = w16_q2_sym_dot_group(pk[0], pk[1], static_cast<uint8_t>(sc2 & 0xffu), sh_x_u32, sh_x_sc, sh_x_sum, g2 << 1, acc);
                    acc = w16_q2_sym_dot_group(pk[2], pk[3], static_cast<uint8_t>(sc2 >> 8), sh_x_u32, sh_x_sc, sh_x_sum, (g2 << 1) + 1, acc);
                }
            } else {
                for (int g = lane; g < ng; g += 32) {
                    const w16_u32x2 pk = w_row[g];
                    acc = w16_q2_sym_dot_group(pk[0], pk[1], sc_row[g], sh_x_u32, sh_x_sc, sh_x_sum, g, acc);
                }
            }
        }
    } else {
        for (int g0 = 0; g0 < ng; g0 += 128) {
            const int g_rem = min(128, ng - g0);
            w16_load_quant_x_tile<256, 128>(xr, g0, g_rem, tid, sh_x_u32, sh_x_sc, sh_x_sum);
            w16_lds_barrier();
            if (n < N) {
                if (even_ng && (g_rem & 1) == 0) {
                    w16_gcu4_ptr w_row4 = reinterpret_cast<w16_gcu4_ptr>(w_row);
                    w16_gcu16_ptr sc_row2 = reinterpret_cast<w16_gcu16_ptr>(sc_row);
                    for (int lg2 = lane; lg2 < (g_rem >> 1); lg2 += 32) {
                        const int g2 = (g0 >> 1) + lg2;
                        const w16_u32x4 pk = w16_nt_ld_gu4(w_row4 + g2);
                        const uint16_t sc2 = sc_row2[g2];
                        acc = w16_q2_sym_dot_group(pk[0], pk[1], static_cast<uint8_t>(sc2 & 0xffu), sh_x_u32, sh_x_sc, sh_x_sum, lg2 << 1, acc);
                        acc = w16_q2_sym_dot_group(pk[2], pk[3], static_cast<uint8_t>(sc2 >> 8), sh_x_u32, sh_x_sc, sh_x_sum, (lg2 << 1) + 1, acc);
                    }
                } else {
                    for (int lg = lane; lg < g_rem; lg += 32) {
                        const w16_u32x2 pk = w_row[g0 + lg];
                        acc = w16_q2_sym_dot_group(pk[0], pk[1], sc_row[g0 + lg], sh_x_u32, sh_x_sc, sh_x_sum, lg, acc);
                    }
                }
            }
            w16_lds_barrier();
        }
    }
    if (n < N) {
        acc = w16_wave_sum(acc);
        if (lane == 0) inter[static_cast<int64_t>(pair) * N + n] = f32_to_bf16_rn(clamped_relu2(acc, clamp_scale, inv_clamp_scale));
    }
}

// Coalesced 128B NT uint4 sudot4 q2_g32 routed MoE W2 split-K GEMV (0 flat, 0 bperm, 0 sub16B_NT).
__global__ void __launch_bounds__(128) tf_ml5_w16_q2g32_moe_w2_nt(
    const uint16_t* __restrict__ inter, const uint64_t* __restrict__ w2_codes_ptrs,
    const uint64_t* __restrict__ w2_scales_ptrs, const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights, float* __restrict__ partial_f32,
    const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t topk, int32_t N, int32_t K, int32_t split_k) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int pair = static_cast<int>(blockIdx.y), ks = static_cast<int>(blockIdx.z);
    if (pair >= rows * topk) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave;
    const int e = top_ids[pair];
    w16_gcu2_ptr codes = (e >= 0) ? reinterpret_cast<w16_gcu2_ptr>(w2_codes_ptrs[e]) : nullptr;
    w16_gcu8_ptr scales = (e >= 0) ? reinterpret_cast<w16_gcu8_ptr>(w2_scales_ptrs[e]) : nullptr;
    if (codes == nullptr || scales == nullptr) {
        if (n < N && lane == 0) partial_f32[(static_cast<int64_t>(pair) * split_k + ks) * N + n] = 0.0f;
        return;
    }
    const int ng = K >> 5, g_beg = (ng * ks) / split_k, g_end = (ng * (ks + 1)) / split_k, g_span = g_end - g_beg;
    __shared__ uint32_t sh_x_u32[8][128];
    __shared__ float sh_x_sc[128], sh_x_sum[128];
    const uint16_t* xr = inter + static_cast<int64_t>(pair) * K;
    w16_gcu2_ptr w_row = (n < N) ? (codes + static_cast<int64_t>(n) * ng) : nullptr;
    w16_gcu8_ptr sc_row = (n < N) ? (scales + static_cast<int64_t>(n) * ng) : nullptr;
    const bool even_slice = ((ng & 1) == 0 && (g_beg & 1) == 0 && (g_span & 1) == 0);
    float acc = 0.0f;
    if (g_span <= 128) {
        w16_load_quant_x_tile<128, 128>(xr, g_beg, g_span, tid, sh_x_u32, sh_x_sc, sh_x_sum);
        w16_lds_barrier();
        if (n < N) {
            if (even_slice) {
                w16_gcu4_ptr w_row4 = reinterpret_cast<w16_gcu4_ptr>(w_row);
                w16_gcu16_ptr sc_row2 = reinterpret_cast<w16_gcu16_ptr>(sc_row);
                for (int lg2 = lane; lg2 < (g_span >> 1); lg2 += 32) {
                    const int g2 = (g_beg >> 1) + lg2;
                    const w16_u32x4 pk = w16_nt_ld_gu4(w_row4 + g2);
                    const uint16_t sc2 = sc_row2[g2];
                    acc = w16_q2_sym_dot_group(pk[0], pk[1], static_cast<uint8_t>(sc2 & 0xffu), sh_x_u32, sh_x_sc, sh_x_sum, lg2 << 1, acc);
                    acc = w16_q2_sym_dot_group(pk[2], pk[3], static_cast<uint8_t>(sc2 >> 8), sh_x_u32, sh_x_sc, sh_x_sum, (lg2 << 1) + 1, acc);
                }
            } else {
                for (int lg = lane; lg < g_span; lg += 32) {
                    const w16_u32x2 pk = w_row[g_beg + lg];
                    acc = w16_q2_sym_dot_group(pk[0], pk[1], sc_row[g_beg + lg], sh_x_u32, sh_x_sc, sh_x_sum, lg, acc);
                }
            }
        }
    } else {
        for (int g0 = g_beg; g0 < g_end; g0 += 128) {
            const int g_rem = min(128, g_end - g0);
            w16_load_quant_x_tile<128, 128>(xr, g0, g_rem, tid, sh_x_u32, sh_x_sc, sh_x_sum);
            w16_lds_barrier();
            if (n < N) {
                if (even_slice && (g_rem & 1) == 0) {
                    w16_gcu4_ptr w_row4 = reinterpret_cast<w16_gcu4_ptr>(w_row);
                    w16_gcu16_ptr sc_row2 = reinterpret_cast<w16_gcu16_ptr>(sc_row);
                    for (int lg2 = lane; lg2 < (g_rem >> 1); lg2 += 32) {
                        const int g2 = (g0 >> 1) + lg2;
                        const w16_u32x4 pk = w16_nt_ld_gu4(w_row4 + g2);
                        const uint16_t sc2 = sc_row2[g2];
                        acc = w16_q2_sym_dot_group(pk[0], pk[1], static_cast<uint8_t>(sc2 & 0xffu), sh_x_u32, sh_x_sc, sh_x_sum, lg2 << 1, acc);
                        acc = w16_q2_sym_dot_group(pk[2], pk[3], static_cast<uint8_t>(sc2 >> 8), sh_x_u32, sh_x_sc, sh_x_sum, (lg2 << 1) + 1, acc);
                    }
                } else {
                    for (int lg = lane; lg < g_rem; lg += 32) {
                        const w16_u32x2 pk = w_row[g0 + lg];
                        acc = w16_q2_sym_dot_group(pk[0], pk[1], sc_row[g0 + lg], sh_x_u32, sh_x_sc, sh_x_sum, lg, acc);
                    }
                }
            }
            w16_lds_barrier();
        }
    }
    if (n < N) {
        acc = w16_wave_sum(acc);
        if (lane == 0) partial_f32[(static_cast<int64_t>(pair) * split_k + ks) * N + n] = top_weights[pair] * acc;
    }
}

}  // extern "C"
