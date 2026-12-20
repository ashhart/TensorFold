// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 22A E8M0-folded MXFP4->FP8 768-TOPS WMMA MoE (BM=64, 0 ginv).
#include "exl3_common.hpp"

namespace {
typedef uint32_t w15m_u32x4 __attribute__((ext_vector_type(4)));
typedef float w15m_f2 __attribute__((ext_vector_type(2)));
using w22_gptr_u8 = const uint8_t __attribute__((address_space(1)))*;
using w22_gptr_u4 = const uint4 __attribute__((address_space(1)))*;
using w22_gptr_u32 = const uint32_t __attribute__((address_space(1)))*;

__device__ __forceinline__ uint32_t w22_max_grp4(uint32_t v) {
    v = max(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xb1, 0xf, 0xf, true)));
    return max(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x4e, 0xf, 0xf, true)));
}

__device__ __forceinline__ uint8_t w15m_nt_u8(const uint8_t* p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ f32x8 w15m_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ f32x8 w15m_wmma_fp8(i32x2 a, i32x2 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
__device__ __forceinline__ uint32_t w15m_pack_fp8_4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false), true);
}
__device__ __forceinline__ uint2 w20_e2m1_x8_lut(uint32_t packed, uint32_t lutLo, uint32_t lutHi) {
    const uint32_t em = packed & 0x07070707u, om = (packed >> 4) & 0x07070707u;
    const uint32_t fe = __builtin_amdgcn_perm(lutHi, lutLo, em) | ((packed << 4) & 0x80808080u);
    const uint32_t fo = __builtin_amdgcn_perm(lutHi, lutLo, om) | (packed & 0x80808080u);
    return make_uint2(__builtin_amdgcn_perm(fo, fe, 0x05010400u), __builtin_amdgcn_perm(fo, fe, 0x07030602u));
}
__device__ __forceinline__ void w20_mxfp4_lut(uint32_t d_g, uint32_t& lutLo, uint32_t& lutHi) {
    const uint32_t ok = (d_g <= 11u) ? 0xffffffffu : 0u, s8 = d_g << 3;
    lutLo = (0x6C686000u - __builtin_amdgcn_perm(0u, s8, 0x0000000cu)) & ok;
    lutHi = (0x7C787470u - __builtin_amdgcn_perm(0u, s8, 0x00000000u)) & ok;
}
__device__ __forceinline__ float w15m_dot_mxfp4_bf16_8(uint32_t packed, uint4 xv) {
    const uint2 fp8 = w20_e2m1_x8_lut(packed, 0x3C383000u, 0x4C484440u);
    const w15m_f2 w0 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8.x, false), w1 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8.x >> 16, false);
    const w15m_f2 w2 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8.y, false), w3 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8.y >> 16, false);
    float d = w0.x * bf16_to_f32(static_cast<uint16_t>(xv.x & 0xffffu));
    d = fmaf(w0.y, bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)), d);
    d = fmaf(w1.x, bf16_to_f32(static_cast<uint16_t>(xv.y & 0xffffu)), d);
    d = fmaf(w1.y, bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)), d);
    d = fmaf(w2.x, bf16_to_f32(static_cast<uint16_t>(xv.z & 0xffffu)), d);
    d = fmaf(w2.y, bf16_to_f32(static_cast<uint16_t>(xv.z >> 16)), d);
    d = fmaf(w3.x, bf16_to_f32(static_cast<uint16_t>(xv.w & 0xffffu)), d);
    return fmaf(w3.y, bf16_to_f32(static_cast<uint16_t>(xv.w >> 16)), d);
}
__device__ __forceinline__ uint32_t w24_max_pair(uint32_t v) {
    return max(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xb1, 0xf, 0xf, true)));
}
__device__ __forceinline__ float w24_wave_max(float v) {
    uint32_t u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(u), 0xb1, 0xf, 0xf, true))));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(u), 0x4e, 0xf, 0xf, true))));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)));
    u = __float_as_uint(v);
    return fmaxf(v, __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w24_clamped_relu2(float x, float cs, float ics) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (cs > 0.0f) {
        const float e = __expf(-2.0f * (x * ics));
        v = cs * (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    }
    v = bf16r(v);
    return (v > 0.0f) ? bf16r(v * v) : 0.0f;
}
__device__ __forceinline__ void w22_lds_barrier() {
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ i32x2 w22_u2i(uint2 v) { return i32x2{static_cast<int>(v.x), static_cast<int>(v.y)}; }
__device__ __forceinline__ void w32_st64_a2(uint8_t* dst, uint4 v0, uint4 v1, int sw) {
    if (!sw) {
        *reinterpret_cast<uint4*>(dst) = v0;
        *reinterpret_cast<uint4*>(dst + 2048) = v1;
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(v0.z, v0.w, v0.x, v0.y);
        *reinterpret_cast<uint4*>(dst + 2048) = make_uint4(v1.z, v1.w, v1.x, v1.y);
    }
}
__device__ __forceinline__ void w32_st64_mxfp4_2x32(
    uint8_t* base, uint32_t off0, uint32_t off1, uint4 pk0, uint32_t d0, uint4 pk1, uint32_t d1, int sw) {
    uint32_t l0, h0, l1, h1;
    w20_mxfp4_lut(d0, l0, h0); w20_mxfp4_lut(d1, l1, h1);
    const uint2 a0 = w20_e2m1_x8_lut(pk0.x, l0, h0), a1 = w20_e2m1_x8_lut(pk0.y, l0, h0);
    const uint2 a2 = w20_e2m1_x8_lut(pk0.z, l0, h0), a3 = w20_e2m1_x8_lut(pk0.w, l0, h0);
    const uint2 b0 = w20_e2m1_x8_lut(pk1.x, l1, h1), b1 = w20_e2m1_x8_lut(pk1.y, l1, h1);
    const uint2 b2 = w20_e2m1_x8_lut(pk1.z, l1, h1), b3 = w20_e2m1_x8_lut(pk1.w, l1, h1);
    if (!sw) {
        *reinterpret_cast<uint4*>(base + off0) = make_uint4(a0.x, a0.y, a1.x, a1.y);
        *reinterpret_cast<uint4*>(base + off1) = make_uint4(a2.x, a2.y, a3.x, a3.y);
        *reinterpret_cast<uint4*>(base + 4096 + off0) = make_uint4(b0.x, b0.y, b1.x, b1.y);
        *reinterpret_cast<uint4*>(base + 4096 + off1) = make_uint4(b2.x, b2.y, b3.x, b3.y);
    } else {
        *reinterpret_cast<uint4*>(base + off0) = make_uint4(a1.x, a1.y, a0.x, a0.y);
        *reinterpret_cast<uint4*>(base + off1) = make_uint4(a3.x, a3.y, a2.x, a2.y);
        *reinterpret_cast<uint4*>(base + 4096 + off0) = make_uint4(b1.x, b1.y, b0.x, b0.y);
        *reinterpret_cast<uint4*>(base + 4096 + off1) = make_uint4(b3.x, b3.y, b2.x, b2.y);
    }
}
__device__ __forceinline__ uint4 w32_mask_u4(uint4 v, uint32_t m) { return make_uint4(v.x & m, v.y & m, v.z & m, v.w & m); }
__device__ __forceinline__ uint32_t w20_u32_max_byte(uint32_t u) {
    return max(max(u & 0xffu, (u >> 8) & 0xffu), max((u >> 16) & 0xffu, u >> 24));
}
__device__ __forceinline__ uint32_t w24_row_emax_pair(w22_gptr_u8 srow, int ng, int bk) {
    if (ng == 32) {
        const uint4 s16 = *reinterpret_cast<w22_gptr_u4>(srow + bk * 16);
        return w24_max_pair(max(max(w20_u32_max_byte(s16.x), w20_u32_max_byte(s16.y)),
                                max(w20_u32_max_byte(s16.z), w20_u32_max_byte(s16.w))));
    }
    if (ng == 24) {
        w22_gptr_u32 s4 = reinterpret_cast<w22_gptr_u32>(srow) + bk * 3;
        return w24_max_pair(max(w20_u32_max_byte(s4[0]), max(w20_u32_max_byte(s4[1]), w20_u32_max_byte(s4[2]))));
    }
    uint32_t em = 0u; const int ng4 = ng >> 2; w22_gptr_u32 s4 = reinterpret_cast<w22_gptr_u32>(srow);
    for (int i = bk; i < ng4; i += 2) em = max(em, w20_u32_max_byte(s4[i]));
    return w24_max_pair(em);
}
__device__ __forceinline__ int w20_mt2(int wm, int m) { return wm + (m << 1); }
__device__ __forceinline__ int w21_opaque_i32(int x) { asm volatile("" : "+v"(x)); return x; }

}  // namespace

extern "C" {
// High-bandwidth M=1..32 MXFP4 MoE W1 GEMV using v_perm_b32 E2M1->FP8 + cvt_pk_f32_fp8 + NT loads.
__global__ void __launch_bounds__(128) tf_ml5_w15_mxfp4_moe_w1_r1_nt(
    const uint16_t* __restrict__ x, const uint64_t* __restrict__ w1_codes_ptrs,
    const uint64_t* __restrict__ w1_scales_ptrs, const int32_t* __restrict__ top_ids,
    uint16_t* __restrict__ inter, int32_t rows, int32_t topk, int32_t N, int32_t K,
    float clamp_scale, float inv_clamp_scale) {
    const int pair = static_cast<int>(blockIdx.y);
    if (pair >= rows * topk) return;
    const int e = top_ids[pair];
    if (e < 0) return;
    const uint8_t* codes = reinterpret_cast<const uint8_t*>(w1_codes_ptrs[e]);
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(w1_scales_ptrs[e]);
    if (codes == nullptr || scales == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;
    const int ng = K >> 5, batch_row = pair / topk, sub = lane & 3, g0 = lane >> 2;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(codes + static_cast<int64_t>(row) * (K >> 1));
    const uint8_t* srow = scales + static_cast<int64_t>(row) * ng;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(batch_row) * K);
    float acc = 0.0f;
    for (int g = g0; g < ng; g += 8) {
        const float sc = e8m0_to_f32(w15m_nt_u8(srow + g));
        acc = fmaf(sc, w15m_dot_mxfp4_bf16_8(__builtin_nontemporal_load(w32 + g * 4 + sub), x4[g * 4 + sub]), acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) inter[static_cast<int64_t>(pair) * N + row] = f32_to_bf16_rn(clamped_relu2(acc, clamp_scale, inv_clamp_scale));
}

// High-bandwidth M=1..32 MXFP4 MoE W2 split-K GEMV using v_perm_b32 E2M1->FP8 + cvt_pk_f32_fp8 + NT loads.
__global__ void __launch_bounds__(128) tf_ml5_w15_mxfp4_moe_w2_r1_nt(
    const uint16_t* __restrict__ inter, const uint64_t* __restrict__ w2_codes_ptrs,
    const uint64_t* __restrict__ w2_scales_ptrs, const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights, float* __restrict__ partial_f32,
    int32_t pairs, int32_t N, int32_t K, int32_t split_k) {
    const int pair = static_cast<int>(blockIdx.y), ks = static_cast<int>(blockIdx.z);
    if (pair >= pairs) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;
    const int e = top_ids[pair];
    const uint8_t* codes = (e >= 0) ? reinterpret_cast<const uint8_t*>(w2_codes_ptrs[e]) : nullptr;
    const uint8_t* scales = (e >= 0) ? reinterpret_cast<const uint8_t*>(w2_scales_ptrs[e]) : nullptr;
    if (codes == nullptr || scales == nullptr) {
        if (lane == 0) partial_f32[(static_cast<int64_t>(pair) * split_k + ks) * N + row] = 0.0f;
        return;
    }
    const int ng = K >> 5, g_beg = (ng * ks) / split_k, g_end = (ng * (ks + 1)) / split_k;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(codes + static_cast<int64_t>(row) * (K >> 1));
    const uint8_t* srow = scales + static_cast<int64_t>(row) * ng;
    const uint4* x4 = reinterpret_cast<const uint4*>(inter + static_cast<int64_t>(pair) * K);
    const int sub = lane & 3, g_lane = lane >> 2;
    float acc = 0.0f;
    for (int g = g_beg + g_lane; g < g_end; g += 8) {
        const float sc = e8m0_to_f32(w15m_nt_u8(srow + g));
        acc = fmaf(sc, w15m_dot_mxfp4_bf16_8(__builtin_nontemporal_load(w32 + g * 4 + sub), x4[g * 4 + sub]), acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) partial_f32[(static_cast<int64_t>(pair) * split_k + ks) * N + row] = top_weights[pair] * acc;
}

// Wave 32C 128T (4x2 wave, 2 CTAs/CU) DB BK=64 MXFP4->FP8 MoE W1 (ds_store_b128, s_setprio, fast tanh).
__global__ void __launch_bounds__(128, 2) tf_ml5_w15_mxfp4_moe_w1_fp8_wmma(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_sc_row,
    const uint64_t* __restrict__ w1_codes_ptrs, const uint64_t* __restrict__ w1_scales_ptrs,
    const int32_t* __restrict__ tile_desc_64, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, uint8_t* __restrict__ out_w2_fp8,
    float* __restrict__ out_w2_sc, int32_t N_inter, int32_t K_latent, int32_t topk_div,
    float clamp_scale, float inv_clamp_scale) {
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int ntiles = n_active[2], h = lane >> 4, mr = lane & 15;
    const int ng = K_latent >> 5, nsteps = ng >> 1, n_nb = N_inter >> 7;
    __shared__ __align__(16) struct {
        union {
            struct { uint8_t a[2][64 * 64]; uint8_t b[2][128 * 64]; } main;
            int32_t srow[64];
            float epi[2][16 * 128];
        } u;
        float xsc[64]; float wsc[128];
    } smem;
    const int n0 = nb * 128, ar0 = tid >> 2, ak = tid & 3, bk = lane & 1;
    const int br0 = (wave >> 1) * 32 + (lane >> 4) * 16 + (wave & 1) * 8 + ((lane >> 1) & 7);
    const int st_sw = __builtin_amdgcn_readfirstlane(wave & 1);
    const uint32_t st_a_off = static_cast<uint32_t>(ar0 * 64 + (ak ^ ((ar0 >> 1) & 3)) * 16);
    const uint32_t b_swq = static_cast<uint32_t>((br0 >> 1) & 3);
    const uint32_t st_b_off0 = static_cast<uint32_t>(br0 * 64 + ((bk * 2) ^ b_swq) * 16);
    const uint32_t st_b_off1 = static_cast<uint32_t>(br0 * 64 + ((bk * 2 + 1) ^ b_swq) * 16);
    const uint32_t a_rb = static_cast<uint32_t>(mr * 64), b_rb = static_cast<uint32_t>((wave * 32 + mr) * 64);
    const uint32_t mr_q = static_cast<uint32_t>((mr >> 1) & 3), h_sw = static_cast<uint32_t>(h ^ (mr >> 3)) * 8u;
    const uint32_t vb0_i = static_cast<uint32_t>(br0) * static_cast<uint32_t>(K_latent >> 1) + static_cast<uint32_t>(bk * 16);
    const uint32_t vb1_i = vb0_i + static_cast<uint32_t>(64) * static_cast<uint32_t>(K_latent >> 1);
    const uint32_t vs0_i = static_cast<uint32_t>(br0) * static_cast<uint32_t>(ng) + static_cast<uint32_t>(bk);
    const uint32_t vs1_i = vs0_i + static_cast<uint32_t>(64) * static_cast<uint32_t>(ng);
    for (int ti = static_cast<int>(blockIdx.y); ti < ntiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc_64[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << 6;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(64, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        w22_gptr_u8 codes = reinterpret_cast<w22_gptr_u8>(w1_codes_ptrs[e]);
        w22_gptr_u8 scales = reinterpret_cast<w22_gptr_u8>(w1_scales_ptrs[e]);
        if (codes == nullptr || scales == nullptr || rem <= 0) continue;
        if (tid < 64) {
            const int sr_t = (tid < rem) ? ((topk_div > 0) ? (sorted_pairs[sbase + tid] / topk_div) : (sbase + tid)) : -1;
            smem.u.srow[tid] = sr_t; smem.xsc[tid] = (sr_t >= 0) ? x_sc_row[sr_t] : 0.0f;
        }
        w22_lds_barrier();
        const int sr0 = smem.u.srow[ar0], sr1 = smem.u.srow[ar0 + 32];
        const uint32_t m0_a = (sr0 >= 0) ? 0xffffffffu : 0u, m1_a = (sr1 >= 0) ? 0xffffffffu : 0u;
        uint32_t va0 = static_cast<uint32_t>(sr0 >= 0 ? sr0 : 0) * static_cast<uint32_t>(K_latent) + static_cast<uint32_t>(ak * 16);
        uint32_t va1 = static_cast<uint32_t>(sr1 >= 0 ? sr1 : 0) * static_cast<uint32_t>(K_latent) + static_cast<uint32_t>(ak * 16);
        w22_gptr_u8 c_n0 = codes + static_cast<size_t>(n0) * (K_latent >> 1);
        w22_gptr_u8 s_n0 = scales + static_cast<size_t>(n0) * ng;
        const uint32_t em0 = w24_row_emax_pair(s_n0 + static_cast<size_t>(br0) * ng, ng, bk);
        const uint32_t em1 = w24_row_emax_pair(s_n0 + static_cast<size_t>(br0 + 64) * ng, ng, bk);
        if (bk == 0) {
            smem.wsc[br0] = e8m0_to_f32(static_cast<uint8_t>(em0)) * (1.0f / 64.0f);
            smem.wsc[br0 + 64] = e8m0_to_f32(static_cast<uint8_t>(em1)) * (1.0f / 64.0f);
        }
        w22_lds_barrier();
        uint32_t vb0 = vb0_i, vb1 = vb1_i, vs0 = vs0_i, vs1 = vs1_i;
        f32x8 acc[4][2]; for (int m = 0; m < 4; ++m) { acc[m][0] = w15m_zf(); acc[m][1] = w15m_zf(); }
        auto ld_step = [&](uint32_t oa0, uint32_t oa1, uint32_t ob0, uint32_t ob1, uint32_t os0, uint32_t os1,
                           uint4& xa0, uint4& xa1, uint4& wb0, uint4& wb1, uint32_t& eg0, uint32_t& eg1) {
            xa0 = *reinterpret_cast<const uint4*>(x_fp8 + oa0); xa1 = *reinterpret_cast<const uint4*>(x_fp8 + oa1);
            wb0 = *reinterpret_cast<w22_gptr_u4>(c_n0 + ob0); wb1 = *reinterpret_cast<w22_gptr_u4>(c_n0 + ob1);
            eg0 = static_cast<uint32_t>(s_n0[os0]); eg1 = static_cast<uint32_t>(s_n0[os1]);
        };
        auto st_a = [&](int buf, uint4 xa0, uint4 xa1) {
            w32_st64_a2(smem.u.main.a[buf] + st_a_off, w32_mask_u4(xa0, m0_a), w32_mask_u4(xa1, m1_a), st_sw);
        };
        auto st_b = [&](int buf, uint4 wb0, uint4 wb1, uint32_t eg0, uint32_t eg1) {
            w32_st64_mxfp4_2x32(smem.u.main.b[buf], st_b_off0, st_b_off1, wb0, em0 - eg0, wb1, em1 - eg1, st_sw);
        };
        auto ld_k = [&](int buf, int k, i32x2 (&a)[4], i32x2 (&b)[2]) {
            const uint32_t co = ((static_cast<uint32_t>(k) ^ mr_q) << 4) + h_sw;
            const uint8_t* pa = smem.u.main.a[buf] + a_rb + co; const uint8_t* pb = smem.u.main.b[buf] + b_rb + co;
            a[0] = w22_u2i(*reinterpret_cast<const uint2*>(pa)); a[1] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 1024));
            a[2] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 2048)); a[3] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 3072));
            b[0] = w22_u2i(*reinterpret_cast<const uint2*>(pb)); b[1] = w22_u2i(*reinterpret_cast<const uint2*>(pb + 1024));
        };
        auto mma8 = [&](const i32x2 (&a)[4], const i32x2 (&b)[2]) {
            for (int m = 0; m < 4; ++m) { acc[m][0] = w15m_wmma_fp8(a[m], b[0], acc[m][0]); acc[m][1] = w15m_wmma_fp8(a[m], b[1], acc[m][1]); }
        };
        if (nsteps > 0) {
            uint4 xa0, xa1, wb0, wb1; uint32_t eg0, eg1;
            ld_step(va0, va1, vb0, vb1, vs0, vs1, xa0, xa1, wb0, wb1, eg0, eg1);
            st_a(0, xa0, xa1); st_b(0, wb0, wb1, eg0, eg1);
        }
        w22_lds_barrier();
        for (int s = 0; s + 1 < nsteps; ++s) {
            const int buf = s & 1, nbuf = buf ^ 1;
            uint4 xa0, xa1, wb0, wb1; uint32_t eg0, eg1;
            va0 += 64u; va1 += 64u; vb0 += 32u; vb1 += 32u; vs0 += 2u; vs1 += 2u;
            ld_step(va0, va1, vb0, vb1, vs0, vs1, xa0, xa1, wb0, wb1, eg0, eg1);
            i32x2 a0[4], b0[2], a1[4], b1[2]; ld_k(buf, 0, a0, b0);
            __builtin_amdgcn_s_setprio(1);
            ld_k(buf, 1, a1, b1); mma8(a0, b0); ld_k(buf, 2, a0, b0); mma8(a1, b1);
            ld_k(buf, 3, a1, b1); mma8(a0, b0); st_a(nbuf, xa0, xa1); mma8(a1, b1);
            __builtin_amdgcn_s_setprio(0);
            st_b(nbuf, wb0, wb1, eg0, eg1);
            w22_lds_barrier();
        }
        if (nsteps > 0) {
            const int lb = (nsteps - 1) & 1; i32x2 a0[4], b0[2], a1[4], b1[2];
            ld_k(lb, 0, a0, b0); ld_k(lb, 1, a1, b1); mma8(a0, b0);
            ld_k(lb, 2, a0, b0); mma8(a1, b1); ld_k(lb, 3, a1, b1); mma8(a0, b0); mma8(a1, b1);
        }
        const int el = w21_opaque_i32(lane), ew = w21_opaque_i32(wave), eh = el >> 4, emr = el & 15;
        const int er0 = ew * 32 + emr, er1 = er0 + 16, ecolb = n0 + 4 * el;
        const float wsc0 = smem.wsc[er0], wsc1 = smem.wsc[er1];
        w22_lds_barrier();
        for (int p = 0; p < 2; ++p) {
            for (int ms = 0; ms < 2; ++ms) {
                const int m = 2 * p + ms;
                if (m < nm) for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * eh + rr;
                    const float xsc = (ml < rem) ? smem.xsc[ml] : 0.0f;
                    smem.u.epi[ms][(8 * eh + rr) * 128 + er0] = acc[m][0][rr] * (wsc0 * xsc);
                    smem.u.epi[ms][(8 * eh + rr) * 128 + er1] = acc[m][1][rr] * (wsc1 * xsc);
                }
            }
            w22_lds_barrier();
            for (int ms = 0; ms < 2; ++ms) {
                const int m = 2 * p + ms;
                if (m >= nm) continue;
                for (int rr = ew; rr < 16; rr += 4) {
                    const int ml = m * 16 + rr; if (ml >= rem) continue;
                    const int sidx = sbase + ml;
                    const float4 er = *reinterpret_cast<const float4*>(&smem.u.epi[ms][rr * 128 + 4 * el]);
                    const float v0 = w24_clamped_relu2(er.x, clamp_scale, inv_clamp_scale);
                    const float v1 = w24_clamped_relu2(er.y, clamp_scale, inv_clamp_scale);
                    const float v2 = w24_clamped_relu2(er.z, clamp_scale, inv_clamp_scale);
                    const float v3 = w24_clamped_relu2(er.w, clamp_scale, inv_clamp_scale);
                    const float amax = w24_wave_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    const float inv = (amax > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
                    *reinterpret_cast<uint32_t*>(out_w2_fp8 + static_cast<int64_t>(sidx) * N_inter + ecolb) =
                        w15m_pack_fp8_4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
                    if (el == 0) out_w2_sc[static_cast<int64_t>(sidx) * n_nb + nb] = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                }
            }
            w22_lds_barrier();
        }
    }
}

// Wave 32C 128T (4x2 wave, 2 CTAs/CU) DB BK=64 per-128-scale MXFP4->FP8 MoE W2 (ds_store_b128, s_setprio).
__global__ void __launch_bounds__(128, 2) tf_ml5_w15_mxfp4_moe_w2_fp8_wmma(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_sc_blk,
    const uint64_t* __restrict__ w2_codes_ptrs, const uint64_t* __restrict__ w2_scales_ptrs,
    const int32_t* __restrict__ tile_desc_64, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int ntiles = n_active[2], h = lane >> 4, mr = lane & 15;
    const int ng = N_inter >> 5, nsteps = ng >> 2;
    __shared__ __align__(16) union {
        struct { uint8_t a[2][64 * 64]; uint8_t b[2][128 * 64]; float asc[2][64]; float wsc[2][128]; } main;
        float epi[2][16 * 128];
    } smem;
    const int n0 = nb * 128, n_r0 = wave * 32 + mr, n_r1 = n_r0 + 16;
    const int ar0 = tid >> 2, ak = tid & 3, bk = lane & 1;
    const int br0 = (wave >> 1) * 32 + (lane >> 4) * 16 + (wave & 1) * 8 + ((lane >> 1) & 7);
    const int st_sw = __builtin_amdgcn_readfirstlane(wave & 1);
    const uint32_t st_a_off = static_cast<uint32_t>(ar0 * 64 + (ak ^ ((ar0 >> 1) & 3)) * 16);
    const uint32_t b_swq = static_cast<uint32_t>((br0 >> 1) & 3);
    const uint32_t st_b_off0 = static_cast<uint32_t>(br0 * 64 + ((bk * 2) ^ b_swq) * 16);
    const uint32_t st_b_off1 = static_cast<uint32_t>(br0 * 64 + ((bk * 2 + 1) ^ b_swq) * 16);
    const uint32_t a_rb = static_cast<uint32_t>(mr * 64), b_rb = static_cast<uint32_t>(n_r0 * 64);
    const uint32_t mr_q = static_cast<uint32_t>((mr >> 1) & 3), h_sw = static_cast<uint32_t>(h ^ (mr >> 3)) * 8u;
    const uint32_t vb0_i = static_cast<uint32_t>(br0) * static_cast<uint32_t>(N_inter >> 1) + static_cast<uint32_t>(bk * 16);
    const uint32_t vb1_i = vb0_i + static_cast<uint32_t>(64) * static_cast<uint32_t>(N_inter >> 1);
    const uint32_t vs_my_i = static_cast<uint32_t>(br0 + bk * 64) * static_cast<uint32_t>(ng);
    for (int ti = static_cast<int>(blockIdx.y); ti < ntiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc_64[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << 6;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(64, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        w22_gptr_u8 codes = reinterpret_cast<w22_gptr_u8>(w2_codes_ptrs[e]);
        w22_gptr_u8 scales = reinterpret_cast<w22_gptr_u8>(w2_scales_ptrs[e]);
        if (codes == nullptr || scales == nullptr || rem <= 0) continue;
        const int rr0_s = min(ar0, rem - 1), rr1_s = min(32 + ar0, rem - 1);
        const uint32_t m0_a = (ar0 < rem) ? 0xffffffffu : 0u, m1_a = (32 + ar0 < rem) ? 0xffffffffu : 0u;
        const uint8_t* x_b = x_fp8 + static_cast<size_t>(sbase) * N_inter;
        const float* xsc_b = x_sc_blk + static_cast<size_t>(sbase) * nsteps;
        w22_gptr_u8 c_n0 = codes + static_cast<size_t>(n0) * (N_inter >> 1);
        w22_gptr_u8 s_n0 = scales + static_cast<size_t>(n0) * ng;
        uint32_t va0 = static_cast<uint32_t>(rr0_s) * static_cast<uint32_t>(N_inter) + static_cast<uint32_t>(ak * 16);
        uint32_t va1 = static_cast<uint32_t>(rr1_s) * static_cast<uint32_t>(N_inter) + static_cast<uint32_t>(ak * 16);
        uint32_t vb0 = vb0_i, vb1 = vb1_i, vs_my = vs_my_i;
        uint32_t vsc = static_cast<uint32_t>(min(tid & 63, rem - 1)) * static_cast<uint32_t>(nsteps);
        f32x8 facc[4][2]; for (int m = 0; m < 4; ++m) { facc[m][0] = w15m_zf(); facc[m][1] = w15m_zf(); }
        auto ld_ab = [&](uint32_t oa0, uint32_t oa1, uint32_t ob0, uint32_t ob1, uint4& xa0, uint4& xa1, uint4& wb0, uint4& wb1) {
            xa0 = *reinterpret_cast<const uint4*>(x_b + oa0); xa1 = *reinterpret_cast<const uint4*>(x_b + oa1);
            wb0 = *reinterpret_cast<w22_gptr_u4>(c_n0 + ob0); wb1 = *reinterpret_cast<w22_gptr_u4>(c_n0 + ob1);
        };
        auto st_a = [&](int buf, uint4 xa0, uint4 xa1) {
            w32_st64_a2(smem.main.a[buf] + st_a_off, w32_mask_u4(xa0, m0_a), w32_mask_u4(xa1, m1_a), st_sw);
        };
        auto st_b = [&](int buf, uint4 wb0, uint4 wb1, uint32_t d0, uint32_t d1) {
            w32_st64_mxfp4_2x32(smem.main.b[buf], st_b_off0, st_b_off1, wb0, d0, wb1, d1, st_sw);
        };
        auto unpack_sc = [&](uint32_t s4_my, float sc_a, int sc_slot, uint32_t& s4_0, uint32_t& s4_1, uint32_t& em0, uint32_t& em1) {
            const uint32_t s4_peer = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(s4_my), 0xb1, 0xf, 0xf, true));
            s4_0 = bk ? s4_peer : s4_my; s4_1 = bk ? s4_my : s4_peer;
            em0 = w20_u32_max_byte(s4_0); em1 = w20_u32_max_byte(s4_1);
            if (bk == 0) {
                smem.main.wsc[sc_slot][br0] = e8m0_to_f32(static_cast<uint8_t>(em0)) * (1.0f / 64.0f);
                smem.main.wsc[sc_slot][br0 + 64] = e8m0_to_f32(static_cast<uint8_t>(em1)) * (1.0f / 64.0f);
            }
            if (tid < 64) smem.main.asc[sc_slot][tid] = (tid < rem) ? sc_a : 0.0f;
        };
        auto ld_k = [&](int buf, int k, i32x2 (&a)[4], i32x2 (&b)[2]) {
            const uint32_t co = ((static_cast<uint32_t>(k) ^ mr_q) << 4) + h_sw;
            const uint8_t* pa = smem.main.a[buf] + a_rb + co; const uint8_t* pb = smem.main.b[buf] + b_rb + co;
            a[0] = w22_u2i(*reinterpret_cast<const uint2*>(pa)); a[1] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 1024));
            a[2] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 2048)); a[3] = w22_u2i(*reinterpret_cast<const uint2*>(pa + 3072));
            b[0] = w22_u2i(*reinterpret_cast<const uint2*>(pb)); b[1] = w22_u2i(*reinterpret_cast<const uint2*>(pb + 1024));
        };
        auto mma8 = [&](f32x8 (&ba)[4][2], const i32x2 (&a)[4], const i32x2 (&b)[2]) {
            for (int m = 0; m < 4; ++m) { ba[m][0] = w15m_wmma_fp8(a[m], b[0], ba[m][0]); ba[m][1] = w15m_wmma_fp8(a[m], b[1], ba[m][1]); }
        };
        uint32_t s4_0 = 0u, s4_1 = 0u, em0 = 0u, em1 = 0u;
        if (nsteps > 0) {
            uint4 xa0, xa1, wb0, wb1; ld_ab(va0, va1, vb0, vb1, xa0, xa1, wb0, wb1);
            const uint32_t s4_my = *reinterpret_cast<w22_gptr_u32>(s_n0 + vs_my);
            const float sc0 = (tid < 64) ? xsc_b[vsc] : 0.0f;
            unpack_sc(s4_my, sc0, 0, s4_0, s4_1, em0, em1);
            st_a(0, xa0, xa1);
            st_b(0, wb0, wb1, em0 - ((s4_0 >> (bk * 8)) & 0xffu), em1 - ((s4_1 >> (bk * 8)) & 0xffu));
        }
        w22_lds_barrier();
        for (int s = 0; s < nsteps; ++s) {
            const int sc_cur = s & 1, sc_nxt = sc_cur ^ 1;
            uint4 xa0, xa1, wb0, wb1;
            va0 += 64u; va1 += 64u; vb0 += 32u; vb1 += 32u;
            ld_ab(va0, va1, vb0, vb1, xa0, xa1, wb0, wb1);
            f32x8 bacc[4][2]; for (int m = 0; m < 4; ++m) { bacc[m][0] = w15m_zf(); bacc[m][1] = w15m_zf(); }
            i32x2 a0[4], b0[2], a1[4], b1[2]; ld_k(0, 0, a0, b0);
            __builtin_amdgcn_s_setprio(1);
            ld_k(0, 1, a1, b1); mma8(bacc, a0, b0); ld_k(0, 2, a0, b0); mma8(bacc, a1, b1);
            ld_k(0, 3, a1, b1); mma8(bacc, a0, b0); st_a(1, xa0, xa1); mma8(bacc, a1, b1);
            __builtin_amdgcn_s_setprio(0);
            st_b(1, wb0, wb1, em0 - ((s4_0 >> (16 + bk * 8)) & 0xffu), em1 - ((s4_1 >> (16 + bk * 8)) & 0xffu));
            w22_lds_barrier();
            uint4 nx0, nx1, nw0, nw1; uint32_t ns4_my = 0u; float nsc_a = 0.0f;
            va0 += 64u; va1 += 64u; vb0 += 32u; vb1 += 32u; vs_my += 4u; vsc += 1u;
            if (s + 1 < nsteps) {
                ld_ab(va0, va1, vb0, vb1, nx0, nx1, nw0, nw1);
                ns4_my = *reinterpret_cast<w22_gptr_u32>(s_n0 + vs_my);
                if (tid < 64) nsc_a = xsc_b[vsc];
            }
            ld_k(1, 0, a0, b0);
            __builtin_amdgcn_s_setprio(1);
            ld_k(1, 1, a1, b1); mma8(bacc, a0, b0); ld_k(1, 2, a0, b0); mma8(bacc, a1, b1);
            ld_k(1, 3, a1, b1); mma8(bacc, a0, b0); if (s + 1 < nsteps) st_a(0, nx0, nx1); mma8(bacc, a1, b1);
            __builtin_amdgcn_s_setprio(0);
            const float wsc0 = smem.main.wsc[sc_cur][n_r0], wsc1 = smem.main.wsc[sc_cur][n_r1];
            for (int m = 0; m < 4; ++m) {
                const float4 sa = *reinterpret_cast<const float4*>(&smem.main.asc[sc_cur][m * 16 + 8 * h]);
                const float4 sb = *reinterpret_cast<const float4*>(&smem.main.asc[sc_cur][m * 16 + 8 * h + 4]);
                for (int ri = 0; ri < 2; ++ri) {
                    const float ws_r = (ri == 0) ? wsc0 : wsc1;
                    facc[m][ri][0] = fmaf(bacc[m][ri][0], sa.x * ws_r, facc[m][ri][0]); facc[m][ri][1] = fmaf(bacc[m][ri][1], sa.y * ws_r, facc[m][ri][1]);
                    facc[m][ri][2] = fmaf(bacc[m][ri][2], sa.z * ws_r, facc[m][ri][2]); facc[m][ri][3] = fmaf(bacc[m][ri][3], sa.w * ws_r, facc[m][ri][3]);
                    facc[m][ri][4] = fmaf(bacc[m][ri][4], sb.x * ws_r, facc[m][ri][4]); facc[m][ri][5] = fmaf(bacc[m][ri][5], sb.y * ws_r, facc[m][ri][5]);
                    facc[m][ri][6] = fmaf(bacc[m][ri][6], sb.z * ws_r, facc[m][ri][6]); facc[m][ri][7] = fmaf(bacc[m][ri][7], sb.w * ws_r, facc[m][ri][7]);
                }
            }
            if (s + 1 < nsteps) {
                unpack_sc(ns4_my, nsc_a, sc_nxt, s4_0, s4_1, em0, em1);
                st_b(0, nw0, nw1, em0 - ((s4_0 >> (bk * 8)) & 0xffu), em1 - ((s4_1 >> (bk * 8)) & 0xffu));
                w22_lds_barrier();
            }
        }
        w22_lds_barrier();
        const int el = w21_opaque_i32(lane), ew = w21_opaque_i32(wave), eh = el >> 4, emr = el & 15;
        const int er0 = ew * 32 + emr, er1 = er0 + 16, ecolb = n0 + 4 * el;
        for (int p = 0; p < 2; ++p) {
            for (int ms = 0; ms < 2; ++ms) {
                const int m = 2 * p + ms;
                if (m < nm) for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * eh + rr;
                    smem.epi[ms][(8 * eh + rr) * 128 + er0] = (ml < rem) ? facc[m][0][rr] : 0.0f;
                    smem.epi[ms][(8 * eh + rr) * 128 + er1] = (ml < rem) ? facc[m][1][rr] : 0.0f;
                }
            }
            w22_lds_barrier();
            for (int ms = 0; ms < 2; ++ms) {
                const int m = 2 * p + ms; if (m >= nm) continue;
                for (int rr = ew; rr < 16; rr += 4) {
                    const int ml = m * 16 + rr; if (ml >= rem) continue;
                    const int pair = sorted_pairs[sbase + ml];
                    const float wt = top_weights[pair];
                    const float4 er = *reinterpret_cast<const float4*>(&smem.epi[ms][rr * 128 + 4 * el]);
                    *reinterpret_cast<f32x4*>(partial_f32 + static_cast<int64_t>(pair) * K_latent + ecolb) =
                        f32x4{wt * er.x, wt * er.y, wt * er.z, wt * er.w};
                }
            }
            w22_lds_barrier();
        }
    }
}

}  // extern "C"
