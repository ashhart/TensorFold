// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 29B: fused expert_norm+BF16 up_proj+add & dual RMSNorm+quant.
#include "common.hpp"

namespace {

typedef __bf16 w29_bf2 __attribute__((ext_vector_type(2)));
typedef uint32_t w29_u4v __attribute__((ext_vector_type(4)));
typedef float w29_f4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void w29_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ uint4 w29_nt_u4(const uint4* p) {
    const w29_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w29_u4v*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float4 w29_nt_f4(const float* p) {
    const w29_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w29_f4v*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
template <int CTRL>
__device__ __forceinline__ uint32_t w29_dpp_u32(uint32_t u) {
    return __builtin_amdgcn_update_dpp(u, u, CTRL, 0xf, 0xf, false);
}
__device__ __forceinline__ uint32_t w29_perm16_u32(uint32_t u, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(u), static_cast<int>(u), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w29_permx16_u32(uint32_t u) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(u), static_cast<int>(u), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ void w29_argmax_cmp(float& bv, int32_t& bi, float v, int32_t i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}
__device__ __forceinline__ void w29_wave_argmax(float& bv, int32_t& bi) {
    w29_argmax_cmp(bv, bi, __uint_as_float(w29_dpp_u32<0xb1>(__float_as_uint(bv))), static_cast<int32_t>(w29_dpp_u32<0xb1>(static_cast<uint32_t>(bi))));
    w29_argmax_cmp(bv, bi, __uint_as_float(w29_dpp_u32<0x4e>(__float_as_uint(bv))), static_cast<int32_t>(w29_dpp_u32<0x4e>(static_cast<uint32_t>(bi))));
    w29_argmax_cmp(bv, bi, __uint_as_float(w29_perm16_u32(__float_as_uint(bv), 0x32107654u, 0xba98fedcu)),
                   static_cast<int32_t>(w29_perm16_u32(static_cast<uint32_t>(bi), 0x32107654u, 0xba98fedcu)));
    w29_argmax_cmp(bv, bi, __uint_as_float(w29_perm16_u32(__float_as_uint(bv), 0xfedcba98u, 0x76543210u)),
                   static_cast<int32_t>(w29_perm16_u32(static_cast<uint32_t>(bi), 0xfedcba98u, 0x76543210u)));
    w29_argmax_cmp(bv, bi, __uint_as_float(w29_permx16_u32(__float_as_uint(bv))), static_cast<int32_t>(w29_permx16_u32(static_cast<uint32_t>(bi))));
}
__device__ __forceinline__ float w29_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w29_bf2, w), __builtin_bit_cast(w29_bf2, x), acc, false);
}
__device__ __forceinline__ float w29_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w29_bf16_dot2(wv.x, xv.x, acc);
    acc = w29_bf16_dot2(wv.y, xv.y, acc);
    acc = w29_bf16_dot2(wv.z, xv.z, acc);
    return w29_bf16_dot2(wv.w, xv.w, acc);
}
template <int CTRL>
__device__ __forceinline__ float w29_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w29_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w29_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w29_grp4_max(float v) {
    v = fmaxf(v, w29_dpp_f<0xb1>(v));
    return fmaxf(v, w29_dpp_f<0x4e>(v));
}
__device__ __forceinline__ float w29_wave_sum(float v) {
    v += w29_dpp_f<0xb1>(v);
    v += w29_dpp_f<0x4e>(v);
    v += w29_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w29_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w29_permx16_f(v);
}
__device__ __forceinline__ float w29_wave_max(float v) {
    v = w29_grp4_max(v);
    v = fmaxf(v, w29_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w29_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w29_permx16_f(v));
}
__device__ __forceinline__ uint32_t w29_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a * inv)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(b * inv)))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(c * inv)))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(d * inv)))) << 24);
}
__device__ __forceinline__ uint32_t w29_pack_fp8_4(float a, float b, float c, float d) {
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), lo, true);
}
__device__ __forceinline__ uint2 w29_pack_bf16_4(float a, float b, float c, float d) {
    return make_uint2(f32_to_bf16_rn(a) | (f32_to_bf16_rn(b) << 16), f32_to_bf16_rn(c) | (f32_to_bf16_rn(d) << 16));
}

template <bool NT, int RM>
__device__ __forceinline__ void w29_up_dot_lds(
    const uint4* w4, const uint4 (*sh_x)[128], int rem, int nvec, int lane, float (&acc)[8]) {
    constexpr int RR = RM > 0 ? RM : 8;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 wv = NT ? w29_nt_u4(w4 + i) : w4[i];
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (RM > 0 || r < rem) acc[r] = w29_bf16_dot8(wv, sh_x[r][i], acc[r]);
        }
    }
}

}  // namespace

extern "C" {

// Fused expert_norm RMSNorm (in LDS) + BF16 up_proj GEMV + in-place add into ffn_out col slice (K<=1024, M=1..64).
__global__ void __launch_bounds__(256) tf_ml5_w29_rms_norm_bf16_up_add(
    const uint16_t* __restrict__ latent_out, const uint16_t* __restrict__ norm_w,
    const uint16_t* __restrict__ w_up, uint16_t* __restrict__ ffn_out,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K, int32_t full_dim, int32_t col_off, float eps) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return;
    int32_t eff_rows = rows;
    if (d_actual_rows != nullptr) {
        const int32_t ar = __hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        eff_rows = (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
    }
    const int r0 = static_cast<int>(blockIdx.y) * 8, rem = min(8, eff_rows - r0);
    if (rem <= 0 || eff_rows > 64 || K <= 0 || K > 1024 || (K & 7) != 0) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nvec = K >> 3;
    __shared__ __align__(16) uint4 sh_x[8][128];
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    if (warp < rem) {
        const int r = warp;
        const uint4* xr4 = reinterpret_cast<const uint4*>(latent_out + static_cast<int64_t>(r0 + r) * K);
        uint4 xv[4];
        float ssq = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = lane + c * 32;
            if (idx < nvec) {
                xv[c] = xr4[idx];
                const float f0 = bf16_to_f32(xv[c].x & 0xffffu), f1 = bf16_to_f32(xv[c].x >> 16);
                const float f2 = bf16_to_f32(xv[c].y & 0xffffu), f3 = bf16_to_f32(xv[c].y >> 16);
                const float f4 = bf16_to_f32(xv[c].z & 0xffffu), f5 = bf16_to_f32(xv[c].z >> 16);
                const float f6 = bf16_to_f32(xv[c].w & 0xffffu), f7 = bf16_to_f32(xv[c].w >> 16);
                ssq += ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) + ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
            }
        }
        const float inv = rsqrtf(w29_wave_sum(ssq) * __builtin_amdgcn_rcpf(static_cast<float>(K)) + eps);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = lane + c * 32;
            if (idx < nvec) {
                const uint4 nw = nw4[idx];
                const uint2 o0 = w29_pack_bf16_4(
                    bf16_to_f32(xv[c].x & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu),
                    bf16_to_f32(xv[c].x >> 16) * inv * bf16_to_f32(nw.x >> 16),
                    bf16_to_f32(xv[c].y & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu),
                    bf16_to_f32(xv[c].y >> 16) * inv * bf16_to_f32(nw.y >> 16));
                const uint2 o1 = w29_pack_bf16_4(
                    bf16_to_f32(xv[c].z & 0xffffu) * inv * bf16_to_f32(nw.z & 0xffffu),
                    bf16_to_f32(xv[c].z >> 16) * inv * bf16_to_f32(nw.z >> 16),
                    bf16_to_f32(xv[c].w & 0xffffu) * inv * bf16_to_f32(nw.w & 0xffffu),
                    bf16_to_f32(xv[c].w >> 16) * inv * bf16_to_f32(nw.w >> 16));
                sh_x[r][idx] = make_uint4(o0.x, o0.y, o1.x, o1.y);
            }
        }
    }
    w29_lds_barrier();

    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_up + static_cast<int64_t>(n) * K);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (eff_rows <= 8) {
        if (rem == 1) w29_up_dot_lds<true, 1>(w4, sh_x, 1, nvec, lane, acc);
        else if (rem == 4) w29_up_dot_lds<true, 4>(w4, sh_x, 4, nvec, lane, acc);
        else if (rem == 8) w29_up_dot_lds<true, 8>(w4, sh_x, 8, nvec, lane, acc);
        else w29_up_dot_lds<true, 0>(w4, sh_x, rem, nvec, lane, acc);
    } else {
        if (rem == 8) w29_up_dot_lds<false, 8>(w4, sh_x, 8, nvec, lane, acc);
        else w29_up_dot_lds<false, 0>(w4, sh_x, rem, nvec, lane, acc);
    }
    for (int r = 0; r < rem; ++r) {
        const float v = w29_wave_sum(acc[r]);
        if (lane == 0) {
            uint16_t* dst = ffn_out + static_cast<int64_t>(r0 + r) * full_dim + col_off + n;
            *dst = f32_to_bf16_rn(bf16_to_f32(*dst) + bf16_to_f32(f32_to_bf16_rn(v)));
        }
    }
}

// Fused dual RMSNorm sharing input x (e.g. MTP shortcut_pre_norm + attn_norm + optional i8_g32/fp8 quant).
__global__ void __launch_bounds__(256) tf_ml5_w29_dual_rms_norm_quant(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w0, uint16_t* __restrict__ out0,
    const uint16_t* __restrict__ w1, uint16_t* __restrict__ out1,
    uint8_t* __restrict__ q_out, float* __restrict__ q_sc, int32_t q_mode,
    int32_t rows, int32_t dim, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || dim <= 0 || dim > 4096 || (dim & 31) != 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n8 = dim >> 3, ng = dim >> 5;
    __shared__ float s_red[8];
    const int64_t roff = static_cast<int64_t>(r) * dim;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + roff);
    uint4 rv[2];
    float ssq = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        rv[g] = (ch < n8) ? x4[ch] : make_uint4(0u, 0u, 0u, 0u);
        if (ch < n8) {
            const float f0 = bf16_to_f32(rv[g].x & 0xffffu), f1 = bf16_to_f32(rv[g].x >> 16);
            const float f2 = bf16_to_f32(rv[g].y & 0xffffu), f3 = bf16_to_f32(rv[g].y >> 16);
            const float f4 = bf16_to_f32(rv[g].z & 0xffffu), f5 = bf16_to_f32(rv[g].z >> 16);
            const float f6 = bf16_to_f32(rv[g].w & 0xffffu), f7 = bf16_to_f32(rv[g].w >> 16);
            ssq += ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) + ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
        }
    }
    ssq = w29_wave_sum(ssq);
    if (lane == 0) s_red[warp] = ssq;
    w29_lds_barrier();
    const float tot = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) + ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]));
    const float inv = rsqrtf(tot * __builtin_amdgcn_rcpf(static_cast<float>(dim)) + eps);

    const uint4* nw0 = (w0 != nullptr && out0 != nullptr) ? reinterpret_cast<const uint4*>(w0) : nullptr;
    uint4* dst0 = (nw0 != nullptr) ? reinterpret_cast<uint4*>(out0 + roff) : nullptr;
    const uint4* nw1 = reinterpret_cast<const uint4*>(w1);
    uint4* dst1 = (out1 != nullptr) ? reinterpret_cast<uint4*>(out1 + roff) : nullptr;
    uint2* q64 = (q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + roff) : nullptr;
    const bool do_q = (q64 != nullptr && q_sc != nullptr && q_mode != 0);
    float row_amax = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const float x0 = bf16_to_f32(rv[g].x & 0xffffu) * inv, x1 = bf16_to_f32(rv[g].x >> 16) * inv;
            const float x2 = bf16_to_f32(rv[g].y & 0xffffu) * inv, x3 = bf16_to_f32(rv[g].y >> 16) * inv;
            const float x4f = bf16_to_f32(rv[g].z & 0xffffu) * inv, x5 = bf16_to_f32(rv[g].z >> 16) * inv;
            const float x6 = bf16_to_f32(rv[g].w & 0xffffu) * inv, x7 = bf16_to_f32(rv[g].w >> 16) * inv;
            if (dst0 != nullptr) {
                const uint4 wv0 = nw0[ch];
                const uint2 a0 = w29_pack_bf16_4(x0 * bf16_to_f32(wv0.x & 0xffffu), x1 * bf16_to_f32(wv0.x >> 16),
                                                 x2 * bf16_to_f32(wv0.y & 0xffffu), x3 * bf16_to_f32(wv0.y >> 16));
                const uint2 a1 = w29_pack_bf16_4(x4f * bf16_to_f32(wv0.z & 0xffffu), x5 * bf16_to_f32(wv0.z >> 16),
                                                 x6 * bf16_to_f32(wv0.w & 0xffffu), x7 * bf16_to_f32(wv0.w >> 16));
                dst0[ch] = make_uint4(a0.x, a0.y, a1.x, a1.y);
            }
            const uint4 wv1 = nw1[ch];
            const float v0 = bf16r(x0 * bf16_to_f32(wv1.x & 0xffffu)), v1 = bf16r(x1 * bf16_to_f32(wv1.x >> 16));
            const float v2 = bf16r(x2 * bf16_to_f32(wv1.y & 0xffffu)), v3 = bf16r(x3 * bf16_to_f32(wv1.y >> 16));
            const float v4 = bf16r(x4f * bf16_to_f32(wv1.z & 0xffffu)), v5 = bf16r(x5 * bf16_to_f32(wv1.z >> 16));
            const float v6 = bf16r(x6 * bf16_to_f32(wv1.w & 0xffffu)), v7 = bf16r(x7 * bf16_to_f32(wv1.w >> 16));
            const uint2 b0 = w29_pack_bf16_4(v0, v1, v2, v3), b1 = w29_pack_bf16_4(v4, v5, v6, v7);
            const uint4 ov = make_uint4(b0.x, b0.y, b1.x, b1.y);
            if (dst1 != nullptr) dst1[ch] = ov;
            const float lmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            if (do_q && q_mode == 2) {
                const float gmax = w29_grp4_max(lmax);
                const float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
                const float qinv = (gmax > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(gmax)) : 0.0f;
                q64[ch] = make_uint2(w29_pack_i8_4(v0, v1, v2, v3, qinv), w29_pack_i8_4(v4, v5, v6, v7, qinv));
                if ((lane & 3) == 0) q_sc[static_cast<int64_t>(r) * ng + (ch >> 2)] = sc;
            } else if (do_q && q_mode == 1) {
                rv[g] = ov;
                row_amax = fmaxf(row_amax, lmax);
            }
        }
    }
    if (!do_q || q_mode != 1) return;
    row_amax = w29_wave_max(row_amax);
    if (lane == 0) s_red[warp] = row_amax;
    w29_lds_barrier();
    const float atot = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
                             fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7])));
    const float qinv = (atot > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(atot)) : 0.0f;
    if (tid == 0) q_sc[r] = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const uint4 mv = rv[g];
            q64[ch] = make_uint2(
                w29_pack_fp8_4(bf16_to_f32(mv.x & 0xffffu) * qinv, bf16_to_f32(mv.x >> 16) * qinv,
                               bf16_to_f32(mv.y & 0xffffu) * qinv, bf16_to_f32(mv.y >> 16) * qinv),
                w29_pack_fp8_4(bf16_to_f32(mv.z & 0xffffu) * qinv, bf16_to_f32(mv.z >> 16) * qinv,
                               bf16_to_f32(mv.w & 0xffffu) * qinv, bf16_to_f32(mv.w >> 16) * qinv));
        }
    }
}

// Wave 30B: single-launch 64-CTA 4x-unrolled float4 NT argmax with atomic last-CTA combine (0 bperm, 0 stage2).
__global__ void __launch_bounds__(256) tf_ml5_w29_argmax_f32_fused(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, uint32_t* __restrict__ done_cnt,
    int32_t rows, int32_t vocab_size, int32_t idx_offset, int32_t n_blocks) {
    const int rb = static_cast<int>(blockIdx.x), row = static_cast<int>(blockIdx.y);
    if (row >= rows || rb >= n_blocks || n_blocks <= 0 || n_blocks > 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t begin = (static_cast<int64_t>(vocab_size) * rb) / n_blocks;
    const int64_t end = (static_cast<int64_t>(vocab_size) * (rb + 1)) / n_blocks;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;
    float bv = -3.4028234663852886e38f;
    int32_t bi = 0x7fffffff;
    if ((begin & 3) == 0 && (end & 3) == 0) {
        const int64_t b4 = begin >> 2, e4 = end >> 2;
        int64_t i = b4 + tid;
        for (; i + 768 < e4; i += 1024) {
            const float4 f0 = w29_nt_f4(lr + (i << 2));
            const float4 f1 = w29_nt_f4(lr + ((i + 256) << 2));
            const float4 f2 = w29_nt_f4(lr + ((i + 512) << 2));
            const float4 f3 = w29_nt_f4(lr + ((i + 768) << 2));
            const int32_t c0 = static_cast<int32_t>(i << 2);
            w29_argmax_cmp(bv, bi, f0.x, c0); w29_argmax_cmp(bv, bi, f0.y, c0 + 1);
            w29_argmax_cmp(bv, bi, f0.z, c0 + 2); w29_argmax_cmp(bv, bi, f0.w, c0 + 3);
            const int32_t c1 = c0 + 1024;
            w29_argmax_cmp(bv, bi, f1.x, c1); w29_argmax_cmp(bv, bi, f1.y, c1 + 1);
            w29_argmax_cmp(bv, bi, f1.z, c1 + 2); w29_argmax_cmp(bv, bi, f1.w, c1 + 3);
            const int32_t c2 = c0 + 2048;
            w29_argmax_cmp(bv, bi, f2.x, c2); w29_argmax_cmp(bv, bi, f2.y, c2 + 1);
            w29_argmax_cmp(bv, bi, f2.z, c2 + 2); w29_argmax_cmp(bv, bi, f2.w, c2 + 3);
            const int32_t c3 = c0 + 3072;
            w29_argmax_cmp(bv, bi, f3.x, c3); w29_argmax_cmp(bv, bi, f3.y, c3 + 1);
            w29_argmax_cmp(bv, bi, f3.z, c3 + 2); w29_argmax_cmp(bv, bi, f3.w, c3 + 3);
        }
        for (; i < e4; i += 256) {
            const float4 f = w29_nt_f4(lr + (i << 2));
            const int32_t c = static_cast<int32_t>(i << 2);
            w29_argmax_cmp(bv, bi, f.x, c); w29_argmax_cmp(bv, bi, f.y, c + 1);
            w29_argmax_cmp(bv, bi, f.z, c + 2); w29_argmax_cmp(bv, bi, f.w, c + 3);
        }
    } else {
        for (int64_t i = begin + tid; i < end; i += 256) w29_argmax_cmp(bv, bi, lr[i], static_cast<int32_t>(i));
    }
    w29_wave_argmax(bv, bi);
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    w29_lds_barrier();
    if (tid == 0) {
        float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) w29_argmax_cmp(wv, wi, sv[w], si[w]);
        if (n_blocks == 1) {
            out_vals[row] = wv;
            out_ids[row] = wi + idx_offset;
        } else {
            const int64_t p_idx = static_cast<int64_t>(row) * 64 + rb;
            __hip_atomic_store(reinterpret_cast<uint32_t*>(pvals + p_idx), __float_as_uint(wv),
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(reinterpret_cast<uint32_t*>(pids + p_idx), static_cast<uint32_t>(wi + idx_offset),
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if (n_blocks == 1) return;
    __shared__ uint32_t s_prev;
    __threadfence();
    w29_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[row], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    w29_lds_barrier();
    if (s_prev != static_cast<uint32_t>(n_blocks - 1)) return;
    if (tid == 0) __hip_atomic_store(&done_cnt[row], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (warp < 2) {
        const int64_t base = static_cast<int64_t>(row) * 64;
        float fv = -3.4028234663852886e38f;
        int32_t fi = 0x7fffffff;
        if (tid < n_blocks) {
            fv = __uint_as_float(__hip_atomic_load(reinterpret_cast<uint32_t*>(pvals + base + tid),
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            fi = static_cast<int32_t>(__hip_atomic_load(reinterpret_cast<uint32_t*>(pids + base + tid),
                                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        }
        w29_wave_argmax(fv, fi);
        if (lane == 0) { sv[warp] = fv; si[warp] = fi; }
    }
    w29_lds_barrier();
    if (tid == 0) {
        float wv = sv[0]; int32_t wi = si[0];
        if (n_blocks > 32) w29_argmax_cmp(wv, wi, sv[1], si[1]);
        out_vals[row] = wv;
        out_ids[row] = wi;
    }
}

// Wave 30B: 1-wave kernarg-passed control writer (eliminates 4 small H2D copyBuffers/rank/rd in MTP chain).
__global__ void __launch_bounds__(32) tf_ml5_w29_init_chain_ctrl(
    int32_t* __restrict__ d_step_meta, int32_t* __restrict__ d_actual_rows, int32_t* __restrict__ d_tok_ids,
    int32_t mode, int32_t m_toks,
    int32_t m0, int32_t m1, int32_t m2, int32_t m3, int32_t m4, int32_t m5, int32_t m6, int32_t m7, int32_t m8,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3, int32_t a4, int32_t a5) {
    const int tid = threadIdx.x;
    if (mode == 0) {
        if (tid == 0) {
            d_step_meta[0] = m0; d_step_meta[1] = m1; d_step_meta[2] = m2; d_step_meta[3] = m3;
            d_step_meta[4] = m4; d_step_meta[5] = m5; d_step_meta[6] = m6; d_step_meta[7] = m7; d_step_meta[8] = m8;
            if (d_actual_rows != nullptr) {
                d_actual_rows[0] = a0; d_actual_rows[1] = a1; d_actual_rows[2] = a2;
                d_actual_rows[3] = a3; d_actual_rows[4] = a4; d_actual_rows[5] = a5;
            }
        }
        if (d_tok_ids != nullptr && tid < m_toks) d_tok_ids[tid] = (tid == 0) ? m0 : 0;
    } else if (tid == 0) {
        d_step_meta[0] = m0; d_step_meta[1] = m1; d_step_meta[2] = m2; d_step_meta[3] = m3;
    }
}

}  // extern "C"
