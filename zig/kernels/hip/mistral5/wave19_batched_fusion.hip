// SPDX-License-Identifier: Apache-2.0 | Mistral 5 W19A/W44C batched (B=2..16, M<=16) 0-barrier dv-split fused GDP.
#include "common.hpp"

namespace {

typedef __bf16 w19_bf2 __attribute__((ext_vector_type(2)));
typedef float w19_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t w19_u4v __attribute__((ext_vector_type(4)));
typedef float __attribute__((address_space(1)))* w19_gf32_ptr;
typedef uint16_t __attribute__((address_space(1)))* w19_gu16_ptr;
typedef uint32_t __attribute__((address_space(1)))* w19_gu32_ptr;
typedef uint2 __attribute__((address_space(1)))* w19_gu2_ptr;
typedef w19_u4v __attribute__((address_space(1)))* w19_gu4_ptr;
typedef const w19_u4v __attribute__((address_space(1)))* w19_gcu4_ptr;
typedef w19_f4v __attribute__((address_space(1)))* w19_gf4_ptr;
typedef const w19_f4v __attribute__((address_space(1)))* w19_gcf4_ptr;

__device__ __forceinline__ void w19_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ float w19_silu_fast(float x) { return x * __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ float w19_sigmoid_fast(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ float w19_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w19_bf2, w), __builtin_bit_cast(w19_bf2, x), acc, false);
}
__device__ __forceinline__ float w19_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w19_bf16_dot2(wv.x, xv.x, acc);
    acc = w19_bf16_dot2(wv.y, xv.y, acc);
    acc = w19_bf16_dot2(wv.z, xv.z, acc);
    return w19_bf16_dot2(wv.w, xv.w, acc);
}
template <int CTRL>
__device__ __forceinline__ float w19_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w19_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w19_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w19_wave_sum(float v) {
    v += w19_dpp_f<0xb1>(v);
    v += w19_dpp_f<0x4e>(v);
    v += w19_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w19_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w19_permx16_f(v);
}
// Even/odd 16-lane reduction across dk_l=0..15 keeping c2=(lane&1) disjoint (0 ds_bpermute, 0 LDS, 0 barrier).
__device__ __forceinline__ float w19_sum16_eo(float v) {
    v += w19_dpp_f<0x4e>(v);
    v += w19_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w19_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w19_permx16_f(v);
}
__device__ __forceinline__ float w19_wave_max(float v) {
    v = fmaxf(v, w19_dpp_f<0xb1>(v));
    v = fmaxf(v, w19_dpp_f<0x4e>(v));
    v = fmaxf(v, w19_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w19_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w19_permx16_f(v));
}
__device__ __forceinline__ uint4 w19_nt_u4(const uint4* p) {
    const w19_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w19_u4v*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float4 w19_nt_ld_gf4(w19_gf32_ptr p) {
    const w19_f4v v = __builtin_nontemporal_load(reinterpret_cast<w19_gcf4_ptr>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w19_nt_st_gf4(w19_gf32_ptr p, float4 v) {
    __builtin_nontemporal_store(w19_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w19_gf4_ptr>(p));
}
__device__ __forceinline__ int8_t w19_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    return static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
}
__device__ __forceinline__ int w19_swiz(int row16, int col4) { return col4 ^ ((row16 & 3) << 1); }

template <int RM>
__device__ __forceinline__ void w19_decay_dot(const uint16_t* wrow, const uint16_t* x, int rem, int dim,
                                              int wave, int lane, float* s_red) {
    constexpr int RR = RM > 0 ? RM : 16;
    const int nvec = dim >> 3, v0 = (nvec * wave) >> 2, v1 = (nvec * (wave + 1)) >> 2;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) acc[r] = 0.0f;
    for (int i = v0 + lane; i < v1; i += 32) {
        const uint4 wv = w19_nt_u4(w4 + i);
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (RM > 0 || r < rem) {
                const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * dim)[i];
                acc[r] = w19_bf16_dot8(wv, xv, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
        if (RM > 0 || r < rem) {
            const float v = w19_wave_sum(acc[r]);
            if (lane == 0) s_red[r * 4 + wave] = v;
        }
    }
}

// Compute head's 1 decay + 3 beta logits into LDS (L2-cached weights shared across B seqs, 4-row tiles for low VGPRs).
__device__ __forceinline__ void w19_fused_decay_beta_lds(
    const uint16_t* w_decay, const uint16_t* w_beta, const uint16_t* x_base,
    const uint16_t* a_log, const uint16_t* dt_bias, int hd, int n_rows, int dim, float lower_bound,
    int wid, int lane, float* s_tmp, float* sh_decay, float (*sh_beta)[3]) {
    const int p = wid >> 1, pw = wid & 1;
    const uint4* wp = reinterpret_cast<const uint4*>(
        (p == 0) ? (w_decay + static_cast<int64_t>(hd) * dim) : (w_beta + static_cast<int64_t>(hd * 3 + (p - 1)) * dim));
    const int nvec = dim >> 3, v0 = (nvec * pw) >> 1, v1 = (nvec * (pw + 1)) >> 1;
    const float a_exp = (p == 0 && pw == 0) ? -expf(bf16_to_f32(a_log[hd])) : 0.0f;
    const float dt_b = (p == 0 && pw == 0) ? bf16_to_f32(dt_bias[hd]) : 0.0f;
    for (int r0 = 0; r0 < n_rows; r0 += 4) {
        const int rem = min(4, n_rows - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int i = v0 + lane; i < v1; i += 32) {
            const uint4 wv = wp[i];
            a0 = w19_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0) * dim)[i], a0);
            if (rem > 1) a1 = w19_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 1) * dim)[i], a1);
            if (rem > 2) a2 = w19_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 2) * dim)[i], a2);
            if (rem > 3) a3 = w19_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 3) * dim)[i], a3);
        }
        a0 = w19_wave_sum(a0);
        if (rem > 1) a1 = w19_wave_sum(a1);
        if (rem > 2) a2 = w19_wave_sum(a2);
        if (rem > 3) a3 = w19_wave_sum(a3);
        if (lane == 0) {
            s_tmp[p * 8 + pw * 4 + 0] = a0;
            if (rem > 1) s_tmp[p * 8 + pw * 4 + 1] = a1;
            if (rem > 2) s_tmp[p * 8 + pw * 4 + 2] = a2;
            if (rem > 3) s_tmp[p * 8 + pw * 4 + 3] = a3;
        }
        w19_lds_barrier();
        if (pw == 0 && lane < rem) {
            const float tot_bf = bf16_to_f32(f32_to_bf16_rn(s_tmp[p * 8 + lane] + s_tmp[p * 8 + 4 + lane]));
            if (p == 0) {
                const float xv = tot_bf + dt_b;
                const float sp = (xv <= 20.0f) ? log1pf(expf(xv)) : xv;
                sh_decay[r0 + lane] = expf(fmaxf(a_exp * sp, lower_bound));
            } else {
                sh_beta[r0 + lane][p - 1] = w19_sigmoid_fast(tot_bf);
            }
        }
        if (r0 + 4 < n_rows) w19_lds_barrier();
    }
}

__device__ __forceinline__ void w19_conv_state_load_u4(
    w19_u4v* sh_st4, w19_gu16_ptr q_st, w19_gu16_ptr k_st, w19_gu16_ptr v_st,
    int q_off, int k_off, int v_off, int tid) {
    w19_gcu4_ptr q4 = reinterpret_cast<w19_gcu4_ptr>(q_st + static_cast<int64_t>(q_off) * 3);
    w19_gcu4_ptr k4 = reinterpret_cast<w19_gcu4_ptr>(k_st + static_cast<int64_t>(k_off) * 3);
    w19_gcu4_ptr v4 = reinterpret_cast<w19_gcu4_ptr>(v_st + static_cast<int64_t>(v_off) * 3);
    for (int i = tid; i < 264; i += 256) sh_st4[i] = (i < 48) ? q4[i] : ((i < 192) ? k4[i - 48] : v4[i - 192]);
}
__device__ __forceinline__ void w19_conv_state_store_u4(
    const w19_u4v* sh_st4, w19_gu16_ptr q_st, w19_gu16_ptr k_st, w19_gu16_ptr v_st,
    int q_off, int k_off, int v_off, int tid) {
    w19_gu4_ptr q4 = reinterpret_cast<w19_gu4_ptr>(q_st + static_cast<int64_t>(q_off) * 3);
    w19_gu4_ptr k4 = reinterpret_cast<w19_gu4_ptr>(k_st + static_cast<int64_t>(k_off) * 3);
    w19_gu4_ptr v4 = reinterpret_cast<w19_gu4_ptr>(v_st + static_cast<int64_t>(v_off) * 3);
    for (int i = tid; i < 264; i += 256) {
        if (i < 48) q4[i] = sh_st4[i];
        else if (i < 192) k4[i - 48] = sh_st4[i];
        else v4[i - 192] = sh_st4[i];
    }
}

// Packed-weight register-resident 4-step conv1d + fast SiLU + L2norm (128ch: wid=0..3, 0 inter-stage barrier).
__device__ __forceinline__ void w19_conv_l2norm128_chunk(
    const uint16_t* in_base, uint16_t* st_head, w19_gu16_ptr snap_base, const uint16_t* w_base,
    float* out_lds, int out_stride, int in_stride, int head_off, int snap_row_stride,
    int b, int M, int hd, int n_heads, int r0, int mc, float extra_scale, int lane) {
    const int d0 = lane * 4;
    uint16_t u0[4], u1[4], u2[4];
    uint2 ww[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t* st = st_head + (d0 + i) * 3;
        u0[i] = st[0]; u1[i] = st[1]; u2[i] = st[2];
        ww[i] = *reinterpret_cast<const uint2*>(w_base + static_cast<int64_t>(head_off + d0 + i) * 4);
    }
    for (int s = 0; s < mc; ++s) {
        const int m = r0 + s;
        const int64_t rh = (static_cast<int64_t>(b) * M + m) * n_heads + hd;
        const uint2 xv = *reinterpret_cast<const uint2*>(in_base + rh * in_stride + d0);
        const uint16_t xr[4] = {
            static_cast<uint16_t>(xv.x & 0xffffu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xffffu), static_cast<uint16_t>(xv.y >> 16),
        };
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float w0 = bf16_to_f32(static_cast<uint16_t>(ww[i].x & 0xffffu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(ww[i].x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(ww[i].y & 0xffffu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(ww[i].y >> 16));
            const float acc = fmaf(bf16_to_f32(u0[i]), w0, fmaf(bf16_to_f32(u1[i]), w1,
                                   fmaf(bf16_to_f32(u2[i]), w2, bf16_to_f32(xr[i]) * w3)));
            u0[i] = u1[i]; u1[i] = u2[i]; u2[i] = xr[i];
            y[i] = bf16r(w19_silu_fast(acc));
        }
        if (snap_base != nullptr && (m + 1 < M)) {
            w19_gu2_ptr sn2 = reinterpret_cast<w19_gu2_ptr>(snap_base + (static_cast<int64_t>(m) * snap_row_stride + head_off + d0) * 3);
            sn2[0] = make_uint2(static_cast<uint32_t>(u0[0]) | (static_cast<uint32_t>(u1[0]) << 16),
                                static_cast<uint32_t>(u2[0]) | (static_cast<uint32_t>(u0[1]) << 16));
            sn2[1] = make_uint2(static_cast<uint32_t>(u1[1]) | (static_cast<uint32_t>(u2[1]) << 16),
                                static_cast<uint32_t>(u0[2]) | (static_cast<uint32_t>(u1[2]) << 16));
            sn2[2] = make_uint2(static_cast<uint32_t>(u2[2]) | (static_cast<uint32_t>(u0[3]) << 16),
                                static_cast<uint32_t>(u1[3]) | (static_cast<uint32_t>(u2[3]) << 16));
        }
        const float sq = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], y[3] * y[3])));
        const float inv = rsqrtf(w19_wave_sum(sq) + 1e-6f) * extra_scale;
        *reinterpret_cast<float4*>(out_lds + s * out_stride + d0) = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t* st = st_head + (d0 + i) * 3;
        st[0] = u0[i]; st[1] = u1[i]; st[2] = u2[i];
    }
}

// Packed-weight register-resident 4-step conv1d + fast SiLU -> BF16 LDS (64ch: wid=4..6, halves sh_v LDS).
__device__ __forceinline__ void w19_conv_v64_chunk(
    const uint16_t* v_in, uint16_t* st_head, w19_gu16_ptr v_snap, const uint16_t* v_w,
    uint16_t* out_lds_bf16, int u_idx, int v_off, int v_dim, int b, int M, int hd, int n_heads,
    int r0, int mc, int lane) {
    const int d0 = lane * 2, du = u_idx * 64 + d0;
    uint16_t u0[2], u1[2], u2[2];
    uint2 ww[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint16_t* st = st_head + (du + i) * 3;
        u0[i] = st[0]; u1[i] = st[1]; u2[i] = st[2];
        ww[i] = *reinterpret_cast<const uint2*>(v_w + static_cast<int64_t>(v_off + du + i) * 4);
    }
    for (int s = 0; s < mc; ++s) {
        const int m = r0 + s;
        const int64_t rh = (static_cast<int64_t>(b) * M + m) * n_heads + hd;
        const uint32_t xv = *reinterpret_cast<const uint32_t*>(v_in + rh * 192 + du);
        const uint16_t xr[2] = {static_cast<uint16_t>(xv & 0xffffu), static_cast<uint16_t>(xv >> 16)};
        uint16_t yb[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float w0 = bf16_to_f32(static_cast<uint16_t>(ww[i].x & 0xffffu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(ww[i].x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(ww[i].y & 0xffffu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(ww[i].y >> 16));
            const float acc = fmaf(bf16_to_f32(u0[i]), w0, fmaf(bf16_to_f32(u1[i]), w1,
                                   fmaf(bf16_to_f32(u2[i]), w2, bf16_to_f32(xr[i]) * w3)));
            u0[i] = u1[i]; u1[i] = u2[i]; u2[i] = xr[i];
            yb[i] = f32_to_bf16_rn(w19_silu_fast(acc));
        }
        if (v_snap != nullptr && (m + 1 < M)) {
            w19_gu32_ptr sn4 = reinterpret_cast<w19_gu32_ptr>(v_snap + (static_cast<int64_t>(m) * v_dim + v_off + du) * 3);
            sn4[0] = static_cast<uint32_t>(u0[0]) | (static_cast<uint32_t>(u1[0]) << 16);
            sn4[1] = static_cast<uint32_t>(u2[0]) | (static_cast<uint32_t>(u0[1]) << 16);
            sn4[2] = static_cast<uint32_t>(u1[1]) | (static_cast<uint32_t>(u2[1]) << 16);
        }
        *reinterpret_cast<uint32_t*>(out_lds_bf16 + s * 192 + du) =
            static_cast<uint32_t>(yb[0]) | (static_cast<uint32_t>(yb[1]) << 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint16_t* st = st_head + (du + i) * 3;
        st[0] = u0[i]; st[1] = u1[i]; st[2] = u2[i];
    }
}

// 100%-coalesced 2x512B/wave NT S[128x64] store via 0-bank-conflict XOR-swizzled 8 KB sh_s32 (4 passes).
__device__ __forceinline__ void w19_store_s_coalesced_32(
    w19_gf32_ptr dst_s, const float4 (&s_reg)[8], float4 (*sh_s32)[16][16],
    int dk_l, int dv_c4, int row16, int col16) {
    const int sw_w = w19_swiz(dk_l, dv_c4), sw_r = w19_swiz(row16, col16);
#pragma unroll
    for (int p = 0; p < 8; p += 2) {
        sh_s32[0][dk_l][sw_w] = s_reg[p];
        sh_s32[1][dk_l][sw_w] = s_reg[p + 1];
        w19_lds_barrier();
        const float4 v0 = sh_s32[0][row16][sw_r], v1 = sh_s32[1][row16][sw_r];
        w19_nt_st_gf4(dst_s + static_cast<int64_t>(p * 16 + row16) * 64 + col16 * 4, v0);
        w19_nt_st_gf4(dst_s + static_cast<int64_t>((p + 1) * 16 + row16) * 64 + col16 * 4, v1);
        if (p + 2 < 8) w19_lds_barrier();
    }
}

}  // namespace

extern "C" {

// Fused batched w_decay + w_beta GEMV + softplus/exp for arbitrary rows (1..64+ via 16-row Y-tiles).
__global__ void __launch_bounds__(128) tf_ml5_w19_gdp_decay_beta_batch(
    const uint16_t* __restrict__ w_decay, const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias, float* __restrict__ g_out,
    uint16_t* __restrict__ beta_out, int32_t rows, int32_t nh, int32_t nb, int32_t dim, float lower_bound) {
    const int bid = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * 16;
    const int rem = min(16, rows - r0);
    if (rem <= 0 || dim <= 0 || (dim & 7) != 0) return;
    const bool is_decay = (bid < nh);
    const int proj = is_decay ? bid : (bid - nh);
    if (!is_decay && proj >= nb) return;
    const int width = is_decay ? nh : nb;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint16_t* wrow = (is_decay ? w_decay : w_beta) + static_cast<int64_t>(proj) * dim;
    const uint16_t* xr = x + static_cast<int64_t>(r0) * dim;
    __shared__ float s_red[16 * 4];
    if (rem == 16) w19_decay_dot<16>(wrow, xr, rem, dim, wave, lane, s_red);
    else if (rem == 8) w19_decay_dot<8>(wrow, xr, rem, dim, wave, lane, s_red);
    else if (rem == 4) w19_decay_dot<4>(wrow, xr, rem, dim, wave, lane, s_red);
    else if (rem == 2) w19_decay_dot<2>(wrow, xr, rem, dim, wave, lane, s_red);
    else w19_decay_dot<0>(wrow, xr, rem, dim, wave, lane, s_red);
    w19_lds_barrier();
    if (tid < rem) {
        const int r = r0 + tid;
        const float total = s_red[tid * 4] + s_red[tid * 4 + 1] + s_red[tid * 4 + 2] + s_red[tid * 4 + 3];
        if (is_decay) {
            const float xv = bf16_to_f32(f32_to_bf16_rn(total)) + bf16_to_f32(dt_bias[proj]);
            const float sp = (xv <= 20.0f) ? log1pf(expf(xv)) : xv;
            g_out[static_cast<int64_t>(r) * width + proj] = fmaxf(-expf(bf16_to_f32(a_log[proj])) * sp, lower_bound);
        } else {
            beta_out[static_cast<int64_t>(r) * width + proj] = f32_to_bf16_rn(total);
        }
    }
}

// Wave 44C: 0-barrier dv-split batched GDP with 100%-coalesced 512B/wave NT S load/store/snaps (<=16KB LDS).
__global__ void __launch_bounds__(256) tf_ml5_w19_gdp_conv_recur_norm_batch(
    const uint64_t* __restrict__ s_ptrs, const uint64_t* __restrict__ s_snap_ptrs,
    const uint16_t* __restrict__ q_in, const uint64_t* __restrict__ q_st_ptrs, const uint64_t* __restrict__ q_sn_ptrs,
    const uint16_t* __restrict__ q_w,
    const uint16_t* __restrict__ k_in, const uint64_t* __restrict__ k_st_ptrs, const uint64_t* __restrict__ k_sn_ptrs,
    const uint16_t* __restrict__ k_w,
    const uint16_t* __restrict__ v_in, const uint64_t* __restrict__ v_st_ptrs, const uint64_t* __restrict__ v_sn_ptrs,
    const uint16_t* __restrict__ v_w,
    const uint16_t* __restrict__ w_decay, const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ x_in, const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ o_norm,
    uint16_t* __restrict__ norm_out, int8_t* __restrict__ q_out, float* __restrict__ q_sc,
    int32_t B, int32_t M, int32_t n_heads, int32_t dim, float lower_bound, float eps,
    const int32_t* __restrict__ slot_meta, const int32_t* __restrict__ d_gdp_cur_slot) {
    const int hd = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y);
    if (hd >= n_heads || b >= B || M <= 0 || M > 16 || dim <= 0 || (dim & 7) != 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int c2 = lane & 1, dk_l = lane >> 1, dv_c4 = wid * 2 + c2, dv0 = dv_c4 * 4;
    const int row16 = tid >> 4, col16 = tid & 15;
    const int q_dim = n_heads * 128, k_dim = n_heads * 384, v_dim = n_heads * 192;
    const int q_off = hd * 128, k_off = hd * 384, v_off = hd * 192;

    w19_gu16_ptr q_st = reinterpret_cast<w19_gu16_ptr>(q_st_ptrs[b]);
    w19_gu16_ptr k_st = reinterpret_cast<w19_gu16_ptr>(k_st_ptrs[b]);
    w19_gu16_ptr v_st = reinterpret_cast<w19_gu16_ptr>(v_st_ptrs[b]);
    w19_gu16_ptr q_snap = q_sn_ptrs ? reinterpret_cast<w19_gu16_ptr>(q_sn_ptrs[b]) : nullptr;
    w19_gu16_ptr k_snap = k_sn_ptrs ? reinterpret_cast<w19_gu16_ptr>(k_sn_ptrs[b]) : nullptr;
    w19_gu16_ptr v_snap = v_sn_ptrs ? reinterpret_cast<w19_gu16_ptr>(v_sn_ptrs[b]) : nullptr;
    w19_gf32_ptr s_mat = reinterpret_cast<w19_gf32_ptr>(s_ptrs[b]);
    w19_gf32_ptr s_mat_snaps = s_snap_ptrs ? reinterpret_cast<w19_gf32_ptr>(s_snap_ptrs[b]) : nullptr;

    int32_t ring_cur = 0, ring_stride = 0;
    if (slot_meta != nullptr && d_gdp_cur_slot != nullptr && s_mat_snaps != nullptr) {
        const int32_t sm = __hip_atomic_load(const_cast<int32_t*>(slot_meta + b), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int32_t rs = sm >> 8;
        if (rs > M) {
            ring_stride = rs;
            ring_cur = __hip_atomic_load(const_cast<int32_t*>(d_gdp_cur_slot + (sm & 0xff)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    const int64_t head_elems = 128 * 64, state_elems = static_cast<int64_t>(n_heads) * head_elems;
    w19_gf32_ptr S = s_mat + static_cast<int64_t>(ring_cur) * state_elems + static_cast<int64_t>(hd) * head_elems;

    // Cycle-0 100%-coalesced 512B/wave NT S[128x64] prefetch into s_reg (in-place transpose -> -32 VGPRs!).
    float4 s_reg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s_reg[j] = w19_nt_ld_gf4(S + static_cast<int64_t>(j * 16 + row16) * 64 + col16 * 4);

    __shared__ __align__(16) union {
        struct {
            union {
                w19_u4v st4[264];
                float4 s32[2][16][16];
            } st_or_s;
            float q[4][128];
            float k[4][384];
            uint16_t v[4][192];
            float out[4][64];
        } work;
        float4 s64[4][16][16];
    } sh;
    __shared__ __align__(16) float sh_o_norm[64];
    __shared__ __align__(16) float sh_decay[16];
    __shared__ __align__(16) float sh_beta[16][3];

    if (tid < 64) sh_o_norm[tid] = bf16_to_f32(o_norm[static_cast<int64_t>(hd) * 64 + tid]);
    w19_fused_decay_beta_lds(w_decay, w_beta, x_in + static_cast<int64_t>(b) * M * dim, a_log, dt_bias,
                             hd, M, dim, lower_bound, wid, lane, &sh.work.out[0][0], sh_decay, sh_beta);
    w19_lds_barrier();

    // In-place transpose 100%-coalesced s_reg[0..7] -> dv-split s_reg[0..7] via 16 KB sh.s64 (2 passes!).
    const int sw_c = w19_swiz(row16, col16), sw_d = w19_swiz(dk_l, dv_c4);
#pragma unroll
    for (int p = 0; p < 8; p += 4) {
        sh.s64[0][row16][sw_c] = s_reg[p + 0]; sh.s64[1][row16][sw_c] = s_reg[p + 1];
        sh.s64[2][row16][sw_c] = s_reg[p + 2]; sh.s64[3][row16][sw_c] = s_reg[p + 3];
        w19_lds_barrier();
        s_reg[p + 0] = sh.s64[0][dk_l][sw_d]; s_reg[p + 1] = sh.s64[1][dk_l][sw_d];
        s_reg[p + 2] = sh.s64[2][dk_l][sw_d]; s_reg[p + 3] = sh.s64[3][dk_l][sw_d];
        w19_lds_barrier();
    }

    uint16_t* sh_st = reinterpret_cast<uint16_t*>(sh.work.st_or_s.st4);
    for (int32_t r0 = 0; r0 < M; r0 += 4) {
        const int mc = min(4, M - r0);
        w19_conv_state_load_u4(sh.work.st_or_s.st4, q_st, k_st, v_st, q_off, k_off, v_off, tid);
        w19_lds_barrier();
        if (wid == 0) {
            w19_conv_l2norm128_chunk(q_in, sh_st, q_snap, q_w, &sh.work.q[0][0], 128, 128, q_off, q_dim, b, M, hd, n_heads, r0, mc, kHadScale, lane);
        } else if (wid <= 3) {
            const int u = wid - 1;
            w19_conv_l2norm128_chunk(k_in + u * 128, sh_st + (128 + u * 128) * 3, k_snap ? (k_snap + u * 128 * 3) : nullptr,
                                     k_w + u * 128 * 4, &sh.work.k[0][u * 128], 384, 384, k_off, k_dim, b, M, hd, n_heads, r0, mc, 1.0f, lane);
        } else if (wid <= 6) {
            w19_conv_v64_chunk(v_in, sh_st + 512 * 3, v_snap, v_w, &sh.work.v[0][0], wid - 4, v_off, v_dim, b, M, hd, n_heads, r0, mc, lane);
        }
        w19_lds_barrier();
        w19_conv_state_store_u4(sh.work.st_or_s.st4, q_st, k_st, v_st, q_off, k_off, v_off, tid);
        if (s_mat_snaps != nullptr) w19_lds_barrier();

        // Zero-barrier dv-split delta-rule recurrence across all mc<=4 tokens (0 ds_bpermute, 0 cross-warp sh_red).
        for (int s = 0; s < mc; ++s) {
            const int m = r0 + s;
            const float decay = sh_decay[m];
#pragma unroll
            for (int j = 0; j < 8; ++j) { s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay; }
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const float* ku = &sh.work.k[s][u * 128];
                float kv[8], p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float k = ku[j * 16 + dk_l];
                    kv[j] = k;
                    p0 = fmaf(s_reg[j].x, k, p0); p1 = fmaf(s_reg[j].y, k, p1);
                    p2 = fmaf(s_reg[j].z, k, p2); p3 = fmaf(s_reg[j].w, k, p3);
                }
                const float bu = sh_beta[m][u];
                const uint2 vr = *reinterpret_cast<const uint2*>(&sh.work.v[s][u * 64 + dv0]);
                const float d0 = bu * (bf16_to_f32(vr.x & 0xffffu) - w19_sum16_eo(p0));
                const float d1 = bu * (bf16_to_f32(vr.x >> 16) - w19_sum16_eo(p1));
                const float d2 = bu * (bf16_to_f32(vr.y & 0xffffu) - w19_sum16_eo(p2));
                const float d3 = bu * (bf16_to_f32(vr.y >> 16) - w19_sum16_eo(p3));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float k = kv[j];
                    s_reg[j].x = fmaf(d0, k, s_reg[j].x); s_reg[j].y = fmaf(d1, k, s_reg[j].y);
                    s_reg[j].z = fmaf(d2, k, s_reg[j].z); s_reg[j].w = fmaf(d3, k, s_reg[j].w);
                }
            }
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float qv = sh.work.q[s][j * 16 + dk_l];
                q0 = fmaf(s_reg[j].x, qv, q0); q1 = fmaf(s_reg[j].y, qv, q1);
                q2 = fmaf(s_reg[j].z, qv, q2); q3 = fmaf(s_reg[j].w, qv, q3);
            }
            q0 = w19_sum16_eo(q0); q1 = w19_sum16_eo(q1); q2 = w19_sum16_eo(q2); q3 = w19_sum16_eo(q3);
            if (dk_l == 0) *reinterpret_cast<float4*>(&sh.work.out[s][dv0]) = make_float4(q0, q1, q2, q3);
            if (s_mat_snaps != nullptr && (m + 1 < M)) {
                w19_gf32_ptr sn;
                if (ring_stride > 0) {
                    int32_t ns = ring_cur + 1 + m;
                    if (ns >= ring_stride) ns -= ring_stride;
                    sn = s_mat + static_cast<int64_t>(ns) * state_elems + static_cast<int64_t>(hd) * head_elems;
                } else {
                    sn = s_mat_snaps + static_cast<int64_t>(m) * state_elems + static_cast<int64_t>(hd) * head_elems;
                }
                w19_store_s_coalesced_32(sn, s_reg, sh.work.st_or_s.s32, dk_l, dv_c4, row16, col16);
                if (s + 1 < mc) w19_lds_barrier();
            }
        }
        w19_lds_barrier();

        // 4-way parallel gated RMSNorm + optional i8_g32 quant (wid < mc, 0 v_div).
        if (wid < mc) {
            const int64_t rh = (static_cast<int64_t>(b) * M + r0 + wid) * n_heads + hd;
            const int d0 = lane, d1 = lane + 32;
            const float y0 = bf16r(sh.work.out[wid][d0]) * w19_silu_fast(bf16_to_f32(gate[rh * 64 + d0]));
            const float y1 = bf16r(sh.work.out[wid][d1]) * w19_silu_fast(bf16_to_f32(gate[rh * 64 + d1]));
            const float inv_rms = rsqrtf(w19_wave_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + eps);
            const uint16_t b0 = f32_to_bf16_rn(y0 * inv_rms * sh_o_norm[d0]);
            const uint16_t b1 = f32_to_bf16_rn(y1 * inv_rms * sh_o_norm[d1]);
            if (norm_out != nullptr) { norm_out[rh * 64 + d0] = b0; norm_out[rh * 64 + d1] = b1; }
            if (q_out != nullptr && q_sc != nullptr) {
                const float n0 = bf16_to_f32(b0), n1 = bf16_to_f32(b1);
                const float am0 = w19_wave_max(fabsf(n0)), am1 = w19_wave_max(fabsf(n1));
                q_out[rh * 64 + d0] = w19_quant_i8(n0, (am0 > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am0)) : 0.0f);
                q_out[rh * 64 + d1] = w19_quant_i8(n1, (am1 > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am1)) : 0.0f);
                if (lane == 0) {
                    q_sc[rh * 2 + 0] = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f;
                    q_sc[rh * 2 + 1] = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f;
                }
            }
        }
        w19_lds_barrier();
    }

    // 100%-coalesced 4x512B/wave NT final S[128x64] store via 16 KB sh.s64 (2 passes!).
    w19_gf32_ptr S_out = S;
    if (ring_stride > 0) {
        int32_t fs = ring_cur + M;
        if (fs >= ring_stride) fs -= ring_stride;
        S_out = s_mat + static_cast<int64_t>(fs) * state_elems + static_cast<int64_t>(hd) * head_elems;
    }
#pragma unroll
    for (int p = 0; p < 8; p += 4) {
        sh.s64[0][dk_l][sw_d] = s_reg[p + 0]; sh.s64[1][dk_l][sw_d] = s_reg[p + 1];
        sh.s64[2][dk_l][sw_d] = s_reg[p + 2]; sh.s64[3][dk_l][sw_d] = s_reg[p + 3];
        w19_lds_barrier();
        const float4 o0 = sh.s64[0][row16][sw_c], o1 = sh.s64[1][row16][sw_c];
        const float4 o2 = sh.s64[2][row16][sw_c], o3 = sh.s64[3][row16][sw_c];
        w19_nt_st_gf4(S_out + static_cast<int64_t>((p + 0) * 16 + row16) * 64 + col16 * 4, o0);
        w19_nt_st_gf4(S_out + static_cast<int64_t>((p + 1) * 16 + row16) * 64 + col16 * 4, o1);
        w19_nt_st_gf4(S_out + static_cast<int64_t>((p + 2) * 16 + row16) * 64 + col16 * 4, o2);
        w19_nt_st_gf4(S_out + static_cast<int64_t>((p + 3) * 16 + row16) * 64 + col16 * 4, o3);
        if (p + 4 < 8) w19_lds_barrier();
    }
}

}  // extern "C"
