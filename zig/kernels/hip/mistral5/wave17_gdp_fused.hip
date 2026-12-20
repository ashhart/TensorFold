// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 17A/34A: B=1 dv-split 0-barrier fused GDP & add-RMSNorm kernels.
#include "common.hpp"

namespace {

typedef __bf16 w17_bf2 __attribute__((ext_vector_type(2)));
typedef float w17_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t w17_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float w17_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w17_bf2, w), __builtin_bit_cast(w17_bf2, x), acc, false);
}
__device__ __forceinline__ float w17_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w17_bf16_dot2(wv.x, xv.x, acc);
    acc = w17_bf16_dot2(wv.y, xv.y, acc);
    acc = w17_bf16_dot2(wv.z, xv.z, acc);
    return w17_bf16_dot2(wv.w, xv.w, acc);
}
__device__ __forceinline__ uint4 w17_nt_u4(const uint4* p) {
    const w17_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w17_u4v*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float4 w17_nt_ld_f4(const float* p) {
    const w17_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w17_f4v*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w17_nt_store_f4(float* p, float4 v) {
    __builtin_nontemporal_store(w17_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w17_f4v*>(p));
}
__device__ __forceinline__ int32_t w17_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = __hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ void w17_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ float w17_silu_fast(float x) { return x * __builtin_amdgcn_rcpf(1.0f + expf(-x)); }
__device__ __forceinline__ float w17_sigmoid_fast(float x) { return __builtin_amdgcn_rcpf(1.0f + expf(-x)); }

template <int CTRL>
__device__ __forceinline__ float w17_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w17_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w17_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
__device__ __forceinline__ float w17_wave_sum(float v) {
    v += w17_dpp_f<0xb1>(v);
    v += w17_dpp_f<0x4e>(v);
    v += w17_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w17_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w17_permx16_f(v);
}
// Even/odd 16-lane reduction across dk_l=0..15 keeping c2=(lane&1) disjoint (0 ds_bpermute, 0 LDS, 0 barrier).
__device__ __forceinline__ float w17_sum16_eo(float v) {
    v += w17_dpp_f<0x4e>(v);
    v += w17_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w17_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w17_permx16_f(v);
}
__device__ __forceinline__ float w17_wave_max(float v) {
    v = fmaxf(v, w17_dpp_f<0xb1>(v));
    v = fmaxf(v, w17_dpp_f<0x4e>(v));
    v = fmaxf(v, w17_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w17_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w17_permx16_f(v));
}
__device__ __forceinline__ int8_t w17_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    return static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
}

template <int RM>
__device__ __forceinline__ void w17_decay_dot(const uint16_t* wrow, const uint16_t* x, int rows, int dim,
                                              int wave, int lane, float* s_red) {
    constexpr int RR = RM > 0 ? RM : 16;
    const int nvec = dim >> 3, v0 = (nvec * wave) >> 2, v1 = (nvec * (wave + 1)) >> 2;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) acc[r] = 0.0f;
    for (int i = v0 + lane; i < v1; i += 32) {
        const uint4 wv = w17_nt_u4(w4 + i);
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (RM > 0 || r < rows) {
                const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * dim)[i];
                acc[r] = w17_bf16_dot8(wv, xv, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
        if (RM > 0 || r < rows) {
            const float v = w17_wave_sum(acc[r]);
            if (lane == 0) s_red[r * 4 + wave] = v;
        }
    }
}

// Compute head's 1 decay + 3 beta logits in 8 warps directly into LDS (0 global gdp_g/beta, 0 v_div).
__device__ __forceinline__ void w17_fused_decay_beta_lds(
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
            const uint4 wv = w17_nt_u4(wp + i);
            a0 = w17_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0) * dim)[i], a0);
            if (rem > 1) a1 = w17_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 1) * dim)[i], a1);
            if (rem > 2) a2 = w17_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 2) * dim)[i], a2);
            if (rem > 3) a3 = w17_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 3) * dim)[i], a3);
        }
        a0 = w17_wave_sum(a0);
        if (rem > 1) a1 = w17_wave_sum(a1);
        if (rem > 2) a2 = w17_wave_sum(a2);
        if (rem > 3) a3 = w17_wave_sum(a3);
        if (lane == 0) {
            s_tmp[p * 8 + pw * 4 + 0] = a0;
            if (rem > 1) s_tmp[p * 8 + pw * 4 + 1] = a1;
            if (rem > 2) s_tmp[p * 8 + pw * 4 + 2] = a2;
            if (rem > 3) s_tmp[p * 8 + pw * 4 + 3] = a3;
        }
        w17_lds_barrier();
        if (pw == 0 && lane < rem) {
            const float tot_bf = bf16_to_f32(f32_to_bf16_rn(s_tmp[p * 8 + lane] + s_tmp[p * 8 + 4 + lane]));
            if (p == 0) {
                const float xv = tot_bf + dt_b;
                const float sp = (xv <= 20.0f) ? log1pf(expf(xv)) : xv;
                sh_decay[r0 + lane] = expf(fmaxf(a_exp * sp, lower_bound));
            } else {
                sh_beta[r0 + lane][p - 1] = w17_sigmoid_fast(tot_bf);
            }
        }
        if (r0 + 4 < n_rows) w17_lds_barrier();
    }
}

// Coalesced 264x uint4 (b128) conv-state load/store for 1 head (q=48, k=144, v=72 uint4s).
__device__ __forceinline__ void w17_conv_state_load_u4(
    uint4* sh_st4, const uint16_t* q_st, const uint16_t* k_st, const uint16_t* v_st,
    int q_off, int k_off, int v_off, int tid) {
    const uint4* q4 = reinterpret_cast<const uint4*>(q_st + static_cast<int64_t>(q_off) * 3);
    const uint4* k4 = reinterpret_cast<const uint4*>(k_st + static_cast<int64_t>(k_off) * 3);
    const uint4* v4 = reinterpret_cast<const uint4*>(v_st + static_cast<int64_t>(v_off) * 3);
    for (int i = tid; i < 264; i += 256) {
        sh_st4[i] = (i < 48) ? q4[i] : (i < 192) ? k4[i - 48] : v4[i - 192];
    }
}
__device__ __forceinline__ void w17_conv_state_store_u4(
    const uint4* sh_st4, uint16_t* q_st, uint16_t* k_st, uint16_t* v_st,
    int q_off, int k_off, int v_off, int tid) {
    uint4* q4 = reinterpret_cast<uint4*>(q_st + static_cast<int64_t>(q_off) * 3);
    uint4* k4 = reinterpret_cast<uint4*>(k_st + static_cast<int64_t>(k_off) * 3);
    uint4* v4 = reinterpret_cast<uint4*>(v_st + static_cast<int64_t>(v_off) * 3);
    for (int i = tid; i < 264; i += 256) {
        if (i < 48) q4[i] = sh_st4[i];
        else if (i < 192) k4[i - 48] = sh_st4[i];
        else v4[i - 192] = sh_st4[i];
    }
}

// Fused 4-step chunked conv1d + w17_silu_fast + in-register l2norm (128ch: wid=0..3 q/k0/k1/k2, 0 inter-stage barrier).
__device__ __forceinline__ void w17_conv_l2norm128_chunk(
    const uint16_t* in_base, uint16_t* st_head, uint16_t* snap_base, const uint16_t* w_base,
    float* out_lds, int out_stride, int in_stride, int head_off, int snap_row_stride,
    int hd, int n_heads, int r0, int mc, int eff_rows, float extra_scale, int lane) {
    const int d0 = lane * 4;
    uint16_t u0[4], u1[4], u2[4];
    float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t* st = st_head + (d0 + i) * 3;
        u0[i] = st[0]; u1[i] = st[1]; u2[i] = st[2];
        const uint2 ww = *reinterpret_cast<const uint2*>(w_base + static_cast<int64_t>(head_off + d0 + i) * 4);
        w0[i] = bf16_to_f32(static_cast<uint16_t>(ww.x & 0xffffu));
        w1[i] = bf16_to_f32(static_cast<uint16_t>(ww.x >> 16));
        w2[i] = bf16_to_f32(static_cast<uint16_t>(ww.y & 0xffffu));
        w3[i] = bf16_to_f32(static_cast<uint16_t>(ww.y >> 16));
    }
    for (int s = 0; s < mc; ++s) {
        const int r = r0 + s;
        const int64_t rh = static_cast<int64_t>(r) * n_heads + hd;
        const uint2 xv = *reinterpret_cast<const uint2*>(in_base + rh * in_stride + d0);
        const uint16_t xr[4] = {
            static_cast<uint16_t>(xv.x & 0xffffu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xffffu), static_cast<uint16_t>(xv.y >> 16),
        };
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float acc = fmaf(bf16_to_f32(u0[i]), w0[i], fmaf(bf16_to_f32(u1[i]), w1[i],
                                   fmaf(bf16_to_f32(u2[i]), w2[i], bf16_to_f32(xr[i]) * w3[i])));
            u0[i] = u1[i]; u1[i] = u2[i]; u2[i] = xr[i];
            y[i] = bf16r(w17_silu_fast(acc));
        }
        if (snap_base != nullptr && (r + 1 < eff_rows)) {
            uint2* sn2 = reinterpret_cast<uint2*>(snap_base + (static_cast<int64_t>(r) * snap_row_stride + head_off + d0) * 3);
            sn2[0] = make_uint2(static_cast<uint32_t>(u0[0]) | (static_cast<uint32_t>(u1[0]) << 16),
                                static_cast<uint32_t>(u2[0]) | (static_cast<uint32_t>(u0[1]) << 16));
            sn2[1] = make_uint2(static_cast<uint32_t>(u1[1]) | (static_cast<uint32_t>(u2[1]) << 16),
                                static_cast<uint32_t>(u0[2]) | (static_cast<uint32_t>(u1[2]) << 16));
            sn2[2] = make_uint2(static_cast<uint32_t>(u2[2]) | (static_cast<uint32_t>(u0[3]) << 16),
                                static_cast<uint32_t>(u1[3]) | (static_cast<uint32_t>(u2[3]) << 16));
        }
        const float sq = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], y[3] * y[3])));
        const float inv = rsqrtf(w17_wave_sum(sq) + 1e-6f) * extra_scale;
        *reinterpret_cast<float4*>(out_lds + s * out_stride + d0) = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t* st = st_head + (d0 + i) * 3;
        st[0] = u0[i]; st[1] = u1[i]; st[2] = u2[i];
    }
}

// Fused 4-step chunked conv1d + w17_silu_fast (64ch: wid=4..6 v0/v1/v2).
__device__ __forceinline__ void w17_conv_v64_chunk(
    const uint16_t* v_in, uint16_t* st_head, uint16_t* v_snap, const uint16_t* v_w,
    float* out_lds, int u_idx, int v_off, int v_dim, int hd, int n_heads,
    int r0, int mc, int eff_rows, int lane) {
    const int d0 = lane * 2, du = u_idx * 64 + d0;
    uint16_t u0[2], u1[2], u2[2];
    float w0[2], w1[2], w2[2], w3[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint16_t* st = st_head + (du + i) * 3;
        u0[i] = st[0]; u1[i] = st[1]; u2[i] = st[2];
        const uint2 ww = *reinterpret_cast<const uint2*>(v_w + static_cast<int64_t>(v_off + du + i) * 4);
        w0[i] = bf16_to_f32(static_cast<uint16_t>(ww.x & 0xffffu));
        w1[i] = bf16_to_f32(static_cast<uint16_t>(ww.x >> 16));
        w2[i] = bf16_to_f32(static_cast<uint16_t>(ww.y & 0xffffu));
        w3[i] = bf16_to_f32(static_cast<uint16_t>(ww.y >> 16));
    }
    for (int s = 0; s < mc; ++s) {
        const int r = r0 + s;
        const int64_t rh = static_cast<int64_t>(r) * n_heads + hd;
        const uint32_t xv = *reinterpret_cast<const uint32_t*>(v_in + rh * 192 + du);
        const uint16_t xr[2] = {static_cast<uint16_t>(xv & 0xffffu), static_cast<uint16_t>(xv >> 16)};
        float y[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float acc = fmaf(bf16_to_f32(u0[i]), w0[i], fmaf(bf16_to_f32(u1[i]), w1[i],
                                   fmaf(bf16_to_f32(u2[i]), w2[i], bf16_to_f32(xr[i]) * w3[i])));
            u0[i] = u1[i]; u1[i] = u2[i]; u2[i] = xr[i];
            y[i] = bf16r(w17_silu_fast(acc));
        }
        if (v_snap != nullptr && (r + 1 < eff_rows)) {
            uint32_t* sn4 = reinterpret_cast<uint32_t*>(v_snap + (static_cast<int64_t>(r) * v_dim + v_off + du) * 3);
            sn4[0] = static_cast<uint32_t>(u0[0]) | (static_cast<uint32_t>(u1[0]) << 16);
            sn4[1] = static_cast<uint32_t>(u2[0]) | (static_cast<uint32_t>(u0[1]) << 16);
            sn4[2] = static_cast<uint32_t>(u1[1]) | (static_cast<uint32_t>(u2[1]) << 16);
        }
        *reinterpret_cast<float2*>(out_lds + s * 192 + du) = make_float2(y[0], y[1]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint16_t* st = st_head + (du + i) * 3;
        st[0] = u0[i]; st[1] = u1[i]; st[2] = u2[i];
    }
}

}  // namespace

extern "C" {

// Fused w_decay + w_beta GEMV + softplus/exp with exact d_actual_rows skip and NT weight bursts.
__global__ void __launch_bounds__(128) tf_ml5_w17_gdp_decay_beta_exact(
    const uint16_t* __restrict__ w_decay, const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias, float* __restrict__ g_out,
    uint16_t* __restrict__ beta_out, const int32_t* __restrict__ d_actual_rows,
    int32_t rows, int32_t nh, int32_t nb, int32_t dim, float lower_bound) {
    const int32_t eff_rows = w17_clamp_rows(d_actual_rows, rows);
    if (eff_rows <= 0 || eff_rows > 16 || dim <= 0 || (dim & 7) != 0) return;
    const int bid = static_cast<int>(blockIdx.x);
    const bool is_decay = (bid < nh);
    const int proj = is_decay ? bid : (bid - nh);
    if (!is_decay && proj >= nb) return;
    const int width = is_decay ? nh : nb, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint16_t* wrow = (is_decay ? w_decay : w_beta) + static_cast<int64_t>(proj) * dim;
    __shared__ float s_red[16 * 4];
    if (eff_rows == 1) w17_decay_dot<1>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 2) w17_decay_dot<2>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 3) w17_decay_dot<3>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 4) w17_decay_dot<4>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 5) w17_decay_dot<5>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 6) w17_decay_dot<6>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 7) w17_decay_dot<7>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else if (eff_rows == 8) w17_decay_dot<8>(wrow, x, eff_rows, dim, wave, lane, s_red);
    else w17_decay_dot<0>(wrow, x, eff_rows, dim, wave, lane, s_red);
    w17_lds_barrier();
    if (tid < eff_rows) {
        const int r = tid;
        const float total = s_red[r * 4] + s_red[r * 4 + 1] + s_red[r * 4 + 2] + s_red[r * 4 + 3];
        if (is_decay) {
            const float xv = bf16_to_f32(f32_to_bf16_rn(total)) + bf16_to_f32(dt_bias[proj]);
            const float sp = (xv <= 20.0f) ? log1pf(expf(xv)) : xv;
            g_out[static_cast<int64_t>(r) * width + proj] = fmaxf(-expf(bf16_to_f32(a_log[proj])) * sp, lower_bound);
        } else {
            beta_out[static_cast<int64_t>(r) * width + proj] = f32_to_bf16_rn(total);
        }
    }
}

// Wave 34A: B=1 dv-split 0-barrier fused GDP (cycle-0 NT S prefetch, uint4 conv, r+1<eff_rows snap skip, 0 v_div).
__global__ void __launch_bounds__(256) tf_ml5_w17_gdp_conv_recur_norm_fused(
    float* __restrict__ s_mat, float* __restrict__ s_mat_snaps,
    const uint16_t* __restrict__ q_in, uint16_t* __restrict__ q_st, uint16_t* __restrict__ q_snap,
    const uint16_t* __restrict__ q_w,
    const uint16_t* __restrict__ k_in, uint16_t* __restrict__ k_st, uint16_t* __restrict__ k_snap,
    const uint16_t* __restrict__ k_w,
    const uint16_t* __restrict__ v_in, uint16_t* __restrict__ v_st, uint16_t* __restrict__ v_snap,
    const uint16_t* __restrict__ v_w,
    const uint16_t* __restrict__ w_decay, const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ x_in, const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ o_norm,
    uint16_t* __restrict__ norm_out, int8_t* __restrict__ out_xq, float* __restrict__ out_xsc,
    const int32_t* __restrict__ d_actual_rows, int32_t rows, int32_t n_heads, int32_t dim,
    float lower_bound, float eps, const int32_t* __restrict__ d_cur_slot, int32_t ring_stride) {
    const int hd = static_cast<int>(blockIdx.x);
    const int32_t eff_rows = w17_clamp_rows(d_actual_rows, rows);
    if (hd >= n_heads || eff_rows <= 0 || eff_rows > 16 || dim <= 0 || (dim & 7) != 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int c2 = lane & 1, dk_l = lane >> 1, dv0 = wid * 8 + c2 * 4;
    const int q_dim = n_heads * 128, k_dim = n_heads * 384, v_dim = n_heads * 192;
    const int q_off = hd * 128, k_off = hd * 384, v_off = hd * 192;
    const int64_t head_elems = 128 * 64, state_elems = static_cast<int64_t>(n_heads) * head_elems;
    const int32_t cur_s = (d_cur_slot != nullptr)
        ? __hip_atomic_load(const_cast<int32_t*>(d_cur_slot), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
        : 0;
    const int32_t use_ring = (s_mat_snaps != nullptr && ring_stride > eff_rows) ? ring_stride : 0;
    float* S = s_mat + static_cast<int64_t>(cur_s) * state_elems + static_cast<int64_t>(hd) * head_elems;

    // Cycle-0 NT S[128x64] prefetch: overlaps 100% of S DRAM latency behind decay/beta + conv1d + l2norm.
    float4 s_reg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s_reg[j] = w17_nt_ld_f4(S + static_cast<int64_t>(dk_l + j * 16) * 64 + dv0);

    __shared__ __align__(16) uint4 sh_st4[264];
    __shared__ __align__(16) float sh_q[4][128];
    __shared__ __align__(16) float sh_k[4][384];
    __shared__ __align__(16) float sh_v[4][192];
    __shared__ __align__(16) float sh_out[4][64];
    __shared__ __align__(16) float sh_o_norm[64];
    __shared__ __align__(16) float sh_decay[16];
    __shared__ __align__(16) float sh_beta[16][3];

    if (tid < 64) sh_o_norm[tid] = bf16_to_f32(o_norm[static_cast<int64_t>(hd) * 64 + tid]);
    w17_conv_state_load_u4(sh_st4, q_st, k_st, v_st, q_off, k_off, v_off, tid);
    w17_fused_decay_beta_lds(w_decay, w_beta, x_in, a_log, dt_bias, hd, eff_rows, dim, lower_bound,
                             wid, lane, &sh_out[0][0], sh_decay, sh_beta);
    uint16_t* sh_st = reinterpret_cast<uint16_t*>(sh_st4);

    for (int32_t r0 = 0; r0 < eff_rows; r0 += 4) {
        const int mc = min(4, eff_rows - r0);
        if (wid == 0) {
            w17_conv_l2norm128_chunk(q_in, sh_st, q_snap, q_w, &sh_q[0][0], 128, 128, q_off, q_dim, hd, n_heads, r0, mc, eff_rows, kHadScale, lane);
        } else if (wid <= 3) {
            const int u = wid - 1;
            w17_conv_l2norm128_chunk(k_in + u * 128, sh_st + (128 + u * 128) * 3, k_snap ? (k_snap + u * 128 * 3) : nullptr,
                                     k_w + u * 128 * 4, &sh_k[0][u * 128], 384, 384, k_off, k_dim, hd, n_heads, r0, mc, eff_rows, 1.0f, lane);
        } else if (wid <= 6) {
            w17_conv_v64_chunk(v_in, sh_st + 512 * 3, v_snap, v_w, &sh_v[0][0], wid - 4, v_off, v_dim, hd, n_heads, r0, mc, eff_rows, lane);
        }
        w17_lds_barrier();

        // Zero-barrier dv-split delta-rule recurrence across all mc<=4 steps (0 ds_bpermute, 0 LDS sh_red).
        for (int s = 0; s < mc; ++s) {
            const int r = r0 + s;
            const float decay = sh_decay[r];
#pragma unroll
            for (int j = 0; j < 8; ++j) { s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay; }
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const float* ku = &sh_k[s][u * 128];
                float kv[8], p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float k = ku[dk_l + j * 16];
                    kv[j] = k;
                    p0 = fmaf(s_reg[j].x, k, p0); p1 = fmaf(s_reg[j].y, k, p1);
                    p2 = fmaf(s_reg[j].z, k, p2); p3 = fmaf(s_reg[j].w, k, p3);
                }
                const float bu = sh_beta[r][u];
                const float4 vv = *reinterpret_cast<const float4*>(&sh_v[s][u * 64 + dv0]);
                const float d0 = bu * (vv.x - w17_sum16_eo(p0)), d1 = bu * (vv.y - w17_sum16_eo(p1));
                const float d2 = bu * (vv.z - w17_sum16_eo(p2)), d3 = bu * (vv.w - w17_sum16_eo(p3));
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
                const float qv = sh_q[s][dk_l + j * 16];
                q0 = fmaf(s_reg[j].x, qv, q0); q1 = fmaf(s_reg[j].y, qv, q1);
                q2 = fmaf(s_reg[j].z, qv, q2); q3 = fmaf(s_reg[j].w, qv, q3);
            }
            q0 = w17_sum16_eo(q0); q1 = w17_sum16_eo(q1); q2 = w17_sum16_eo(q2); q3 = w17_sum16_eo(q3);
            if (dk_l == 0) *reinterpret_cast<float4*>(&sh_out[s][dv0]) = make_float4(q0, q1, q2, q3);
            if (s_mat_snaps != nullptr && (r + 1 < eff_rows)) {
                float* sn;
                if (use_ring > 0) {
                    int32_t ns = cur_s + 1 + r;
                    if (ns >= use_ring) ns -= use_ring;
                    sn = s_mat + static_cast<int64_t>(ns) * state_elems + static_cast<int64_t>(hd) * head_elems;
                } else {
                    sn = s_mat_snaps + static_cast<int64_t>(r) * state_elems + static_cast<int64_t>(hd) * head_elems;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) w17_nt_store_f4(sn + static_cast<int64_t>(dk_l + j * 16) * 64 + dv0, s_reg[j]);
            }
        }
        w17_lds_barrier();

        // 4-way parallel gated RMSNorm + optional i8_g32 quant (wid < mc, 0 v_div).
        if (wid < mc) {
            const int64_t rh = static_cast<int64_t>(r0 + wid) * n_heads + hd;
            const int d0 = lane, d1 = lane + 32;
            const float y0 = bf16r(sh_out[wid][d0]) * w17_silu_fast(bf16_to_f32(gate[rh * 64 + d0]));
            const float y1 = bf16r(sh_out[wid][d1]) * w17_silu_fast(bf16_to_f32(gate[rh * 64 + d1]));
            const float inv_rms = rsqrtf(w17_wave_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + eps);
            const uint16_t b0 = f32_to_bf16_rn(y0 * inv_rms * sh_o_norm[d0]);
            const uint16_t b1 = f32_to_bf16_rn(y1 * inv_rms * sh_o_norm[d1]);
            if (norm_out != nullptr) { norm_out[rh * 64 + d0] = b0; norm_out[rh * 64 + d1] = b1; }
            if (out_xq != nullptr && out_xsc != nullptr) {
                const float n0 = bf16_to_f32(b0), n1 = bf16_to_f32(b1);
                const float am0 = w17_wave_max(fabsf(n0)), am1 = w17_wave_max(fabsf(n1));
                out_xq[rh * 64 + d0] = w17_quant_i8(n0, (am0 > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am0)) : 0.0f);
                out_xq[rh * 64 + d1] = w17_quant_i8(n1, (am1 > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am1)) : 0.0f);
                if (lane == 0) {
                    out_xsc[rh * 2 + 0] = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f;
                    out_xsc[rh * 2 + 1] = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f;
                }
            }
        }
        if (r0 + 4 < eff_rows) w17_lds_barrier();
    }

    float* S_out = S;
    if (use_ring > 0) {
        int32_t fs = cur_s + eff_rows;
        if (fs >= use_ring) fs -= use_ring;
        S_out = s_mat + static_cast<int64_t>(fs) * state_elems + static_cast<int64_t>(hd) * head_elems;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) w17_nt_store_f4(S_out + static_cast<int64_t>(dk_l + j * 16) * 64 + dv0, s_reg[j]);
    w17_conv_state_store_u4(sh_st4, q_st, k_st, v_st, q_off, k_off, v_off, tid);
}

// Fused residual add (io = io + delta) + RMSNorm (+ optional i8_g32 quant) with GPU skip flag.
__global__ void __launch_bounds__(256) tf_ml5_w17_add_rms_norm_bf16(
    uint16_t* __restrict__ io, const uint16_t* __restrict__ delta, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int8_t* __restrict__ out_xq, float* __restrict__ out_xsc,
    const int32_t* __restrict__ d_skip_flag, int32_t dim, float eps) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float s_red[8];
    float sq = 0.0f;
    if ((dim & 7) == 0) {
        const int n8 = dim >> 3;
        uint4* io4 = reinterpret_cast<uint4*>(io);
        const uint4* d4 = reinterpret_cast<const uint4*>(delta);
        for (int i = tid; i < n8; i += 256) {
            const uint4 a = io4[i], b = d4[i];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
            uint32_t sw[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = bf16r(bf16_to_f32(static_cast<uint16_t>(aw[k] & 0xffffu)) +
                                       bf16_to_f32(static_cast<uint16_t>(bw[k] & 0xffffu)));
                const float v1 = bf16r(bf16_to_f32(static_cast<uint16_t>(aw[k] >> 16)) +
                                       bf16_to_f32(static_cast<uint16_t>(bw[k] >> 16)));
                sq = fmaf(v0, v0, fmaf(v1, v1, sq));
                sw[k] = static_cast<uint32_t>(f32_to_bf16_rn(v0)) | (static_cast<uint32_t>(f32_to_bf16_rn(v1)) << 16);
            }
            io4[i] = make_uint4(sw[0], sw[1], sw[2], sw[3]);
        }
    } else {
        for (int c = tid; c < dim; c += 256) {
            const uint16_t s = f32_to_bf16_rn(bf16_to_f32(io[c]) + bf16_to_f32(delta[c]));
            io[c] = s;
            const float v = bf16_to_f32(s);
            sq = fmaf(v, v, sq);
        }
    }
    const float wsq = w17_wave_sum(sq);
    if (lane == 0) s_red[wid] = wsq;
    w17_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += s_red[i];
    const float inv = rsqrtf(tot * __builtin_amdgcn_rcpf(static_cast<float>(dim)) + eps);
    if (out_xq != nullptr && out_xsc != nullptr && (dim & 31) == 0) {
        const int ng = dim >> 5;
        for (int g = wid; g < ng; g += 8) {
            const int c = (g << 5) + lane;
            const uint16_t b = f32_to_bf16_rn(bf16_to_f32(io[c]) * inv * bf16_to_f32(w[c]));
            if (out != nullptr) out[c] = b;
            const float v = bf16_to_f32(b);
            const float am = w17_wave_max(fabsf(v));
            out_xq[c] = w17_quant_i8(v, (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f);
            if (lane == 0) out_xsc[g] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
    } else if ((dim & 7) == 0) {
        const int n8 = dim >> 3;
        const uint4* io4 = reinterpret_cast<const uint4*>(io), *w4 = reinterpret_cast<const uint4*>(w);
        uint4* o4 = reinterpret_cast<uint4*>(out);
        for (int i = tid; i < n8; i += 256) {
            const uint4 a = io4[i], ww = w4[i];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, wg[4] = {ww.x, ww.y, ww.z, ww.w};
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t o0 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(aw[k] & 0xffffu)) * inv *
                                                   bf16_to_f32(static_cast<uint16_t>(wg[k] & 0xffffu)));
                const uint16_t o1 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(aw[k] >> 16)) * inv *
                                                   bf16_to_f32(static_cast<uint16_t>(wg[k] >> 16)));
                ow[k] = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16);
            }
            o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (int c = tid; c < dim; c += 256) out[c] = f32_to_bf16_rn(bf16_to_f32(io[c]) * inv * bf16_to_f32(w[c]));
    }
}

}  // extern "C"
