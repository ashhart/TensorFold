// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 33B 0-barrier-recurrence batched GDP (dv-split, NT S, 3 bars).
#include "common.hpp"

namespace {

typedef __bf16 w33_bf2 __attribute__((ext_vector_type(2)));
typedef float w33_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t w33_u4v __attribute__((ext_vector_type(4)));
typedef uint32_t w33_u2v __attribute__((ext_vector_type(2)));
typedef float __attribute__((address_space(1)))* w33_gf32_ptr;
typedef uint16_t __attribute__((address_space(1)))* w33_gu16_ptr;
typedef uint32_t __attribute__((address_space(1)))* w33_gu32_ptr;
typedef w33_u2v __attribute__((address_space(1)))* w33_gu2_ptr;
typedef w33_u4v __attribute__((address_space(1)))* w33_gu4_ptr;
typedef const w33_u4v __attribute__((address_space(1)))* w33_gcu4_ptr;
typedef w33_f4v __attribute__((address_space(1)))* w33_gf4_ptr;
typedef const w33_f4v __attribute__((address_space(1)))* w33_gcf4_ptr;

__device__ __forceinline__ void w33_lds_barrier() {
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ float w33_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w33_bf2, w), __builtin_bit_cast(w33_bf2, x), acc, false);
}
__device__ __forceinline__ float w33_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w33_bf16_dot2(wv.x, xv.x, acc); acc = w33_bf16_dot2(wv.y, xv.y, acc);
    acc = w33_bf16_dot2(wv.z, xv.z, acc); return w33_bf16_dot2(wv.w, xv.w, acc);
}
template <int CTRL>
__device__ __forceinline__ float w33_dpp_f(float v) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float w33_perm16_f(float v, uint32_t s0, uint32_t s1) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlane16(vi, vi, s0, s1, false, false)));
}
__device__ __forceinline__ float w33_permx16_f(float v) {
    const int vi = static_cast<int>(__float_as_uint(v));
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false)));
}
// Full 32-lane wave sum/max (0 ds_bpermute).
__device__ __forceinline__ float w33_wave_sum(float v) {
    v += w33_dpp_f<0xb1>(v); v += w33_dpp_f<0x4e>(v);
    v += w33_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w33_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w33_permx16_f(v);
}
__device__ __forceinline__ float w33_wave_max(float v) {
    v = fmaxf(v, w33_dpp_f<0xb1>(v)); v = fmaxf(v, w33_dpp_f<0x4e>(v));
    v = fmaxf(v, w33_perm16_f(v, 0x32107654u, 0xba98fedcu));
    v = fmaxf(v, w33_perm16_f(v, 0xfedcba98u, 0x76543210u));
    return fmaxf(v, w33_permx16_f(v));
}
// 16-lane even/odd-preserving reduction (XOR 2,4,8,16) over all dk=0..127 inside one wave (0 LDS, 0 barriers).
__device__ __forceinline__ float w33_sum16_eo(float v) {
    v += w33_dpp_f<0x4e>(v);
    v += w33_perm16_f(v, 0x32107654u, 0xba98fedcu);
    v += w33_perm16_f(v, 0xfedcba98u, 0x76543210u);
    return v + w33_permx16_f(v);
}
__device__ __forceinline__ float w33_silu_fast(float x) { return x * __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ float w33_sigmoid_fast(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ float4 w33_nt_ld_gf4(w33_gf32_ptr p) {
    const w33_f4v v = __builtin_nontemporal_load(reinterpret_cast<w33_gcf4_ptr>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w33_nt_st_gf4(w33_gf32_ptr p, float4 v) {
    __builtin_nontemporal_store(w33_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w33_gf4_ptr>(p));
}
__device__ __forceinline__ int8_t w33_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return static_cast<int8_t>(q);
}
__device__ __forceinline__ uint32_t w33_pk16(uint16_t a, uint16_t b) {
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ void w33_st_snap4(w33_gu16_ptr sn, const uint16_t (&u0)[4], const uint16_t (&u1)[4], const uint16_t (&u2)[4]) {
    w33_gu2_ptr p = reinterpret_cast<w33_gu2_ptr>(sn);
    p[0] = w33_u2v{w33_pk16(u0[0], u1[0]), w33_pk16(u2[0], u0[1])};
    p[1] = w33_u2v{w33_pk16(u1[1], u2[1]), w33_pk16(u0[2], u1[2])};
    p[2] = w33_u2v{w33_pk16(u2[2], u0[3]), w33_pk16(u1[3], u2[3])};
}
__device__ __forceinline__ void w33_st_snap2(w33_gu16_ptr sn, const uint16_t (&u0)[2], const uint16_t (&u1)[2], const uint16_t (&u2)[2]) {
    w33_gu32_ptr p = reinterpret_cast<w33_gu32_ptr>(sn);
    p[0] = w33_pk16(u0[0], u1[0]); p[1] = w33_pk16(u2[0], u0[1]); p[2] = w33_pk16(u1[1], u2[1]);
}
__device__ __forceinline__ void w33_fused_decay_beta_lds(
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
            a0 = w33_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0) * dim)[i], a0);
            if (rem > 1) a1 = w33_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 1) * dim)[i], a1);
            if (rem > 2) a2 = w33_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 2) * dim)[i], a2);
            if (rem > 3) a3 = w33_bf16_dot8(wv, reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(r0 + 3) * dim)[i], a3);
        }
        a0 = w33_wave_sum(a0);
        if (rem > 1) a1 = w33_wave_sum(a1);
        if (rem > 2) a2 = w33_wave_sum(a2);
        if (rem > 3) a3 = w33_wave_sum(a3);
        if (lane == 0) {
            s_tmp[p * 8 + pw * 4 + 0] = a0;
            if (rem > 1) s_tmp[p * 8 + pw * 4 + 1] = a1;
            if (rem > 2) s_tmp[p * 8 + pw * 4 + 2] = a2;
            if (rem > 3) s_tmp[p * 8 + pw * 4 + 3] = a3;
        }
        w33_lds_barrier();
        if (pw == 0 && lane < rem) {
            const float tot_bf = bf16r(s_tmp[p * 8 + lane] + s_tmp[p * 8 + 4 + lane]);
            if (p == 0) {
                const float xv = tot_bf + dt_b;
                const float sp = (xv <= 20.0f) ? log1pf(expf(xv)) : xv;
                sh_decay[r0 + lane] = expf(fmaxf(a_exp * sp, lower_bound));
            } else {
                sh_beta[r0 + lane][p - 1] = w33_sigmoid_fast(tot_bf);
            }
        }
        if (r0 + 4 < n_rows) w33_lds_barrier();
    }
}

}  // namespace

extern "C" {

// Wave 33B single-launch batched GDP: cycle-0 NT S prefetch, 0-barrier dv-split recurrence, 4-way norm+quant.
__global__ void __launch_bounds__(256) tf_ml5_w33_gdp_conv_recur_norm_batch(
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
    int32_t B, int32_t M, int32_t n_heads, int32_t dim, float lower_bound, float eps) {
    const int hd = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y);
    if (hd >= n_heads || b >= B || M <= 0 || M > 16 || dim <= 0 || (dim & 7) != 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int c2 = lane & 1, dk_l = lane >> 1, dv0 = wid * 8 + c2 * 4;
    const int q_dim = n_heads * 128, k_dim = n_heads * 384, v_dim = n_heads * 192;
    const int q_off = hd * 128, k_off = hd * 384, v_off = hd * 192;
    const int64_t head_elems = 128 * 64, state_elems = static_cast<int64_t>(n_heads) * head_elems;

    w33_gf32_ptr S = reinterpret_cast<w33_gf32_ptr>(s_ptrs[b]) + static_cast<int64_t>(hd) * head_elems;
    w33_gf32_ptr s_mat_snaps = s_snap_ptrs ? reinterpret_cast<w33_gf32_ptr>(s_snap_ptrs[b]) : nullptr;
    float4 s_reg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s_reg[j] = w33_nt_ld_gf4(S + static_cast<int64_t>(dk_l + j * 16) * 64 + dv0);

    w33_gu16_ptr q_st = reinterpret_cast<w33_gu16_ptr>(q_st_ptrs[b]);
    w33_gu16_ptr k_st = reinterpret_cast<w33_gu16_ptr>(k_st_ptrs[b]);
    w33_gu16_ptr v_st = reinterpret_cast<w33_gu16_ptr>(v_st_ptrs[b]);
    w33_gu16_ptr q_snap = q_sn_ptrs ? reinterpret_cast<w33_gu16_ptr>(q_sn_ptrs[b]) : nullptr;
    w33_gu16_ptr k_snap = k_sn_ptrs ? reinterpret_cast<w33_gu16_ptr>(k_sn_ptrs[b]) : nullptr;
    w33_gu16_ptr v_snap = v_sn_ptrs ? reinterpret_cast<w33_gu16_ptr>(v_sn_ptrs[b]) : nullptr;

    __shared__ __align__(16) uint16_t sh_st[704 * 3];
    __shared__ __align__(16) float sh_q[4][128];
    __shared__ __align__(16) float sh_k[4][384];
    __shared__ __align__(16) float sh_v[4][192];
    __shared__ __align__(16) float sh_out[4][64];
    __shared__ __align__(16) float sh_o_norm[64];
    __shared__ __align__(16) float sh_decay[16];
    __shared__ __align__(16) float sh_beta[16][3];
    __shared__ __align__(16) float sh_tmp[32];

    if (tid < 64) sh_o_norm[tid] = bf16_to_f32(o_norm[static_cast<int64_t>(hd) * 64 + tid]);
    w33_gcu4_ptr q_st4 = reinterpret_cast<w33_gcu4_ptr>(q_st + static_cast<int64_t>(q_off) * 3);
    w33_gcu4_ptr k_st4 = reinterpret_cast<w33_gcu4_ptr>(k_st + static_cast<int64_t>(k_off) * 3);
    w33_gcu4_ptr v_st4 = reinterpret_cast<w33_gcu4_ptr>(v_st + static_cast<int64_t>(v_off) * 3);
    w33_u4v* sh_st4 = reinterpret_cast<w33_u4v*>(sh_st);
    for (int i = tid; i < 264; i += 256) {
        sh_st4[i] = (i < 48) ? q_st4[i] : ((i < 192) ? k_st4[i - 48] : v_st4[i - 192]);
    }
    w33_fused_decay_beta_lds(w_decay, w_beta, x_in + static_cast<int64_t>(b) * M * dim, a_log, dt_bias,
                             hd, M, dim, lower_bound, wid, lane, sh_tmp, sh_decay, sh_beta);

    for (int32_t m0 = 0; m0 < M; m0 += 4) {
        const int32_t mc = min(4, M - m0);
        if (wid < 4) {
            const bool is_q = (wid == 0);
            const int u = wid - 1, d0 = lane * 4;
            const int gc0 = is_q ? (q_off + d0) : (k_off + u * 128 + d0);
            const uint16_t* w_base = (is_q ? q_w : k_w) + static_cast<int64_t>(gc0) * 4;
            uint16_t* st_loc = sh_st + (is_q ? d0 : (128 + u * 128 + d0)) * 3;
            float w0[4], w1[4], w2[4], w3[4];
            uint16_t u0[4], u1[4], u2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 ww = *reinterpret_cast<const uint2*>(w_base + j * 4);
                w0[j] = bf16_to_f32(ww.x & 0xffffu); w1[j] = bf16_to_f32(ww.x >> 16);
                w2[j] = bf16_to_f32(ww.y & 0xffffu); w3[j] = bf16_to_f32(ww.y >> 16);
                u0[j] = st_loc[j * 3 + 0]; u1[j] = st_loc[j * 3 + 1]; u2[j] = st_loc[j * 3 + 2];
            }
            const float l2_sc = is_q ? kHadScale : 1.0f;
            for (int32_t mb = 0; mb < mc; ++mb) {
                const int32_t m = m0 + mb;
                const int64_t rh = (static_cast<int64_t>(b) * M + m) * n_heads + hd;
                const uint16_t* xrow = is_q ? (q_in + rh * 128 + d0) : (k_in + rh * 384 + u * 128 + d0);
                const uint2 xin = *reinterpret_cast<const uint2*>(xrow);
                const uint16_t xu[4] = {
                    static_cast<uint16_t>(xin.x & 0xffffu), static_cast<uint16_t>(xin.x >> 16),
                    static_cast<uint16_t>(xin.y & 0xffffu), static_cast<uint16_t>(xin.y >> 16),
                };
                float yv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float acc = fmaf(bf16_to_f32(u0[j]), w0[j], fmaf(bf16_to_f32(u1[j]), w1[j],
                                      fmaf(bf16_to_f32(u2[j]), w2[j], bf16_to_f32(xu[j]) * w3[j])));
                    yv[j] = bf16r(w33_silu_fast(acc));
                    u0[j] = u1[j]; u1[j] = u2[j]; u2[j] = xu[j];
                }
                const float sq = fmaf(yv[0], yv[0], fmaf(yv[1], yv[1], fmaf(yv[2], yv[2], yv[3] * yv[3])));
                const float inv = rsqrtf(w33_wave_sum(sq) + 1e-6f) * l2_sc;
                float* dst = is_q ? (sh_q[mb] + d0) : (sh_k[mb] + u * 128 + d0);
                *reinterpret_cast<float4*>(dst) = make_float4(yv[0] * inv, yv[1] * inv, yv[2] * inv, yv[3] * inv);
                if (m + 1 < M) {
                    w33_gu16_ptr sn_base = is_q ? q_snap : k_snap;
                    if (sn_base != nullptr) {
                        const int64_t sdim = is_q ? q_dim : k_dim;
                        w33_st_snap4(sn_base + (static_cast<int64_t>(m) * sdim + gc0) * 3, u0, u1, u2);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) { st_loc[j * 3 + 0] = u0[j]; st_loc[j * 3 + 1] = u1[j]; st_loc[j * 3 + 2] = u2[j]; }
        } else if (wid < 7) {
            const int u = wid - 4, d0 = lane * 2, gc0 = v_off + u * 64 + d0;
            const uint16_t* w_base = v_w + static_cast<int64_t>(gc0) * 4;
            uint16_t* st_loc = sh_st + (512 + u * 64 + d0) * 3;
            float w0[2], w1[2], w2[2], w3[2];
            uint16_t u0[2], u1[2], u2[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint2 ww = *reinterpret_cast<const uint2*>(w_base + j * 4);
                w0[j] = bf16_to_f32(ww.x & 0xffffu); w1[j] = bf16_to_f32(ww.x >> 16);
                w2[j] = bf16_to_f32(ww.y & 0xffffu); w3[j] = bf16_to_f32(ww.y >> 16);
                u0[j] = st_loc[j * 3 + 0]; u1[j] = st_loc[j * 3 + 1]; u2[j] = st_loc[j * 3 + 2];
            }
            for (int32_t mb = 0; mb < mc; ++mb) {
                const int32_t m = m0 + mb;
                const int64_t rh = (static_cast<int64_t>(b) * M + m) * n_heads + hd;
                const uint32_t xin = *reinterpret_cast<const uint32_t*>(v_in + rh * 192 + u * 64 + d0);
                const uint16_t xu[2] = { static_cast<uint16_t>(xin & 0xffffu), static_cast<uint16_t>(xin >> 16) };
                float yv[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float acc = fmaf(bf16_to_f32(u0[j]), w0[j], fmaf(bf16_to_f32(u1[j]), w1[j],
                                      fmaf(bf16_to_f32(u2[j]), w2[j], bf16_to_f32(xu[j]) * w3[j])));
                    yv[j] = bf16r(w33_silu_fast(acc));
                    u0[j] = u1[j]; u1[j] = u2[j]; u2[j] = xu[j];
                }
                *reinterpret_cast<float2*>(sh_v[mb] + u * 64 + d0) = make_float2(yv[0], yv[1]);
                if (m + 1 < M && v_snap != nullptr) {
                    w33_st_snap2(v_snap + (static_cast<int64_t>(m) * v_dim + gc0) * 3, u0, u1, u2);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) { st_loc[j * 3 + 0] = u0[j]; st_loc[j * 3 + 1] = u1[j]; st_loc[j * 3 + 2] = u2[j]; }
        }
        w33_lds_barrier();

        for (int32_t mb = 0; mb < mc; ++mb) {
            const int32_t m = m0 + mb;
            const float decay = sh_decay[m];
#pragma unroll
            for (int j = 0; j < 8; ++j) { s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay; }
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                const float* ku = sh_k[mb] + u * 128;
                float kv[8], p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float k = ku[dk_l + j * 16];
                    kv[j] = k;
                    p0 = fmaf(s_reg[j].x, k, p0); p1 = fmaf(s_reg[j].y, k, p1);
                    p2 = fmaf(s_reg[j].z, k, p2); p3 = fmaf(s_reg[j].w, k, p3);
                }
                p0 = w33_sum16_eo(p0); p1 = w33_sum16_eo(p1); p2 = w33_sum16_eo(p2); p3 = w33_sum16_eo(p3);
                const float bu = sh_beta[m][u];
                const float4 vv = *reinterpret_cast<const float4*>(sh_v[mb] + u * 64 + dv0);
                const float d0 = bu * (vv.x - p0), d1 = bu * (vv.y - p1), d2 = bu * (vv.z - p2), d3 = bu * (vv.w - p3);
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
                const float qv = sh_q[mb][dk_l + j * 16];
                q0 = fmaf(s_reg[j].x, qv, q0); q1 = fmaf(s_reg[j].y, qv, q1);
                q2 = fmaf(s_reg[j].z, qv, q2); q3 = fmaf(s_reg[j].w, qv, q3);
            }
            q0 = w33_sum16_eo(q0); q1 = w33_sum16_eo(q1); q2 = w33_sum16_eo(q2); q3 = w33_sum16_eo(q3);
            if (dk_l == 0) *reinterpret_cast<float4*>(sh_out[mb] + dv0) = make_float4(q0, q1, q2, q3);
            if (s_mat_snaps != nullptr && m + 1 < M) {
                w33_gf32_ptr sn = s_mat_snaps + static_cast<int64_t>(m) * state_elems + static_cast<int64_t>(hd) * head_elems;
#pragma unroll
                for (int j = 0; j < 8; ++j) w33_nt_st_gf4(sn + static_cast<int64_t>(dk_l + j * 16) * 64 + dv0, s_reg[j]);
            }
        }
        w33_lds_barrier();

        if (wid < mc) {
            const int32_t m = m0 + wid;
            const int64_t rh = (static_cast<int64_t>(b) * M + m) * n_heads + hd;
            const int d0 = lane, d1 = lane + 32;
            const float y0 = bf16r(sh_out[wid][d0]) * w33_silu_fast(bf16_to_f32(gate[rh * 64 + d0]));
            const float y1 = bf16r(sh_out[wid][d1]) * w33_silu_fast(bf16_to_f32(gate[rh * 64 + d1]));
            const float inv_rms = rsqrtf(w33_wave_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + eps);
            const float n0 = bf16r(y0 * inv_rms * sh_o_norm[d0]);
            const float n1 = bf16r(y1 * inv_rms * sh_o_norm[d1]);
            if (norm_out != nullptr) {
                norm_out[rh * 64 + d0] = f32_to_bf16_rn(n0);
                norm_out[rh * 64 + d1] = f32_to_bf16_rn(n1);
            }
            if (q_out != nullptr && q_sc != nullptr) {
                const float am0 = w33_wave_max(fabsf(n0)), am1 = w33_wave_max(fabsf(n1));
                const float inv0 = (am0 > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am0)) : 0.0f;
                const float inv1 = (am1 > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am1)) : 0.0f;
                q_out[rh * 64 + d0] = w33_quant_i8(n0, inv0);
                q_out[rh * 64 + d1] = w33_quant_i8(n1, inv1);
                if (lane == 0) {
                    q_sc[rh * 2 + 0] = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f;
                    q_sc[rh * 2 + 1] = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f;
                }
            }
        }
        if (m0 + 4 < M) w33_lds_barrier();
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) w33_nt_st_gf4(S + static_cast<int64_t>(dk_l + j * 16) * 64 + dv0, s_reg[j]);
    w33_gu4_ptr q_st4_w = reinterpret_cast<w33_gu4_ptr>(q_st + static_cast<int64_t>(q_off) * 3);
    w33_gu4_ptr k_st4_w = reinterpret_cast<w33_gu4_ptr>(k_st + static_cast<int64_t>(k_off) * 3);
    w33_gu4_ptr v_st4_w = reinterpret_cast<w33_gu4_ptr>(v_st + static_cast<int64_t>(v_off) * 3);
    for (int i = tid; i < 264; i += 256) {
        if (i < 48) q_st4_w[i] = sh_st4[i];
        else if (i < 192) k_st4_w[i - 48] = sh_st4[i];
        else v_st4_w[i - 192] = sh_st4[i];
    }
}

}  // extern "C"
