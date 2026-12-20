// SPDX-License-Identifier: Apache-2.0 | Mistral 5 HIP GDP kernels.
#include "common.hpp"

namespace {

constexpr int kDk = 128;
constexpr int kDv = 64;
constexpr float kQScale = 0.08838834764831845f;
constexpr float kL2Eps = 1e-6f;

__device__ __forceinline__ void gdp_norm_vec128(const uint16_t* __restrict__ src, float* dst, float extra_scale,
                                                float* warp_red, int dv, int warp, int lane, int n_warps) {
    const float x0 = (dv < kDv) ? bf16_to_f32(src[dv]) : 0.0f;
    const float x1 = (dv < kDv) ? bf16_to_f32(src[dv + kDv]) : 0.0f;
    const float wsq = wave_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0 && warp < 8) warp_red[warp] = wsq;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < n_warps && w < 8; ++w) tot += warp_red[w];
    const float inv = rsqrtf(tot + kL2Eps) * extra_scale;
    if (dv < kDv) {
        dst[dv] = x0 * inv;
        dst[dv + kDv] = x1 * inv;
    }
    __syncthreads();
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ state, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t C) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    uint16_t* st = state + static_cast<int64_t>(c) * 3;
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float s0 = bf16_to_f32(st[0]), s1 = bf16_to_f32(st[1]), s2 = bf16_to_f32(st[2]);
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]), w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    const float xr = bf16_to_f32(x[c]);
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xr * w3)));
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x[c];
    out[c] = f32_to_bf16_rn(silu_f32(acc));
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu_rows(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ state, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t rows, int32_t C) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    uint16_t* st = state + static_cast<int64_t>(c) * 3;
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]), w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0 = bf16_to_f32(st[0]), h1 = bf16_to_f32(st[1]), h2 = bf16_to_f32(st[2]);
    for (int32_t r = 0; r < rows; ++r) {
        const float xr = bf16_to_f32(x[static_cast<int64_t>(r) * C + c]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[static_cast<int64_t>(r) * C + c] = f32_to_bf16_rn(silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = xr;
    }
    st[0] = f32_to_bf16_rn(h0);
    st[1] = f32_to_bf16_rn(h1);
    st[2] = f32_to_bf16_rn(h2);
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu_rows_snap(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ state, uint16_t* __restrict__ snap_states,
    const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int32_t rows, int32_t C) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    uint16_t* st = state + static_cast<int64_t>(c) * 3;
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]), w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0 = bf16_to_f32(st[0]), h1 = bf16_to_f32(st[1]), h2 = bf16_to_f32(st[2]);
    for (int32_t r = 0; r < rows; ++r) {
        const float xr = bf16_to_f32(x[static_cast<int64_t>(r) * C + c]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[static_cast<int64_t>(r) * C + c] = f32_to_bf16_rn(silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = xr;
        if (snap_states != nullptr) {
            uint16_t* sn = snap_states + (static_cast<int64_t>(r) * C + c) * 3;
            sn[0] = f32_to_bf16_rn(h0);
            sn[1] = f32_to_bf16_rn(h1);
            sn[2] = f32_to_bf16_rn(h2);
        }
    }
    st[0] = f32_to_bf16_rn(h0);
    st[1] = f32_to_bf16_rn(h1);
    st[2] = f32_to_bf16_rn(h2);
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_log_decay(
    const uint16_t* __restrict__ decay_logit, const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias, float* __restrict__ g_out,
    int32_t rows, int32_t n_heads, float lower_bound) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * n_heads;
    if (idx >= total) return;
    const int32_t h = static_cast<int32_t>(idx % n_heads);
    const float x = bf16_to_f32(decay_logit[idx]) + bf16_to_f32(dt_bias[h]);
    const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
    g_out[idx] = fmaxf(-expf(bf16_to_f32(a_log[h])) * sp, lower_bound);
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_decode(
    float* __restrict__ state, const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const float* __restrict__ g, const uint16_t* __restrict__ beta_logit,
    uint16_t* __restrict__ out, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
    const int hd = blockIdx.x;
    if (hd >= n_heads || blockDim.x < 64) return;
    const int dv = threadIdx.x;
    const int warp = dv >> 5;
    const int lane = dv & 31;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    __shared__ float S_sh[128][64];
    __shared__ float q_s[128];
    __shared__ float k_s[3 * 128];
    __shared__ float warp_red[8];
    const uint16_t* q_ptr = q + static_cast<int64_t>(hd) * qk_dim;
    const uint16_t* k_base = k + static_cast<int64_t>(hd) * num_h * qk_dim;
    const uint16_t* v_base = v + static_cast<int64_t>(hd) * num_h * v_dim;
    const uint16_t* beta_base = beta_logit + static_cast<int64_t>(hd) * num_h;
    gdp_norm_vec128(q_ptr, q_s, kQScale, warp_red, dv, warp, lane, n_warps);
    for (int32_t u = 0; u < num_h; ++u) {
        gdp_norm_vec128(k_base + static_cast<int64_t>(u) * qk_dim, k_s + u * kDk, 1.0f,
                        warp_red, dv, warp, lane, n_warps);
    }
    if (dv < v_dim) {
        float* S = state + static_cast<int64_t>(hd) * qk_dim * v_dim;
        const float decay = expf(g[hd]);
        for (int32_t dk = 0; dk < qk_dim; ++dk) S_sh[dk][dv] = S[static_cast<int64_t>(dk) * v_dim + dv] * decay;
        for (int32_t u = 0; u < num_h; ++u) {
            const float* ku = k_s + u * kDk;
            const float vu = bf16_to_f32(v_base[static_cast<int64_t>(u) * v_dim + dv]);
            const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
            float pred = 0.0f;
            for (int32_t dk = 0; dk < qk_dim; ++dk) pred = fmaf(S_sh[dk][dv], ku[dk], pred);
            const float delta = bu * (vu - pred);
            for (int32_t dk = 0; dk < qk_dim; ++dk) S_sh[dk][dv] = fmaf(delta, ku[dk], S_sh[dk][dv]);
        }
        float acc = 0.0f;
        for (int32_t dk = 0; dk < qk_dim; ++dk) {
            const float sv = S_sh[dk][dv];
            S[static_cast<int64_t>(dk) * v_dim + dv] = sv;
            acc = fmaf(sv, q_s[dk], acc);
        }
        out[static_cast<int64_t>(hd) * v_dim + dv] = f32_to_bf16_rn(acc);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_prefill_chunk(
    float* __restrict__ state, float* __restrict__ snap_states,
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ out,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
    const int hd = blockIdx.x;
    if (hd >= n_heads || blockDim.x < 64) return;
    const int dv = threadIdx.x;
    const int warp = dv >> 5;
    const int lane = dv & 31;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    __shared__ float S_sh[128][64];
    __shared__ float q_s[128];
    __shared__ float k_s[3 * 128];
    __shared__ float warp_red[8];
    const int64_t head_elems = static_cast<int64_t>(qk_dim) * v_dim;
    const int64_t state_elems = static_cast<int64_t>(n_heads) * head_elems;
    float* S = state + static_cast<int64_t>(hd) * head_elems;
    if (dv < v_dim) {
        for (int32_t dk = 0; dk < qk_dim; ++dk) S_sh[dk][dv] = S[static_cast<int64_t>(dk) * v_dim + dv];
    }
    for (int32_t r = 0; r < rows; ++r) {
        const uint16_t* q_ptr = q + (static_cast<int64_t>(r) * n_heads + hd) * qk_dim;
        const uint16_t* k_base = k + (static_cast<int64_t>(r) * n_heads + hd) * num_h * qk_dim;
        const uint16_t* v_base = v + (static_cast<int64_t>(r) * n_heads + hd) * num_h * v_dim;
        const uint16_t* beta_base = beta_logit + (static_cast<int64_t>(r) * n_heads + hd) * num_h;
        gdp_norm_vec128(q_ptr, q_s, kQScale, warp_red, dv, warp, lane, n_warps);
        for (int32_t u = 0; u < num_h; ++u) {
            gdp_norm_vec128(k_base + static_cast<int64_t>(u) * qk_dim, k_s + u * kDk, 1.0f,
                            warp_red, dv, warp, lane, n_warps);
        }
        if (dv < v_dim) {
            const float decay = expf(g[static_cast<int64_t>(r) * n_heads + hd]);
            for (int32_t dk = 0; dk < qk_dim; ++dk) S_sh[dk][dv] *= decay;
            for (int32_t u = 0; u < num_h; ++u) {
                const float* ku = k_s + u * kDk;
                const float vu = bf16_to_f32(v_base[static_cast<int64_t>(u) * v_dim + dv]);
                const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
                float pred = 0.0f;
                for (int32_t dk = 0; dk < qk_dim; ++dk) pred = fmaf(S_sh[dk][dv], ku[dk], pred);
                const float delta = bu * (vu - pred);
                for (int32_t dk = 0; dk < qk_dim; ++dk) S_sh[dk][dv] = fmaf(delta, ku[dk], S_sh[dk][dv]);
            }
            float acc = 0.0f;
            for (int32_t dk = 0; dk < qk_dim; ++dk) acc = fmaf(S_sh[dk][dv], q_s[dk], acc);
            out[(static_cast<int64_t>(r) * n_heads + hd) * v_dim + dv] = f32_to_bf16_rn(acc);
            if (snap_states != nullptr) {
                float* sn = snap_states + static_cast<int64_t>(r) * state_elems + static_cast<int64_t>(hd) * head_elems;
                for (int32_t dk = 0; dk < qk_dim; ++dk) sn[static_cast<int64_t>(dk) * v_dim + dv] = S_sh[dk][dv];
            }
        }
        __syncthreads();
    }
    if (dv < v_dim) {
        for (int32_t dk = 0; dk < qk_dim; ++dk) S[static_cast<int64_t>(dk) * v_dim + dv] = S_sh[dk][dv];
    }
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_rollback(
    float* __restrict__ state, const float* __restrict__ snap_states,
    uint16_t* __restrict__ q_conv, const uint16_t* __restrict__ q_conv_snap,
    uint16_t* __restrict__ k_conv, const uint16_t* __restrict__ k_conv_snap,
    uint16_t* __restrict__ v_conv, const uint16_t* __restrict__ v_conv_snap,
    int32_t accept_idx, int32_t state_elems, int32_t q_elems, int32_t k_elems, int32_t v_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float* s_src = snap_states + static_cast<int64_t>(accept_idx) * state_elems;
    for (int64_t i = idx; i < state_elems; i += stride) state[i] = s_src[i];
    const uint16_t* q_src = q_conv_snap + static_cast<int64_t>(accept_idx) * q_elems;
    for (int64_t i = idx; i < q_elems; i += stride) q_conv[i] = q_src[i];
    const uint16_t* k_src = k_conv_snap + static_cast<int64_t>(accept_idx) * k_elems;
    for (int64_t i = idx; i < k_elems; i += stride) k_conv[i] = k_src[i];
    const uint16_t* v_src = v_conv_snap + static_cast<int64_t>(accept_idx) * v_elems;
    for (int64_t i = idx; i < v_elems; i += stride) v_conv[i] = v_src[i];
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_gated_rms_norm(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ gate, const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out, int32_t rows, int32_t n_groups, int32_t group_size, float eps) {
    const int64_t rg = static_cast<int64_t>(blockIdx.x);
    const int64_t total_g = static_cast<int64_t>(rows) * n_groups;
    if (rg >= total_g) return;
    const int i = threadIdx.x;
    const int g = static_cast<int>(rg % n_groups);
    const int64_t x_base = rg * group_size;
    const int64_t w_base = static_cast<int64_t>(g) * group_size;
    __shared__ float warp_red[8];
    const int warp = i >> 5;
    const int lane = i & 31;
    const int n_warps = (static_cast<int>(blockDim.x) + 31) >> 5;
    float v = 0.0f;
    if (i < group_size) {
        v = bf16_to_f32(x[x_base + i]) * silu_f32(bf16_to_f32(gate[x_base + i]));
    }
    const float wsq = wave_reduce_sum(v * v);
    if (lane == 0 && warp < 8) warp_red[warp] = wsq;
    __syncthreads();
    float sum_sq = 0.0f;
    for (int w = 0; w < n_warps && w < 8; ++w) sum_sq += warp_red[w];
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(group_size) + eps);
    if (i < group_size) {
        out[x_base + i] = f32_to_bf16_rn(v * inv_rms * bf16_to_f32(weight[w_base + i]));
    }
}

}  // extern "C"
