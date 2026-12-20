// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) Gated DeltaProduct (GDP-3, num_householder...

#include "mistral5_gdp.cuh"
#include "common/qmm_frag.cuh"

#include <cmath>
#include <cstdint>

#include "mistral5_gdp_helpers.cuh"
#include "mistral5_gdp_decode.cuh"
#include "mistral5_gdp_wy.cuh"

extern "C" {

// 8. KERNEL_ABI.md §3 Drop-In Entry Points (zero Zig ABI changes for tf-mistral5-family) State layout: [n_heads, qk_...

__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int32_t C) {
    const int32_t c = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    __nv_bfloat16* st = state + (int64_t)c * 3;
    const __nv_bfloat16* wc = w + (int64_t)c * 4;
    const float acc = fmaf(__bfloat162float(st[0]), __bfloat162float(wc[0]),
                      fmaf(__bfloat162float(st[1]), __bfloat162float(wc[1]),
                      fmaf(__bfloat162float(st[2]), __bfloat162float(wc[2]),
                           __bfloat162float(x[c]) * __bfloat162float(wc[3]))));
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x[c];
    out[c] = __float2bfloat16_rn(tf_ml5_gdp::silu_f32(acc));
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu_rows(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int32_t rows, int32_t C) {
    const int32_t c = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    __nv_bfloat16* st = state + (int64_t)c * 3;
    const __nv_bfloat16* wc = w + (int64_t)c * 4;
    const float w0 = __bfloat162float(wc[0]);
    const float w1 = __bfloat162float(wc[1]);
    const float w2 = __bfloat162float(wc[2]);
    const float w3 = __bfloat162float(wc[3]);
    float h0 = __bfloat162float(st[0]);
    float h1 = __bfloat162float(st[1]);
    float h2 = __bfloat162float(st[2]);
    for (int32_t r = 0; r < rows; ++r) {
        const float xr = __bfloat162float(x[(int64_t)r * C + c]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[(int64_t)r * C + c] = __float2bfloat16_rn(tf_ml5_gdp::silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = xr;
    }
    st[0] = __float2bfloat16_rn(h0);
    st[1] = __float2bfloat16_rn(h1);
    st[2] = __float2bfloat16_rn(h2);
}

__global__ void __launch_bounds__(128) tf_ml5_gdp_log_decay(
    const __nv_bfloat16* __restrict__ decay_logit, const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias, float* __restrict__ g_out,
    int32_t rows, int32_t n_heads, float lower_bound) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * n_heads;
    if (idx >= total) return;
    const int32_t h = (int32_t)(idx % n_heads);
    const float x = __bfloat162float(decay_logit[idx]) + __bfloat162float(dt_bias[h]);
    const float sp = tf_ml5_gdp::softplus_f32(x);
    g_out[idx] = fmaxf(-expf(__bfloat162float(a_log[h])) * sp, lower_bound);
}

// On-chip SMEM-resident GDP-3 single-token decode for [n_heads, qk_dim=128, v_dim=64] layout. Grid: (n_heads, 1, 1)...
__global__ void __launch_bounds__(64, 2) tf_ml5_gdp_decode(
    float* __restrict__ state, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g, const __nv_bfloat16* __restrict__ beta_logit,
    __nv_bfloat16* __restrict__ out, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
    const int hd = (int)blockIdx.x;
    const int dv = (int)threadIdx.x;
    if (hd >= n_heads) return;

    __shared__ __align__(16) float S_sh[tf_ml5_gdp::DK][tf_ml5_gdp::DV];
    __shared__ float q_s[tf_ml5_gdp::DK];
    __shared__ float k_s[tf_ml5_gdp::NH * tf_ml5_gdp::DK];
    __shared__ float warp_red[2];

    const __nv_bfloat16* q_ptr = q + (int64_t)hd * qk_dim;
    const __nv_bfloat16* k_base = k + (int64_t)hd * num_h * qk_dim;
    const __nv_bfloat16* v_base = v + (int64_t)hd * num_h * v_dim;
    const __nv_bfloat16* beta_base = beta_logit + (int64_t)hd * num_h;

    const int warp = dv >> 5, lane = dv & 31;
    auto norm_vec128 = [&](const __nv_bfloat16* src, float* dst, float extra_scale) {
        const float x0 = __bfloat162float(src[dv]);
        const float x1 = __bfloat162float(src[dv + 64]);
        const float wsq = tf_ml5_gdp::warp_sum(x0 * x0 + x1 * x1);
        if (lane == 0) warp_red[warp] = wsq;
        __syncthreads();
        const float inv = rsqrtf(warp_red[0] + warp_red[1] + tf_ml5_gdp::L2_EPS) * extra_scale;
        dst[dv] = x0 * inv;
        dst[dv + 64] = x1 * inv;
        __syncthreads();
    };

    norm_vec128(q_ptr, q_s, tf_ml5_gdp::Q_SCALE);
#pragma unroll
    for (int u = 0; u < tf_ml5_gdp::NH; ++u) {
        if (u < num_h) norm_vec128(k_base + u * qk_dim, k_s + u * tf_ml5_gdp::DK, 1.0f);
    }

    if (dv >= v_dim) return;
    float* S = state + (int64_t)hd * qk_dim * v_dim;
    const float decay = expf(g[hd]);

#pragma unroll 8
    for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) S_sh[dk][dv] = S[dk * v_dim + dv] * decay;

    for (int u = 0; u < num_h; ++u) {
        const float* ku = k_s + u * tf_ml5_gdp::DK;
        const float vu = __bfloat162float(v_base[u * v_dim + dv]);
        const float bu = tf_ml5_gdp::sigmoid_f32(__bfloat162float(beta_base[u]));
        float pred = 0.0f;
#pragma unroll 8
        for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) pred = fmaf(S_sh[dk][dv], ku[dk], pred);
        const float delta = bu * (vu - pred);
#pragma unroll 8
        for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) S_sh[dk][dv] = fmaf(delta, ku[dk], S_sh[dk][dv]);
    }

    float acc = 0.0f;
#pragma unroll 8
    for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) {
        const float sv = S_sh[dk][dv];
        S[dk * v_dim + dv] = sv;
        acc = fmaf(sv, q_s[dk], acc);
    }
    out[(int64_t)hd * v_dim + dv] = __float2bfloat16_rn(acc);
}

// On-chip SMEM-resident GDP-3 chunked prefill / MTP verify with optional per-token state snapshots. Grid: (n_heads...
__global__ void __launch_bounds__(64, 2) tf_ml5_gdp_prefill_chunk(
    float* __restrict__ state, float* __restrict__ snap_states,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ beta_logit, __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
    const int hd = (int)blockIdx.x;
    const int dv = (int)threadIdx.x;
    if (hd >= n_heads) return;

    __shared__ __align__(16) float S_sh[tf_ml5_gdp::DK][tf_ml5_gdp::DV];
    __shared__ float q_s[tf_ml5_gdp::DK];
    __shared__ float k_s[tf_ml5_gdp::NH * tf_ml5_gdp::DK];
    __shared__ float warp_red[2];
    const int warp = dv >> 5, lane = dv & 31;

    const int64_t head_elems = (int64_t)qk_dim * v_dim;
    const int64_t state_elems = (int64_t)n_heads * head_elems;
    float* S = state + (int64_t)hd * head_elems;

    if (dv < v_dim) {
#pragma unroll 8
        for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) S_sh[dk][dv] = S[dk * v_dim + dv];
    }

    auto norm_vec128 = [&](const __nv_bfloat16* src, float* dst, float extra_scale) {
        const float x0 = __bfloat162float(src[dv]);
        const float x1 = __bfloat162float(src[dv + 64]);
        const float wsq = tf_ml5_gdp::warp_sum(x0 * x0 + x1 * x1);
        if (lane == 0) warp_red[warp] = wsq;
        __syncthreads();
        const float inv = rsqrtf(warp_red[0] + warp_red[1] + tf_ml5_gdp::L2_EPS) * extra_scale;
        dst[dv] = x0 * inv;
        dst[dv + 64] = x1 * inv;
        __syncthreads();
    };

    for (int32_t r = 0; r < rows; ++r) {
        const __nv_bfloat16* q_ptr = q + ((int64_t)r * n_heads + hd) * qk_dim;
        const __nv_bfloat16* k_base = k + ((int64_t)r * n_heads + hd) * num_h * qk_dim;
        const __nv_bfloat16* v_base = v + ((int64_t)r * n_heads + hd) * num_h * v_dim;
        const __nv_bfloat16* beta_base = beta_logit + ((int64_t)r * n_heads + hd) * num_h;

        norm_vec128(q_ptr, q_s, tf_ml5_gdp::Q_SCALE);
#pragma unroll
        for (int u = 0; u < tf_ml5_gdp::NH; ++u) {
            if (u < num_h) norm_vec128(k_base + u * qk_dim, k_s + u * tf_ml5_gdp::DK, 1.0f);
        }

        if (dv < v_dim) {
            const float decay = expf(g[(int64_t)r * n_heads + hd]);
#pragma unroll 8
            for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) S_sh[dk][dv] *= decay;

            for (int u = 0; u < num_h; ++u) {
                const float* ku = k_s + u * tf_ml5_gdp::DK;
                const float vu = __bfloat162float(v_base[u * v_dim + dv]);
                const float bu = tf_ml5_gdp::sigmoid_f32(__bfloat162float(beta_base[u]));
                float pred = 0.0f;
#pragma unroll 8
                for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) pred = fmaf(S_sh[dk][dv], ku[dk], pred);
                const float delta = bu * (vu - pred);
#pragma unroll 8
                for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) S_sh[dk][dv] = fmaf(delta, ku[dk], S_sh[dk][dv]);
            }

            float acc = 0.0f;
#pragma unroll 8
            for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) acc = fmaf(S_sh[dk][dv], q_s[dk], acc);
            out[((int64_t)r * n_heads + hd) * v_dim + dv] = __float2bfloat16_rn(acc);

            if (snap_states != nullptr) {
                float* sn = snap_states + (int64_t)r * state_elems + (int64_t)hd * head_elems;
#pragma unroll 8
                for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) sn[dk * v_dim + dv] = S_sh[dk][dv];
            }
        }
        __syncthreads();
    }

    if (dv < v_dim) {
#pragma unroll 8
        for (int dk = 0; dk < tf_ml5_gdp::DK; ++dk) S[dk * v_dim + dv] = S_sh[dk][dv];
    }
}

// O(1) snapshot-based GDP-3 rollback (KERNEL_ABI.md §3).
__global__ void __launch_bounds__(256) tf_ml5_gdp_rollback(
    float* __restrict__ state, const float* __restrict__ snap_states,
    __nv_bfloat16* __restrict__ q_conv, const __nv_bfloat16* __restrict__ q_conv_snap,
    __nv_bfloat16* __restrict__ k_conv, const __nv_bfloat16* __restrict__ k_conv_snap,
    __nv_bfloat16* __restrict__ v_conv, const __nv_bfloat16* __restrict__ v_conv_snap,
    int32_t accept_idx, int32_t state_elems, int32_t q_elems, int32_t k_elems, int32_t v_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float* s_src = snap_states + (int64_t)accept_idx * state_elems;
    for (int64_t i = idx; i < state_elems; i += stride) state[i] = s_src[i];
    const __nv_bfloat16* q_src = q_conv_snap + (int64_t)accept_idx * q_elems;
    for (int64_t i = idx; i < q_elems; i += stride) q_conv[i] = q_src[i];
    const __nv_bfloat16* k_src = k_conv_snap + (int64_t)accept_idx * k_elems;
    for (int64_t i = idx; i < k_elems; i += stride) k_conv[i] = k_src[i];
    const __nv_bfloat16* v_src = v_conv_snap + (int64_t)accept_idx * v_elems;
    for (int64_t i = idx; i < v_elems; i += stride) v_conv[i] = v_src[i];
}

// Multi-row Mamba2 Gated RMSNorm (KERNEL_ABI.md §3): Grid (rows * n_groups, 1, 1), Block (group_size, 1, 1). Support...
__global__ void __launch_bounds__(256) tf_ml5_gdp_gated_rms_norm(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out,
    int32_t rows, int32_t n_groups, int32_t group_size, float eps) {
    const int64_t rg = (int64_t)blockIdx.x;
    const int64_t total_g = (int64_t)rows * n_groups;
    if (rg >= total_g) return;
    const int i = (int)threadIdx.x;
    const int g = (int)(rg % n_groups);
    const int64_t x_base = rg * group_size;
    const int64_t w_base = (int64_t)g * group_size;
    __shared__ float warp_red[8];
    const int warp = i >> 5, lane = i & 31;
    const int n_warps = ((int)blockDim.x + 31) >> 5;

    float v = 0.0f;
    if (i < group_size) {
        v = __bfloat162float(x[x_base + i]) * tf_ml5_gdp::silu_f32(__bfloat162float(gate[x_base + i]));
    }
    const float wsq = tf_ml5_gdp::warp_sum(v * v);
    if (lane == 0 && warp < 8) warp_red[warp] = wsq;
    __syncthreads();
    float sum_sq = 0.0f;
    for (int w = 0; w < n_warps && w < 8; ++w) sum_sq += warp_red[w];
    const float inv_rms = rsqrtf(sum_sq / (float)group_size + eps);
    if (i < group_size) {
        out[x_base + i] = __float2bfloat16_rn(v * inv_rms * __bfloat162float(weight[w_base + i]));
    }
}

}  // extern "C"
