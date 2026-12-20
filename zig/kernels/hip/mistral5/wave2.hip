// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 2 HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {

constexpr int kGdpDv = 64;
constexpr int kGdpDk = 128;
constexpr float kGdpL2Eps = 1e-6f;

__device__ __forceinline__ float dot_bf16_8_w2(const uint4 wv, const uint4 xv) {
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t w = ww[m], x = xw[m];
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w & 0xffffu)),
                   bf16_to_f32(static_cast<uint16_t>(x & 0xffffu)), acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w >> 16)),
                   bf16_to_f32(static_cast<uint16_t>(x >> 16)), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_i8_bf16_4_w2(uint32_t wv, uint2 xv) {
    float d = fmaf(static_cast<float>(static_cast<int8_t>(wv & 0xffu)),
                   bf16_to_f32(static_cast<uint16_t>(xv.x & 0xffffu)), 0.0f);
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)), d);
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(xv.y & 0xffffu)), d);
    d = fmaf(static_cast<float>(static_cast<int8_t>(wv >> 24)),
             bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)), d);
    return d;
}

__device__ __forceinline__ void gdp_norm_vec128_w2(const uint16_t* __restrict__ src, float* dst, float extra_scale,
                                                   float* warp_red, int dv, int warp, int lane) {
    const float x0 = (dv < kGdpDv) ? bf16_to_f32(src[dv]) : 0.0f;
    const float x1 = (dv < kGdpDv) ? bf16_to_f32(src[dv + kGdpDv]) : 0.0f;
    const float wsq = wave_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0 && warp < 2) warp_red[warp] = wsq;
    __syncthreads();
    const float tot = warp_red[0] + warp_red[1];
    const float inv = rsqrtf(tot + kGdpL2Eps) * extra_scale;
    if (dv < kGdpDv) {
        dst[dv] = x0 * inv;
        dst[dv + kGdpDv] = x1 * inv;
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t bf16x4_add(uint64_t a, uint64_t b) {
    const uint32_t lo0 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a & 0xffffu)) +
                                        bf16_to_f32(static_cast<uint16_t>(b & 0xffffu)));
    const uint32_t lo1 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>((a >> 16) & 0xffffu)) +
                                        bf16_to_f32(static_cast<uint16_t>((b >> 16) & 0xffffu)));
    const uint32_t lo2 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>((a >> 32) & 0xffffu)) +
                                        bf16_to_f32(static_cast<uint16_t>((b >> 32) & 0xffffu)));
    const uint32_t lo3 = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a >> 48)) +
                                        bf16_to_f32(static_cast<uint16_t>(b >> 48)));
    return static_cast<uint64_t>(lo0 | (lo1 << 16)) | (static_cast<uint64_t>(lo2 | (lo3 << 16)) << 32);
}

template <bool F32OUT>
__device__ __forceinline__ void bf16_gemv_mr_body(const uint16_t* __restrict__ W, const uint16_t* __restrict__ x,
                                                  void* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int n = static_cast<int>(blockIdx.x) * wpb + warp;
    if (n >= N) return;
    const int k8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
    for (int32_t r0 = 0; r0 < rows; r0 += 8) {
        const int nr = (rows - r0 < 8) ? (rows - r0) : 8;
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w_row[i];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < nr) {
                    const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K);
                    acc[r] += dot_bf16_8_w2(wv, x_vec[i]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
                const float v = wave_reduce_sum(acc[r]);
                if (lane == 0) {
                    const int64_t oidx = static_cast<int64_t>(r0 + r) * N + n;
                    if constexpr (F32OUT) static_cast<float*>(y)[oidx] = v;
                    else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v);
                }
            }
        }
    }
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_dot2_mr(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, float* __restrict__ partial_f32, int32_t rows, int32_t N, int32_t K,
    int32_t k2, int32_t split_k) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 4) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int total = (N >> 7) * split_k;
    __shared__ __align__(16) uint32_t sh_stage[4][512];
    __shared__ float sh_red[4][128];
#define ML5_W2_DMR_CASE(K2_) case K2_: ml5_mul24::dense_dot2_mul24_mr_k2<K2_>(xh, T, stride_k, stride_nb, svh, partial_f32, rows, N, K, split_k, item, lane, sh_stage[wave], sh_red[wave]); break;
    for (int item = gwave; item < total; item += total_waves) {
        switch (k2) {
            ML5_W2_DMR_CASE(2) ML5_W2_DMR_CASE(3) ML5_W2_DMR_CASE(4) ML5_W2_DMR_CASE(5)
            ML5_W2_DMR_CASE(6) ML5_W2_DMR_CASE(7) ML5_W2_DMR_CASE(8) ML5_W2_DMR_CASE(9)
            ML5_W2_DMR_CASE(10) ML5_W2_DMR_CASE(12) ML5_W2_DMR_CASE(14) ML5_W2_DMR_CASE(16)
            default: break;
        }
    }
#undef ML5_W2_DMR_CASE
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_rot_slots(
    const uint16_t* __restrict__ inter, const int32_t* __restrict__ top_ids, const __half* __restrict__ w2_suh,
    __half* __restrict__ out_rot, int32_t rows, int32_t topk, int32_t N_inter) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 4) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int nblk = N_inter >> 7;
    const int total = rows * topk * nblk;
    for (int item = gwave; item < total; item += total_waves) {
        const int p = item / nblk;
        const int kb = item - p * nblk;
        const int col = kb * 128 + 4 * lane;
        __half* dst = out_rot + static_cast<int64_t>(p) * N_inter + col;
        const int e = top_ids[p];
        if (e < 0) {
            const __half z = __float2half_rn(0.0f);
            dst[0] = z;
            dst[1] = z;
            dst[2] = z;
            dst[3] = z;
            continue;
        }
        float v[4];
        load_bf16_4(inter + static_cast<int64_t>(p) * N_inter + col, v);
        if (w2_suh != nullptr) {
            float sv[4];
            load_f16_4(w2_suh + static_cast<int64_t>(e) * N_inter + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = __float2half_rn(opaque(v[j] * kHadScale));
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w2_prerot_split(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32, const uint64_t* __restrict__ w2_trellis_ptrs,
    const int32_t* __restrict__ w2_k2, const __half* __restrict__ w2_svh, const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights, int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter,
    int32_t split_k) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 4) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int kblk = K_latent >> 7;
    const int total = rows * topk * kblk * split_k;
    __shared__ __align__(16) uint32_t sh_stage[4][512];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int ks = item % split_k, tmp = item / split_k;
        const int nb = tmp % kblk, p = tmp / kblk;
        const int e = top_ids[p];
        const long long out_off = static_cast<long long>(p * split_k + ks) * K_latent + nb * 128 + 4 * lane;
        if (e < 0 || w2_k2[e] == 0 || w2_trellis_ptrs[e] == 0) {
            *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            continue;
        }
        const int32_t k2 = w2_k2[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        const __half* inter_p = inter_rot + static_cast<long long>(p) * N_inter;
        const __half* svh_row = (w2_svh != nullptr) ? (w2_svh + static_cast<long long>(e) * K_latent) : nullptr;
        const float wt = top_weights[p];
        const int kb_begin = ((N_inter >> 7) * ks) / split_k, kb_end = ((N_inter >> 7) * (ks + 1)) / split_k;
        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#define ML5_W2_W2P_CASE(K2_) case K2_: ml5_mul24::w2_prerot_mul24_k2<K2_>(inter_p, svh_row, T, nb, K_latent, wt, kb_begin, kb_end, lane, sh_stage[wave], sh_red[wave], acc4); break;
        switch (k2) {
            ML5_W2_W2P_CASE(2) ML5_W2_W2P_CASE(3) ML5_W2_W2P_CASE(4) ML5_W2_W2P_CASE(5)
            ML5_W2_W2P_CASE(6) ML5_W2_W2P_CASE(7) ML5_W2_W2P_CASE(8) ML5_W2_W2P_CASE(9)
            ML5_W2_W2P_CASE(10) ML5_W2_W2P_CASE(12) ML5_W2_W2P_CASE(14) ML5_W2_W2P_CASE(16)
            default: break;
        }
#undef ML5_W2_W2P_CASE
        *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{acc4[0], acc4[1], acc4[2], acc4[3]};
    }
}

__global__ void __launch_bounds__(128) tf_ml5_i8w32_gemv_mr_f32out(
    const int8_t* __restrict__ W, const __half* __restrict__ scales, const uint16_t* __restrict__ x,
    float* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int n = static_cast<int>(blockIdx.x) * wpb + warp;
    if (n >= N) return;
    const int ngroups = K >> 5;
    const int sub = lane >> 3;
    const int b4 = lane & 7;
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(W + static_cast<int64_t>(n) * K);
    const __half* srow = scales + static_cast<int64_t>(n) * ngroups;
    for (int32_t r0 = 0; r0 < rows; r0 += 8) {
        const int nr = (rows - r0 < 8) ? (rows - r0) : 8;
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int g = sub; g < ngroups; g += 4) {
            const int off = g * 32 + b4 * 4;
            const uint32_t wv = *reinterpret_cast<const uint32_t*>(wrow + off);
            const float sc = __half2float(__ldg(srow + g));
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < nr) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<int64_t>(r0 + r) * K + off);
                    acc[r] = fmaf(sc, dot_i8_bf16_4_w2(wv, xv), acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
                const float v = wave_reduce_sum(acc[r]);
                if (lane == 0) y[static_cast<int64_t>(r0 + r) * N + n] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128) tf_ml5_bf16_gemv_mr(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    bf16_gemv_mr_body<false>(W, x, y, rows, N, K);
}

__global__ void __launch_bounds__(128) tf_ml5_bf16_gemv_mr_f32out(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    bf16_gemv_mr_body<true>(W, x, y, rows, N, K);
}

__global__ void __launch_bounds__(64) tf_ml5_gdp_decode_vsplit(
    float* __restrict__ state, const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const float* __restrict__ g, const uint16_t* __restrict__ beta_logit,
    uint16_t* __restrict__ out, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t num_h) {
    const int hd = static_cast<int>(blockIdx.x);
    const int vt = static_cast<int>(blockIdx.y);
    if (hd >= n_heads || vt >= 4) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nlane = tid & 31;
    const int dvl = tid & 15;
    const int dkp = tid >> 4;
    const int dv = vt * 16 + dvl;
    const bool valid = dv < v_dim;
    const int dk0 = dkp * 32;
    __shared__ float q_s[128];
    __shared__ float k_s[3 * 128];
    __shared__ float warp_red[2];
    __shared__ float s_red[4][16];
    const uint16_t* q_ptr = q + static_cast<int64_t>(hd) * qk_dim;
    const uint16_t* k_base = k + static_cast<int64_t>(hd) * num_h * qk_dim;
    const uint16_t* v_base = v + static_cast<int64_t>(hd) * num_h * v_dim;
    const uint16_t* beta_base = beta_logit + static_cast<int64_t>(hd) * num_h;
    gdp_norm_vec128_w2(q_ptr, q_s, kHadScale, warp_red, tid, warp, nlane);
    for (int32_t u = 0; u < num_h; ++u) {
        gdp_norm_vec128_w2(k_base + static_cast<int64_t>(u) * qk_dim, k_s + u * 128, 1.0f,
                           warp_red, tid, warp, nlane);
    }
    float s_reg[32];
    float* S = state + static_cast<int64_t>(hd) * qk_dim * v_dim;
    if (valid) {
        const float decay = expf(g[hd]);
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = S[static_cast<int64_t>(dk0 + j) * v_dim + dv] * decay;
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = 0.0f;
    }
    for (int32_t u = 0; u < num_h; ++u) {
        const float* ku = k_s + u * 128;
        float pred_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) pred_part = fmaf(s_reg[j], ku[dk0 + j], pred_part);
        s_red[dkp][dvl] = pred_part;
        __syncthreads();
        const float pred = (s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl]);
        const float vu = valid ? bf16_to_f32(v_base[static_cast<int64_t>(u) * v_dim + dv]) : 0.0f;
        const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
        const float delta = bu * (vu - pred);
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = fmaf(delta, ku[dk0 + j], s_reg[j]);
        __syncthreads();
    }
    float acc_part = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) acc_part = fmaf(s_reg[j], q_s[dk0 + j], acc_part);
    s_red[dkp][dvl] = acc_part;
    __syncthreads();
    const float acc = (s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl]);
    if (valid) {
#pragma unroll
        for (int j = 0; j < 32; ++j) S[static_cast<int64_t>(dk0 + j) * v_dim + dv] = s_reg[j];
        out[static_cast<int64_t>(hd) * v_dim + dv] = f32_to_bf16_rn(acc);
    }
}

__global__ void __launch_bounds__(64) tf_ml5_gdp_prefill_vsplit(
    float* __restrict__ state, float* __restrict__ snap_states, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const float* __restrict__ g,
    const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ out, int32_t rows, int32_t n_heads,
    int32_t qk_dim, int32_t v_dim, int32_t num_h) {
    const int hd = static_cast<int>(blockIdx.x);
    const int vt = static_cast<int>(blockIdx.y);
    if (hd >= n_heads || vt >= 4) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nlane = tid & 31;
    const int dvl = tid & 15;
    const int dkp = tid >> 4;
    const int dv = vt * 16 + dvl;
    const bool valid = dv < v_dim;
    const int dk0 = dkp * 32;
    __shared__ float q_s[128];
    __shared__ float k_s[3 * 128];
    __shared__ float warp_red[2];
    __shared__ float s_red[4][16];
    const int64_t head_elems = static_cast<int64_t>(qk_dim) * v_dim;
    const int64_t state_elems = static_cast<int64_t>(n_heads) * head_elems;
    float* S = state + static_cast<int64_t>(hd) * head_elems;
    float s_reg[32];
    if (valid) {
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = S[static_cast<int64_t>(dk0 + j) * v_dim + dv];
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = 0.0f;
    }
    for (int32_t r = 0; r < rows; ++r) {
        const uint16_t* q_ptr = q + (static_cast<int64_t>(r) * n_heads + hd) * qk_dim;
        const uint16_t* k_base = k + (static_cast<int64_t>(r) * n_heads + hd) * num_h * qk_dim;
        const uint16_t* v_base = v + (static_cast<int64_t>(r) * n_heads + hd) * num_h * v_dim;
        const uint16_t* beta_base = beta_logit + (static_cast<int64_t>(r) * n_heads + hd) * num_h;
        gdp_norm_vec128_w2(q_ptr, q_s, kHadScale, warp_red, tid, warp, nlane);
        for (int32_t u = 0; u < num_h; ++u) {
            gdp_norm_vec128_w2(k_base + static_cast<int64_t>(u) * qk_dim, k_s + u * 128, 1.0f,
                               warp_red, tid, warp, nlane);
        }
        const float decay = expf(g[static_cast<int64_t>(r) * n_heads + hd]);
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] *= decay;
        for (int32_t u = 0; u < num_h; ++u) {
            const float* ku = k_s + u * 128;
            float pred_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) pred_part = fmaf(s_reg[j], ku[dk0 + j], pred_part);
            s_red[dkp][dvl] = pred_part;
            __syncthreads();
            const float pred = (s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl]);
            const float vu = valid ? bf16_to_f32(v_base[static_cast<int64_t>(u) * v_dim + dv]) : 0.0f;
            const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
            const float delta = bu * (vu - pred);
#pragma unroll
            for (int j = 0; j < 32; ++j) s_reg[j] = fmaf(delta, ku[dk0 + j], s_reg[j]);
            __syncthreads();
        }
        float acc_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc_part = fmaf(s_reg[j], q_s[dk0 + j], acc_part);
        s_red[dkp][dvl] = acc_part;
        __syncthreads();
        const float acc = (s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl]);
        if (valid) {
            out[(static_cast<int64_t>(r) * n_heads + hd) * v_dim + dv] = f32_to_bf16_rn(acc);
            if (snap_states != nullptr) {
                float* sn = snap_states + static_cast<int64_t>(r) * state_elems +
                            static_cast<int64_t>(hd) * head_elems;
#pragma unroll
                for (int j = 0; j < 32; ++j) sn[static_cast<int64_t>(dk0 + j) * v_dim + dv] = s_reg[j];
            }
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int j = 0; j < 32; ++j) S[static_cast<int64_t>(dk0 + j) * v_dim + dv] = s_reg[j];
    }
}

__global__ void __launch_bounds__(256) tf_ml5_router_topk_fast(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    int32_t rows, int32_t E, int32_t topk, float routed_scale, int32_t bias_on_logits) {
    if (topk <= 0 || topk > 16) return;
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + static_cast<int64_t>(row) * E;
    __shared__ int32_t s_fids[16];
    __shared__ float s_fkeys[16];
    __shared__ float s_fraw[16];
    __shared__ float s_wk[8];
    __shared__ int32_t s_we[8];
    __shared__ float s_ws[8];
    __shared__ float s_top[16];
    __shared__ int32_t s_win_e;
    if (E > 512) {
        if (tid == 0) {
            for (int k = 0; k < topk; ++k) {
                s_fids[k] = -1; s_fraw[k] = 0.0f; s_fkeys[k] = -1e30f;
            }
            for (int32_t e = 0; e < E; ++e) {
                const float lg = lr[e];
                const float s = sigmoid_f32(lg);
                const float b = (biases != nullptr) ? biases[e] : 0.0f;
                const float key = (bias_on_logits != 0) ? (lg + b) : (s + b);
                if (key > s_fkeys[topk - 1]) {
                    int pos = topk - 1;
                    while (pos > 0 && key > s_fkeys[pos - 1]) {
                        s_fkeys[pos] = s_fkeys[pos - 1];
                        s_fraw[pos] = s_fraw[pos - 1];
                        s_fids[pos] = s_fids[pos - 1];
                        --pos;
                    }
                    s_fkeys[pos] = key;
                    s_fraw[pos] = s;
                    s_fids[pos] = e;
                }
            }
            float denom = 0.0f;
            for (int k = 0; k < topk; ++k) denom += s_fraw[k];
            const float inv = denom > 0.0f ? (routed_scale / denom) : 0.0f;
            for (int k = 0; k < topk; ++k) {
                top_ids[static_cast<int64_t>(row) * topk + k] = s_fids[k];
                top_weights[static_cast<int64_t>(row) * topk + k] = s_fraw[k] * inv;
            }
        }
        return;
    }
    float k0 = -1e30f, s0 = 0.0f, k1 = -1e30f, s1 = 0.0f;
    if (tid < E) {
        const float lg = lr[tid], s = sigmoid_f32(lg);
        const float b = (biases != nullptr) ? biases[tid] : 0.0f;
        k0 = (bias_on_logits != 0) ? (lg + b) : (s + b);
        s0 = s;
    }
    const int e1 = tid + 256;
    if (e1 < E) {
        const float lg = lr[e1], s = sigmoid_f32(lg);
        const float b = (biases != nullptr) ? biases[e1] : 0.0f;
        k1 = (bias_on_logits != 0) ? (lg + b) : (s + b);
        s1 = s;
    }
    for (int r = 0; r < topk; ++r) {
        float bk = -1e30f, bs = 0.0f;
        int32_t be = 0x7fffffff;
        if (k0 > bk) { bk = k0; bs = s0; be = tid; }
        if (k1 > bk) { bk = k1; bs = s1; be = e1; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ok = __shfl_xor(bk, off);
            const int32_t oe = __shfl_xor(be, off);
            const float os = __shfl_xor(bs, off);
            if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; bs = os; }
        }
        if (lane == 0) {
            s_wk[warp] = bk; s_we[warp] = be; s_ws[warp] = bs;
        }
        __syncthreads();
        if (tid == 0) {
            float gk = s_wk[0], gs = s_ws[0];
            int32_t ge = s_we[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wk[w] > gk || (s_wk[w] == gk && s_we[w] < ge)) {
                    gk = s_wk[w]; ge = s_we[w]; gs = s_ws[w];
                }
            }
            s_win_e = ge;
            if (ge != 0x7fffffff) {
                top_ids[static_cast<int64_t>(row) * topk + r] = ge;
                s_top[r] = gs;
            } else {
                top_ids[static_cast<int64_t>(row) * topk + r] = -1;
                s_top[r] = 0.0f;
            }
        }
        __syncthreads();
        const int32_t we = s_win_e;
        if (we == tid) k0 = -1e30f;
        else if (we == e1) k1 = -1e30f;
    }
    if (tid == 0) {
        float denom = 0.0f;
        for (int r = 0; r < topk; ++r) denom += s_top[r];
        const float inv = denom > 0.0f ? (routed_scale / denom) : 0.0f;
        for (int r = 0; r < topk; ++r) top_weights[static_cast<int64_t>(row) * topk + r] = s_top[r] * inv;
    }
}

__global__ void __launch_bounds__(256) tf_ml5_shm_allreduce_bf16_v4(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ shm_my_slot, const uint16_t* __restrict__ shm_peer_slot,
    uint32_t* __restrict__ shm_my_flag, const uint32_t* __restrict__ shm_peer_flag, int64_t n, uint32_t seq) {
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(blockDim.x);
    const int64_t n64 = n >> 2;
    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(buf);
    uint64_t* mine64 = reinterpret_cast<uint64_t*>(shm_my_slot);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(shm_peer_slot);
    for (int64_t base = 0; base < n64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < n64) __hip_atomic_store(mine64 + i0, src64[i0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (i1 < n64) __hip_atomic_store(mine64 + i1, src64[i1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const int tail = static_cast<int>(n & 3);
    const int64_t t0 = n64 << 2;
    if (tid < tail) {
        __hip_atomic_store(shm_my_slot + t0 + tid, buf[t0 + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(shm_my_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(shm_peer_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    for (int64_t base = 0; base < n64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < n64) {
            const uint64_t b = __hip_atomic_load(peer64 + i0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf)[i0] = bf16x4_add(src64[i0], b);
        }
        if (i1 < n64) {
            const uint64_t b = __hip_atomic_load(peer64 + i1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf)[i1] = bf16x4_add(src64[i1], b);
        }
    }
    if (tid < tail) {
        const uint16_t a = buf[t0 + tid];
        const uint16_t b = __hip_atomic_load(shm_peer_slot + t0 + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf[t0 + tid] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}

}  // extern "C"
