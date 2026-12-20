// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 7 prefill HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
typedef __bf16 w7_bf8 __attribute__((ext_vector_type(8)));
typedef __bf16 w7_bf2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ f32x8 w7_wmma_bf16(const uint16_t* A, int astride, const uint16_t* BT, int bstride,
                                              int arow0, int brow0, int K, int lane) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const w7_bf8 av = __builtin_bit_cast(w7_bf8, *reinterpret_cast<const uint4*>(A + ma * astride + k + koff));
        const w7_bf8 bv = __builtin_bit_cast(w7_bf8, *reinterpret_cast<const uint4*>(BT + nb * bstride + k + koff));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
    }
    return acc;
}
__device__ __forceinline__ float w7_bf16_dot2_add(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w7_bf2, w), __builtin_bit_cast(w7_bf2, x), acc, false);
}
__device__ __forceinline__ float w7_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float w7_fp8_u(uint16_t loc, uint8_t pb, float scale, const float* lut) {
    return bf16_to_f32(f32_to_bf16_rn(bf16_to_f32(loc) + lut[pb] * scale));
}
__device__ __forceinline__ void w7_wide8(float* streams, int64_t sb, int s, int dim, int c0,
                                         const float (&u)[8], float rw, float ww) {
    float4* p4 = reinterpret_cast<float4*>(streams + sb + (int64_t)s * dim + c0);
    float4 a = p4[0], b = p4[1];
    a.x = a.x * rw + u[0] * ww; a.y = a.y * rw + u[1] * ww;
    a.z = a.z * rw + u[2] * ww; a.w = a.w * rw + u[3] * ww;
    b.x = b.x * rw + u[4] * ww; b.y = b.y * rw + u[5] * ww;
    b.z = b.z * rw + u[6] * ww; b.w = b.w * rw + u[7] * ww;
    p4[0] = a; p4[1] = b;
}
__device__ __forceinline__ void w7_pack_row(const uint16_t* src, uint8_t* out_pack, int rows, int cols,
                                            int r, float* s_amax) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint16_t* rowp = src + (int64_t)r * cols;
    float amax = 0.0f;
    for (int c = tid; c < cols; c += 256) amax = fmaxf(amax, fabsf(bf16_to_f32(rowp[c])));
    amax = w7_wave_max(amax);
    if (lane == 0) s_amax[wave] = amax;
    __syncthreads();
    float tot = s_amax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) tot = fmaxf(tot, s_amax[w]);
    const float scale = tot / 448.0f, inv = (tot > 0.0f) ? (448.0f / tot) : 0.0f;
    uint8_t* dst = out_pack + (int64_t)r * cols;
    if ((cols & 3) == 0) {
        for (int i = tid; i < (cols >> 2); i += 256) {
            const uint2 raw = *reinterpret_cast<const uint2*>(rowp + 4 * i);
            const uint32_t pk = static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(raw.x & 0xffffu) * inv)) |
                                (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(raw.x >> 16) * inv)) << 8) |
                                (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(raw.y & 0xffffu) * inv)) << 16) |
                                (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(raw.y >> 16) * inv)) << 24);
            *reinterpret_cast<uint32_t*>(dst + 4 * i) = pk;
        }
    } else for (int c = tid; c < cols; c += 256)
        dst[c] = f32_to_fp8_e4m3(bf16_to_f32(rowp[c]) * inv);
    if (tid == 0) reinterpret_cast<float*>(out_pack + (((int64_t)rows * cols + 15) & ~15LL))[r] = scale;
    __syncthreads();
}
__device__ __forceinline__ void w7_wide_body(
    const uint16_t* __restrict__ local_a, uint16_t* __restrict__ local_b,
    const uint8_t* __restrict__ pack_a, int32_t cols_a, const uint8_t* __restrict__ pack_b, int32_t cols_b,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    int32_t rows, int32_t nres, float max_forget, float* sh_lut, float* s_ww, float* s_ret) {
    const int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows || nres <= 0 || nres > 8) return;
    sh_lut[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
    }
    __syncthreads();
    const int64_t sb = (int64_t)r * nres * cols_a;
    const float scale_a = reinterpret_cast<const float*>(pack_a + (((int64_t)rows * cols_a + 15) & ~15LL))[r];
    const uint16_t* la = local_a + (int64_t)r * cols_a;
    const uint8_t* pa = pack_a + (int64_t)r * cols_a;
    if ((cols_a & 7) == 0) {
        for (int c = tid * 8; c < cols_a; c += 2048) {
            const uint2 pv = *reinterpret_cast<const uint2*>(pa + c);
            const uint4 dv = *reinterpret_cast<const uint4*>(la + c);
            const uint32_t pw[2] = {pv.x, pv.y}, dw[4] = {dv.x, dv.y, dv.z, dv.w};
            float u[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wj = pw[j >> 1];
                u[2 * j] = w7_fp8_u(dw[j] & 0xffffu, (wj >> (8 * (2 * j & 3))) & 0xffu, scale_a, sh_lut);
                u[2 * j + 1] = w7_fp8_u(dw[j] >> 16, (wj >> (8 * ((2 * j + 1) & 3))) & 0xffu, scale_a, sh_lut);
            }
            for (int s = 0; s < nres; ++s) w7_wide8(streams, sb, s, cols_a, c, u, s_ret[s], s_ww[s]);
        }
    } else for (int c = tid; c < cols_a; c += 256) {
        const float uv = w7_fp8_u(la[c], pa[c], scale_a, sh_lut);
        float* base = streams + sb + c;
        for (int s = 0; s < nres; ++s)
            base[(int64_t)s * cols_a] = base[(int64_t)s * cols_a] * s_ret[s] + uv * s_ww[s];
    }
    if (local_b == nullptr) return;
    const float scale_b = reinterpret_cast<const float*>(pack_b + (((int64_t)rows * cols_b + 15) & ~15LL))[r];
    uint16_t* lb = local_b + (int64_t)r * cols_b;
    const uint8_t* pb = pack_b + (int64_t)r * cols_b;
    if ((cols_b & 7) == 0) {
        for (int c = tid * 8; c < cols_b; c += 2048) {
            const uint2 pv = *reinterpret_cast<const uint2*>(pb + c);
            const uint4 dv = *reinterpret_cast<const uint4*>(lb + c);
            const uint32_t pw[2] = {pv.x, pv.y}, dw[4] = {dv.x, dv.y, dv.z, dv.w};
            uint32_t ow[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wj = pw[j >> 1];
                const float f0 = bf16_to_f32(dw[j] & 0xffffu) +
                                 sh_lut[(wj >> (8 * (2 * j & 3))) & 0xffu] * scale_b;
                const float f1 = bf16_to_f32(dw[j] >> 16) +
                                 sh_lut[(wj >> (8 * ((2 * j + 1) & 3))) & 0xffu] * scale_b;
                ow[j] = static_cast<uint32_t>(f32_to_bf16_rn(f0)) |
                        (static_cast<uint32_t>(f32_to_bf16_rn(f1)) << 16);
            }
            *reinterpret_cast<uint4*>(lb + c) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else for (int c = tid; c < cols_b; c += 256)
        lb[c] = f32_to_bf16_rn(bf16_to_f32(lb[c]) + sh_lut[pb[c]] * scale_b);
}
union W7ScanSh {
    struct { uint16_t st[16 * 136]; uint16_t w[48 * 136]; } p1;
    struct { uint16_t kend[128 * 56]; float ds[128 * 16]; } p2;
};
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_prefill_fp8_v3(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nh_blk = min(8, n_heads - h0);
    __shared__ uint16_t sh_lut[256]; __shared__ __align__(16) uint16_t sh_q[8 * 256];
    __shared__ float sh_acc[8 * 256], sh_m[8], sh_l[8];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32(static_cast<uint8_t>(tid)));
    const uint16_t* qbase = q + ((int64_t)r * n_heads + h0) * head_dim;
    for (int i = tid; i < nh_blk * head_dim; i += 256) sh_q[i] = qbase[i];
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len; const float sl = scale * 1.4426950408889634f;
    float m[8], l[8], acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }
    __syncthreads();
    for (int p = wid; p < limit; p += 8) {
        const int32_t kp = use_tk ? tk_row[p] : p; if (kp < 0 || kp >= seq_len) continue;
        const uint2 kr = *reinterpret_cast<const uint2*>(k_cache + (int64_t)kp * head_dim + lane * 8);
        const uint32_t w0 = kr.x, w1 = kr.y;
        const uint32_t kw[4] = {
            (uint32_t)sh_lut[w0 & 0xffu] | ((uint32_t)sh_lut[(w0 >> 8) & 0xffu] << 16),
            (uint32_t)sh_lut[(w0 >> 16) & 0xffu] | ((uint32_t)sh_lut[w0 >> 24] << 16),
            (uint32_t)sh_lut[w1 & 0xffu] | ((uint32_t)sh_lut[(w1 >> 8) & 0xffu] << 16),
            (uint32_t)sh_lut[(w1 >> 16) & 0xffu] | ((uint32_t)sh_lut[w1 >> 24] << 16)};
        const float ks = k_scale[kp];
        const uint2 vr = *reinterpret_cast<const uint2*>(v_cache + (int64_t)kp * head_dim + lane * 8);
        const float vs = v_scale[kp];
        float vf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = (j < 4) ? vr.x : vr.y;
            vf[j] = bf16_to_f32(sh_lut[(word >> (8 * (j & 3))) & 0xffu]) * vs;
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < nh_blk) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + h * head_dim + lane * 8);
                float dot = 0.0f;
                dot = w7_bf16_dot2_add(qp.x, kw[0], dot); dot = w7_bf16_dot2_add(qp.y, kw[1], dot);
                dot = w7_bf16_dot2_add(qp.z, kw[2], dot); dot = w7_bf16_dot2_add(qp.w, kw[3], dot);
                const float score = wave_reduce_sum(dot) * ks * sl;
                if (score > m[h]) {
                    const float alpha = exp2f(m[h] - score);
                    m[h] = score; l[h] = l[h] * alpha + 1.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(alpha, acc[h][j], vf[j]);
                } else {
                    const float pw = exp2f(score - m[h]);
                    l[h] += pw;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(pw, vf[j], acc[h][j]);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < nh_blk) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sh_acc[wid * 256 + lane * 8 + j] = acc[h][j];
            if (lane == 0) { sh_m[wid] = m[h]; sh_l[wid] = l[h]; }
            __syncthreads();
            if (tid < head_dim) {
                float mx = sh_m[0], lsum = 0.0f, asum = 0.0f;
                for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_m[w]);
                for (int w = 0; w < 8; ++w) {
                    const float sc = exp2f(sh_m[w] - mx);
                    lsum += sh_l[w] * sc; asum += sh_acc[w * 256 + tid] * sc;
                }
                out[((int64_t)r * n_heads + h0 + h) * head_dim + tid] =
                    f32_to_bf16_rn(lsum > 0.0f ? asum / lsum : 0.0f);
            }
            __syncthreads();
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_prep_v2(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_k_norm, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    float* __restrict__ wy_g_cum, int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int t0 = c * 16;
    if (t0 >= rows) return; const int bt = min(16, rows - t0), L = bt * 3;
    const int64_t ch = (int64_t)c * n_heads + hd;
    __shared__ __align__(16) uint8_t sh_pool[23040];
    __shared__ float s_G[16], s_beta[48], s_eb[48];
    uint16_t* sh_K = reinterpret_cast<uint16_t*>(sh_pool);
    float* sh_A = reinterpret_cast<float*>(sh_pool + 12288);
    float run = 0.0f;
    if (tid == 0) for (int t = 0; t < 16; ++t) {
        if (t < bt) run += g[(int64_t)(t0 + t) * n_heads + hd];
        s_G[t] = run; wy_g_cum[ch * 16 + t] = run;
    }
    __syncthreads();
    if (tid < 48) {
        const int i = tid, t = i / 3, u = i - t * 3;
        const float b = (i < L)
            ? sigmoid_f32(bf16_to_f32(beta_logit[(((int64_t)(t0 + t) * n_heads + hd) * n_h) + u])) : 0.0f;
        s_beta[i] = b; s_eb[i] = b * expf(s_G[t]);
    }
    for (int row = wave; row < 64; row += 4) {
        const bool is_q = (row < 16); const int idx = is_q ? row : (row - 16);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const int t = is_q ? idx : (idx / 3), u = is_q ? 0 : (idx - t * 3);
        const uint16_t* src = valid ? (is_q
            ? (q + ((int64_t)(t0 + t) * n_heads + hd) * qk_dim + lane * 4)
            : (k + ((((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + lane * 4)) : nullptr;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            x0 = bf16_to_f32(raw.x & 0xffffu); x1 = bf16_to_f32(raw.x >> 16);
            x2 = bf16_to_f32(raw.y & 0xffffu); x3 = bf16_to_f32(raw.y >> 16);
        }
        const float sq = wave_reduce_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
        const float inv = valid ? rsqrtf(sq + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        const uint2 pk = make_uint2(
            (uint32_t)f32_to_bf16_rn(x0 * inv) | ((uint32_t)f32_to_bf16_rn(x1 * inv) << 16),
            (uint32_t)f32_to_bf16_rn(x2 * inv) | ((uint32_t)f32_to_bf16_rn(x3 * inv) << 16));
        if (is_q) *reinterpret_cast<uint2*>(wy_q_norm + ch * 16 * 128 + t * 128 + lane * 4) = pk;
        else {
            *reinterpret_cast<uint2*>(sh_K + idx * 128 + lane * 4) = pk;
            *reinterpret_cast<uint2*>(wy_k_norm + ch * 48 * 128 + idx * 128 + lane * 4) = pk;
        }
    }
    __syncthreads();
    const int koff = 8 * (lane >> 4);
    for (int ti = wave; ti < 9; ti += 4) {
        const int mi = ti / 3, mj = ti - mi * 3;
        const f32x8 kk = w7_wmma_bf16(sh_K, 128, sh_K, 128, mi * 16, mj * 16, 128, lane);
        const int j = mj * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int i = mi * 16 + koff + e;
            sh_A[i * 48 + j] = (i < L && j < L && j < i)
                ? s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e] : 0.0f;
        }
    }
    __syncthreads();
    float* X = reinterpret_cast<float*>(sh_pool);
    for (int idx = tid; idx < 2304; idx += 128) X[idx] = 0.0f;
    __syncthreads();
    if (tid < 48) {
        const int j = tid; X[j * 48 + j] = 1.0f;
        for (int i = j + 1; i < 48; ++i) {
            float acc = 0.0f;
            for (int m = j; m < i; ++m) acc += sh_A[i * 48 + m] * X[m * 48 + j];
            X[i * 48 + j] = -acc;
        }
    }
    __syncthreads();
    float tv[18];
#pragma unroll
    for (int i = 0; i < 18; ++i) tv[i] = X[tid + i * 128];
    __syncthreads();
    uint16_t* sh_Ainv = reinterpret_cast<uint16_t*>(sh_pool);
#pragma unroll
    for (int i = 0; i < 18; ++i) sh_Ainv[tid + i * 128] = f32_to_bf16_rn(tv[i]);
    uint16_t* sh_ebK_T = reinterpret_cast<uint16_t*>(sh_pool + 4608);
    const uint16_t* kn = wy_k_norm + ch * 48 * 128;
    for (int m = 0; m < 48; ++m)
        sh_ebK_T[tid * 48 + m] = f32_to_bf16_rn(s_eb[m] * bf16_to_f32(kn[m * 128 + tid]));
    uint16_t* sh_bV_T = reinterpret_cast<uint16_t*>(sh_pool + 16896);
    if (tid < 64) for (int m = 0; m < 48; ++m) {
        float vv = 0.0f;
        if (m < L) { const int t = m / 3, u = m - t * 3;
            vv = bf16_to_f32(v[(((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * v_dim + tid]); }
        sh_bV_T[tid * 48 + m] = f32_to_bf16_rn(s_beta[m] * vv);
    }
    __syncthreads();
    for (int ti = wave; ti < 24; ti += 4) {
        const int mi = ti >> 3, d0 = (ti & 7) * 16, d = d0 + (lane & 15);
        const f32x8 acc = w7_wmma_bf16(sh_Ainv, 48, sh_ebK_T, 48, mi * 16, d0, 48, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wy_w[(ch * 48 + mi * 16 + koff + e) * 128 + d] = f32_to_bf16_rn(acc[e]);
    }
    for (int ti = wave; ti < 12; ti += 4) {
        const int mi = ti >> 2, d0 = (ti & 3) * 16, dv = d0 + (lane & 15);
        const f32x8 acc = w7_wmma_bf16(sh_Ainv, 48, sh_bV_T, 48, mi * 16, d0, 48, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wy_u[(ch * 48 + mi * 16 + koff + e) * v_dim + dv] = f32_to_bf16_rn(acc[e]);
    }
}
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_scan_v2(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_k_norm, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum, uint16_t* __restrict__ wy_s_hist,
    uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = blockIdx.x, vt = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int koff = 8 * (lane >> 4), num_chunks = (rows + 15) >> 4, dv0 = vt * 16, dk = tid;
    __shared__ __align__(16) W7ScanSh sh;
    __shared__ __align__(16) uint16_t sh_VnT[16 * 56];
    __shared__ float s_decay[48];
    float* S = s_mat + (int64_t)hd * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[(int64_t)dk * 64 + dv0 + j];
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * 16, bt = min(16, rows - t0), L = bt * 3;
        const int64_t ch = (int64_t)c * n_heads + hd;
        uint32_t hp[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t b0 = f32_to_bf16_rn(s_reg[2 * j]), b1 = f32_to_bf16_rn(s_reg[2 * j + 1]);
            sh.p1.st[(2 * j) * 136 + dk] = b0; sh.p1.st[(2 * j + 1) * 136 + dk] = b1;
            hp[j] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        }
        uint16_t* hist = wy_s_hist + (ch * 128 + dk) * 64 + dv0;
        *reinterpret_cast<uint4*>(hist) = make_uint4(hp[0], hp[1], hp[2], hp[3]);
        *reinterpret_cast<uint4*>(hist + 8) = make_uint4(hp[4], hp[5], hp[6], hp[7]);
        const uint16_t* wsrc = wy_w + ch * 48 * 128;
        for (int i = tid; i < 768; i += 128) {
            const int row = i >> 4, chunk = i & 15;
            *reinterpret_cast<uint4*>(sh.p1.w + row * 136 + chunk * 8) =
                *reinterpret_cast<const uint4*>(wsrc + row * 128 + chunk * 8);
        }
        if (tid < 48) {
            const float g_end = wy_g_cum[ch * 16 + (bt - 1)];
            s_decay[tid] = (tid < L) ? expf(g_end - wy_g_cum[ch * 16 + tid / 3]) : 0.0f;
        }
        __syncthreads();
        if (wave < 3) {
            const f32x8 ws = w7_wmma_bf16(sh.p1.w, 136, sh.p1.st, 136, wave * 16, 0, 128, lane);
            const int dv_loc = lane & 15, dv = dv0 + dv_loc;
            const int64_t ubase = ch * 48 * 64;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = wave * 16 + koff + e;
                const uint16_t vb = f32_to_bf16_rn(bf16_to_f32(wy_u[ubase + i * 64 + dv]) - ws[e]);
                wy_v_new[ubase + i * 64 + dv] = vb;
                sh_VnT[dv_loc * 56 + i] = vb;
            }
        }
        __syncthreads();
        const uint16_t* ksrc = wy_k_norm + ch * 48 * 128;
        uint16_t* kdst = sh.p2.kend + dk * 56;
        for (int i = 0; i < 48; ++i) {
            const float kf = (i < L) ? (s_decay[i] * bf16_to_f32(ksrc[i * 128 + dk])) : 0.0f;
            kdst[i] = f32_to_bf16_rn(kf);
        }
        __syncthreads();
        const int dv_loc = lane & 15;
#pragma unroll 1
        for (int mi = wave; mi < 8; mi += 4) {
            const f32x8 ds = w7_wmma_bf16(sh.p2.kend, 56, sh_VnT, 56, mi * 16, 0, 48, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) sh.p2.ds[(mi * 16 + koff + e) * 16 + dv_loc] = ds[e];
        }
        __syncthreads();
        const float dec = expf(wy_g_cum[ch * 16 + (bt - 1)]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(dec, s_reg[j], sh.p2.ds[dk * 16 + j]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[(int64_t)dk * 64 + dv0 + j] = s_reg[j];
}
__global__ void __launch_bounds__(256) tf_ml5_bf16_to_fp8_pack_pair(
    const uint16_t* __restrict__ src_a, int32_t cols_a, const uint16_t* __restrict__ src_b, int32_t cols_b,
    uint8_t* __restrict__ dst_pack, int32_t rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s_amax[8];
    w7_pack_row(src_a, dst_pack, rows, cols_a, r, s_amax);
    const int64_t a_bytes = (((int64_t)rows * cols_a + 15) & ~15LL) + (int64_t)rows * 4;
    w7_pack_row(src_b, dst_pack + ((a_bytes + 15) & ~15LL), rows, cols_b, r, s_amax);
}
__global__ void __launch_bounds__(256) tf_ml5_fp8_peer_add_wide_write(
    const uint16_t* __restrict__ local_bf16, const uint8_t* __restrict__ peer_pack,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ ret_logit, int32_t rows, int32_t nres, int32_t dim, float max_forget) {
    __shared__ float sh_lut[256], s_ww[8], s_ret[8];
    w7_wide_body(local_bf16, nullptr, peer_pack, dim, nullptr, 0, streams, write_logit, ret_logit,
                 rows, nres, max_forget, sh_lut, s_ww, s_ret);
}
__global__ void __launch_bounds__(256) tf_ml5_fp8_peer_add_pair_wide_write(
    const uint16_t* __restrict__ local_a, uint16_t* __restrict__ local_b, const uint8_t* __restrict__ peer_pack,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ ret_logit, int32_t rows, int32_t cols_a, int32_t cols_b, int32_t nres,
    float max_forget) {
    __shared__ float sh_lut[256], s_ww[8], s_ret[8];
    const int64_t a_bytes = (((int64_t)rows * cols_a + 15) & ~15LL) + (int64_t)rows * 4;
    w7_wide_body(local_a, local_b, peer_pack, cols_a, peer_pack + ((a_bytes + 15) & ~15LL), cols_b,
                 streams, write_logit, ret_logit, rows, nres, max_forget, sh_lut, s_ww, s_ret);
}
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7_v3(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int nb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    const int na = *n_active;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ __align__(16) int8_t sh_x[2][64][32];
    __shared__ int32_t sh_pairs[64];
    __shared__ float sh_epi[16 * 128];
    const int nkt = N_inter >> 4, nks = (nkt + 1) >> 1;
    const int64_t stride_k = (int64_t)(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + (int64_t)(nb * 8) * TW;
        for (int m0 = 0; m0 < cnt; m0 += 64) {
            if (threadIdx.x < 64) {
                const int m = m0 + (int)threadIdx.x;
                sh_pairs[threadIdx.x] = (m < cnt) ? sorted_pairs[off + m] : -1;
            }
            __syncthreads();
            const int nm = min(4, (cnt - m0 + 15) >> 4);
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][i] = 0;
            auto load_x = [&](int ks, int buf) {
                const int kt = ks * 2, row = (int)threadIdx.x >> 2, q = (int)threadIdx.x & 3;
                uint2 v = make_uint2(0u, 0u);
                const int pair = sh_pairs[row];
                if (pair >= 0 && kt + (q >> 1) < nkt) {
                    v = *reinterpret_cast<const uint2*>(xq + (size_t)pair * N_inter + kt * 16 + q * 8);
                }
                *reinterpret_cast<uint2*>(&sh_x[buf][row][q * 8]) = v;
            };
            if (nks > 0) load_x(0, 0);
            __syncthreads();
            for (int ks = 0; ks < nks; ++ks) {
                const int buf = ks & 1, kt = ks * 2;
                if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
                const uint32_t* tp0 = Tb + (int64_t)kt * stride_k + (int64_t)wave * TW;
                const bool has1 = (kt + 1 < nkt);
                for (int i = lane; i < TW; i += 32) {
                    sh_tw[wave][i] = tp0[i];
                    sh_tw[wave][TW + i] = has1 ? tp0[stride_k + i] : 0u;
                }
                lds_fence();
                const i32x2 b0 = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
                const i32x2 b1 = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave] + TW, win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < nm) {
                        const int8_t* xr = &sh_x[buf][m * 16 + mr][8 * h];
                        const uint2 r0 = *reinterpret_cast<const uint2*>(xr);
                        const uint2 r1 = *reinterpret_cast<const uint2*>(xr + 16);
                        const i32x2 a0 = i32x2{(int)r0.x, (int)r0.y};
                        const i32x2 a1 = i32x2{(int)r1.x, (int)r1.y};
                        acc[m] = wmma_i8(a1, b1, wmma_i8(a0, b0, acc[m]));
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int ml = m * 16, col = wave * 16 + (lane & 15);
                if (m0 + ml >= cnt) break;
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int pair = sh_pairs[ml + 8 * h + rr];
                    float val = 0.0f;
                    if (pair >= 0) {
                        val = fmaf(ml5_mul24::kMul24Scale * x_scale[pair], (float)acc[m][rr],
                                   ml5_mul24::kMul24Bias * x_sum[pair]);
                    }
                    sh_epi[(8 * h + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += nwaves) {
                    const int mlr = ml + rr;
                    if (m0 + mlr >= cnt) continue;
                    const int pair = sh_pairs[mlr], colb = nb * 128 + 4 * lane;
                    float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                                  sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
                    const float wt = top_weights[pair];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w2_svh != nullptr)
                            ? __half2float(w2_svh[(long long)e * K_latent + colb + j]) : 1.0f;
                        partial_f32[(long long)pair * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                    }
                }
                __syncthreads();
            }
        }
    }
}
}  // extern "C"
