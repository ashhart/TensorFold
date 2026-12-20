// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 14 prefill sparse-MQA and GDP-WY roof HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef __bf16 w14_bf8 __attribute__((ext_vector_type(8)));
typedef float w14_f2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ f32x8 w14_z() { return f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ float w14_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ f32x8 w14_mma(uint4 a, uint4 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(w14_bf8, a), __builtin_bit_cast(w14_bf8, b), c);
}
__device__ __forceinline__ f32x8 w14_wmma(const uint16_t* A, int astride, const uint16_t* B, int bstride,
                                          int arow0, int brow0, int K, int lane, f32x8 acc) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const uint4 a = *reinterpret_cast<const uint4*>(A + ma * astride + k + koff);
        const uint4 b = *reinterpret_cast<const uint4*>(B + nb * bstride + k + koff);
        acc = w14_mma(a, b, acc);
    }
    return acc;
}
__device__ __forceinline__ uint32_t w14_fp8x2_bf16x2(uint32_t x) {
    const w14_f2 f = __builtin_amdgcn_cvt_pk_f32_fp8(x, false);
    const uint32_t a = __float_as_uint(f.x), b = __float_as_uint(f.y);
    const uint32_t ra = a + 0x7fffu + ((a >> 16) & 1u), rb = b + 0x7fffu + ((b >> 16) & 1u);
    return (ra >> 16) | (rb & 0xffff0000u);
}
__device__ __forceinline__ void w14_deq16(const uint4& r, uint32_t (&o)[8]) {
    const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        o[2 * q] = w14_fp8x2_bf16x2(w[q]); o[2 * q + 1] = w14_fp8x2_bf16x2(w[q] >> 16);
    }
}
__device__ __forceinline__ int w14_mqa_kp(const int32_t* tk_row, int idx, int limit, bool use_tk, int seq_len) {
    if (idx >= limit) return -1;
    const int kk = use_tk ? tk_row[idx] : idx;
    return (kk >= 0 && kk < seq_len) ? kk : -1;
}
union W14MqaBuf { uint16_t K[32 * 264]; uint32_t VT[256 * 16]; };
union W14ScanSh {
    struct { uint16_t st[16 * 136]; uint16_t w[48 * 136]; } p1;
    struct { uint16_t kend[128 * 56]; float ds[128 * 16]; } p2;
};
__device__ __forceinline__ void w14_mm16(const float* A, int astride, float* C, const float* B, bool accum,
                                         float sgn, int tid) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128, r = idx >> 4, c = idx & 15;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(A[r * astride + k], B[k * 16 + c], acc);
        C[r * 16 + c] = accum ? (C[r * 16 + c] + sgn * acc) : (sgn * acc);
    }
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256, 2) tf_ml5_w14_sparse_mqa_prefill_fp8_wmma(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4);
    const int nh_blk = min(8, n_heads - h0), arow = lane & 15;
    __shared__ __align__(16) uint16_t sh_Q[8 * 264], sh_P[8 * 40];
    __shared__ __align__(16) W14MqaBuf sh_kv;
    __shared__ __align__(16) float sh_red[4 * 8 * 32];
    __shared__ float sh_m[8], sh_l[8], sh_alpha[8];
    if (tid < 8) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    const float sl = scale * 1.4426950408889634f;
    const uint16_t* qbase = q + ((int64_t)r * n_heads + h0) * head_dim;
    const int qr = tid >> 5, qc = tid & 31;
    const uint4 qv = (qr < nh_blk) ? *reinterpret_cast<const uint4*>(qbase + qr * head_dim + qc * 8)
                                   : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(sh_Q + qr * 264 + qc * 8) = qv;
    f32x8 acc[2] = {w14_z(), w14_z()};
    __syncthreads();
#pragma unroll 1
    for (int p0 = 0; p0 < limit; p0 += 32) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256, j = idx >> 4, c16 = idx & 15;
            const int kp = w14_mqa_kp(tk_row, p0 + j, limit, use_tk, seq_len);
            const uint4 raw = (kp >= 0) ? *reinterpret_cast<const uint4*>(k_cache + (int64_t)kp * 256 + c16 * 16)
                                        : make_uint4(0u, 0u, 0u, 0u);
            uint32_t o[8];
            w14_deq16(raw, o);
            uint16_t* dst = sh_kv.K + j * 264 + c16 * 16;
            *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
        }
        __syncthreads();
        const int kt_blk = wave >> 2, d_slice = wave & 3, brow0 = kt_blk * 16;
        const bool aval = arow < 8;
        f32x8 s = w14_z();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ko = d_slice * 64 + k * 16 + koff;
            const uint4 a = aval ? *reinterpret_cast<const uint4*>(sh_Q + arow * 264 + ko)
                                 : make_uint4(0u, 0u, 0u, 0u);
            const uint4 b = *reinterpret_cast<const uint4*>(sh_kv.K + (brow0 + arow) * 264 + ko);
            s = w14_mma(a, b, s);
        }
        if (koff == 0) { const int col = kt_blk * 16 + arow;
#pragma unroll
            for (int e = 0; e < 8; ++e) sh_red[(d_slice * 8 + e) * 32 + col] = s[e];
        }
        __syncthreads();
        const int vc16 = tid & 15, vp = tid >> 4;
        const int kpv0 = w14_mqa_kp(tk_row, p0 + 2 * vp, limit, use_tk, seq_len);
        const int kpv1 = w14_mqa_kp(tk_row, p0 + 2 * vp + 1, limit, use_tk, seq_len);
        const uint4 raw0 = (kpv0 >= 0) ? *reinterpret_cast<const uint4*>(v_cache + (int64_t)kpv0 * 256 + vc16 * 16)
                                       : make_uint4(0u, 0u, 0u, 0u);
        const uint4 raw1 = (kpv1 >= 0) ? *reinterpret_cast<const uint4*>(v_cache + (int64_t)kpv1 * 256 + vc16 * 16)
                                       : make_uint4(0u, 0u, 0u, 0u);
        const int h = wave;
        if (h < nh_blk) {
            const int kp_l = w14_mqa_kp(tk_row, p0 + lane, limit, use_tk, seq_len);
            const float ks_l = (kp_l >= 0) ? k_scale[kp_l] : 0.0f;
            const float vs_l = (kp_l >= 0) ? v_scale[kp_l] : 0.0f;
            const float s0 = (sh_red[(0 * 8 + h) * 32 + lane] + sh_red[(1 * 8 + h) * 32 + lane]) +
                             (sh_red[(2 * 8 + h) * 32 + lane] + sh_red[(3 * 8 + h) * 32 + lane]);
            const float sv = (kp_l >= 0) ? (s0 * ks_l * sl) : -1e30f;
            const float m_old = sh_m[h], m_new = fmaxf(m_old, w14_wave_max(sv));
            const float alpha = exp2f(m_old - m_new);
            const float p = (kp_l >= 0) ? exp2f(sv - m_new) : 0.0f;
            const float ps = wave_reduce_sum(p);
            if (lane == 0) { sh_m[h] = m_new; sh_alpha[h] = alpha; sh_l[h] = sh_l[h] * alpha + ps; }
            sh_P[h * 40 + lane] = f32_to_bf16_rn(p * vs_l);
        } else sh_P[h * 40 + lane] = 0;
        uint32_t oa[8], ob[8];
        w14_deq16(raw0, oa);
        w14_deq16(raw1, ob);
        const int dim_base = vc16 * 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ta = oa[k], tb = ob[k];
            const int d0 = dim_base + 2 * k;
            sh_kv.VT[d0 * 16 + (vp ^ vc16 ^ (2 * k))] = (ta & 0xffffu) | (tb << 16);
            sh_kv.VT[(d0 + 1) * 16 + (vp ^ vc16 ^ (2 * k + 1))] = (ta >> 16) | (tb & 0xffff0000u);
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float al = sh_alpha[e]; acc[0][e] *= al; acc[1][e] *= al; }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int dim = wave * 32 + nt * 16 + arow;
            const int s = ((dim >> 4) ^ (dim & 15)) & 15;
            const bool aval = arow < 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16 + koff;
                const uint4 a = aval ? *reinterpret_cast<const uint4*>(sh_P + arow * 40 + ko)
                                     : make_uint4(0u, 0u, 0u, 0u);
                const int blk = (ks * 2 + (lane >> 4)) ^ (s >> 2), low = s & 3;
                const uint4 pv = *reinterpret_cast<const uint4*>(sh_kv.VT + dim * 16 + blk * 4);
                const bool b_0 = (low & 1) != 0, b_1 = (low & 2) != 0;
                const uint32_t x0 = b_0 ? pv.y : pv.x, x1 = b_0 ? pv.x : pv.y;
                const uint32_t x2 = b_0 ? pv.w : pv.z, x3 = b_0 ? pv.z : pv.w;
                const uint4 bv = make_uint4(b_1 ? x2 : x0, b_1 ? x3 : x1, b_1 ? x0 : x2, b_1 ? x1 : x3);
                acc[nt] = w14_mma(a, bv, acc[nt]);
            }
        }
        __syncthreads();
    }
    const int dv_l = lane & 15;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int dv = wave * 32 + nt * 16 + dv_l;
        if (lane < 16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) if (e < nh_blk) {
                const float lv = sh_l[e];
                out[((int64_t)r * n_heads + h0 + e) * head_dim + dv] =
                    f32_to_bf16_rn(lv > 0.0f ? acc[nt][e] / lv : 0.0f);
            }
        }
    }
}
__global__ void __launch_bounds__(128, 2) tf_ml5_w14_gdp_wy_prep(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_k_norm, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    uint16_t* __restrict__ wy_k_end_t, float* __restrict__ wy_g_cum,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3; const int64_t ch = (int64_t)c * n_heads + hd;
    __shared__ __align__(16) uint8_t pool[29952];
    __shared__ float s_G[16], s_beta[48], s_eb[48];
    uint16_t* sh_K = reinterpret_cast<uint16_t*>(pool);
    float* sh_A = reinterpret_cast<float*>(pool + 13056);
    float* sh_Xf = reinterpret_cast<float*>(pool + 22272);
    float* sh_T = reinterpret_cast<float*>(pool + 28416);
    uint16_t* sh_Xb = reinterpret_cast<uint16_t*>(pool + 13056);
    uint16_t* sh_ebK_T = reinterpret_cast<uint16_t*>(pool + 17664);
    if (tid == 0) {
        float run = 0.0f;
#pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            if (t < bt) run += g[(int64_t)(t0 + t) * n_heads + hd];
            s_G[t] = run; wy_g_cum[ch * 16 + t] = run;
        }
    }
    __syncthreads();
    if (tid < 48) {
        const int i = tid, t = i / 3, u = i - t * 3;
        const float b = (i < L) ?
            sigmoid_f32(bf16_to_f32(beta_logit[(((int64_t)(t0 + t) * n_heads + hd) * n_h) + u])) : 0.0f;
        s_beta[i] = b; s_eb[i] = b * expf(s_G[t]);
    }
#pragma unroll 1
    for (int row = wave; row < 64; row += 4) {
        const bool is_q = (row < 16);
        const int idx = is_q ? row : (row - 16), t = is_q ? idx : (idx / 3), u = is_q ? 0 : (idx - t * 3);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const uint16_t* src = valid ? (is_q ?
            (q + ((int64_t)(t0 + t) * n_heads + hd) * qk_dim + lane * 4) :
            (k + ((((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + lane * 4)) : nullptr;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            x0 = bf16_to_f32(raw.x & 0xffffu); x1 = bf16_to_f32(raw.x >> 16);
            x2 = bf16_to_f32(raw.y & 0xffffu); x3 = bf16_to_f32(raw.y >> 16);
        }
        const float sq = wave_reduce_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
        const float inv = valid ? rsqrtf(sq + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        const uint2 pk = make_uint2((uint32_t)f32_to_bf16_rn(x0 * inv) | ((uint32_t)f32_to_bf16_rn(x1 * inv) << 16),
                                    (uint32_t)f32_to_bf16_rn(x2 * inv) | ((uint32_t)f32_to_bf16_rn(x3 * inv) << 16));
        if (is_q) *reinterpret_cast<uint2*>(wy_q_norm + ch * 16 * 128 + t * 128 + lane * 4) = pk;
        else {
            *reinterpret_cast<uint2*>(sh_K + idx * 136 + lane * 4) = pk;
            *reinterpret_cast<uint2*>(wy_k_norm + ch * 48 * 128 + idx * 128 + lane * 4) = pk;
        }
    }
    __syncthreads();
    const int koff = 8 * (lane >> 4);
#pragma unroll 1
    for (int ti = wave; ti < 9; ti += 4) {
        const int mi = ti / 3, mj = ti - mi * 3;
        const f32x8 kk = w14_wmma(sh_K, 136, sh_K, 136, mi * 16, mj * 16, 128, lane, w14_z());
        const int j = mj * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int i = mi * 16 + koff + e;
            sh_A[i * 48 + j] = (i < L && j < L && j < i) ?
                s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e] : 0.0f;
        }
    }
    __syncthreads();
    if (tid < 48) {
        const int blk = tid >> 4, j = tid & 15;
        const float* Ab = sh_A + (blk * 16) * 48 + blk * 16;
        float* Xo = sh_Xf + (blk == 0 ? 0 : (blk == 1 ? 512 : 1280));
#pragma unroll 1
        for (int i = 0; i < 16; ++i) Xo[i * 16 + j] = 0.0f;
#pragma unroll 1
        for (int i = j; i < 16; ++i) {
            float acc = 0.0f;
#pragma unroll 1
            for (int m = j; m < i; ++m) acc = fmaf(Ab[i * 48 + m], Xo[m * 16 + j], acc);
            Xo[i * 16 + j] = (i == j) ? 1.0f : -acc;
        }
    }
    __syncthreads();
    w14_mm16(sh_A + 16 * 48, 48, sh_T, sh_Xf, false, 1.0f, tid);
    __syncthreads();
    w14_mm16(sh_Xf + 512, 16, sh_Xf + 256, sh_T, false, -1.0f, tid);
    __syncthreads();
    w14_mm16(sh_A + 32 * 48 + 16, 48, sh_T, sh_Xf + 512, false, 1.0f, tid);
    __syncthreads();
    w14_mm16(sh_Xf + 1280, 16, sh_Xf + 1024, sh_T, false, -1.0f, tid);
    __syncthreads();
    w14_mm16(sh_A + 32 * 48, 48, sh_T, sh_Xf, false, 1.0f, tid);
    w14_mm16(sh_A + 32 * 48 + 16, 48, sh_T, sh_Xf + 256, true, 1.0f, tid);
    __syncthreads();
    w14_mm16(sh_Xf + 1280, 16, sh_Xf + 768, sh_T, false, -1.0f, tid);
    __syncthreads();
#pragma unroll 1
    for (int idx = tid; idx < 2304; idx += 128) {
        const int i = idx / 48, j = idx - i * 48, bi = i >> 4, bj = j >> 4;
        float val = 0.0f;
        if (bi >= bj) val = sh_Xf[((bi * (bi + 1)) / 2 + bj) * 256 + (i & 15) * 16 + (j & 15)];
        sh_Xb[idx] = f32_to_bf16_rn(val);
    }
    __syncthreads();
#pragma unroll 1
    for (int m = 0; m < 48; ++m)
        sh_ebK_T[tid * 48 + m] = f32_to_bf16_rn(s_eb[m] * bf16_to_f32(sh_K[m * 136 + tid]));
    __syncthreads();
#pragma unroll 1
    for (int ti = wave; ti < 24; ti += 4) {
        const int mi = ti >> 3, d0 = (ti & 7) * 16, d = d0 + (lane & 15);
        const f32x8 acc = w14_wmma(sh_Xb, 48, sh_ebK_T, 48, mi * 16, d0, 48, lane, w14_z());
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wy_w[(ch * 48 + mi * 16 + koff + e) * 128 + d] = f32_to_bf16_rn(acc[e]);
    }
    __syncthreads();
    uint16_t* sh_bV_T = reinterpret_cast<uint16_t*>(pool + 17664);
    const int vc = tid & 63, vm = (tid >> 6) * 24;
#pragma unroll 1
    for (int m = vm; m < vm + 24; ++m) {
        float vv = 0.0f;
        if (m < L) {
            const int t = m / 3, u = m - t * 3;
            vv = bf16_to_f32(v[(((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * v_dim + vc]);
        }
        sh_bV_T[vc * 48 + m] = f32_to_bf16_rn(s_beta[m] * vv);
    }
    __syncthreads();
#pragma unroll 1
    for (int ti = wave; ti < 12; ti += 4) {
        const int mi = ti >> 2, d0 = (ti & 3) * 16, dv = d0 + (lane & 15);
        const f32x8 acc = w14_wmma(sh_Xb, 48, sh_bV_T, 48, mi * 16, d0, 48, lane, w14_z());
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wy_u[(ch * 48 + mi * 16 + koff + e) * v_dim + dv] = f32_to_bf16_rn(acc[e]);
    }
    __syncthreads();
    uint16_t* sh_end = reinterpret_cast<uint16_t*>(pool + 13056);
    *reinterpret_cast<uint4*>(sh_end + tid * 56 + 48) = make_uint4(0u, 0u, 0u, 0u);
    const float g_end = s_G[bt - 1];
#pragma unroll 1
    for (int i = 0; i < 48; ++i) {
        const float kf = (i < L) ? (expf(g_end - s_G[i / 3]) * bf16_to_f32(sh_K[i * 136 + tid])) : 0.0f;
        sh_end[tid * 56 + i] = f32_to_bf16_rn(kf);
    }
    __syncthreads();
    uint16_t* kdst = wy_k_end_t + ch * 128 * 56;
    for (int i = tid; i < 896; i += 128)
        *reinterpret_cast<uint4*>(kdst + i * 8) = *reinterpret_cast<const uint4*>(sh_end + i * 8);
}
__global__ void __launch_bounds__(128, 2) tf_ml5_w14_gdp_wy_scan(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_k_end_t, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum, uint16_t* __restrict__ wy_s_hist,
    uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = blockIdx.x, dv0 = (int)blockIdx.y * 16, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int koff = 8 * (lane >> 4), num_chunks = (rows + 15) >> 4, dk = tid, dv_loc = lane & 15;
    __shared__ __align__(16) W14ScanSh sh;
    __shared__ __align__(16) uint16_t sh_VnT[16 * 56];
    for (int i = tid; i < 16 * 56; i += 128) sh_VnT[i] = 0;
    __syncthreads();
    float* S = s_mat + (int64_t)hd * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[(int64_t)dk * 64 + dv0 + j];
#pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * 16, bt = min(16, rows - t0);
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
        __syncthreads();
        if (wave < 3) {
            const f32x8 ws = w14_wmma(sh.p1.w, 136, sh.p1.st, 136, wave * 16, 0, 128, lane, w14_z());
            const int dv = dv0 + dv_loc; const int64_t ubase = ch * 48 * 64;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = wave * 16 + koff + e;
                const uint16_t vb = f32_to_bf16_rn(bf16_to_f32(wy_u[ubase + i * 64 + dv]) - ws[e]);
                wy_v_new[ubase + i * 64 + dv] = vb;
                sh_VnT[dv_loc * 56 + i] = vb;
            }
        }
        __syncthreads();
        const uint16_t* end_src = wy_k_end_t + ch * 128 * 56;
        for (int i = tid; i < 896; i += 128)
            *reinterpret_cast<uint4*>(sh.p2.kend + i * 8) = *reinterpret_cast<const uint4*>(end_src + i * 8);
        __syncthreads();
#pragma unroll 1
        for (int mi = wave; mi < 8; mi += 4) {
            const f32x8 ds = w14_wmma(sh.p2.kend, 56, sh_VnT, 56, mi * 16, 0, 48, lane, w14_z());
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
}  // extern "C"
