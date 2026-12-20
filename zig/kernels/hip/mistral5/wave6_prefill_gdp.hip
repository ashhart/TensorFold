// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 6 prefill GDP conv1d and chunked WY-3 HIP kernels.
#include "common.hpp"

namespace {

typedef __bf16 w6_bf8 __attribute__((ext_vector_type(8)));
typedef float w6_f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ w6_bf8 w6_ld_bf8(const uint16_t* p) {
    return __builtin_bit_cast(w6_bf8, *reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ w6_f32x8 w6_wmma_bf16(const uint16_t* A, int astride, const uint16_t* BT, int bstride,
                                                 int arow0, int brow0, int K, int lane) {
    const int koff = 8 * (lane >> 4);
    const int ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
    w6_f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const w6_bf8 av = w6_ld_bf8(A + ma * astride + k + koff);
        const w6_bf8 bv = w6_ld_bf8(BT + nb * bstride + k + koff);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
    }
    return acc;
}

}  // namespace

extern "C" {

// Race-free 2D conv1d: state_in is read-only history for row block 0; later blocks read x rows directly.
__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu_rows_2d(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ state_in, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t rows, int32_t C) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    const int32_t r0 = static_cast<int32_t>(blockIdx.y) * 32;
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]);
    const float w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0, h1, h2;
    if (r0 == 0) {
        const uint16_t* st = state_in + static_cast<int64_t>(c) * 3;
        h0 = bf16_to_f32(st[0]);
        h1 = bf16_to_f32(st[1]);
        h2 = bf16_to_f32(st[2]);
    } else {
        h0 = bf16_to_f32(x[static_cast<int64_t>(r0 - 3) * C + c]);
        h1 = bf16_to_f32(x[static_cast<int64_t>(r0 - 2) * C + c]);
        h2 = bf16_to_f32(x[static_cast<int64_t>(r0 - 1) * C + c]);
    }
    const int32_t rend = min(r0 + 32, rows);
    for (int32_t r = r0; r < rend; ++r) {
        const float xr = bf16_to_f32(x[static_cast<int64_t>(r) * C + c]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[static_cast<int64_t>(r) * C + c] = f32_to_bf16_rn(silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = xr;
    }
}

// Tail state update after conv1d_silu_rows_2d: last 3 x rows, or shifted old state if rows < 3.
__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_state_tail(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ state, int32_t rows, int32_t C) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C || rows <= 0) return;
    uint16_t* st = state + static_cast<int64_t>(c) * 3;
    const uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
    if (rows >= 3) {
        st[0] = x[static_cast<int64_t>(rows - 3) * C + c];
        st[1] = x[static_cast<int64_t>(rows - 2) * C + c];
        st[2] = x[static_cast<int64_t>(rows - 1) * C + c];
    } else if (rows == 2) {
        st[0] = s2;
        st[1] = x[c];
        st[2] = x[static_cast<int64_t>(C) + c];
    } else {
        st[0] = s1;
        st[1] = s2;
        st[2] = x[c];
    }
}

// Kernel A: per (head, chunk) normalize Q/K and solve (I+A) W = b*exp(G)*K, (I+A) U = b*V.
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_prep(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_k_norm, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    float* __restrict__ wy_g_cum, int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3;
    const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
    __shared__ __align__(16) uint16_t sh_K[48 * 128];
    __shared__ __align__(16) float sh_A[48 * 48];
    __shared__ __align__(16) float sh_sol[48 * 128];
    __shared__ float s_G[16], s_beta[48], s_eb[48];
    if (tid == 0) {
        float run = 0.0f;
        for (int t = 0; t < 16; ++t) {
            if (t < bt) run += g[static_cast<int64_t>(t0 + t) * n_heads + hd];
            s_G[t] = run;
            wy_g_cum[ch * 16 + t] = run;
        }
    }
    __syncthreads();
    if (tid < 48) {
        const int i = tid, t = i / 3, u = i - t * 3;
        float b = 0.0f;
        if (i < L) {
            b = sigmoid_f32(bf16_to_f32(beta_logit[((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h) + u]));
        }
        s_beta[i] = b;
        s_eb[i] = b * expf(s_G[t]);
    }
    for (int row = wave; row < 64; row += 4) {
        const bool is_q = (row < 16);
        const int idx = is_q ? row : (row - 16);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const int t = is_q ? idx : (idx / 3), u = is_q ? 0 : (idx - t * 3);
        const uint16_t* src = nullptr;
        if (valid) {
            if (is_q) {
                src = q + ((static_cast<int64_t>(t0 + t) * n_heads + hd) * qk_dim) + lane * 4;
            } else {
                src = k + (((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + lane * 4;
            }
        }
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            x0 = bf16_to_f32(static_cast<uint16_t>(raw.x));
            x1 = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            x2 = bf16_to_f32(static_cast<uint16_t>(raw.y));
            x3 = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        }
        const float sq = wave_reduce_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
        const float inv = valid ? rsqrtf(sq + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        const uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_rn(x0 * inv)) |
                            (static_cast<uint32_t>(f32_to_bf16_rn(x1 * inv)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_rn(x2 * inv)) |
                            (static_cast<uint32_t>(f32_to_bf16_rn(x3 * inv)) << 16);
        const uint2 pk = make_uint2(p0, p1);
        if (is_q) {
            *reinterpret_cast<uint2*>(wy_q_norm + ch * 16 * 128 + t * 128 + lane * 4) = pk;
        } else {
            *reinterpret_cast<uint2*>(sh_K + idx * 128 + lane * 4) = pk;
            *reinterpret_cast<uint2*>(wy_k_norm + ch * 48 * 128 + idx * 128 + lane * 4) = pk;
        }
    }
    __syncthreads();
    const int koff = 8 * (lane >> 4);
    for (int ti = wave; ti < 9; ti += 4) {
        const int mi = ti / 3, mj = ti - mi * 3;
        const w6_f32x8 kk = w6_wmma_bf16(sh_K, 128, sh_K, 128, mi * 16, mj * 16, 128, lane);
        const int j = mj * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int i = mi * 16 + koff + e;
            sh_A[i * 48 + j] = (i < L && j < L && j < i)
                ? s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e] : 0.0f;
        }
    }
    __syncthreads();
    {
        const int col = tid;
        for (int i = 0; i < 48; ++i) {
            float acc = 0.0f;
            if (i < L) {
                acc = s_eb[i] * bf16_to_f32(sh_K[i * 128 + col]);
                for (int j = 0; j < i; ++j) acc -= sh_A[i * 48 + j] * sh_sol[j * 128 + col];
            }
            sh_sol[i * 128 + col] = acc;
            wy_w[(ch * 48 + i) * 128 + col] = f32_to_bf16_rn(acc);
        }
    }
    __syncthreads();
    if (tid < 64) {
        const int dv = tid;
        for (int i = 0; i < 48; ++i) {
            float acc = 0.0f;
            if (i < L) {
                const int t = i / 3, u = i - t * 3;
                const uint16_t vv = v[(((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h + u) * v_dim) + dv];
                acc = s_beta[i] * bf16_to_f32(vv);
                for (int j = 0; j < i; ++j) acc -= sh_A[i * 48 + j] * sh_sol[j * 128 + dv];
            }
            sh_sol[i * 128 + dv] = acc;
            wy_u[(ch * 48 + i) * v_dim + dv] = f32_to_bf16_rn(acc);
        }
    }
}

// Kernel B: per (head, 16-col V-tile) scan chunks; S[128,16] stays in registers across all chunks.
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_scan(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_k_norm, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum, uint16_t* __restrict__ wy_s_hist,
    uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), vt = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4);
    const int num_chunks = (rows + 15) >> 4, dv0 = vt * 16, dk = tid;
    __shared__ __align__(16) uint16_t sh_ST[16 * 136];
    __shared__ __align__(16) uint16_t sh_W[48 * 128];
    __shared__ __align__(16) uint16_t sh_VnT[16 * 48];
    __shared__ __align__(16) uint16_t sh_KendT[128 * 48];
    __shared__ float sh_dS[128 * 16];
    __shared__ float s_decay[48];
    float* S = s_mat + static_cast<int64_t>(hd) * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[static_cast<int64_t>(dk) * 64 + dv0 + j];
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * 16, bt = min(16, rows - t0), L = bt * 3;
        const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
        uint32_t hp[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t b0 = f32_to_bf16_rn(s_reg[2 * j]);
            const uint16_t b1 = f32_to_bf16_rn(s_reg[2 * j + 1]);
            sh_ST[(2 * j) * 136 + dk] = b0;
            sh_ST[(2 * j + 1) * 136 + dk] = b1;
            hp[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        uint16_t* hist = wy_s_hist + (ch * 128 + dk) * 64 + dv0;
        *reinterpret_cast<uint4*>(hist) = make_uint4(hp[0], hp[1], hp[2], hp[3]);
        *reinterpret_cast<uint4*>(hist + 8) = make_uint4(hp[4], hp[5], hp[6], hp[7]);
        const uint16_t* wsrc = wy_w + ch * 48 * 128;
        for (int i = tid; i < 768; i += 128) {
            *reinterpret_cast<uint4*>(sh_W + i * 8) = *reinterpret_cast<const uint4*>(wsrc + i * 8);
        }
        if (tid < 48) {
            const float g_end = wy_g_cum[ch * 16 + (bt - 1)];
            s_decay[tid] = (tid < L) ? expf(g_end - wy_g_cum[ch * 16 + tid / 3]) : 0.0f;
        }
        __syncthreads();
        if (wave < 3) {
            const w6_f32x8 ws = w6_wmma_bf16(sh_W, 128, sh_ST, 136, wave * 16, 0, 128, lane);
            const int dv_loc = lane & 15, dv = dv0 + dv_loc;
            const int64_t ubase = ch * 48 * 64;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = wave * 16 + koff + e;
                const uint16_t vb = f32_to_bf16_rn(bf16_to_f32(wy_u[ubase + i * 64 + dv]) - ws[e]);
                wy_v_new[ubase + i * 64 + dv] = vb;
                sh_VnT[dv_loc * 48 + i] = vb;
            }
        }
        {
            const uint16_t* ksrc = wy_k_norm + ch * 48 * 128;
            uint16_t* kdst = sh_KendT + dk * 48;
            for (int i = 0; i < 48; ++i) {
                const float kf = (i < L) ? (s_decay[i] * bf16_to_f32(ksrc[i * 128 + dk])) : 0.0f;
                kdst[i] = f32_to_bf16_rn(kf);
            }
        }
        __syncthreads();
        {
            const int dv_loc = lane & 15;
#pragma unroll 1
            for (int mi = wave; mi < 8; mi += 4) {
                const w6_f32x8 ds = w6_wmma_bf16(sh_KendT, 48, sh_VnT, 48, mi * 16, 0, 48, lane);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int dk_row = mi * 16 + koff + e;
                    sh_dS[dk_row * 16 + dv_loc] = ds[e];
                }
            }
        }
        __syncthreads();
        const float dec = expf(wy_g_cum[ch * 16 + (bt - 1)]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(dec, s_reg[j], sh_dS[dk * 16 + j]);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[static_cast<int64_t>(dk) * 64 + dv0 + j] = s_reg[j];
}

// Kernel C: per (head, chunk) compute inter-chunk + intra-chunk outputs.
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_out(
    const uint16_t* __restrict__ wy_q_norm, const uint16_t* __restrict__ wy_k_norm,
    const uint16_t* __restrict__ wy_s_hist, const uint16_t* __restrict__ wy_v_new,
    const float* __restrict__ wy_g_cum, uint16_t* __restrict__ out, int32_t rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
    const int t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4);
    const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
    __shared__ __align__(16) uint16_t sh_Q[16 * 128];
    __shared__ __align__(16) uint16_t sh_U[64 * 128];
    __shared__ __align__(16) uint16_t sh_M[16 * 48];
    __shared__ __align__(16) uint16_t sh_VnT[64 * 48];
    __shared__ float s_G[16], s_eG[16];
    if (tid < 16) {
        const float gv = wy_g_cum[ch * 16 + tid];
        s_G[tid] = gv;
        s_eG[tid] = expf(gv);
    }
    {
        const uint16_t* qsrc = wy_q_norm + ch * 16 * 128;
        for (int i = tid; i < 256; i += 128) {
            *reinterpret_cast<uint4*>(sh_Q + i * 8) = *reinterpret_cast<const uint4*>(qsrc + i * 8);
        }
    }
    {
        const uint16_t* hsrc = wy_s_hist + ch * 128 * 64;
        for (int i = tid; i < 1024; i += 128) {
            const int dk = i >> 3, dvb = (i & 7) * 8;
            const uint4 raw = *reinterpret_cast<const uint4*>(hsrc + dk * 64 + dvb);
            const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                sh_U[(dvb + 2 * m) * 128 + dk] = static_cast<uint16_t>(wv[m] & 0xffffu);
                sh_U[(dvb + 2 * m + 1) * 128 + dk] = static_cast<uint16_t>(wv[m] >> 16);
            }
        }
    }
    {
        const uint16_t* vsrc = wy_v_new + ch * 48 * 64;
        for (int i = tid; i < 384; i += 128) {
            const int j = i >> 3, dvb = (i & 7) * 8;
            const uint4 raw = *reinterpret_cast<const uint4*>(vsrc + j * 64 + dvb);
            const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                sh_VnT[(dvb + 2 * m) * 48 + j] = static_cast<uint16_t>(wv[m] & 0xffffu);
                sh_VnT[(dvb + 2 * m + 1) * 48 + j] = static_cast<uint16_t>(wv[m] >> 16);
            }
        }
    }
    __syncthreads();
    const w6_f32x8 o_inter = w6_wmma_bf16(sh_Q, 128, sh_U, 128, 0, wave * 16, 128, lane);
    __syncthreads();
    {
        const uint16_t* ksrc = wy_k_norm + ch * 48 * 128;
        for (int i = tid; i < 768; i += 128) {
            *reinterpret_cast<uint4*>(sh_U + i * 8) = *reinterpret_cast<const uint4*>(ksrc + i * 8);
        }
    }
    __syncthreads();
    if (wave < 3) {
        const w6_f32x8 qk = w6_wmma_bf16(sh_Q, 128, sh_U, 128, 0, wave * 16, 128, lane);
        const int j = wave * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = koff + e;
            float mv = 0.0f;
            if (t < bt && j < L && j / 3 <= t) mv = expf(s_G[t] - s_G[j / 3]) * qk[e];
            sh_M[t * 48 + j] = f32_to_bf16_rn(mv);
        }
    }
    __syncthreads();
    {
        const int dv = wave * 16 + (lane & 15);
        const w6_f32x8 oi = w6_wmma_bf16(sh_M, 48, sh_VnT, 48, 0, wave * 16, 48, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = koff + e;
            if (t < bt) {
                out[(((static_cast<int64_t>(t0 + t) * n_heads + hd) * 64) + dv)] =
                    f32_to_bf16_rn(s_eG[t] * o_inter[e] + oi[e]);
            }
        }
    }
}

}  // extern "C"
