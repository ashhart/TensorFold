// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 7 decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;

constexpr int kW7TW = 48;
constexpr long long kW7SNB = 8 * kW7TW;
constexpr float kW7Sc = kMul24Scale * kHadScale * 0.25f;

__device__ __forceinline__ void w7_r8_compute(
    const __half* __restrict__ xh, const uint32_t* __restrict__ tiles, long long stride_k,
    int kt0, int ktn, int rows, int K, int wave, int lane, uint32_t* sh_stage, uint4* sh_x) {
    const _Float16* xh16 = reinterpret_cast<const _Float16*>(xh);
    const int ar = min(lane >> 1, rows - 1);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    ml5_mul24::strip_rows_part_x4<12, 8, 8, 0>(tiles, stride_k, kt0, ktn,
        xh16 + static_cast<size_t>(ar) * K, rows, sh_stage + wave * (8 * kW7TW),
        sh_x + wave * 32, lane, acc);
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w) {
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = 2 * i + (lane >> 4);
                    if (rr < rows) {
                        const int idx = rr * 128 + t * 16 + (lane & 15);
                        if (w == 0) red[idx] = acc[t][i]; else red[idx] += acc[t][i];
                    }
                }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void w7_emit_r8(
    const float* red, const __half* __restrict__ svh, void* __restrict__ y, int rows, int wave,
    int lane, int col, int Np, int kind) {
    for (int r = wave; r < rows; r += 4) {
        const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= kW7Sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, kind, static_cast<long long>(r) * Np + col, v);
    }
}

__device__ __forceinline__ float w7_dot_i8_bf16_4(uint32_t wv, uint32_t x0, uint32_t x1) {
    float d = static_cast<float>(static_cast<int8_t>(wv & 0xffu)) * bf16_to_f32(static_cast<uint16_t>(x0 & 0xffffu));
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(x0 >> 16)), d);
    d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xffu)),
             bf16_to_f32(static_cast<uint16_t>(x1 & 0xffffu)), d);
    return fmaf(static_cast<float>(static_cast<int8_t>(wv >> 24)),
                bf16_to_f32(static_cast<uint16_t>(x1 >> 16)), d);
}

__device__ __forceinline__ float w7_dot_i8_bf16_16(const int4 wv, uint4 xa, uint4 xb) {
    float d = w7_dot_i8_bf16_4(wv.x, xa.x, xa.y);
    d += w7_dot_i8_bf16_4(wv.y, xa.z, xa.w);
    d += w7_dot_i8_bf16_4(wv.z, xb.x, xb.y);
    d += w7_dot_i8_bf16_4(wv.w, xb.z, xb.w);
    return d;
}

template <int RM>
__device__ __forceinline__ void w7_i8_rows_small(
    const int4* __restrict__ wrow, const __half* __restrict__ srow, const uint4* __restrict__ x4,
    float* __restrict__ y, int n, int N, int kh, int lane) {
    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;
    for (int i = lane; i < kh; i += 32) {
        const int4 wv = wrow[i];
        const float sc = __half2float(srow[i >> 1]);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int64_t xo = static_cast<int64_t>(r) * (kh * 2) + 2 * i;
            acc[r] = fmaf(sc, w7_dot_i8_bf16_16(wv, x4[xo], x4[xo + 1]), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const float v = wave_reduce_sum(acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r) * N + n] = v;
    }
}

__device__ __forceinline__ void w7_i8_rows_many(
    const int4* __restrict__ wrow, const __half* __restrict__ srow, const uint4* __restrict__ x4,
    float* __restrict__ y, int n, int rows, int N, int kh, int lane) {
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int i = lane; i < kh; i += 32) {
        const int4 wv = wrow[i];
        const float sc = __half2float(srow[i >> 1]);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < rows) {
                const int64_t xo = static_cast<int64_t>(r) * (kh * 2) + 2 * i;
                acc[r] = fmaf(sc, w7_dot_i8_bf16_16(wv, x4[xo], x4[xo + 1]), acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < rows) {
            const float v = wave_reduce_sum(acc[r]);
            if (lane == 0) y[static_cast<int64_t>(r) * N + n] = v;
        }
    }
}

__device__ __forceinline__ uint32_t w7_sort_key(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(128) tf_ml5_exl3_rot_in_multi4(
    const uint16_t* __restrict__ x,
    const __half* __restrict__ suh0, const __half* __restrict__ suh1,
    const __half* __restrict__ suh2, const __half* __restrict__ suh3,
    __half* __restrict__ xh0, __half* __restrict__ xh1,
    __half* __restrict__ xh2, __half* __restrict__ xh3,
    int32_t rows, int32_t K, int32_t count) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y;
    const int kb = static_cast<int>(blockIdx.x) * 4 + wave;
    const int nkb = K >> 7;
    if (row >= rows || kb >= nkb) return;
    const int col = kb * 128 + 4 * lane;
    const int64_t roff = static_cast<int64_t>(row) * K + col;
    float xf[4];
    load_bf16_4(x + roff, xf);
    for (int p = 0; p < count; ++p) {
        const __half* sp = (p == 0) ? suh0 : (p == 1) ? suh1 : (p == 2) ? suh2 : suh3;
        __half* dp = (p == 0) ? xh0 : (p == 1) ? xh1 : (p == 2) ? xh2 : xh3;
        float v[4] = {xf[0], xf[1], xf[2], xf[3]};
        if (sp != nullptr) {
            float sv[4];
            load_f16_4(sp + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
        __half* dst = dp + roff;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = __float2half_rn(opaque(v[j] * kHadScale));
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_multi4_r1_k12(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0,
    const __half* __restrict__ xh1, const uint32_t* __restrict__ T1, const __half* __restrict__ svh1,
    void* __restrict__ y1,
    const __half* __restrict__ xh2, const uint32_t* __restrict__ T2, const __half* __restrict__ svh2,
    void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K) {
    const int bi = blockIdx.x;
    if (bi >= nb0 + nb1 + nb2 + nb3) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const __half *xh, *svh;
    const uint32_t* T;
    void* y;
    int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    const long long stride_k = static_cast<long long>(nbp) * kW7SNB;
    const int nkt = K >> 4;
    const int kt0 = (nkt * wave) / 4, ktn = (nkt * (wave + 1)) / 4 - kt0;
    const uint32_t* tiles = T + static_cast<long long>(nb) * kW7SNB;
    const int col = nb * 128 + 4 * lane;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * kW7TW];
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    ml5_mul24::strip_1row_x4<12>(tiles, stride_k, kt0, ktn, reinterpret_cast<const _Float16*>(xh),
                                 sh_stage[wave], lane, acc);
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    if (lane < 16) {
#pragma unroll
        for (int t = 0; t < 8; ++t) red[wave * 128 + t * 16 + lane] = acc[t][0];
    }
    __syncthreads();
    if (wave == 0) {
        const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(red + w * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= kW7Sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, 1, col, v);
    }
    (void)rows;
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_multi4_r8_k12(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0,
    const __half* __restrict__ xh1, const uint32_t* __restrict__ T1, const __half* __restrict__ svh1,
    void* __restrict__ y1,
    const __half* __restrict__ xh2, const uint32_t* __restrict__ T2, const __half* __restrict__ svh2,
    void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K) {
    const int bi = blockIdx.x;
    if (bi >= nb0 + nb1 + nb2 + nb3 || rows <= 0 || rows > 8) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const __half *xh, *svh;
    const uint32_t* T;
    void* y;
    int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    const long long stride_k = static_cast<long long>(nbp) * kW7SNB;
    const int nkt = K >> 4;
    const int kt0 = (nkt * wave) / 4, ktn = (nkt * (wave + 1)) / 4 - kt0;
    const uint32_t* tiles = T + static_cast<long long>(nb) * kW7SNB;
    const int col = nb * 128 + 4 * lane;
    const int Np = nbp * 128;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * kW7TW];
    __shared__ __align__(16) uint4 sh_x[4][32];
    w7_r8_compute(xh, tiles, stride_k, kt0, ktn, rows, K, wave, lane, &sh_stage[0][0], &sh_x[0][0]);
    w7_emit_r8(reinterpret_cast<const float*>(sh_stage), svh, y, rows, wave, lane, col, Np, 1);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_r8_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    if (rows <= 0 || rows > 8) return;
    const int nb = blockIdx.x, sk = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nkt = K >> 4;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * kW7TW];
    __shared__ __align__(16) uint4 sh_x[4][32];
    __shared__ uint32_t s_prev;
    w7_r8_compute(xh, tiles, static_cast<long long>(stride_k), kt0, ktn, rows, K, wave, lane,
                  &sh_stage[0][0], &sh_x[0][0]);
    const float* red = reinterpret_cast<const float*>(sh_stage);
    if (split_k == 1) {
        w7_emit_r8(red, svh, y, rows, wave, lane, col, N, y_dtype);
        return;
    }
    for (int r = wave; r < rows; r += 4) {
        const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
        *reinterpret_cast<float4*>(partials +
            ((static_cast<long long>(nb) * split_k + sk) * rows + r) * 128 + 4 * lane) = u;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        s_prev = __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (int r = wave; r < rows; r += 4) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < split_k; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(partials +
                ((static_cast<long long>(nb) * split_k + s) * rows + r) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= kW7Sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, static_cast<long long>(r) * N + col, v);
    }
}

__global__ void __launch_bounds__(128) tf_ml5_i8w32_gemv_mr_f32out_v3(
    const int8_t* __restrict__ W, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ x,
    float* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;
    const int ngroups = K >> 5;
    const int kh = K >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(W + static_cast<int64_t>(n) * K);
    const __half* srow = reinterpret_cast<const __half*>(scales) + static_cast<int64_t>(n) * ngroups;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    switch (rows) {
        case 1: w7_i8_rows_small<1>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 2: w7_i8_rows_small<2>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 3: w7_i8_rows_small<3>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 4: w7_i8_rows_small<4>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 5: w7_i8_rows_small<5>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 6: w7_i8_rows_small<6>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 7: w7_i8_rows_small<7>(wrow, srow, x4, y, n, N, kh, lane); break;
        case 8: w7_i8_rows_small<8>(wrow, srow, x4, y, n, N, kh, lane); break;
        default: if (rows > 8 && rows <= 16) w7_i8_rows_many(wrow, srow, x4, y, n, rows, N, kh, lane); break;
    }
}

__global__ void __launch_bounds__(256) tf_ml5_dsa_indexer_topk_batch_ind(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights,
    const uint64_t* __restrict__ cache_ptrs, const int32_t* __restrict__ pos_arr,
    float* __restrict__ scores_buf, int32_t* __restrict__ topk_out,
    int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim, int32_t topk) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int seq_len = pos_arr[r] + 1;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }
    const uint64_t* cp = cache_ptrs + static_cast<int64_t>(r) * 6;
    const uint8_t* k_idx_cache = reinterpret_cast<const uint8_t*>(cp[4]);
    const float* k_idx_scale = reinterpret_cast<const float*>(cp[5]);
    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    float* scores = scores_buf + static_cast<int64_t>(r) * stride;
    const uint16_t* qr = q_idx + static_cast<int64_t>(r) * n_heads * idx_dim;
    const float* wr = weights + static_cast<int64_t>(r) * n_heads;
    const float scale = rsqrtf(static_cast<float>(idx_dim)) / static_cast<float>(n_heads);
    __shared__ uint32_t hist[1024];
    __shared__ float s_q[2048];
    __shared__ float s_w[8];
    __shared__ uint32_t s_c1, s_gt1, s_cutoff20, s_out_cnt;
    const int qn = n_heads * idx_dim;
    const bool fast_q = (n_heads <= 8 && qn <= 2048 && (idx_dim & 15) == 0);
    if (fast_q) {
        for (int i = tid; i < qn; i += 256) s_q[i] = bf16_to_f32(qr[i]);
        if (tid < n_heads) s_w[tid] = wr[tid];
    }
    for (int b = tid; b < 1024; b += 256) hist[b] = 0;
    __syncthreads();
    for (int p = tid; p < seq_len; p += 256) {
        const float ks = k_idx_scale[p];
        const uint8_t* kp = k_idx_cache + static_cast<int64_t>(p) * idx_dim;
        float total = 0.0f;
        if (fast_q) {
            float dots[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) dots[h] = 0.0f;
            for (int d0 = 0; d0 < idx_dim; d0 += 16) {
                const uint4 kv = *reinterpret_cast<const uint4*>(kp + d0);
                const uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int d = d0 + j;
                    const uint32_t byte = (words[j >> 2] >> (8 * (j & 3))) & 0xffu;
                    const float kf = fp8_e4m3_to_f32(static_cast<uint8_t>(byte)) * ks;
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        if (h < n_heads) dots[h] = fmaf(s_q[h * idx_dim + d], kf, dots[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h < n_heads) {
                    const float relu_dot = dots[h] > 0.0f ? dots[h] : 0.0f;
                    total = fmaf(s_w[h] * scale, relu_dot, total);
                }
            }
        } else {
            for (int h = 0; h < n_heads; ++h) {
                float dot = 0.0f;
                const uint16_t* qh = qr + static_cast<int64_t>(h) * idx_dim;
                for (int d = 0; d < idx_dim; ++d)
                    dot = fmaf(bf16_to_f32(qh[d]), fp8_e4m3_to_f32(kp[d]) * ks, dot);
                const float relu_dot = dot > 0.0f ? dot : 0.0f;
                total = fmaf(wr[h] * scale, relu_dot, total);
            }
        }
        const float safe_v = isnan(total) ? -1e30f : total;
        scores[p] = safe_v;
        atomicAdd(&hist[w7_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0, c1 = 0, gt1 = 0;
        for (int b = 1023; b >= 0; --b) {
            if (cum + hist[b] >= static_cast<uint32_t>(topk)) { c1 = static_cast<uint32_t>(b); gt1 = cum; break; }
            cum += hist[b];
        }
        s_c1 = c1; s_gt1 = gt1;
    }
    __syncthreads();
    for (int b = tid; b < 1024; b += 256) hist[b] = 0;
    __syncthreads();
    const uint32_t c1 = s_c1;
    for (int p = tid; p < seq_len; p += 256) {
        const uint32_t key = w7_sort_key(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = s_gt1, c2 = 0;
        for (int b = 1023; b >= 0; --b) {
            if (cum + hist[b] >= static_cast<uint32_t>(topk)) { c2 = static_cast<uint32_t>(b); break; }
            cum += hist[b];
        }
        s_cutoff20 = (c1 << 10) | c2; s_out_cnt = 0;
    }
    __syncthreads();
    const uint32_t cutoff20 = s_cutoff20;
    for (int p = tid; p < seq_len; p += 256) {
        const uint32_t key = w7_sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    __syncthreads();
    for (int p = tid; p < seq_len; p += 256) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const uint32_t key = w7_sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
}

}  // extern "C"
