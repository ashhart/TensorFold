// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 4 decode HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Scale;
typedef __bf16 w4_bf2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint64_t bf16x4_add_w4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}
__device__ __forceinline__ void shm_pair_barrier(uint32_t* my, const uint32_t* peer) {
    const uint32_t next_seq = __hip_atomic_load(my, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + 1u;
    __hip_atomic_store(my, next_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(peer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - next_seq) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ float bf16_dot2_add(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w4_bf2, w), __builtin_bit_cast(w4_bf2, x), acc, false);
}
__device__ __forceinline__ float bf16_dot8_native(uint4 wv, uint4 xv, float acc) {
    acc = bf16_dot2_add(wv.x, xv.x, acc); acc = bf16_dot2_add(wv.y, xv.y, acc);
    acc = bf16_dot2_add(wv.z, xv.z, acc); return bf16_dot2_add(wv.w, xv.w, acc);
}
template <bool F32OUT>
__device__ __forceinline__ void bf16_gemv_mr_fast_body(const uint16_t* __restrict__ W, const uint16_t* __restrict__ x,
                                                       void* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wpb = blockDim.x >> 5, n = (int)blockIdx.x * wpb + warp;
    if (n >= N) return;
    const int k8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)n * K);
    for (int32_t r0 = 0; r0 < rows; r0 += 8) {
        const int nr = (rows - r0 < 8) ? (rows - r0) : 8;
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w_row[i];
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r < nr) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (int64_t)(r0 + r) * K);
                acc[r] = bf16_dot8_native(wv, xv[i], acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r < nr) {
            const float v = wave_reduce_sum(acc[r]);
            if (lane == 0) {
                const int64_t oidx = (int64_t)(r0 + r) * N + n;
                if constexpr (F32OUT) static_cast<float*>(y)[oidx] = v;
                else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v);
            }
        }
    }
}
template <int K2>
__device__ __forceinline__ void w12_fast_compute(const __half* xbase, const uint32_t* tbase, long long stride_k,
                                                  int nsteps, int lane, uint32_t* st, float* red, float (&v)[4]) {
    constexpr int TW = 4 * K2;
    const int h = lane >> 4;
    const ml5_mul24::Mul24Win<K2> win(lane);
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    if (nsteps > 0) {
        uint32_t pf[K2]; uint4 xa;
        {
#pragma unroll
            for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gl(tbase) + i * 32 + lane);
            xa = *gl(reinterpret_cast<const uint4*>(xbase + 8 * h));
        }
        for (int j = 0; j < nsteps; ++j) {
#pragma unroll
            for (int i = 0; i < K2; ++i) st[i * 32 + lane] = pf[i];
            const uint4 x = xa;
            if (j + 1 < nsteps) {
                const uint32_t* p0 = tbase + (long long)(j + 1) * stride_k;
#pragma unroll
                for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gl(p0) + i * 32 + lane);
                xa = *gl(reinterpret_cast<const uint4*>(xbase + (j + 1) * 16 + 8 * h));
            }
            lds_fence();
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t own[4]; ml5_mul24::decode_own_x4<K2>(st + t * TW, win, own);
                float a = dot2(own[0], x.x, s[t]); a = dot2(own[1], x.y, a);
                a = dot2(own[2], x.z, a); s[t] = dot2(own[3], x.w, a);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) { const float tot = s[t] + partner(s[t]); if (lane < 16) red[t * 16 + lane] = tot; }
    lds_fence();
    const int c4 = 4 * lane;
    v[0] = red[c4]; v[1] = red[c4 + 1]; v[2] = red[c4 + 2]; v[3] = red[c4 + 3];
    fwht128(v, lane);
    __builtin_amdgcn_wave_barrier();
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_fast_k12(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    ml5_mul24::dense_fast_linear_x4<12, 8>(xh, T, stride_k, stride_nb, svh, y, y_dtype, rows, K, N);
}
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_r1_k12(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    (void)rows;
    constexpr int TW = 48;
    extern __shared__ __attribute__((aligned(16))) float red[];
    __shared__ __attribute__((aligned(16))) uint32_t stage[8][8 * TW];
    const _Float16* xh16 = reinterpret_cast<const _Float16*>(xh);
    const int nb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const int kt0 = (nkt * wave) / 8, ktn = (nkt * (wave + 1)) / 8 - kt0, col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + (long long)nb * stride_nb;
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ml5_mul24::strip_1row_x4<12>(tiles, stride_k, kt0, ktn, xh16, stage[wave], lane, acc);
    __syncthreads();
    if (lane < 16) {
#pragma unroll
        for (int t = 0; t < 8; ++t) red[wave * 128 + t * 16 + lane] = acc[t][0];
    }
    __syncthreads();
    if (wave == 0) {
        const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(red + w * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
        const float sc = kMul24Scale * kHadScale * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, col, v);
    }
}
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_r4_k12(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    constexpr int TW = 48;
    extern __shared__ __attribute__((aligned(16))) float red[];
    __shared__ __attribute__((aligned(16))) uint32_t stage[8][8 * TW];
    const _Float16* xh16 = reinterpret_cast<const _Float16*>(xh);
    const int nb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const int kt0 = (nkt * wave) / 8, ktn = (nkt * (wave + 1)) / 8 - kt0, col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + (long long)nb * stride_nb;
    const int ar = min(lane >> 1, rows - 1);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ml5_mul24::strip_rows_part_x4<12, 4, 8, 0>(tiles, stride_k, kt0, ktn, xh16 + (size_t)ar * K, rows,
                                               stage[wave], reinterpret_cast<uint4*>(red + wave * 128), lane, acc);
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rr = 2 * i + (lane >> 4);
            if (rr < rows) red[(wave * rows + rr) * 128 + t * 16 + (lane & 15)] = acc[t][i];
        }
    __syncthreads();
    for (int r = wave; r < rows; r += 8) {
        const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(red + (w * rows + r) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
        const float sc = kMul24Scale * kHadScale * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, (long long)r * N + col, v);
    }
}
__global__ void __launch_bounds__(128) tf_ml5_bf16_gemv_mr_fast(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) { bf16_gemv_mr_fast_body<false>(W, x, y, rows, N, K); }
__global__ void __launch_bounds__(128) tf_ml5_bf16_gemv_mr_f32out_fast(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) { bf16_gemv_mr_fast_body<true>(W, x, y, rows, N, K); }
__global__ void __launch_bounds__(128) tf_ml5_bf16_gemv_mr_split_fast(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ partial_f32,
    int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const int item = (int)blockIdx.x * wpb + warp, total = N * split_k;
    if (item >= total) return;
    const int ks = item % split_k, n = item / split_k, k8 = K >> 3;
    const int i_beg = (k8 * ks) / split_k, i_end = (k8 * (ks + 1)) / split_k;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)n * K);
    for (int32_t r0 = 0; r0 < rows; r0 += 8) {
        const int nr = (rows - r0 < 8) ? (rows - r0) : 8;
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int i = i_beg + lane; i < i_end; i += 32) {
            const uint4 wv = w_row[i];
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r < nr) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (int64_t)(r0 + r) * K);
                acc[r] = bf16_dot8_native(wv, xv[i], acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r < nr) {
            const float v = wave_reduce_sum(acc[r]);
            if (lane == 0) partial_f32[((int64_t)(r0 + r) * split_k + ks) * N + n] = v;
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w1_fast_k6(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const int32_t* __restrict__ top_ids, uint16_t* __restrict__ out, int32_t rows, int32_t topk, int32_t N_inter,
    int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int wave = threadIdx.x >> 5;
    if (wave >= 4) return;
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const int gwave = (int)blockIdx.x * wpb + wave, total_waves = (int)gridDim.x * wpb;
    const int nblk = N_inter >> 7, total = rows * topk * nblk;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int p = item / nblk, nb = item - p * nblk, e = top_ids[p];
        if (e < 0 || w1_trellis_ptrs[e] == 0) {
            const long long zb = (long long)p * N_inter + nb * 128 + 4 * lane;
            out[zb] = 0; out[zb + 1] = 0; out[zb + 2] = 0; out[zb + 3] = 0;
            continue;
        }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        const long long stride_k = (long long)(N_inter >> 4) * TW;
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        const __half* xrow = x_rot + (size_t)p * K_latent;
        float v[4];
        w12_fast_compute<K2>(xrow, Tb, stride_k, K_latent >> 4, lane, sh_stage[wave], sh_red[wave], v);
        const int col = nb * 128 + 4 * lane;
        const long long oidx = (long long)p * N_inter + col, ecol = (long long)e * N_inter + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
            out[oidx + j] = f32_to_bf16_rn(clamped_relu2(v[j] * kMul24Scale * 0.25f * kHadScale * sv,
                                                         clamp_scale, inv_clamp_scale));
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w2_fast_k7(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32, const uint64_t* __restrict__ w2_trellis_ptrs,
    const __half* __restrict__ w2_svh, const int32_t* __restrict__ top_ids, const float* __restrict__ top_weights,
    int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter, int32_t split_k) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int wave = threadIdx.x >> 5;
    if (wave >= 4) return;
    const int lane = threadIdx.x & 31, wpb = blockDim.x >> 5;
    const int gwave = (int)blockIdx.x * wpb + wave, total_waves = (int)gridDim.x * wpb;
    const int kblk = K_latent >> 7, total = rows * topk * kblk * split_k;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int ks = item % split_k, tmp = item / split_k, nb = tmp % kblk, p = tmp / kblk, e = top_ids[p];
        const long long out_off = (long long)(p * split_k + ks) * K_latent + nb * 128 + 4 * lane;
        if (e < 0 || w2_trellis_ptrs[e] == 0) {
            *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            continue;
        }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        const long long stride_k = (long long)(K_latent >> 4) * TW;
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        const __half* inter_p = inter_rot + (long long)p * N_inter;
        const __half* svh_row = (w2_svh != nullptr) ? (w2_svh + (long long)e * K_latent) : nullptr;
        const float wt = top_weights[p];
        const int kb_begin = ((N_inter >> 7) * ks) / split_k, kb_end = ((N_inter >> 7) * (ks + 1)) / split_k;
        float v[4];
        w12_fast_compute<K2>(inter_p + kb_begin * 128, Tb + (long long)(kb_begin * 8) * stride_k, stride_k,
                             (kb_end - kb_begin) * 8, lane, sh_stage[wave], sh_red[wave], v);
        const int col = nb * 128 + 4 * lane;
        const float sc = kMul24Scale * kHadScale * 0.25f;
        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sv = (svh_row != nullptr) ? __half2float(svh_row[col + j]) : 1.0f;
            acc4[j] = fmaf(wt, v[j] * sc * sv, acc4[j]);
        }
        *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{acc4[0], acc4[1], acc4[2], acc4[3]};
    }
}
__global__ void __launch_bounds__(256) tf_ml5_wide_read_rms_norm_fast(
    const float* __restrict__ streams, const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    int32_t rows, int32_t nres, int32_t dim, float eps) {
    const int32_t row = blockIdx.x;
    if (row >= rows || nres <= 0 || nres > 8) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float wred[8];
    float fac[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) fac[r] = (r < nres) ? sigmoid_f32(bf16_to_f32(read_logit[r])) : 0.0f;
    const float* base = streams + (int64_t)row * nres * dim;
    uint16_t* dst = out + (int64_t)row * dim;
    if (dim <= 4096) {
        float reg[16], sum_sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int c = tid + k * 256;
            float rounded = 0.0f;
            if (c < dim) {
                float acc = 0.0f;
#pragma unroll
                for (int r = 0; r < 8; ++r) if (r < nres) acc += fac[r] * base[(int64_t)r * dim + c];
                rounded = bf16r(acc); sum_sq += rounded * rounded;
            }
            reg[k] = rounded;
        }
        sum_sq = wave_reduce_sum(sum_sq); if (lane == 0) wred[warp] = sum_sq;
        __syncthreads(); float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += wred[w];
        const float inv = rsqrtf(tot / (float)dim + eps);
#pragma unroll
        for (int k = 0; k < 16; ++k) { const int c = tid + k * 256;
            if (c < dim) dst[c] = f32_to_bf16_rn(reg[k] * inv * bf16_to_f32(norm_w[c])); }
        return;
    }
    float sum_sq = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r < nres) acc += fac[r] * base[(int64_t)r * dim + c];
        const float rounded = bf16r(acc);
        sum_sq += rounded * rounded;
    }
    sum_sq = wave_reduce_sum(sum_sq); if (lane == 0) wred[warp] = sum_sq;
    __syncthreads(); float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / (float)dim + eps);
    for (int c = tid; c < dim; c += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r < nres) acc += fac[r] * base[(int64_t)r * dim + c];
        dst[c] = f32_to_bf16_rn(bf16r(acc) * inv * bf16_to_f32(norm_w[c]));
    }
}
__global__ void __launch_bounds__(256) tf_ml5_shm_allreduce_bf16_pair_graph(
    uint16_t* __restrict__ buf_a, int64_t n_a, uint16_t* __restrict__ buf_b, int64_t n_b,
    uint16_t* __restrict__ shm_my_slot, const uint16_t* __restrict__ shm_peer_slot,
    uint32_t* __restrict__ shm_my_flag, const uint32_t* __restrict__ shm_peer_flag) {
    const int64_t tid = threadIdx.x, stride = blockDim.x;
    const int64_t na64 = n_a >> 2, nb64 = n_b >> 2, ob = (n_a + 3) & ~3LL, ob64 = ob >> 2;
    uint64_t* mine64 = reinterpret_cast<uint64_t*>(shm_my_slot);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(shm_peer_slot);
    const uint64_t* src64a = reinterpret_cast<const uint64_t*>(buf_a), *src64b = reinterpret_cast<const uint64_t*>(buf_b);
    for (int64_t base = 0; base < na64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < na64) __hip_atomic_store(mine64 + i0, src64a[i0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (i1 < na64) __hip_atomic_store(mine64 + i1, src64a[i1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (int64_t base = 0; base < nb64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < nb64) __hip_atomic_store(mine64 + ob64 + i0, src64b[i0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (i1 < nb64) __hip_atomic_store(mine64 + ob64 + i1, src64b[i1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const int ta = (int)(n_a & 3), tb = (int)(n_b & 3);
    const int64_t ta0 = na64 << 2, tb0 = nb64 << 2;
    if (tid < ta) __hip_atomic_store(shm_my_slot + ta0 + tid, buf_a[ta0 + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (tid < tb) __hip_atomic_store(shm_my_slot + ob + tb0 + tid, buf_b[tb0 + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) shm_pair_barrier(shm_my_flag, shm_peer_flag);
    __syncthreads();
    for (int64_t base = 0; base < na64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < na64) {
            const uint64_t b = __hip_atomic_load(peer64 + i0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf_a)[i0] = bf16x4_add_w4(src64a[i0], b);
        }
        if (i1 < na64) {
            const uint64_t b = __hip_atomic_load(peer64 + i1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf_a)[i1] = bf16x4_add_w4(src64a[i1], b);
        }
    }
    for (int64_t base = 0; base < nb64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < nb64) {
            const uint64_t b = __hip_atomic_load(peer64 + ob64 + i0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf_b)[i0] = bf16x4_add_w4(src64b[i0], b);
        }
        if (i1 < nb64) {
            const uint64_t b = __hip_atomic_load(peer64 + ob64 + i1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf_b)[i1] = bf16x4_add_w4(src64b[i1], b);
        }
    }
    if (tid < ta) {
        const uint16_t a = buf_a[ta0 + tid];
        const uint16_t b = __hip_atomic_load(shm_peer_slot + ta0 + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf_a[ta0 + tid] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
    if (tid < tb) {
        const uint16_t a = buf_b[tb0 + tid];
        const uint16_t b = __hip_atomic_load(shm_peer_slot + ob + tb0 + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf_b[tb0 + tid] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}
__global__ void __launch_bounds__(256) tf_ml5_shm_ar_wres_write_read_norm_graph(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ shm_my_slot, const uint16_t* __restrict__ shm_peer_slot,
    uint32_t* __restrict__ shm_my_flag, const uint32_t* __restrict__ shm_peer_flag, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    if (rows <= 0 || rows > 8 || nres <= 0 || nres > 8 || dim > 4096) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[8];
    const int64_t tid64 = tid, stride = blockDim.x, total_n = (int64_t)rows * dim, n64 = total_n >> 2;
    uint64_t* mine64 = reinterpret_cast<uint64_t*>(shm_my_slot);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(shm_peer_slot);
    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(buf);
    for (int64_t base64 = 0; base64 < n64; base64 += stride * 2) {
        const int64_t i0 = base64 + tid64, i1 = i0 + stride;
        if (i0 < n64) __hip_atomic_store(mine64 + i0, src64[i0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (i1 < n64) __hip_atomic_store(mine64 + i1, src64[i1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const int tail = (int)(total_n & 3);
    const int64_t t0 = n64 << 2;
    if (tid < tail) __hip_atomic_store(shm_my_slot + t0 + tid, buf[t0 + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(retention_logit[tid]));
        if (out != nullptr) s_rf[tid] = sigmoid_f32(bf16_to_f32(read_logit[tid]));
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) shm_pair_barrier(shm_my_flag, shm_peer_flag);
    __syncthreads();
    float mixreg[16];
    for (int r = 0; r < rows; ++r) {
        const int64_t roff = (int64_t)r * dim, rowbase = (int64_t)r * nres * dim;
        float sum_sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c0 = (tid + k * 256) * 4;
            float u4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (c0 + 4 <= dim && ((roff + c0) & 3) == 0) {
                const int64_t idx64 = (roff + c0) >> 2;
                const uint64_t comb = bf16x4_add_w4(src64[idx64],
                    __hip_atomic_load(peer64 + idx64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
#pragma unroll
                for (int j = 0; j < 4; ++j) u4[j] = bf16_to_f32(static_cast<uint16_t>(comb >> (16 * j)));
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c0 + j;
                    if (c < dim) {
                        const uint16_t a = buf[roff + c];
                        const uint16_t b = __hip_atomic_load(shm_peer_slot + roff + c, __ATOMIC_RELAXED,
                                                             __HIP_MEMORY_SCOPE_SYSTEM);
                        u4[j] = bf16_to_f32(f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b)));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + j;
                if (c < dim) {
                    const int idx = k * 4 + j;
                    const float u = u4[j];
                    float acc = 0.0f;
#pragma unroll
                    for (int s = 0; s < 8; ++s) if (s < nres) {
                        float* p = streams + rowbase + (int64_t)s * dim + c;
                        const float val = p[0] * s_ret[s] + u * s_ww[s];
                        p[0] = val;
                        if (out != nullptr) acc += s_rf[s] * val;
                    }
                    if (out != nullptr) {
                        mixreg[idx] = bf16r(acc);
                        sum_sq += mixreg[idx] * mixreg[idx];
                    }
                }
            }
        }
        if (out != nullptr) {
            sum_sq = wave_reduce_sum(sum_sq);
            if (lane == 0) wred[warp] = sum_sq;
            __syncthreads();
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += wred[w];
            const float inv = rsqrtf(tot / (float)dim + eps);
            uint16_t* dst = out + (int64_t)r * dim;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (tid + k * 256) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c0 + j;
                    if (c < dim) dst[c] = f32_to_bf16_rn(mixreg[k * 4 + j] * inv * bf16_to_f32(norm_w[c]));
                }
            }
            __syncthreads();
        }
    }
}
__global__ void __launch_bounds__(256) tf_ml5_argmax_f32_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    int32_t rows, int32_t vocab_size, int32_t idx_offset) {
    const int rb = (int)blockIdx.x, row = (int)blockIdx.y;
    if (row >= rows || rb >= 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sv[8]; __shared__ int32_t si[8];
    const int64_t begin = (int64_t)vocab_size * rb / 64, end = (int64_t)vocab_size * (rb + 1) / 64;
    const float* lr = logits + (int64_t)row * vocab_size;
    float bv = -1e30f; int32_t bi = 0;
    for (int64_t i = begin + tid; i < end; i += 256) {
        const float v = lr[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off); const int32_t oi = __shfl_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float wv = sv[0]; int32_t wi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
        pvals[(int64_t)row * 64 + rb] = wv; pids[(int64_t)row * 64 + rb] = wi + idx_offset;
    }
}
__global__ void __launch_bounds__(64) tf_ml5_argmax_f32_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t rows, int32_t n_blocks) {
    const int row = (int)blockIdx.y;
    if (row >= rows || n_blocks <= 0) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sv[2]; __shared__ int32_t si[2];
    const int64_t base = (int64_t)row * 64;
    float bv = (tid < n_blocks) ? pvals[base + tid] : -1e30f;
    int32_t bi = (tid < n_blocks) ? pids[base + tid] : 0x7fffffff;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off); const int32_t oi = __shfl_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float wv = sv[0]; int32_t wi = si[0];
        if (sv[1] > wv || (sv[1] == wv && si[1] < wi)) { wv = sv[1]; wi = si[1]; }
        out_vals[row] = wv; out_ids[row] = wi;
    }
}
}  // extern "C"
