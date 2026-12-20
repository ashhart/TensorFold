// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 6 prefill GEMM, MoE and FP8 pack/add kernels.
#include "exl3_mul24_common.hpp"

namespace {

using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;

__device__ __forceinline__ float w6_wave_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

}  // namespace

extern "C" {

// 8 M-tiles (128 rows) per weight decode, shared sh_x[128][16], grid (N/128, ceil(rows/128), 1).
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_i8_wmma_k12_v2(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    constexpr int K2 = 12, TW = 4 * K2;
    const int nb = blockIdx.x, mbase = blockIdx.y * 128;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ __align__(16) int8_t sh_x[2][128][16];
    __shared__ float sh_epi[16 * 128];
    const uint32_t* Tb = T + static_cast<int64_t>(nb) * stride_nb;
    const int nkt = K >> 4;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    i32x8 acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = 0;
    auto load_x = [&](int kt, int buf) {
        const int row = threadIdx.x >> 1, half = threadIdx.x & 1;
        uint2 v = make_uint2(0u, 0u);
        if (mbase + row < rows) {
            v = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(mbase + row) * K + kt * 16 + 8 * half);
        }
        *reinterpret_cast<uint2*>(&sh_x[buf][row][8 * half]) = v;
    };
    if (nkt > 0) load_x(0, 0);
    __syncthreads();
    for (int kt = 0; kt < nkt; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nkt) load_x(kt + 1, buf ^ 1);
        const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
        for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
        lds_fence();
        const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sh_x[buf][m * 16 + mr][8 * h]);
            const i32x2 a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
            acc[m] = wmma_i8(a, b, acc[m]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int m0 = mbase + m * 16;
        if (m0 >= rows) break;
        const int col = wave * 16 + (lane & 15);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            float val = 0.0f;
            if (row < rows) {
                val = fmaf(kMul24Scale * x_scale[row], static_cast<float>(acc[m][rr]), kMul24Bias * x_sum[row]);
            }
            sh_epi[(8 * h + rr) * 128 + col] = val;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += nwaves) {
            const int row = m0 + rr;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                          sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv = (svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f;
                v[j] = v[j] * kHadScale * sv;
            }
            store_out4(y, y_dtype, static_cast<int64_t>(row) * N + colb, v);
        }
        __syncthreads();
    }
}

// W1: 4 M-tiles (64 rows) per weight decode, cached sh_pairs[64], shared sh_x[64][16] double buffer.
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w1_i8_wmma_k6_v2(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, uint16_t* __restrict__ out, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int nb = static_cast<int>(blockIdx.x);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    const int na = *n_active;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ __align__(16) int8_t sh_x[2][64][16];
    __shared__ int32_t sh_pairs[64];
    __shared__ float sh_epi[16 * 128];
    const int nkt = K_latent >> 4;
    const int64_t stride_k = static_cast<int64_t>(N_inter >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e];
        const int off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<int64_t>(nb * 8) * TW;
        for (int m0 = 0; m0 < cnt; m0 += 64) {
            if (threadIdx.x < 64) {
                const int m = m0 + static_cast<int>(threadIdx.x);
                sh_pairs[threadIdx.x] = (m < cnt) ? sorted_pairs[off + m] : -1;
            }
            __syncthreads();
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][i] = 0;
            auto load_x = [&](int kt, int buf) {
                if (threadIdx.x >= 128) return;
                const int row = threadIdx.x >> 1, half = threadIdx.x & 1;
                uint2 v = make_uint2(0u, 0u);
                const int pair = sh_pairs[row];
                if (pair >= 0) {
                    v = *reinterpret_cast<const uint2*>(
                        xq + static_cast<size_t>(pair) * K_latent + kt * 16 + 8 * half);
                }
                *reinterpret_cast<uint2*>(&sh_x[buf][row][8 * half]) = v;
            };
            if (nkt > 0) load_x(0, 0);
            __syncthreads();
            for (int kt = 0; kt < nkt; ++kt) {
                const int buf = kt & 1;
                if (kt + 1 < nkt) load_x(kt + 1, buf ^ 1);
                const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
                lds_fence();
                const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(&sh_x[buf][m * 16 + mr][8 * h]);
                    const i32x2 a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
                    acc[m] = wmma_i8(a, b, acc[m]);
                }
                __syncthreads();
            }
            for (int m = 0; m < 4; ++m) {
                const int ml = m * 16;
                if (m0 + ml >= cnt) break;
                const int col = wave * 16 + (lane & 15);
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int rl = ml + 8 * h + rr;
                    const int pair = sh_pairs[rl];
                    float val = 0.0f;
                    if (pair >= 0) {
                        val = fmaf(kMul24Scale * x_scale[pair], static_cast<float>(acc[m][rr]),
                                   kMul24Bias * x_sum[pair]);
                    }
                    sh_epi[(8 * h + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += nwaves) {
                    const int mlr = ml + rr;
                    if (m0 + mlr >= cnt) continue;
                    const int pair = sh_pairs[mlr];
                    const int colb = nb * 128 + 4 * lane;
                    float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                                  sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w1_svh != nullptr)
                            ? __half2float(w1_svh[static_cast<long long>(e) * N_inter + colb + j]) : 1.0f;
                        const float xv = v[j] * kHadScale * sv;
                        out[static_cast<long long>(pair) * N_inter + colb + j] =
                            f32_to_bf16_rn(clamped_relu2(xv, clamp_scale, inv_clamp_scale));
                    }
                }
                __syncthreads();
            }
        }
    }
}

// W2: 4 M-tiles (64 rows) per weight decode, cached sh_pairs[64], shared sh_x[64][16] double buffer.
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7_v2(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int nb = static_cast<int>(blockIdx.x);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    const int na = *n_active;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ __align__(16) int8_t sh_x[2][64][16];
    __shared__ int32_t sh_pairs[64];
    __shared__ float sh_epi[16 * 128];
    const int nkt = N_inter >> 4;
    const int64_t stride_k = static_cast<int64_t>(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e];
        const int off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<int64_t>(nb * 8) * TW;
        for (int m0 = 0; m0 < cnt; m0 += 64) {
            if (threadIdx.x < 64) {
                const int m = m0 + static_cast<int>(threadIdx.x);
                sh_pairs[threadIdx.x] = (m < cnt) ? sorted_pairs[off + m] : -1;
            }
            __syncthreads();
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][i] = 0;
            auto load_x = [&](int kt, int buf) {
                if (threadIdx.x >= 128) return;
                const int row = threadIdx.x >> 1, half = threadIdx.x & 1;
                uint2 v = make_uint2(0u, 0u);
                const int pair = sh_pairs[row];
                if (pair >= 0) {
                    v = *reinterpret_cast<const uint2*>(
                        xq + static_cast<size_t>(pair) * N_inter + kt * 16 + 8 * half);
                }
                *reinterpret_cast<uint2*>(&sh_x[buf][row][8 * half]) = v;
            };
            if (nkt > 0) load_x(0, 0);
            __syncthreads();
            for (int kt = 0; kt < nkt; ++kt) {
                const int buf = kt & 1;
                if (kt + 1 < nkt) load_x(kt + 1, buf ^ 1);
                const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
                lds_fence();
                const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(&sh_x[buf][m * 16 + mr][8 * h]);
                    const i32x2 a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
                    acc[m] = wmma_i8(a, b, acc[m]);
                }
                __syncthreads();
            }
            for (int m = 0; m < 4; ++m) {
                const int ml = m * 16;
                if (m0 + ml >= cnt) break;
                const int col = wave * 16 + (lane & 15);
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int rl = ml + 8 * h + rr;
                    const int pair = sh_pairs[rl];
                    float val = 0.0f;
                    if (pair >= 0) {
                        val = fmaf(kMul24Scale * x_scale[pair], static_cast<float>(acc[m][rr]),
                                   kMul24Bias * x_sum[pair]);
                    }
                    sh_epi[(8 * h + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += nwaves) {
                    const int mlr = ml + rr;
                    if (m0 + mlr >= cnt) continue;
                    const int pair = sh_pairs[mlr];
                    const int colb = nb * 128 + 4 * lane;
                    float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                                  sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
                    const float wt = top_weights[pair];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w2_svh != nullptr)
                            ? __half2float(w2_svh[static_cast<long long>(e) * K_latent + colb + j]) : 1.0f;
                        const float yv = v[j] * kHadScale * sv;
                        partial_f32[static_cast<long long>(pair) * K_latent + colb + j] = wt * yv;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Packs [rows, cols] bf16 into [fp8 bytes | pad to 16B | float row_scales].
__global__ void __launch_bounds__(256) tf_ml5_bf16_to_fp8_pack(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ dst_pack, int32_t rows, int32_t cols) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint16_t* rowp = src + static_cast<int64_t>(r) * cols;
    float amax = 0.0f;
    for (int c = tid; c < cols; c += 256) amax = fmaxf(amax, fabsf(bf16_to_f32(rowp[c])));
    amax = w6_wave_max_f32(amax);
    __shared__ float s_amax[8];
    if (lane == 0) s_amax[wave] = amax;
    __syncthreads();
    float tot = s_amax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) tot = fmaxf(tot, s_amax[w]);
    const float scale = tot / 448.0f;
    const float inv = (tot > 0.0f) ? (448.0f / tot) : 0.0f;
    uint8_t* dst = dst_pack + static_cast<int64_t>(r) * cols;
    if ((cols & 3) == 0) {
        const int c4 = cols >> 2;
        for (int i = tid; i < c4; i += 256) {
            const uint2 raw = *reinterpret_cast<const uint2*>(rowp + 4 * i);
            const float v0 = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xffffu)) * inv;
            const float v1 = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)) * inv;
            const float v2 = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xffffu)) * inv;
            const float v3 = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)) * inv;
            const uint32_t pk = static_cast<uint32_t>(f32_to_fp8_e4m3(v0)) |
                                (static_cast<uint32_t>(f32_to_fp8_e4m3(v1)) << 8) |
                                (static_cast<uint32_t>(f32_to_fp8_e4m3(v2)) << 16) |
                                (static_cast<uint32_t>(f32_to_fp8_e4m3(v3)) << 24);
            *reinterpret_cast<uint32_t*>(dst + 4 * i) = pk;
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            dst[c] = f32_to_fp8_e4m3(bf16_to_f32(rowp[c]) * inv);
        }
    }
    if (tid == 0) {
        const int64_t aligned = (static_cast<int64_t>(rows) * cols + 15) & ~15LL;
        reinterpret_cast<float*>(dst_pack + aligned)[r] = scale;
    }
}

// Adds dequantized peer fp8 pack into local bf16 buffer in place.
__global__ void __launch_bounds__(256) tf_ml5_fp8_peer_add_bf16(
    uint16_t* __restrict__ local_bf16, const uint8_t* __restrict__ peer_pack, int32_t rows, int32_t cols) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float sh_lut[256];
    sh_lut[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    const int64_t aligned = (static_cast<int64_t>(rows) * cols + 15) & ~15LL;
    const float scale = reinterpret_cast<const float*>(peer_pack + aligned)[r];
    __syncthreads();
    uint16_t* dst = local_bf16 + static_cast<int64_t>(r) * cols;
    const uint8_t* peer = peer_pack + static_cast<int64_t>(r) * cols;
    if ((cols & 15) == 0) {
        const int n16 = cols >> 4;
        for (int i = tid; i < n16; i += 256) {
            const uint4 pv = *reinterpret_cast<const uint4*>(peer + 16 * i);
            const uint4 d0 = *reinterpret_cast<const uint4*>(dst + 16 * i);
            const uint4 d1 = *reinterpret_cast<const uint4*>(dst + 16 * i + 8);
            const uint32_t pw[4] = {pv.x, pv.y, pv.z, pv.w};
            const uint32_t dw[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
            uint32_t ow[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t e_lo = (pw[j >> 1] >> (8 * (2 * j & 3))) & 0xffu;
                const uint32_t e_hi = (pw[j >> 1] >> (8 * ((2 * j + 1) & 3))) & 0xffu;
                const float f0 = bf16_to_f32(static_cast<uint16_t>(dw[j] & 0xffffu)) + sh_lut[e_lo] * scale;
                const float f1 = bf16_to_f32(static_cast<uint16_t>(dw[j] >> 16)) + sh_lut[e_hi] * scale;
                ow[j] = static_cast<uint32_t>(f32_to_bf16_rn(f0)) |
                        (static_cast<uint32_t>(f32_to_bf16_rn(f1)) << 16);
            }
            *reinterpret_cast<uint4*>(dst + 16 * i) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            *reinterpret_cast<uint4*>(dst + 16 * i + 8) = make_uint4(ow[4], ow[5], ow[6], ow[7]);
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            dst[c] = f32_to_bf16_rn(bf16_to_f32(dst[c]) + sh_lut[peer[c]] * scale);
        }
    }
}

}  // extern "C"
