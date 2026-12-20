// SPDX-License-Identifier: Apache-2.0 | Mistral 5 HIP GEMV, FP8 quantize, router top-k, MXFP4 MoE.
#include "common.hpp"

namespace {

__device__ __forceinline__ float dot_fp8_bf16_16(const uint4 wv, const uint4 xv0, const uint4 xv1) {
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const uint32_t w = ww[m >> 1] >> (8 * ((m & 1) * 2));
        const uint32_t x = xw[m];
        acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>(w & 0xffu)),
                   bf16_to_f32(static_cast<uint16_t>(x & 0xffffu)), acc);
        acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 8) & 0xffu)),
                   bf16_to_f32(static_cast<uint16_t>(x >> 16)), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_bf16_8(const uint4 wv, const uint4 xv) {
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t w = ww[m];
        const uint32_t x = xw[m];
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w & 0xffffu)),
                   bf16_to_f32(static_cast<uint16_t>(x & 0xffffu)), acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w >> 16)),
                   bf16_to_f32(static_cast<uint16_t>(x >> 16)), acc);
    }
    return acc;
}

template <bool F32OUT>
__device__ __forceinline__ void fp8_gemv_body(const uint8_t* __restrict__ W, const float* __restrict__ scales,
                                              const uint16_t* __restrict__ x, void* __restrict__ y,
                                              int32_t rows, int32_t N, int32_t K) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int total_x = static_cast<int>(gridDim.x) * warps;
    const int k16 = K >> 4;
    for (int batch_row = static_cast<int>(blockIdx.y); batch_row < rows; batch_row += static_cast<int>(gridDim.y)) {
        const uint16_t* xrow = x + static_cast<int64_t>(batch_row) * K;
        for (int row = static_cast<int>(blockIdx.x) * warps + warp_id; row < N; row += total_x) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);
            const uint4* x_vec = reinterpret_cast<const uint4*>(xrow);
            float acc = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                const uint4 wv = w_row[i];
                const uint4 xv0 = x_vec[i << 1];
                const uint4 xv1 = x_vec[(i << 1) + 1];
                acc += dot_fp8_bf16_16(wv, xv0, xv1);
            }
            acc = wave_reduce_sum(acc);
            if (lane == 0) {
                const float val = acc * __ldg(scales + row);
                const int64_t oidx = static_cast<int64_t>(batch_row) * N + row;
                if constexpr (F32OUT) {
                    static_cast<float*>(y)[oidx] = val;
                } else {
                    static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(val);
                }
            }
        }
    }
}

template <bool F32OUT>
__device__ __forceinline__ void bf16_gemv_body(const uint16_t* __restrict__ W, const uint16_t* __restrict__ x,
                                               void* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int total_x = static_cast<int>(gridDim.x) * warps;
    const int k8 = K >> 3;
    for (int batch_row = static_cast<int>(blockIdx.y); batch_row < rows; batch_row += static_cast<int>(gridDim.y)) {
        const uint16_t* xrow = x + static_cast<int64_t>(batch_row) * K;
        for (int row = static_cast<int>(blockIdx.x) * warps + warp_id; row < N; row += total_x) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);
            const uint4* x_vec = reinterpret_cast<const uint4*>(xrow);
            float acc = 0.0f;
            for (int i = lane; i < k8; i += 32) {
                const uint4 wv = w_row[i];
                const uint4 xv = x_vec[i];
                acc += dot_bf16_8(wv, xv);
            }
            acc = wave_reduce_sum(acc);
            if (lane == 0) {
                const int64_t oidx = static_cast<int64_t>(batch_row) * N + row;
                if constexpr (F32OUT) {
                    static_cast<float*>(y)[oidx] = acc;
                } else {
                    static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc);
                }
            }
        }
    }
}

template <bool F32OUT>
__device__ __forceinline__ void i8w32_gemv_body(const int8_t* __restrict__ W, const __half* __restrict__ scales,
                                                 const uint16_t* __restrict__ x, void* __restrict__ y,
                                                 int32_t rows, int32_t N, int32_t K) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int total_x = static_cast<int>(gridDim.x) * warps;
    const int ngroups = K >> 5;
    const int sub = lane >> 3;
    const int b4 = lane & 7;
    for (int batch_row = static_cast<int>(blockIdx.y); batch_row < rows; batch_row += static_cast<int>(gridDim.y)) {
        const uint16_t* xrow = x + static_cast<int64_t>(batch_row) * K;
        for (int row = static_cast<int>(blockIdx.x) * warps + warp_id; row < N; row += total_x) {
            const uint8_t* wrow = reinterpret_cast<const uint8_t*>(W + static_cast<int64_t>(row) * K);
            const __half* srow = scales + static_cast<int64_t>(row) * ngroups;
            float acc = 0.0f;
            for (int g = sub; g < ngroups; g += 4) {
                const int off = g * 32 + b4 * 4;
                const uint32_t wv = *reinterpret_cast<const uint32_t*>(wrow + off);
                const uint2 xv = *reinterpret_cast<const uint2*>(xrow + off);
                const float sc = __half2float(__ldg(srow + g));
                float d = fmaf(static_cast<float>(static_cast<int8_t>(wv & 0xffu)),
                               bf16_to_f32(static_cast<uint16_t>(xv.x & 0xffffu)), 0.0f);
                d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xffu)),
                         bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)), d);
                d = fmaf(static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xffu)),
                         bf16_to_f32(static_cast<uint16_t>(xv.y & 0xffffu)), d);
                d = fmaf(static_cast<float>(static_cast<int8_t>(wv >> 24)),
                         bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)), d);
                acc = fmaf(sc, d, acc);
            }
            acc = wave_reduce_sum(acc);
            if (lane == 0) {
                const int64_t oidx = static_cast<int64_t>(batch_row) * N + row;
                if constexpr (F32OUT) {
                    static_cast<float*>(y)[oidx] = acc;
                } else {
                    static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc);
                }
            }
        }
    }
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_ml5_quantize_bf16_to_fp8(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ row_scales,
    int32_t N, int32_t K) {
    const int32_t row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smax[256];
    const int tid = threadIdx.x;
    const uint16_t* srow = src + (int64_t)row * K;
    uint8_t* drow = dst + (int64_t)row * K;
    float amax = 0.0f;
    for (int32_t k = tid; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(bf16_to_f32(srow[k])));
    smax[tid] = amax;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float scale = (smax[0] > 0.0f) ? (smax[0] / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (tid == 0) row_scales[row] = scale;
    for (int32_t k = tid; k < K; k += blockDim.x) {
        float v = bf16_to_f32(srow[k]) * inv_scale;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        drow[k] = f32_to_fp8_e4m3(v);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_fp8_gemv(
    const uint8_t* __restrict__ W, const float* __restrict__ row_scales,
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    fp8_gemv_body<false>(W, row_scales, x, y, rows, N, K);
}

__global__ void __launch_bounds__(256) tf_ml5_fp8_gemv_f32out(
    const uint8_t* __restrict__ W, const float* __restrict__ row_scales,
    const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    fp8_gemv_body<true>(W, row_scales, x, y, rows, N, K);
}

__global__ void __launch_bounds__(256) tf_ml5_bf16_gemv(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    bf16_gemv_body<false>(W, x, y, rows, N, K);
}

__global__ void __launch_bounds__(256) tf_ml5_bf16_gemv_f32out(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    bf16_gemv_body<true>(W, x, y, rows, N, K);
}

__global__ void __launch_bounds__(256) tf_ml5_i8w32_gemv(
    const int8_t* __restrict__ W, const __half* __restrict__ scales, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    i8w32_gemv_body<false>(W, scales, x, y, rows, N, K);
}

__global__ void __launch_bounds__(256) tf_ml5_i8w32_gemv_f32out(
    const int8_t* __restrict__ W, const __half* __restrict__ scales, const uint16_t* __restrict__ x,
    float* __restrict__ y, int32_t rows, int32_t N, int32_t K) {
    i8w32_gemv_body<true>(W, scales, x, y, rows, N, K);
}

__global__ void __launch_bounds__(32) tf_ml5_router_topk(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    int32_t rows, int32_t E, int32_t topk, float routed_scale, int32_t bias_on_logits) {
    if (threadIdx.x >= 32 || topk <= 0 || topk > 16) return;
    const int lane = static_cast<int>(threadIdx.x);
    __shared__ float s_top[16];
    for (int32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* lr = logits + (int64_t)row * E;
        if (E > 512) {
            if (lane != 0) continue;
            int32_t ids[16];
            float raw_s[16];
            float keys[16];
            for (int32_t k = 0; k < topk; ++k) {
                ids[k] = -1;
                raw_s[k] = 0.0f;
                keys[k] = -1e30f;
            }
            for (int32_t e = 0; e < E; ++e) {
                const float lg = lr[e];
                const float s = sigmoid_f32(lg);
                const float b = (bias != nullptr) ? bias[e] : 0.0f;
                const float key = (bias_on_logits != 0) ? (lg + b) : (s + b);
                if (key > keys[topk - 1]) {
                    int32_t pos = topk - 1;
                    while (pos > 0 && key > keys[pos - 1]) {
                        keys[pos] = keys[pos - 1];
                        raw_s[pos] = raw_s[pos - 1];
                        ids[pos] = ids[pos - 1];
                        --pos;
                    }
                    keys[pos] = key;
                    raw_s[pos] = s;
                    ids[pos] = e;
                }
            }
            float denom = 0.0f;
            for (int32_t k = 0; k < topk; ++k) denom += raw_s[k];
            const float inv = denom > 0.0f ? (routed_scale / denom) : 0.0f;
            for (int32_t k = 0; k < topk; ++k) {
                top_ids[(int64_t)row * topk + k] = ids[k];
                top_weights[(int64_t)row * topk + k] = raw_s[k] * inv;
            }
            continue;
        }
        float keys[16];
        float raw_s[16];
        int32_t eids[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            keys[j] = -1e30f;
            raw_s[j] = 0.0f;
            eids[j] = -1;
        }
        int32_t ns = 0;
        for (int32_t e = lane, j = 0; e < E; e += 32, ++j) {
            const float lg = lr[e];
            const float s = sigmoid_f32(lg);
            const float b = (bias != nullptr) ? bias[e] : 0.0f;
            keys[j] = (bias_on_logits != 0) ? (lg + b) : (s + b);
            raw_s[j] = s;
            eids[j] = e;
            ns = j + 1;
        }
        float denom = 0.0f;
        for (int32_t r = 0; r < topk; ++r) {
            float bk = -1e30f;
            int32_t be = 0x7fffffff;
            float bs = 0.0f;
            for (int32_t j = 0; j < ns; ++j) {
                if (keys[j] > -1e30f && (keys[j] > bk || (keys[j] == bk && eids[j] < be))) {
                    bk = keys[j];
                    be = eids[j];
                    bs = raw_s[j];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ok = __shfl_xor(bk, off);
                const int32_t oe = __shfl_xor(be, off);
                const float os = __shfl_xor(bs, off);
                if (ok > bk || (ok == bk && oe < be)) {
                    bk = ok;
                    be = oe;
                    bs = os;
                }
            }
            if (be != 0x7fffffff) {
                for (int32_t j = 0; j < ns; ++j) {
                    if (eids[j] == be) keys[j] = -1e30f;
                }
            }
            if (lane == 0) {
                top_ids[(int64_t)row * topk + r] = (be == 0x7fffffff) ? -1 : be;
                s_top[r] = bs;
                denom += bs;
            }
        }
        if (lane == 0) {
            const float inv = denom > 0.0f ? (routed_scale / denom) : 0.0f;
            for (int32_t r = 0; r < topk; ++r) top_weights[(int64_t)row * topk + r] = s_top[r] * inv;
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_mxfp4_moe_w1_relu2(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales, const int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ local_map, uint16_t* __restrict__ inter,
    int32_t rows, int32_t topk, int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int total_x = static_cast<int>(gridDim.x) * warps;
    const int n_blocks = K >> 5;
    const int sub_blk = lane >> 4;
    const int byte_in_blk = lane & 15;
    for (int pair = static_cast<int>(blockIdx.y); pair < rows * topk; pair += static_cast<int>(gridDim.y)) {
        const int batch_row = pair / topk;
        int e = top_ids[pair];
        if (e < 0) continue;
        if (local_map != nullptr) {
            e = local_map[e];
            if (e < 0) continue;
        }
        const uint32_t* x2 = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(batch_row) * K);
        for (int row = static_cast<int>(blockIdx.x) * warps + warp_id; row < N; row += total_x) {
            const int64_t row_idx = static_cast<int64_t>(e) * N + row;
            const uint8_t* codes = w1_codes + row_idx * (K >> 1);
            const uint8_t* scales = w1_scales + row_idx * n_blocks;
            float acc = 0.0f;
            for (int32_t b = sub_blk; b < n_blocks; b += 2) {
                const float sc = e8m0_to_f32(__ldg(scales + b));
                const uint8_t packed = __ldg(codes + b * 16 + byte_in_blk);
                const uint32_t xv = __ldg(x2 + b * 16 + byte_in_blk);
                acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, bf16_to_f32(static_cast<uint16_t>(xv & 0xffffu)), acc);
                acc = fmaf(fp4_e2m1(packed >> 4) * sc, bf16_to_f32(static_cast<uint16_t>(xv >> 16)), acc);
            }
            acc = wave_reduce_sum(acc);
            if (lane == 0) {
                const float act = clamped_relu2(acc, clamp_scale, inv_clamp_scale);
                inter[static_cast<int64_t>(pair) * N + row] = f32_to_bf16_rn(act);
            }
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_mxfp4_moe_w2_accum(
    const uint16_t* __restrict__ inter, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, const int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ local_map, const float* __restrict__ top_weights,
    uint16_t* __restrict__ out, int32_t rows, int32_t topk, int32_t N, int32_t K) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int total_x = static_cast<int>(gridDim.x) * warps;
    const int n_blocks = K >> 5;
    const int sub_blk = lane >> 4;
    const int byte_in_blk = lane & 15;
    for (int batch_row = static_cast<int>(blockIdx.y); batch_row < rows; batch_row += static_cast<int>(gridDim.y)) {
        for (int row = static_cast<int>(blockIdx.x) * warps + warp_id; row < N; row += total_x) {
            float total = 0.0f;
            for (int32_t slot = 0; slot < topk; ++slot) {
                const int32_t pair = batch_row * topk + slot;
                int e = top_ids[pair];
                if (e < 0) continue;
                if (local_map != nullptr) {
                    e = local_map[e];
                    if (e < 0) continue;
                }
                const float wt = top_weights[pair];
                const int64_t row_idx = static_cast<int64_t>(e) * N + row;
                const uint8_t* codes = w2_codes + row_idx * (K >> 1);
                const uint8_t* scales = w2_scales + row_idx * n_blocks;
                const uint32_t* xs2 = reinterpret_cast<const uint32_t*>(inter + static_cast<int64_t>(pair) * K);
                float acc = 0.0f;
                for (int32_t b = sub_blk; b < n_blocks; b += 2) {
                    const float sc = e8m0_to_f32(__ldg(scales + b));
                    const uint8_t packed = __ldg(codes + b * 16 + byte_in_blk);
                    const uint32_t xv = __ldg(xs2 + b * 16 + byte_in_blk);
                    acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, bf16_to_f32(static_cast<uint16_t>(xv & 0xffffu)), acc);
                    acc = fmaf(fp4_e2m1(packed >> 4) * sc, bf16_to_f32(static_cast<uint16_t>(xv >> 16)), acc);
                }
                acc = wave_reduce_sum(acc);
                if (lane == 0) total = fmaf(wt, acc, total);
            }
            if (lane == 0) out[static_cast<int64_t>(batch_row) * N + row] = f32_to_bf16_rn(total);
        }
    }
}

}  // extern "C"
