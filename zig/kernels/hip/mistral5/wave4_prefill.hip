// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 4 prefill HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {

using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;

__device__ __forceinline__ float wave_max_f32_w4(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint32_t sort_key_w4(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

constexpr int kGdpDvW4 = 64;
constexpr float kGdpL2EpsW4 = 1e-6f;

__device__ __forceinline__ void w4_gdp_norm_vec128(const uint16_t* __restrict__ src, float* dst, float extra_scale,
                                                   float* warp_red, int dv, int warp, int lane) {
    const float x0 = (dv < kGdpDvW4) ? bf16_to_f32(src[dv]) : 0.0f;
    const float x1 = (dv < kGdpDvW4) ? bf16_to_f32(src[dv + kGdpDvW4]) : 0.0f;
    const float wsq = wave_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0 && warp < 2) warp_red[warp] = wsq;
    __syncthreads();
    const float tot = warp_red[0] + warp_red[1];
    const float inv = rsqrtf(tot + kGdpL2EpsW4) * extra_scale;
    if (dv < kGdpDvW4) { dst[dv] = x0 * inv; dst[dv + kGdpDvW4] = x1 * inv; }
    __syncthreads();
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_i8_wmma_k12(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    ml5_mul24::dense_i8_wmma_k12_body(xq, x_scale, x_sum, T, stride_k, stride_nb, svh, y, y_dtype, rows, N, K);
}

__global__ void __launch_bounds__(512) tf_ml5_moe_bucket_sort(
    const int32_t* __restrict__ top_ids, const uint64_t* __restrict__ trellis_ptrs,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ active_experts,
    int32_t* __restrict__ n_active, int32_t total_pairs, int32_t num_experts) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_cur[512];
    if (tid < num_experts) s_cur[tid] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 512) {
        const int e = top_ids[p];
        if (e >= 0 && e < num_experts && trellis_ptrs[e] != 0) atomicAdd(&s_cur[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int32_t off = 0, na = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int32_t c = s_cur[e];
            s_cur[e] = off;
            expert_counts[e] = c;
            expert_offsets[e] = off;
            if (c > 0) active_experts[na++] = e;
            off += c;
        }
        *n_active = na;
    }
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 512) {
        const int e = top_ids[p];
        if (e >= 0 && e < num_experts && trellis_ptrs[e] != 0) {
            const int pos = atomicAdd(&s_cur[e], 1);
            sorted_pairs[pos] = p;
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_moe_rot_quant_i8(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ top_ids, const __half* __restrict__ suh,
    int8_t* __restrict__ xq, float* __restrict__ x_scale, float* __restrict__ x_sum,
    int32_t rows, int32_t topk, int32_t K, int32_t x_is_pair_indexed) {
    const int p = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int e = top_ids[p];
    const int nkb = K >> 7;
    int8_t* dst = xq + static_cast<int64_t>(p) * K;
    if (e < 0) {
        for (int c = tid; c < K; c += blockDim.x) dst[c] = 0;
        if (tid == 0) { x_scale[p] = 1.0f; x_sum[p] = 0.0f; }
        return;
    }
    const int xrow = x_is_pair_indexed ? p : (p / topk);
    const uint16_t* src = x + static_cast<int64_t>(xrow) * K;
    const __half* suh_row = (suh != nullptr) ? (suh + static_cast<int64_t>(e) * K) : nullptr;
    __shared__ float s_amax[8];
    __shared__ int32_t s_qsum[8];
    float amax = 0.0f;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        float v[4];
        load_bf16_4(src + col, v);
        if (suh_row != nullptr) {
            float sv[4];
            load_f16_4(suh_row + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * kHadScale));
    }
    amax = wave_max_f32_w4(amax);
    if (lane == 0) s_amax[wave] = amax;
    __syncthreads();
    float atot = s_amax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_amax[w]);
    const float scale = (atot > 0.0f) ? (atot * (1.0f / 127.0f)) : 0.0f;
    const float inv = (atot > 0.0f) ? (127.0f / atot) : 0.0f;
    int32_t qsum = 0;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        float v[4];
        load_bf16_4(src + col, v);
        if (suh_row != nullptr) {
            float sv[4];
            load_f16_4(suh_row + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
        const int q0 = __float2int_rn(v[0] * kHadScale * inv);
        const int q1 = __float2int_rn(v[1] * kHadScale * inv);
        const int q2 = __float2int_rn(v[2] * kHadScale * inv);
        const int q3 = __float2int_rn(v[3] * kHadScale * inv);
        qsum += (q0 + q1) + (q2 + q3);
        const uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
        *reinterpret_cast<uint32_t*>(dst + col) = packed;
    }
    qsum = wave_reduce_sum_i32(qsum);
    if (lane == 0) s_qsum[wave] = qsum;
    __syncthreads();
    if (tid == 0) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_qsum[w];
        x_scale[p] = scale;
        x_sum[p] = scale * static_cast<float>(tot);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w1_i8_wmma_k6(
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
    __shared__ float sh_epi[16 * 128];
    const int nkt = K_latent >> 4;
    const long long stride_k = static_cast<long long>(N_inter >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e];
        const int off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        for (int m0 = 0; m0 < cnt; m0 += 16) {
            i32x8 acc;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0;
            for (int kt = 0; kt < nkt; ++kt) {
                const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k + static_cast<long long>(wave) * TW;
                for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
                lds_fence();
                const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
                const int m = m0 + mr;
                i32x2 a = i32x2{0, 0};
                if (m < cnt) {
                    const int pair = sorted_pairs[off + m];
                    const uint2 raw = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(pair) * K_latent +
                                                                       kt * 16 + 8 * h);
                    a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
                }
                acc = wmma_i8(a, b, acc);
                __builtin_amdgcn_wave_barrier();
            }
            const int col = wave * 16 + (lane & 15);
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int m = m0 + 8 * h + rr;
                float val = 0.0f;
                if (m < cnt) {
                    const int pair = sorted_pairs[off + m];
                    val = fmaf(kMul24Scale * x_scale[pair], static_cast<float>(acc[rr]), kMul24Bias * x_sum[pair]);
                }
                sh_epi[(8 * h + rr) * 128 + col] = val;
            }
            __syncthreads();
            for (int rr = wave; rr < 16; rr += nwaves) {
                const int m = m0 + rr;
                if (m >= cnt) continue;
                const int pair = sorted_pairs[off + m];
                const int colb = nb * 128 + 4 * lane;
                float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                              sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[static_cast<long long>(e) * N_inter +
                                                                                colb + j]) : 1.0f;
                    const float xv = v[j] * kHadScale * sv;
                    out[static_cast<long long>(pair) * N_inter + colb + j] =
                        f32_to_bf16_rn(clamped_relu2(xv, clamp_scale, inv_clamp_scale));
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7(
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
    __shared__ float sh_epi[16 * 128];
    const int nkt = N_inter >> 4;
    const long long stride_k = static_cast<long long>(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
        const int e = active_experts[ai];
        const int cnt = expert_counts[e];
        const int off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        for (int m0 = 0; m0 < cnt; m0 += 16) {
            i32x8 acc;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0;
            for (int kt = 0; kt < nkt; ++kt) {
                const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k + static_cast<long long>(wave) * TW;
                for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
                lds_fence();
                const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
                const int m = m0 + mr;
                i32x2 a = i32x2{0, 0};
                if (m < cnt) {
                    const int pair = sorted_pairs[off + m];
                    const uint2 raw = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(pair) * N_inter +
                                                                       kt * 16 + 8 * h);
                    a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
                }
                acc = wmma_i8(a, b, acc);
                __builtin_amdgcn_wave_barrier();
            }
            const int col = wave * 16 + (lane & 15);
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int m = m0 + 8 * h + rr;
                float val = 0.0f;
                if (m < cnt) {
                    const int pair = sorted_pairs[off + m];
                    val = fmaf(kMul24Scale * x_scale[pair], static_cast<float>(acc[rr]), kMul24Bias * x_sum[pair]);
                }
                sh_epi[(8 * h + rr) * 128 + col] = val;
            }
            __syncthreads();
            for (int rr = wave; rr < 16; rr += nwaves) {
                const int m = m0 + rr;
                if (m >= cnt) continue;
                const int pair = sorted_pairs[off + m];
                const int colb = nb * 128 + 4 * lane;
                float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                              sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
                fwht128(v, lane);
                const float wt = top_weights[pair];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[static_cast<long long>(e) * K_latent +
                                                                                colb + j]) : 1.0f;
                    const float yv = v[j] * kHadScale * sv;
                    partial_f32[static_cast<long long>(pair) * K_latent + colb + j] = wt * yv;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_prefill_fp8_fast(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    __shared__ __align__(16) uint8_t sh_k[16 * 256];
    __shared__ __align__(16) uint8_t sh_v[16 * 256];
    __shared__ int32_t sh_pos[16];
    __shared__ float sh_ks[16], sh_vs[16];
    w4_sparse_mqa_fast_body(q, k_cache, k_scale, v_cache, v_scale, topk_indices, out, start_pos, rows, n_heads,
                            head_dim, topk, scale, sh_k, sh_v, sh_pos, sh_ks, sh_vs);
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_prefill_fp8_fast_ind(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, const int32_t* __restrict__ d_meta, int32_t rows, int32_t n_heads,
    int32_t head_dim, int32_t topk, float scale) {
    __shared__ __align__(16) uint8_t sh_k[16 * 256];
    __shared__ __align__(16) uint8_t sh_v[16 * 256];
    __shared__ int32_t sh_pos[16];
    __shared__ float sh_ks[16], sh_vs[16];
    w4_sparse_mqa_fast_body(q, k_cache, k_scale, v_cache, v_scale, topk_indices, out, d_meta[1], rows, n_heads,
                            head_dim, topk, scale, sh_k, sh_v, sh_pos, sh_ks, sh_vs);
}

__global__ void __launch_bounds__(256) tf_ml5_dsa_indexer_topk_fast(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, float* __restrict__ scores_buf, int32_t* __restrict__ topk_out,
    const int32_t* __restrict__ d_meta, int32_t start_pos, int32_t rows, int32_t score_stride, int32_t n_heads,
    int32_t idx_dim, int32_t topk, int32_t indirect) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;
    if (indirect != 0 && d_meta != nullptr && d_meta[3] > 0 && (start_pos + r) >= d_meta[3]) return;
    const int32_t tid = threadIdx.x;
    const int32_t pos_t = ((indirect != 0) ? (d_meta[1] + start_pos) : start_pos) + r;
    const int32_t seq_len = pos_t + 1;
    if (seq_len <= 0) return;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) {
        for (int32_t i = tid; i < topk; i += blockDim.x) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }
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
        for (int32_t i = tid; i < qn; i += blockDim.x) s_q[i] = bf16_to_f32(qr[i]);
        if (tid < n_heads) s_w[tid] = wr[tid];
    }
    for (int32_t b = tid; b < 1024; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const float ks = k_idx_scale[p];
        const uint8_t* kp = k_idx_cache + static_cast<int64_t>(p) * idx_dim;
        float total = 0.0f;
        if (fast_q) {
            float dots[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) dots[h] = 0.0f;
            for (int32_t d0 = 0; d0 < idx_dim; d0 += 16) {
                const uint4 kv = *reinterpret_cast<const uint4*>(kp + d0);
                const uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int32_t d = d0 + j;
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
            for (int32_t h = 0; h < n_heads; ++h) {
                float dot = 0.0f;
                const uint16_t* qh = qr + static_cast<int64_t>(h) * idx_dim;
                for (int32_t d = 0; d < idx_dim; ++d) {
                    dot = fmaf(bf16_to_f32(qh[d]), fp8_e4m3_to_f32(kp[d]) * ks, dot);
                }
                const float relu_dot = dot > 0.0f ? dot : 0.0f;
                total = fmaf(wr[h] * scale, relu_dot, total);
            }
        }
        const float safe_v = isnan(total) ? -1e30f : total;
        scores[p] = safe_v;
        const uint32_t key = sort_key_w4(__float_as_uint(safe_v));
        atomicAdd(&hist[key >> 22], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0, c1 = 0, gt1 = 0;
        for (int32_t b = 1023; b >= 0; --b) {
            if (cum + hist[b] >= static_cast<uint32_t>(topk)) {
                c1 = static_cast<uint32_t>(b);
                gt1 = cum;
                break;
            }
            cum += hist[b];
        }
        s_c1 = c1;
        s_gt1 = gt1;
    }
    __syncthreads();
    for (int32_t b = tid; b < 1024; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const uint32_t c1 = s_c1;
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const uint32_t key = sort_key_w4(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = s_gt1, c2 = 0;
        for (int32_t b = 1023; b >= 0; --b) {
            if (cum + hist[b] >= static_cast<uint32_t>(topk)) {
                c2 = static_cast<uint32_t>(b);
                break;
            }
            cum += hist[b];
        }
        s_cutoff20 = (c1 << 10) | c2;
        s_out_cnt = 0;
    }
    __syncthreads();
    const uint32_t cutoff20 = s_cutoff20;
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const uint32_t key = sort_key_w4(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const uint32_t key = sort_key_w4(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_bf16_gemm_wmma(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, void* __restrict__ y,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    w4_bf16_gemm_wmma_body(W, x, y, y_dtype, rows, N, K);
}

__global__ void __launch_bounds__(64) tf_ml5_gdp_prefill_vsplit8(
    float* __restrict__ s_mat, float* __restrict__ s_mat_snaps, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const float* __restrict__ g,
    const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ out, int32_t rows, int32_t n_heads,
    int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = (int)blockIdx.x, vt = (int)blockIdx.y;
    if (hd >= n_heads || vt >= 8) return;
    const int tid = threadIdx.x, warp = tid >> 5, nlane = tid & 31;
    const int dvl = tid & 7, dkp = tid >> 3, dv = vt * 8 + dvl, dk0 = dkp * 16;
    const bool valid = dv < v_dim;
    __shared__ float q_s[128], k_s[3 * 128], warp_red[2], s_red[8][8];
    const int64_t head_elems = (int64_t)qk_dim * v_dim, state_elems = (int64_t)n_heads * head_elems;
    float* S = s_mat + (int64_t)hd * head_elems;
    float s_reg[16];
    if (valid) {
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] = S[(int64_t)(dk0 + j) * v_dim + dv];
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] = 0.0f;
    }
    for (int32_t r = 0; r < rows; ++r) {
        const uint16_t* q_ptr = q + ((int64_t)r * n_heads + hd) * qk_dim;
        const uint16_t* k_base = k + ((int64_t)r * n_heads + hd) * n_h * qk_dim;
        const uint16_t* v_base = v + ((int64_t)r * n_heads + hd) * n_h * v_dim;
        const uint16_t* beta_base = beta_logit + ((int64_t)r * n_heads + hd) * n_h;
        w4_gdp_norm_vec128(q_ptr, q_s, kHadScale, warp_red, tid, warp, nlane);
        for (int32_t u = 0; u < n_h; ++u)
            w4_gdp_norm_vec128(k_base + (int64_t)u * qk_dim, k_s + u * 128, 1.0f, warp_red, tid, warp, nlane);
        const float decay = expf(g[(int64_t)r * n_heads + hd]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] *= decay;
        for (int32_t u = 0; u < n_h; ++u) {
            const float* ku = k_s + u * 128;
            float pred_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) pred_part = fmaf(s_reg[j], ku[dk0 + j], pred_part);
            s_red[dkp][dvl] = pred_part;
            __syncthreads();
            const float pred = ((s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl])) +
                               ((s_red[4][dvl] + s_red[5][dvl]) + (s_red[6][dvl] + s_red[7][dvl]));
            const float vu = valid ? bf16_to_f32(v_base[(int64_t)u * v_dim + dv]) : 0.0f;
            const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
            const float delta = bu * (vu - pred);
#pragma unroll
            for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(delta, ku[dk0 + j], s_reg[j]);
            __syncthreads();
        }
        float acc_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc_part = fmaf(s_reg[j], q_s[dk0 + j], acc_part);
        s_red[dkp][dvl] = acc_part;
        __syncthreads();
        const float acc = ((s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl])) +
                          ((s_red[4][dvl] + s_red[5][dvl]) + (s_red[6][dvl] + s_red[7][dvl]));
        if (valid) {
            if (dkp == 0) out[((int64_t)r * n_heads + hd) * v_dim + dv] = f32_to_bf16_rn(acc);
            if (s_mat_snaps != nullptr) {
                float* sn = s_mat_snaps + (int64_t)r * state_elems + (int64_t)hd * head_elems;
#pragma unroll
                for (int j = 0; j < 16; ++j) sn[(int64_t)(dk0 + j) * v_dim + dv] = s_reg[j];
            }
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int j = 0; j < 16; ++j) S[(int64_t)(dk0 + j) * v_dim + dv] = s_reg[j];
    }
}

}  // extern "C"
