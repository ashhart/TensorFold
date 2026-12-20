// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 3 HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {

__device__ __forceinline__ float dot_bf16_8_w3(const uint4 wv, const uint4 xv) {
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

__device__ __forceinline__ uint64_t bf16x4_add_w3(uint64_t a, uint64_t b) {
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

__device__ __forceinline__ void block_amax3(float a, float b, float c, float* sa, float* sb, float* sc) {
    const int tid = threadIdx.x;
    sa[tid] = a;
    sb[tid] = b;
    sc[tid] = c;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sa[tid] = fmaxf(sa[tid], sa[tid + s]);
            sb[tid] = fmaxf(sb[tid], sb[tid + s]);
            sc[tid] = fmaxf(sc[tid], sc[tid + s]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void quant_scale(float amax, float& scale) {
    scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
}

__device__ __forceinline__ void kv_write_body(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                              const uint16_t* __restrict__ k_idx, uint8_t* __restrict__ k_cache,
                                              float* __restrict__ k_scale, uint8_t* __restrict__ v_cache,
                                              float* __restrict__ v_scale, uint8_t* __restrict__ k_idx_cache,
                                              float* __restrict__ k_idx_scale, int64_t pos, int32_t head_dim,
                                              int32_t idx_dim, float* sk, float* sv, float* si) {
    const int32_t tid = threadIdx.x;
    const bool do_idx = (k_idx != nullptr && k_idx_cache != nullptr && k_idx_scale != nullptr);
    const float kv = (tid < head_dim) ? bf16_to_f32(k[tid]) : 0.0f;
    const float vv = (tid < head_dim) ? bf16_to_f32(v[tid]) : 0.0f;
    const float iv = (do_idx && tid < idx_dim) ? bf16_to_f32(k_idx[tid]) : 0.0f;
    block_amax3(fabsf(kv), fabsf(vv), fabsf(iv), sk, sv, si);
    float ks, vs, is;
    quant_scale(sk[0], ks);
    quant_scale(sv[0], vs);
    quant_scale(si[0], is);
    if (tid == 0) {
        k_scale[pos] = ks;
        v_scale[pos] = vs;
        if (do_idx) k_idx_scale[pos] = is;
    }
    if (tid < head_dim) {
        const float qk = fminf(fmaxf(kv / ks, -448.0f), 448.0f);
        const float qv = fminf(fmaxf(vv / vs, -448.0f), 448.0f);
        k_cache[pos * head_dim + tid] = f32_to_fp8_e4m3(qk);
        v_cache[pos * head_dim + tid] = f32_to_fp8_e4m3(qv);
    }
    if (do_idx && tid < idx_dim) {
        const float qi = fminf(fmaxf(iv / is, -448.0f), 448.0f);
        k_idx_cache[pos * idx_dim + tid] = f32_to_fp8_e4m3(qi);
    }
}

__device__ __forceinline__ uint32_t sort_key_w3(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float tree_sum_w3(float v, int d, float* red) {
    red[d] = v;
    __syncthreads();
    for (int s = static_cast<int>(blockDim.x >> 1); s > 0; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    return red[0];
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_dot2_k12(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, float* __restrict__ partial_f32, int32_t rows, int32_t N, int32_t K,
    int32_t split_k) {
    (void)rows;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 4) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int total = (N >> 7) * split_k;
    __shared__ __align__(16) uint32_t sh_stage[4][512];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        ml5_mul24::dense_dot2_mul24_single_k2<12>(xh, T, stride_k, stride_nb, svh, partial_f32, N, K, split_k, item,
                                                 lane, sh_stage[wave], sh_red[wave]);
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_dense_dot2_mr4_k12(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, float* __restrict__ partial_f32, int32_t rows, int32_t N, int32_t K,
    int32_t split_k) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 4) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int total = (N >> 7) * split_k;
    __shared__ __align__(16) uint32_t sh_stage[4][512];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        ml5_mul24::dense_dot2_mul24_mr_k2<12>(xh, T, stride_k, stride_nb, svh, partial_f32, rows, N, K, split_k, item,
                                             lane, sh_stage[wave], sh_red[wave]);
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w1_relu2_k6(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const int32_t* __restrict__ top_ids, uint16_t* __restrict__ out, int32_t rows, int32_t topk, int32_t N_inter,
    int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 4) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int nblk = N_inter >> 7;
    const int total = rows * topk * nblk;
    __shared__ __align__(16) uint32_t sh_stage[4][512];
    __shared__ float sh_red[4][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int p = item / nblk;
        const int nb = item - p * nblk;
        const int e = top_ids[p];
        if (e < 0 || w1_trellis_ptrs[e] == 0) {
            const long long zb = static_cast<long long>(p) * N_inter + nb * 128 + 4 * lane;
            out[zb] = 0; out[zb + 1] = 0; out[zb + 2] = 0; out[zb + 3] = 0;
            continue;
        }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        ml5_mul24::w1_mul24_relu2_k2<6>(x_rot, T, w1_svh, e, p, nb, N_inter, K_latent, clamp_scale,
                                        inv_clamp_scale, out, lane, sh_stage[wave], sh_red[wave]);
    }
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_mul24_moe_w2_prerot_split_k7(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32, const uint64_t* __restrict__ w2_trellis_ptrs,
    const __half* __restrict__ w2_svh, const int32_t* __restrict__ top_ids, const float* __restrict__ top_weights,
    int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter, int32_t split_k) {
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
        if (e < 0 || w2_trellis_ptrs[e] == 0) {
            *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            continue;
        }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        const __half* inter_p = inter_rot + static_cast<long long>(p) * N_inter;
        const __half* svh_row = (w2_svh != nullptr) ? (w2_svh + static_cast<long long>(e) * K_latent) : nullptr;
        const float wt = top_weights[p];
        const int kb_begin = ((N_inter >> 7) * ks) / split_k, kb_end = ((N_inter >> 7) * (ks + 1)) / split_k;
        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ml5_mul24::w2_prerot_mul24_k2<7>(inter_p, svh_row, T, nb, K_latent, wt, kb_begin, kb_end, lane,
                                         sh_stage[wave], sh_red[wave], acc4);
        *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{acc4[0], acc4[1], acc4[2], acc4[3]};
    }
}

__global__ void __launch_bounds__(256) tf_ml5_shm_allreduce_bf16_graph(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ shm_my_slot, const uint16_t* __restrict__ shm_peer_slot,
    uint32_t* __restrict__ shm_my_flag, const uint32_t* __restrict__ shm_peer_flag, int64_t n) {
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
        const uint32_t prev = __hip_atomic_load(shm_my_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t next_seq = prev + 1u;
        __hip_atomic_store(shm_my_flag, next_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (static_cast<int32_t>(__hip_atomic_load(shm_peer_flag, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_SYSTEM) - next_seq) < 0) {
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    for (int64_t base = 0; base < n64; base += stride * 2) {
        const int64_t i0 = base + tid, i1 = i0 + stride;
        if (i0 < n64) {
            const uint64_t b = __hip_atomic_load(peer64 + i0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf)[i0] = bf16x4_add_w3(src64[i0], b);
        }
        if (i1 < n64) {
            const uint64_t b = __hip_atomic_load(peer64 + i1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            reinterpret_cast<uint64_t*>(buf)[i1] = bf16x4_add_w3(src64[i1], b);
        }
    }
    if (tid < tail) {
        const uint16_t a = buf[t0 + tid];
        const uint16_t b = __hip_atomic_load(shm_peer_slot + t0 + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf[t0 + tid] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}

__global__ void __launch_bounds__(256) tf_ml5_kv_write_fp8_rows_ind(
    const uint16_t* __restrict__ k_in, const uint16_t* __restrict__ v_in, const uint16_t* __restrict__ k_idx_in,
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scale, uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale, uint8_t* __restrict__ k_idx_cache, float* __restrict__ k_idx_scale,
    const int32_t* __restrict__ d_meta, int32_t rows, int32_t head_dim, int32_t idx_dim) {
    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const int64_t row = r;
    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float si[256];
    kv_write_body(k_in + row * head_dim, v_in + row * head_dim,
                  k_idx_in ? k_idx_in + row * idx_dim : nullptr, k_cache, k_scale, v_cache, v_scale,
                  k_idx_cache, k_idx_scale, static_cast<int64_t>(d_meta[1]) + row, head_dim, idx_dim, sk, sv, si);
}

__global__ void __launch_bounds__(256) tf_ml5_dsa_indexer_topk_rows_ind(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, float* __restrict__ scores_buf, int32_t* __restrict__ topk_out,
    const int32_t* __restrict__ d_meta, int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim,
    int32_t topk) {
    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t tid = threadIdx.x;
    const int32_t pos_t = d_meta[1] + r;
    const int32_t seq_len = pos_t + 1;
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
    __shared__ uint32_t s_c1, s_gt1, s_cutoff20, s_out_cnt;
    for (int32_t b = tid; b < 1024; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const float ks = k_idx_scale[p];
        const uint8_t* kp = k_idx_cache + static_cast<int64_t>(p) * idx_dim;
        float total = 0.0f;
        for (int32_t h = 0; h < n_heads; ++h) {
            float dot = 0.0f;
            const uint16_t* qh = qr + static_cast<int64_t>(h) * idx_dim;
            for (int32_t d = 0; d < idx_dim; ++d) {
                dot = fmaf(bf16_to_f32(qh[d]), fp8_e4m3_to_f32(kp[d]) * ks, dot);
            }
            const float relu_dot = dot > 0.0f ? dot : 0.0f;
            total = fmaf(wr[h] * scale, relu_dot, total);
        }
        const float safe_v = isnan(total) ? -1e30f : total;
        scores[p] = safe_v;
        const uint32_t key = sort_key_w3(__float_as_uint(safe_v));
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
        const uint32_t key = sort_key_w3(__float_as_uint(scores[p]));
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
        const uint32_t key = sort_key_w3(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const uint32_t key = sort_key_w3(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_prefill_fp8_rows_ind(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, const int32_t* __restrict__ d_meta, int32_t rows, int32_t n_heads,
    int32_t head_dim, int32_t topk, float scale) {
    const int32_t h = blockIdx.x;
    const int32_t r = blockIdx.y;
    if (h >= n_heads || r >= rows) return;
    const int32_t d = threadIdx.x;
    extern __shared__ float smem[];
    const int32_t start_pos = d_meta[1];
    const int32_t seq_len = start_pos + r + 1;
    const int32_t num_active = (seq_len <= topk) ? seq_len : topk;
    const int32_t win_start = (seq_len <= topk) ? 0 : (seq_len - topk);
    const float qd = (d < head_dim) ? bf16_to_f32(q[(static_cast<int64_t>(r) * n_heads + h) * head_dim + d]) : 0.0f;
    const int32_t* tk_row = (topk_indices != nullptr) ? (topk_indices + static_cast<int64_t>(r) * topk) : nullptr;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (int32_t i = 0; i < num_active; ++i) {
        const int32_t pos = (seq_len > topk && tk_row != nullptr) ? tk_row[i] : (win_start + i);
        if (pos < 0 || pos >= seq_len) continue;
        const float ks = k_scale[pos];
        const float vs = v_scale[pos];
        const uint8_t kb = (d < head_dim) ? k_cache[static_cast<int64_t>(pos) * head_dim + d] : 0;
        const uint8_t vb = (d < head_dim) ? v_cache[static_cast<int64_t>(pos) * head_dim + d] : 0;
        const float prod = (d < head_dim) ? qd * (fp8_e4m3_to_f32(kb) * ks) : 0.0f;
        const float score = tree_sum_w3(prod, d, smem) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        const float vd = (d < head_dim) ? (fp8_e4m3_to_f32(vb) * vs) : 0.0f;
        acc = acc * alpha + p * vd;
        l = l * alpha + p;
        m = m_new;
        __syncthreads();
    }
    if (d < head_dim) {
        out[(static_cast<int64_t>(r) * n_heads + h) * head_dim + d] = f32_to_bf16_rn(l > 0.0f ? (acc / l) : 0.0f);
    }
}

__global__ void __launch_bounds__(128) tf_ml5_bf16_gemv_mr_split(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ partial_f32,
    int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int item = static_cast<int>(blockIdx.x) * wpb + warp;
    const int total = N * split_k;
    if (item >= total) return;
    const int ks = item % split_k;
    const int n = item / split_k;
    const int k8 = K >> 3;
    const int i_beg = (k8 * ks) / split_k;
    const int i_end = (k8 * (ks + 1)) / split_k;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
    for (int32_t r0 = 0; r0 < rows; r0 += 8) {
        const int nr = (rows - r0 < 8) ? (rows - r0) : 8;
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int i = i_beg + lane; i < i_end; i += 32) {
            const uint4 wv = w_row[i];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < nr) {
                    const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K);
                    acc[r] += dot_bf16_8_w3(wv, x_vec[i]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
                const float v = wave_reduce_sum(acc[r]);
                if (lane == 0) {
                    partial_f32[(static_cast<int64_t>(r0 + r) * split_k + ks) * N + n] = v;
                }
            }
        }
    }
}

}  // extern "C"
