// SPDX-License-Identifier: Apache-2.0 | Mistral 5 HIP FP8 MQA KV cache, DSA indexer top-k, sparse MQA kernels.
#include "common.hpp"

namespace {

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

__device__ __forceinline__ void kv_write_block_body(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                                    const uint16_t* __restrict__ k_idx, uint8_t* __restrict__ k_block,
                                                    float* __restrict__ k_block_scale, uint8_t* __restrict__ v_block,
                                                    float* __restrict__ v_block_scale, uint8_t* __restrict__ k_idx_cache,
                                                    float* __restrict__ k_idx_scale, int64_t global_pos,
                                                    int32_t offset_in_block, int32_t head_dim, int32_t idx_dim,
                                                    float* sk, float* sv, float* si) {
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
        k_block_scale[offset_in_block] = ks;
        v_block_scale[offset_in_block] = vs;
        if (do_idx) k_idx_scale[global_pos] = is;
    }
    const int64_t off = static_cast<int64_t>(offset_in_block) * head_dim;
    if (tid < head_dim) {
        const float qk = fminf(fmaxf(kv / ks, -448.0f), 448.0f);
        const float qv = fminf(fmaxf(vv / vs, -448.0f), 448.0f);
        k_block[off + tid] = f32_to_fp8_e4m3(qk);
        v_block[off + tid] = f32_to_fp8_e4m3(qv);
    }
    if (do_idx && tid < idx_dim) {
        const float qi = fminf(fmaxf(iv / is, -448.0f), 448.0f);
        k_idx_cache[global_pos * idx_dim + tid] = f32_to_fp8_e4m3(qi);
    }
}

__device__ __forceinline__ uint32_t sort_key(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float tree_sum(float v, int d, float* red) {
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

__global__ void __launch_bounds__(256) tf_ml5_kv_write_fp8_indirect(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ k_idx,
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scale, uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale, uint8_t* __restrict__ k_idx_cache, float* __restrict__ k_idx_scale,
    const int32_t* __restrict__ d_meta, int32_t head_dim, int32_t idx_dim) {
    if (d_meta[1] < 0) return;
    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float si[256];
    kv_write_body(k, v, k_idx, k_cache, k_scale, v_cache, v_scale, k_idx_cache, k_idx_scale,
                  static_cast<int64_t>(d_meta[1]), head_dim, idx_dim, sk, sv, si);
}

__global__ void __launch_bounds__(256) tf_ml5_kv_write_fp8_rows(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ k_idx,
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scale, uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale, uint8_t* __restrict__ k_idx_cache, float* __restrict__ k_idx_scale,
    int32_t start_pos, int32_t rows, int32_t head_dim, int32_t idx_dim) {
    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const int64_t row = r;
    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float si[256];
    kv_write_body(k + row * head_dim, v + row * head_dim, k_idx ? k_idx + row * idx_dim : nullptr,
                  k_cache, k_scale, v_cache, v_scale, k_idx_cache, k_idx_scale,
                  static_cast<int64_t>(start_pos) + r, head_dim, idx_dim, sk, sv, si);
}

__global__ void __launch_bounds__(256) tf_ml5_kv_write_block_fp8(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ k_idx,
    uint8_t* __restrict__ k_block, float* __restrict__ k_block_scale, uint8_t* __restrict__ v_block,
    float* __restrict__ v_block_scale, uint8_t* __restrict__ k_idx_cache, float* __restrict__ k_idx_scale,
    int32_t global_pos, int32_t offset_in_block, int32_t head_dim, int32_t idx_dim) {
    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float si[256];
    kv_write_block_body(k, v, k_idx, k_block, k_block_scale, v_block, v_block_scale, k_idx_cache, k_idx_scale,
                        static_cast<int64_t>(global_pos), offset_in_block, head_dim, idx_dim, sk, sv, si);
}

__global__ void __launch_bounds__(256) tf_ml5_dsa_indexer_topk(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ head_weights,
    const uint8_t* __restrict__ k_idx_cache, const float* __restrict__ k_idx_scale,
    float* __restrict__ score_scratch, int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ d_meta, int32_t start_pos, int32_t rows, int32_t score_stride,
    int32_t idx_heads, int32_t idx_dim, int32_t topk, int32_t use_indirect) {
    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t tid = threadIdx.x;
    const int32_t pos_t = (use_indirect != 0) ? d_meta[1] : (start_pos + r);
    const int32_t seq_len = pos_t + 1;
    int32_t* out_idx = topk_indices + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) {
        for (int32_t i = tid; i < topk; i += blockDim.x) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }
    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    float* scores = score_scratch + static_cast<int64_t>(r) * stride;
    const uint16_t* qr = q_idx + static_cast<int64_t>(r) * idx_heads * idx_dim;
    const float* wr = head_weights + static_cast<int64_t>(r) * idx_heads;
    const float scale = rsqrtf(static_cast<float>(idx_dim)) / static_cast<float>(idx_heads);
    __shared__ uint32_t hist[1024];
    __shared__ uint32_t s_c1, s_gt1, s_cutoff20, s_out_cnt;
    for (int32_t b = tid; b < 1024; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        const float ks = k_idx_scale[p];
        const uint8_t* kp = k_idx_cache + static_cast<int64_t>(p) * idx_dim;
        float total = 0.0f;
        for (int32_t h = 0; h < idx_heads; ++h) {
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
        const uint32_t key = sort_key(__float_as_uint(safe_v));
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
        const uint32_t key = sort_key(__float_as_uint(scores[p]));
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
        const uint32_t key = sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    __syncthreads();
    for (int32_t p = tid; p < seq_len; p += blockDim.x) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const uint32_t key = sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_decode_fp8_indirect(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, const int32_t* __restrict__ d_meta,
    int32_t n_heads, int32_t head_dim, int32_t topk, float scale) {
    const int32_t h = blockIdx.x;
    if (h >= n_heads) return;
    const int32_t d = threadIdx.x;
    extern __shared__ float smem[];
    const int32_t seq_len = d_meta[1] + 1;
    const int32_t num_active = (seq_len <= topk) ? seq_len : topk;
    const int32_t start_pos = (seq_len <= topk) ? 0 : (seq_len - topk);
    const float qd = (d < head_dim) ? bf16_to_f32(q[static_cast<int64_t>(h) * head_dim + d]) : 0.0f;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (int32_t i = 0; i < num_active; ++i) {
        const int32_t pos = (seq_len > topk && topk_indices != nullptr) ? topk_indices[i] : (start_pos + i);
        if (pos < 0) continue;
        const float ks = k_scale[pos];
        const float vs = v_scale[pos];
        const uint8_t kb = (d < head_dim) ? k_cache[static_cast<int64_t>(pos) * head_dim + d] : 0;
        const uint8_t vb = (d < head_dim) ? v_cache[static_cast<int64_t>(pos) * head_dim + d] : 0;
        const float prod = (d < head_dim) ? qd * (fp8_e4m3_to_f32(kb) * ks) : 0.0f;
        const float score = tree_sum(prod, d, smem) * scale;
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
        out[static_cast<int64_t>(h) * head_dim + d] = f32_to_bf16_rn(l > 0.0f ? (acc / l) : 0.0f);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_decode_compact_fp8(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_compact, const float* __restrict__ k_scale_compact,
    const uint8_t* __restrict__ v_compact, const float* __restrict__ v_scale_compact, uint16_t* __restrict__ out,
    int32_t num_active, int32_t n_heads, int32_t head_dim, float scale) {
    const int32_t h = blockIdx.x;
    if (h >= n_heads) return;
    const int32_t d = threadIdx.x;
    extern __shared__ float smem[];
    const float qd = (d < head_dim) ? bf16_to_f32(q[static_cast<int64_t>(h) * head_dim + d]) : 0.0f;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (int32_t i = 0; i < num_active; ++i) {
        const float ks = k_scale_compact[i];
        const float vs = v_scale_compact[i];
        const uint8_t kb = (d < head_dim) ? k_compact[static_cast<int64_t>(i) * head_dim + d] : 0;
        const uint8_t vb = (d < head_dim) ? v_compact[static_cast<int64_t>(i) * head_dim + d] : 0;
        const float prod = (d < head_dim) ? qd * (fp8_e4m3_to_f32(kb) * ks) : 0.0f;
        const float score = tree_sum(prod, d, smem) * scale;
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
        out[static_cast<int64_t>(h) * head_dim + d] = f32_to_bf16_rn(l > 0.0f ? (acc / l) : 0.0f);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_prefill_fp8_rows(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int32_t h = blockIdx.x;
    const int32_t r = blockIdx.y;
    if (h >= n_heads || r >= rows) return;
    const int32_t d = threadIdx.x;
    extern __shared__ float smem[];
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
        const float score = tree_sum(prod, d, smem) * scale;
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

}  // extern "C"
