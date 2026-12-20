// SPDX-License-Identifier: Apache-2.0 | Mistral 5 core HIP ops: wide residual, vision splice, norms, pointwise, argmax.
#include "common.hpp"

namespace {

__device__ __forceinline__ float block_sum(float v, float* red) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    return red[0];
}

__device__ __forceinline__ void argmax_block_f32(const float* logits, float* out_val, int32_t* out_id,
                                                 int32_t vocab_size, int32_t idx_offset, bool write_val) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int32_t i = tid; i < vocab_size; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_id[0] = s_idx[0] + idx_offset;
        if (write_val) out_val[0] = s_val[0];
    }
}

__device__ __forceinline__ void best_pair_warp(float& v, int32_t& i, int32_t& p, int lane) {
    (void)lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off);
        const int32_t oi = __shfl_xor(i, off);
        const int32_t op = __shfl_xor(p, off);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
            p = op;
        }
    }
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_ml5_embed_init_indirect(
    const uint16_t* __restrict__ tok_emb, const uint16_t* __restrict__ vision_override,
    float* __restrict__ streams, const int32_t* __restrict__ d_meta,
    int32_t num_res, int32_t dim) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int32_t flags = d_meta[3];
    const float v = ((flags & 1) != 0 && vision_override != nullptr)
        ? bf16_to_f32(vision_override[c])
        : bf16_to_f32(tok_emb[(int64_t)d_meta[0] * dim + c]);
    for (int32_t r = 0; r < num_res; ++r) streams[(int64_t)r * dim + c] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_init_rows(
    const uint16_t* __restrict__ tok_emb, const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ vision_embeds, const int32_t* __restrict__ vision_row_map,
    float* __restrict__ streams, int32_t rows, int32_t num_res, int32_t dim) {
    const int32_t row = blockIdx.x;
    const int32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || c >= dim) return;
    const int32_t v_idx = (vision_row_map != nullptr) ? vision_row_map[row] : -1;
    const float v = (v_idx >= 0 && vision_embeds != nullptr)
        ? bf16_to_f32(vision_embeds[(int64_t)v_idx * dim + c])
        : bf16_to_f32(tok_emb[(int64_t)token_ids[row] * dim + c]);
    float* base = streams + (int64_t)row * num_res * dim + c;
    for (int32_t r = 0; r < num_res; ++r) base[(int64_t)r * dim] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_init_q8_indirect(
    const int8_t* __restrict__ tok_qw, const __half* __restrict__ tok_scale,
    const uint16_t* __restrict__ vision_override, float* __restrict__ streams,
    const int32_t* __restrict__ d_meta, int32_t num_res, int32_t dim) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int32_t flags = d_meta[3];
    const int32_t tid = d_meta[0];
    const float v = ((flags & 1) != 0 && vision_override != nullptr)
        ? bf16_to_f32(vision_override[c])
        : static_cast<float>(tok_qw[(int64_t)tid * dim + c]) * __half2float(tok_scale[tid]);
    for (int32_t r = 0; r < num_res; ++r) streams[(int64_t)r * dim + c] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_init_q8_rows(
    const int8_t* __restrict__ tok_qw, const __half* __restrict__ tok_scale,
    const int32_t* __restrict__ token_ids, const uint16_t* __restrict__ vision_embeds,
    const int32_t* __restrict__ vision_row_map, float* __restrict__ streams,
    int32_t rows, int32_t num_res, int32_t dim) {
    const int32_t row = blockIdx.x;
    const int32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || c >= dim) return;
    const int32_t vis_idx = (vision_row_map != nullptr) ? vision_row_map[row] : -1;
    float v;
    if (vis_idx >= 0 && vision_embeds != nullptr) {
        v = bf16_to_f32(vision_embeds[(int64_t)vis_idx * dim + c]);
    } else {
        const int64_t tid = token_ids[row];
        const float sc = __half2float(tok_scale[tid]);
        v = bf16r(static_cast<float>(tok_qw[tid * dim + c]) * sc);
    }
    float* base = streams + (int64_t)row * num_res * dim + c;
    for (int32_t r = 0; r < num_res; ++r) base[(int64_t)r * dim] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_lookup_q8(
    const int8_t* __restrict__ tok_qw, const __half* __restrict__ tok_scale,
    uint16_t* __restrict__ out, int32_t token_id, int32_t dim) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const float v = static_cast<float>(tok_qw[(int64_t)token_id * dim + c]) * __half2float(tok_scale[token_id]);
    out[c] = f32_to_bf16_rn(v);
}

__global__ void __launch_bounds__(256) tf_ml5_embed_init_i8w32_indirect(
    const int8_t* __restrict__ tok_qw, const __half* __restrict__ tok_scales,
    const uint16_t* __restrict__ vision_override, float* __restrict__ streams,
    const int32_t* __restrict__ d_meta, int32_t num_res, int32_t dim) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int32_t flags = d_meta[3];
    const int32_t tid = d_meta[0];
    const float v = ((flags & 1) != 0 && vision_override != nullptr)
        ? bf16_to_f32(vision_override[c])
        : static_cast<float>(tok_qw[(int64_t)tid * dim + c]) *
              __half2float(tok_scales[(int64_t)tid * (dim >> 5) + (c >> 5)]);
    for (int32_t r = 0; r < num_res; ++r) streams[(int64_t)r * dim + c] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_init_i8w32_rows(
    const int8_t* __restrict__ tok_qw, const __half* __restrict__ tok_scales,
    const int32_t* __restrict__ token_ids, const uint16_t* __restrict__ vision_embeds,
    const int32_t* __restrict__ vision_row_map, float* __restrict__ streams,
    int32_t rows, int32_t num_res, int32_t dim) {
    const int32_t row = blockIdx.x;
    const int32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || c >= dim) return;
    const int32_t vis_idx = (vision_row_map != nullptr) ? vision_row_map[row] : -1;
    float v;
    if (vis_idx >= 0 && vision_embeds != nullptr) {
        v = bf16_to_f32(vision_embeds[(int64_t)vis_idx * dim + c]);
    } else {
        const int64_t tid = token_ids[row];
        const float sc = __half2float(tok_scales[tid * (dim >> 5) + (c >> 5)]);
        v = static_cast<float>(tok_qw[tid * dim + c]) * sc;
    }
    float* base = streams + (int64_t)row * num_res * dim + c;
    for (int32_t r = 0; r < num_res; ++r) base[(int64_t)r * dim] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_lookup_i8w32(
    const int8_t* __restrict__ tok_qw, const __half* __restrict__ tok_scales,
    uint16_t* __restrict__ out, int32_t token_id, int32_t dim) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const float sc = __half2float(tok_scales[(int64_t)token_id * (dim >> 5) + (c >> 5)]);
    const float v = static_cast<float>(tok_qw[(int64_t)token_id * dim + c]) * sc;
    out[c] = f32_to_bf16_rn(v);
}

__global__ void __launch_bounds__(256) tf_ml5_wide_read_rms_norm(
    const float* __restrict__ streams, const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    int32_t rows, int32_t num_res, int32_t dim, float eps) {
    const int32_t row = blockIdx.x;
    if (row >= rows || num_res <= 0 || num_res > 8) return;
    extern __shared__ float smem[];
    float* mix = smem;
    float* red = smem + dim;
    const int tid = threadIdx.x;
    float factors[8];
    for (int32_t r = 0; r < num_res; ++r) factors[r] = sigmoid_f32(bf16_to_f32(read_logit[r]));
    float sum_sq = 0.0f;
    const float* base = streams + (int64_t)row * num_res * dim;
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        float acc = 0.0f;
        for (int32_t r = 0; r < num_res; ++r) acc += factors[r] * base[(int64_t)r * dim + c];
        const float rounded = bf16r(acc);
        mix[c] = rounded;
        sum_sq += rounded * rounded;
    }
    red[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(red[0] / static_cast<float>(dim) + eps);
    uint16_t* dst = out + (int64_t)row * dim;
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        dst[c] = f32_to_bf16_rn(mix[c] * inv_rms * bf16_to_f32(norm_w[c]));
    }
}

__global__ void __launch_bounds__(256) tf_ml5_wide_write(
    float* __restrict__ streams, const uint16_t* __restrict__ update,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    int32_t rows, int32_t num_res, int32_t dim, float max_forget) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * dim;
    if (idx >= total || num_res <= 0 || num_res > 8) return;
    const int32_t row = static_cast<int32_t>(idx / dim);
    const int32_t col = static_cast<int32_t>(idx % dim);
    const float u = bf16_to_f32(update[idx]);
    float* base = streams + (int64_t)row * num_res * dim + col;
    for (int32_t r = 0; r < num_res; ++r) {
        const float w = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[r]));
        const float ret = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(retention_logit[r]));
        base[(int64_t)r * dim] = base[(int64_t)r * dim] * ret + u * w;
    }
}

__global__ void __launch_bounds__(256) tf_ml5_rms_norm(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t rows, int32_t dim, float eps) {
    const int32_t row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const uint16_t* src = x + (int64_t)row * dim;
    uint16_t* dst = out + (int64_t)row * dim;
    float sum_sq = 0.0f;
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        const float v = bf16_to_f32(src[c]);
        sum_sq += v * v;
    }
    const float tot = block_sum(sum_sq, red);
    const float inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        dst[c] = f32_to_bf16_rn(bf16_to_f32(src[c]) * inv_rms * bf16_to_f32(w[c]));
    }
}

__global__ void __launch_bounds__(256) tf_ml5_layer_norm(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out, int32_t rows, int32_t dim, float eps) {
    const int32_t row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float red[];
    float* s_sum = red;
    float* s_sq = red + blockDim.x;
    const int tid = threadIdx.x;
    const uint16_t* src = x + (int64_t)row * dim;
    uint16_t* dst = out + (int64_t)row * dim;
    float sum = 0.0f;
    for (int32_t c = tid; c < dim; c += blockDim.x) sum += bf16_to_f32(src[c]);
    sum = block_sum(sum, s_sum);
    const float mean = sum / static_cast<float>(dim);
    float var_sum = 0.0f;
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        const float d = bf16_to_f32(src[c]) - mean;
        var_sum += d * d;
    }
    const float vtot = block_sum(var_sum, s_sq);
    const float inv_std = rsqrtf(vtot / static_cast<float>(dim) + eps);
    for (int32_t c = tid; c < dim; c += blockDim.x) {
        const float v = (bf16_to_f32(src[c]) - mean) * inv_std;
        dst[c] = f32_to_bf16_rn(v * bf16_to_f32(w[c]) + bf16_to_f32(b[c]));
    }
}

__global__ void __launch_bounds__(256) tf_ml5_clamped_relu2(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
    int64_t n, float scale, float inv_scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = f32_to_bf16_rn(clamped_relu2(bf16_to_f32(x[i]), scale, inv_scale));
}

__global__ void __launch_bounds__(256) tf_ml5_concat2_bf16(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ out,
    int32_t rows, int32_t dim) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * dim;
    if (idx >= total) return;
    const int32_t row = static_cast<int32_t>(idx / dim);
    const int32_t col = static_cast<int32_t>(idx % dim);
    uint16_t* dst = out + (int64_t)row * (2 * dim);
    dst[col] = a[idx];
    dst[dim + col] = b[idx];
}

__global__ void __launch_bounds__(256) tf_ml5_add_bf16(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = f32_to_bf16_rn(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
}

__global__ void __launch_bounds__(256) tf_ml5_argmax_f32(
    const float* __restrict__ logits, int32_t* __restrict__ out_id, int32_t vocab_size) {
    argmax_block_f32(logits, nullptr, out_id, vocab_size, 0, false);
}

__global__ void __launch_bounds__(256) tf_ml5_argmax_f32_pair(
    const float* __restrict__ logits, float* __restrict__ out_val, int32_t* __restrict__ out_id,
    int32_t vocab_size, int32_t idx_offset) {
    argmax_block_f32(logits, out_val, out_id, vocab_size, idx_offset, true);
}

__global__ void __launch_bounds__(256) tf_ml5_argmax_bf16(
    const uint16_t* __restrict__ logits, int32_t* __restrict__ out_id, int32_t vocab_size) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int32_t i = tid; i < vocab_size; i += blockDim.x) {
        const float v = bf16_to_f32(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_idx[0];
}

__global__ void __launch_bounds__(256) tf_ml5_reduce_f32_to_bf16(
    const float* __restrict__ partials, uint16_t* __restrict__ out,
    int32_t rows, int32_t n_partials, int32_t dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * dim;
    if (idx >= total) return;
    const int64_t row = idx / dim;
    const int32_t c = static_cast<int32_t>(idx - row * dim);
    const int64_t base = (row * n_partials) * dim + c;
    float acc = 0.0f;
    for (int32_t p = 0; p < n_partials; ++p) acc += partials[base + static_cast<int64_t>(p) * dim];
    out[idx] = f32_to_bf16_rn(acc);
}

__global__ void __launch_bounds__(256) tf_ml5_reduce_f32_to_f32(
    const float* __restrict__ partials, float* __restrict__ out,
    int32_t rows, int32_t n_partials, int32_t dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * dim;
    if (idx >= total) return;
    const int64_t row = idx / dim;
    const int32_t c = static_cast<int32_t>(idx - row * dim);
    const int64_t base = (row * n_partials) * dim + c;
    float acc = 0.0f;
    for (int32_t p = 0; p < n_partials; ++p) acc += partials[base + static_cast<int64_t>(p) * dim];
    out[idx] = acc;
}

__global__ void __launch_bounds__(256) tf_ml5_shm_allreduce_bf16(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ shm_my_slot, const uint16_t* __restrict__ shm_peer_slot,
    uint32_t* __restrict__ shm_my_flag, const uint32_t* __restrict__ shm_peer_flag, int64_t n, uint32_t seq) {
    const int64_t tid = threadIdx.x;
    const int64_t n32 = n >> 1;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(buf);
    uint32_t* mine = reinterpret_cast<uint32_t*>(shm_my_slot);
    const uint32_t* peer = reinterpret_cast<const uint32_t*>(shm_peer_slot);
    for (int64_t i = tid; i < n32; i += blockDim.x) {
        __hip_atomic_store(mine + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if ((n & 1) != 0 && tid == 0) {
        __hip_atomic_store(shm_my_slot + (n - 1), buf[n - 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(shm_my_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(shm_peer_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    for (int64_t i = tid; i < n32; i += blockDim.x) {
        const uint32_t a = src[i];
        const uint32_t b = __hip_atomic_load(peer + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t lo = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a & 0xffffu)) +
                                           bf16_to_f32(static_cast<uint16_t>(b & 0xffffu)));
        const uint32_t hi = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(a >> 16)) +
                                           bf16_to_f32(static_cast<uint16_t>(b >> 16)));
        reinterpret_cast<uint32_t*>(buf)[i] = lo | (hi << 16);
    }
    if ((n & 1) != 0 && tid == 0) {
        const uint16_t a = buf[n - 1];
        const uint16_t b = __hip_atomic_load(shm_peer_slot + (n - 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf[n - 1] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}

__global__ void __launch_bounds__(256) tf_ml5_topk_f32(
    const float* __restrict__ logits, float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    int32_t vocab_size, int32_t idx_offset, int32_t k) {
    if (k < 1 || k > 64) return;
    __shared__ float s_sort[256];
    __shared__ float s_red_v[8];
    __shared__ int32_t s_red_i[8];
    __shared__ int32_t s_red_p[8];
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_picked[64];
    __shared__ float s_cv[2048];
    __shared__ int32_t s_ci[2048];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float lmax = -INFINITY;
    for (int32_t i = tid; i < vocab_size; i += 256) {
        const float v = logits[i];
        if (v > lmax) lmax = v;
    }
    s_sort[tid] = lmax;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int sz = 2; sz <= 256; sz <<= 1) {
        for (int st = sz >> 1; st > 0; st >>= 1) {
            const int xi = tid ^ st;
            if (xi > tid) {
                const float a = s_sort[tid], b = s_sort[xi];
                if (((tid & sz) == 0) ? (a > b) : (a < b)) {
                    s_sort[tid] = b;
                    s_sort[xi] = a;
                }
            }
            __syncthreads();
        }
    }
    const float lb = (vocab_size >= k) ? s_sort[256 - k] : -INFINITY;
    for (int32_t i = tid; i < vocab_size; i += 256) {
        const float v = logits[i];
        if (v >= lb) {
            const int32_t pos = atomicAdd(&s_cnt, 1);
            if (pos < 2048) {
                s_cv[pos] = v;
                s_ci[pos] = i;
            }
        }
    }
    __syncthreads();
    const int cnt = s_cnt;
    for (int32_t r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        int32_t bp = -1;
        if (cnt <= 2048) {
            for (int32_t j = tid; j < cnt; j += 256) {
                const float v = s_cv[j];
                const int32_t i = s_ci[j];
                if (i != 0x7fffffff && (v > bv || (v == bv && i < bi))) {
                    bv = v;
                    bi = i;
                    bp = j;
                }
            }
        } else {
            for (int32_t i = tid; i < vocab_size; i += 256) {
                const float v = logits[i];
                if (v > bv || (v == bv && i < bi)) {
                    bool skip = false;
                    for (int32_t q = 0; q < r; ++q) skip = skip || (s_picked[q] == i);
                    if (!skip) {
                        bv = v;
                        bi = i;
                    }
                }
            }
        }
        best_pair_warp(bv, bi, bp, lane);
        if (lane == 0) {
            s_red_v[warp] = bv;
            s_red_i[warp] = bi;
            s_red_p[warp] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float wv = s_red_v[0];
            int32_t wi = s_red_i[0];
            int32_t wp = s_red_p[0];
            for (int w = 1; w < 8; ++w) {
                if (s_red_v[w] > wv || (s_red_v[w] == wv && s_red_i[w] < wi)) {
                    wv = s_red_v[w];
                    wi = s_red_i[w];
                    wp = s_red_p[w];
                }
            }
            out_vals[r] = (wi == 0x7fffffff) ? -INFINITY : wv;
            out_ids[r] = (wi == 0x7fffffff) ? -1 : (wi + idx_offset);
            if (wi != 0x7fffffff) {
                if (cnt <= 2048) {
                    s_cv[wp] = -INFINITY;
                    s_ci[wp] = 0x7fffffff;
                } else {
                    s_picked[r] = wi;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) tf_ml5_add_bf16_col_slice(
    uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int32_t rows, int32_t full_cols, int32_t col_off,
    int32_t slice_cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * slice_cols;
    if (idx >= total) return;
    const int64_t r = idx / slice_cols;
    const int64_t c = idx - r * slice_cols;
    const int64_t doff = r * full_cols + col_off + c;
    dst[doff] = f32_to_bf16_rn(bf16_to_f32(dst[doff]) + bf16_to_f32(src[idx]));
}

}  // extern "C"
