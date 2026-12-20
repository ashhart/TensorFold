// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 5 decode HIP kernels.
#include "common.hpp"
namespace {
typedef __bf16 w5_bf2 __attribute__((ext_vector_type(2)));
constexpr float kNegMaxW5 = -3.4028234663852886e38f;
__device__ __forceinline__ float bf16_dot2_add(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w5_bf2, w), __builtin_bit_cast(w5_bf2, x), acc, false);
}
__device__ __forceinline__ void wave_best_w5(float& v, int32_t& i) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off);
        const int32_t oi = __shfl_xor(i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}
constexpr int kGdpDvW5 = 64;
constexpr float kGdpL2EpsW5 = 1e-6f;
__device__ __forceinline__ void gdp_norm_vec128_w5(const uint16_t* __restrict__ src, float* dst, float extra_scale,
                                                   float* warp_red, int dv, int warp, int lane) {
    const float x0 = (dv < kGdpDvW5) ? bf16_to_f32(src[dv]) : 0.0f;
    const float x1 = (dv < kGdpDvW5) ? bf16_to_f32(src[dv + kGdpDvW5]) : 0.0f;
    const float wsq = wave_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0 && warp < 2) warp_red[warp] = wsq;
    __syncthreads();
    const float inv = rsqrtf(warp_red[0] + warp_red[1] + kGdpL2EpsW5) * extra_scale;
    if (dv < kGdpDvW5) { dst[dv] = x0 * inv; dst[dv + kGdpDvW5] = x1 * inv; }
    __syncthreads();
}
__device__ __forceinline__ void kv_amax3_w5(float a, float b, float c, float* sa, float* sb, float* sc) {
    const int tid = threadIdx.x;
    sa[tid] = a; sb[tid] = b; sc[tid] = c;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) { sa[tid] = fmaxf(sa[tid], sa[tid + s]); sb[tid] = fmaxf(sb[tid], sb[tid + s]);
                       sc[tid] = fmaxf(sc[tid], sc[tid + s]); }
        __syncthreads();
    }
}
__device__ __forceinline__ float kv_qscale_w5(float amax) { return (amax > 0.0f) ? (amax / 448.0f) : 1.0f; }
__device__ __forceinline__ void kv_write_w5(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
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
    kv_amax3_w5(fabsf(kv), fabsf(vv), fabsf(iv), sk, sv, si);
    const float ks = kv_qscale_w5(sk[0]), vs = kv_qscale_w5(sv[0]), is = kv_qscale_w5(si[0]);
    if (tid == 0) {
        k_scale[pos] = ks; v_scale[pos] = vs;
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
typedef uint32_t w5_u4v __attribute__((ext_vector_type(4)));
typedef w5_u4v __attribute__((address_space(1)))* w5_gu4_ptr;
typedef const w5_u4v __attribute__((address_space(1)))* w5_gcu4_ptr;
typedef uint8_t __attribute__((address_space(1)))* w5_gu8_ptr;
typedef const uint8_t __attribute__((address_space(1)))* w5_gcu8_ptr;

__device__ __forceinline__ void w5_nt_copy_bytes(
    uint64_t dst_addr, uint64_t src_addr, int64_t bytes, int64_t tid_base, int64_t gstride) {
    const int64_t n16 = bytes >> 4;
    w5_gu4_ptr d4 = reinterpret_cast<w5_gu4_ptr>(dst_addr);
    w5_gcu4_ptr s4 = reinterpret_cast<w5_gcu4_ptr>(src_addr);
    const int64_t step4 = gstride << 2;
    int64_t i = tid_base;
    for (; i + gstride * 3 < n16; i += step4) {
        const w5_u4v v0 = __builtin_nontemporal_load(s4 + i);
        const w5_u4v v1 = __builtin_nontemporal_load(s4 + i + gstride);
        const w5_u4v v2 = __builtin_nontemporal_load(s4 + i + gstride * 2);
        const w5_u4v v3 = __builtin_nontemporal_load(s4 + i + gstride * 3);
        __builtin_nontemporal_store(v0, d4 + i);
        __builtin_nontemporal_store(v1, d4 + i + gstride);
        __builtin_nontemporal_store(v2, d4 + i + gstride * 2);
        __builtin_nontemporal_store(v3, d4 + i + gstride * 3);
    }
    for (; i < n16; i += gstride) __builtin_nontemporal_store(__builtin_nontemporal_load(s4 + i), d4 + i);
    const int64_t rem = n16 << 4;
    if (rem < bytes) {
        w5_gu8_ptr d1 = reinterpret_cast<w5_gu8_ptr>(dst_addr);
        w5_gcu8_ptr s1 = reinterpret_cast<w5_gcu8_ptr>(src_addr);
        for (int64_t j = rem + tid_base; j < bytes; j += gstride) d1[j] = s1[j];
    }
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256) tf_ml5_topk_f32_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    int32_t rows, int32_t vocab_size, int32_t idx_offset, int32_t k) {
    if (k <= 0 || k > 64) return;
    const int b = (int)blockIdx.x, row = (int)blockIdx.y;
    if (row >= rows || b >= 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t chunk = (vocab_size + 63) / 64;
    const int32_t start = b * chunk, end = min(start + chunk, vocab_size), n = end - start;
    const float* rlog = logits + (int64_t)row * vocab_size;
    const int64_t outbase = ((int64_t)row * 64 + b) * k;
    if (n <= k) {
        for (int i = tid; i < k; i += 256) {
            if (i < n) { pvals[outbase + i] = rlog[start + i]; pids[outbase + i] = start + i + idx_offset; }
            else { pvals[outbase + i] = kNegMaxW5; pids[outbase + i] = 0x7fffffff; }
        }
        return;
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (n <= 4096) {
        float vals[16]; int32_t ids[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int32_t i = tid + j * 256;
            if (i < n) { vals[j] = rlog[start + i]; ids[j] = start + i; }
            else { vals[j] = kNegMaxW5; ids[j] = 0x7fffffff; }
        }
        for (int r = 0; r < k; ++r) {
            float bv = kNegMaxW5; int32_t bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = vals[j];
                if (v > bv || (v == bv && ids[j] < bi)) { bv = v; bi = ids[j]; }
            }
            wave_best_w5(bv, bi);
            if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
            __syncthreads();
            float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
            if (tid == 0) { pvals[outbase + r] = wv; pids[outbase + r] = wi + idx_offset; }
#pragma unroll
            for (int j = 0; j < 16; ++j) if (ids[j] == wi) { vals[j] = kNegMaxW5; ids[j] = 0x7fffffff; }
            __syncthreads();
        }
        return;
    }
    __shared__ int32_t picked[64];
    for (int r = 0; r < k; ++r) {
        float bv = kNegMaxW5; int32_t bi = 0x7fffffff;
        for (int32_t i = start + tid; i < end; i += 256) {
            const float v = rlog[i];
            if (v > bv || (v == bv && i < bi)) {
                bool skip = false;
                for (int q = 0; q < r; ++q) skip = skip || (picked[q] == i);
                if (!skip) { bv = v; bi = i; }
            }
        }
        wave_best_w5(bv, bi);
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
        if (tid == 0) { pvals[outbase + r] = wv; pids[outbase + r] = wi + idx_offset; picked[r] = wi; }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) tf_ml5_topk_f32_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t rows, int32_t n_blocks, int32_t k) {
    if (k <= 0 || k > 64) return;
    const int row = (int)blockIdx.y;
    if (row >= rows || n_blocks <= 0 || n_blocks > 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int N = n_blocks * k;
    const int64_t inbase = (int64_t)row * 64 * k;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    float vals[16]; int32_t ids[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = tid + j * 256;
        if (idx < N) { vals[j] = pvals[inbase + idx]; ids[j] = pids[inbase + idx]; }
        else { vals[j] = kNegMaxW5; ids[j] = 0x7fffffff; }
    }
    for (int r = 0; r < k; ++r) {
        float bv = kNegMaxW5; int32_t bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = vals[j];
            if (v > bv || (v == bv && ids[j] < bi)) { bv = v; bi = ids[j]; }
        }
        wave_best_w5(bv, bi);
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
        if (tid == 0) { out_vals[(int64_t)row * k + r] = wv; out_ids[(int64_t)row * k + r] = (wi == 0x7fffffff) ? -1 : wi; }
#pragma unroll
        for (int j = 0; j < 16; ++j) if (ids[j] == wi) { vals[j] = kNegMaxW5; ids[j] = 0x7fffffff; }
        __syncthreads();
    }
}
// Wave 30B: 4x-unrolled b128 NT GDP rollback + optional fused dual norm_buf/mtp_last_norm copy (kills 2 copyBuffers).
__global__ void __launch_bounds__(256) tf_ml5_gdp_rollback_all(
    const uint64_t* __restrict__ ptr_table, int32_t n_layers, int32_t accept_idx, int32_t s_elems,
    int32_t q_elems, int32_t k_elems, int32_t v_elems,
    const uint16_t* __restrict__ norm_src, uint16_t* __restrict__ norm_dst0, uint16_t* __restrict__ norm_dst1,
    int32_t norm_dim) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer == 0 && blockIdx.x == 0 && norm_src != nullptr && norm_dim > 0) {
        const int n8 = norm_dim >> 3;
        w5_gcu4_ptr s4 = reinterpret_cast<w5_gcu4_ptr>(reinterpret_cast<uint64_t>(norm_src));
        w5_gu4_ptr d0 = (norm_dst0 != nullptr) ? reinterpret_cast<w5_gu4_ptr>(reinterpret_cast<uint64_t>(norm_dst0)) : nullptr;
        w5_gu4_ptr d1 = (norm_dst1 != nullptr) ? reinterpret_cast<w5_gu4_ptr>(reinterpret_cast<uint64_t>(norm_dst1)) : nullptr;
        for (int i = threadIdx.x; i < n8; i += 256) {
            const w5_u4v v = s4[i];
            if (d0 != nullptr) d0[i] = v;
            if (d1 != nullptr) d1[i] = v;
        }
    }
    if (layer >= n_layers || ptr_table == nullptr) return;
    const int64_t tid_base = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t gstride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint64_t* p = ptr_table + static_cast<int64_t>(layer) * 8;
    const int64_t acc = static_cast<int64_t>(accept_idx);
    const int64_t s_bytes = static_cast<int64_t>(s_elems) * 4;
    const int64_t q_bytes = static_cast<int64_t>(q_elems) * 2;
    const int64_t k_bytes = static_cast<int64_t>(k_elems) * 2;
    const int64_t v_bytes = static_cast<int64_t>(v_elems) * 2;
    w5_nt_copy_bytes(p[0], p[1] + acc * s_bytes, s_bytes, tid_base, gstride);
    w5_nt_copy_bytes(p[2], p[3] + acc * q_bytes, q_bytes, tid_base, gstride);
    w5_nt_copy_bytes(p[4], p[5] + acc * k_bytes, k_bytes, tid_base, gstride);
    w5_nt_copy_bytes(p[6], p[7] + acc * v_bytes, v_bytes, tid_base, gstride);
}
__global__ void __launch_bounds__(256) tf_ml5_embed_lookup_i8w32_ind(
    const int8_t* __restrict__ qweight, const uint16_t* __restrict__ scales, uint16_t* __restrict__ out,
    const int32_t* __restrict__ d_step_meta, int32_t dim) {
    const int32_t c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int32_t tid = d_step_meta[0];
    const __half* sc = reinterpret_cast<const __half*>(scales);
    const float v = (float)qweight[(int64_t)tid * dim + c] * __half2float(sc[(int64_t)tid * (dim >> 5) + (c >> 5)]);
    out[c] = f32_to_bf16_rn(v);
}
__global__ void __launch_bounds__(256) tf_ml5_gdp_conv1d_silu_batch(
    const uint16_t* __restrict__ x, const uint64_t* __restrict__ state_ptrs, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t B, int32_t C) {
    const int32_t c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int b = (int)blockIdx.y;
    if (c >= C || b >= B) return;
    uint16_t* st = (uint16_t*)state_ptrs[b] + (int64_t)c * 3;
    const uint16_t* wc = w + (int64_t)c * 4;
    const uint16_t* xb = x + (int64_t)b * C;
    const float s0 = bf16_to_f32(st[0]), s1 = bf16_to_f32(st[1]), s2 = bf16_to_f32(st[2]);
    const float acc = fmaf(s0, bf16_to_f32(wc[0]), fmaf(s1, bf16_to_f32(wc[1]),
                      fmaf(s2, bf16_to_f32(wc[2]), bf16_to_f32(xb[c]) * bf16_to_f32(wc[3]))));
    st[0] = st[1]; st[1] = st[2]; st[2] = xb[c];
    out[(int64_t)b * C + c] = f32_to_bf16_rn(silu_f32(acc));
}
__global__ void __launch_bounds__(64) tf_ml5_gdp_decode_vsplit_batch(
    const uint64_t* __restrict__ s_ptrs, const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const float* __restrict__ g, const uint16_t* __restrict__ beta_logit,
    uint16_t* __restrict__ out, int32_t B, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = (int)blockIdx.x, vt = (int)blockIdx.y, b = (int)blockIdx.z;
    if (hd >= n_heads || vt >= 4 || b >= B) return;
    const int tid = threadIdx.x, warp = tid >> 5, nlane = tid & 31;
    const int dvl = tid & 15, dkp = tid >> 4, dv = vt * 16 + dvl, dk0 = dkp * 32;
    const bool valid = dv < v_dim;
    __shared__ float q_s[128], k_s[3 * 128], warp_red[2], s_red[4][16];
    const uint16_t* q_ptr = q + ((int64_t)b * n_heads + hd) * qk_dim;
    const uint16_t* k_base = k + (((int64_t)b * n_heads + hd) * n_h) * qk_dim;
    const uint16_t* v_base = v + (((int64_t)b * n_heads + hd) * n_h) * v_dim;
    const uint16_t* beta_base = beta_logit + (((int64_t)b * n_heads + hd) * n_h);
    gdp_norm_vec128_w5(q_ptr, q_s, kHadScale, warp_red, tid, warp, nlane);
    for (int32_t u = 0; u < n_h; ++u)
        gdp_norm_vec128_w5(k_base + (int64_t)u * qk_dim, k_s + u * 128, 1.0f, warp_red, tid, warp, nlane);
    float s_reg[32];
    float* S = (float*)s_ptrs[b] + (int64_t)hd * qk_dim * v_dim;
    if (valid) {
        const float decay = expf(g[(int64_t)b * n_heads + hd]);
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = S[(int64_t)(dk0 + j) * v_dim + dv] * decay;
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = 0.0f;
    }
    for (int32_t u = 0; u < n_h; ++u) {
        const float* ku = k_s + u * 128;
        float pred_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) pred_part = fmaf(s_reg[j], ku[dk0 + j], pred_part);
        s_red[dkp][dvl] = pred_part;
        __syncthreads();
        const float pred = (s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl]);
        const float vu = valid ? bf16_to_f32(v_base[(int64_t)u * v_dim + dv]) : 0.0f;
        const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
        const float delta = bu * (vu - pred);
#pragma unroll
        for (int j = 0; j < 32; ++j) s_reg[j] = fmaf(delta, ku[dk0 + j], s_reg[j]);
        __syncthreads();
    }
    float acc_part = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) acc_part = fmaf(s_reg[j], q_s[dk0 + j], acc_part);
    s_red[dkp][dvl] = acc_part;
    __syncthreads();
    const float acc = (s_red[0][dvl] + s_red[1][dvl]) + (s_red[2][dvl] + s_red[3][dvl]);
    if (valid) {
#pragma unroll
        for (int j = 0; j < 32; ++j) S[(int64_t)(dk0 + j) * v_dim + dv] = s_reg[j];
        out[((int64_t)b * n_heads + hd) * v_dim + dv] = f32_to_bf16_rn(acc);
    }
}
__global__ void __launch_bounds__(256) tf_ml5_mqa_kv_write_batch(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ k_idx,
    const uint64_t* __restrict__ cache_ptrs, const int32_t* __restrict__ pos_arr,
    int32_t B, int32_t head_dim, int32_t idx_dim) {
    const int b = (int)blockIdx.x;
    if (b >= B) return;
    const uint64_t* cp = cache_ptrs + (int64_t)b * 6;
    __shared__ float sk[256], sv[256], si[256];
    kv_write_w5(k + (int64_t)b * head_dim, v + (int64_t)b * head_dim,
                k_idx ? (k_idx + (int64_t)b * idx_dim) : nullptr, (uint8_t*)cp[0], (float*)cp[1],
                (uint8_t*)cp[2], (float*)cp[3], (uint8_t*)cp[4], (float*)cp[5], pos_arr[b], head_dim, idx_dim,
                sk, sv, si);
}
__global__ void __launch_bounds__(256) tf_ml5_sparse_mqa_decode_batch(
    const uint16_t* __restrict__ q, const uint64_t* __restrict__ cache_ptrs,
    const int32_t* __restrict__ topk_indices, const int32_t* __restrict__ pos_arr, uint16_t* __restrict__ out,
    int32_t B, int32_t n_heads, int32_t head_dim, int32_t topk, float scale) {
    const int b = (int)blockIdx.x, h0 = (int)blockIdx.y * 8;
    if (b >= B || h0 >= n_heads) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nh_blk = min(8, n_heads - h0);
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_q[8 * 256];
    __shared__ float sh_acc[8 * 256], sh_m[8], sh_l[8];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid));
    const uint16_t* qbase = q + ((int64_t)b * n_heads + h0) * head_dim;
    for (int i = tid; i < nh_blk * head_dim; i += 256) sh_q[i] = qbase[i];
    const uint64_t* cp = cache_ptrs + (int64_t)b * 6;
    const uint8_t* k_cache = (const uint8_t*)cp[0]; const float* k_scale = (const float*)cp[1];
    const uint8_t* v_cache = (const uint8_t*)cp[2]; const float* v_scale = (const float*)cp[3];
    const int32_t seq_len = pos_arr[b] + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)b * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        const int hbase = pass * 4, hcount = min(4, nh_blk - hbase);
        if (hcount <= 0) continue;
        float m[4], l[4], acc[4][8];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
        }
        for (int p = wid; p < limit; p += 8) {
            const int32_t kp = use_tk ? tk_row[p] : p;
            if (kp < 0) continue;
            const uint2 kr = *reinterpret_cast<const uint2*>(k_cache + (int64_t)kp * head_dim + lane * 8);
            const uint32_t w0 = kr.x, w1 = kr.y;
            uint32_t kw[4];
            kw[0] = sh_lut[w0 & 0xffu] | ((uint32_t)sh_lut[(w0 >> 8) & 0xffu] << 16);
            kw[1] = sh_lut[(w0 >> 16) & 0xffu] | ((uint32_t)sh_lut[w0 >> 24] << 16);
            kw[2] = sh_lut[w1 & 0xffu] | ((uint32_t)sh_lut[(w1 >> 8) & 0xffu] << 16);
            kw[3] = sh_lut[(w1 >> 16) & 0xffu] | ((uint32_t)sh_lut[w1 >> 24] << 16);
            const float ks = k_scale[kp];
            const uint2 vr = *reinterpret_cast<const uint2*>(v_cache + (int64_t)kp * head_dim + lane * 8);
            const float vs = v_scale[kp];
            float vf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = (j < 4) ? vr.x : vr.y;
                vf[j] = bf16_to_f32(sh_lut[(word >> (8 * (j & 3))) & 0xffu]) * vs;
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) if (h < hcount) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + (hbase + h) * head_dim + lane * 8);
                float dot = 0.0f;
                dot = bf16_dot2_add(qp.x, kw[0], dot); dot = bf16_dot2_add(qp.y, kw[1], dot);
                dot = bf16_dot2_add(qp.z, kw[2], dot); dot = bf16_dot2_add(qp.w, kw[3], dot);
                dot = wave_reduce_sum(dot);
                const float score = dot * ks * scale;
                const float mn = fmaxf(m[h], score);
                const float alpha = expf(m[h] - mn), pw = expf(score - mn);
                l[h] = l[h] * alpha + pw; m[h] = mn;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] = acc[h][j] * alpha + pw * vf[j];
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < hcount) {
#pragma unroll
                for (int j = 0; j < 8; ++j) sh_acc[wid * 256 + lane * 8 + j] = acc[h][j];
                if (lane == 0) { sh_m[wid] = m[h]; sh_l[wid] = l[h]; }
            }
            __syncthreads();
            if (h < hcount && tid < head_dim) {
                float mx = sh_m[0];
                for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_m[w]);
                float lsum = 0.0f, asum = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    const float sc = expf(sh_m[w] - mx);
                    lsum += sh_l[w] * sc; asum += sh_acc[w * 256 + tid] * sc;
                }
                out[((int64_t)b * n_heads + h0 + hbase + h) * head_dim + tid] =
                    f32_to_bf16_rn(lsum > 0.0f ? asum / lsum : 0.0f);
            }
            __syncthreads();
        }
    }
}
}  // extern "C"
