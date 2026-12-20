// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 19B/36B: Split-KV b128 DSA + FlashDecoding Sparse MQA (64-CU).
#include "common.hpp"

namespace {

typedef __bf16 w19s_bf2 __attribute__((ext_vector_type(2)));
typedef float w19s_f2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float w19s_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w19s_bf2, w), __builtin_bit_cast(w19s_bf2, x), acc, false);
}
template <bool HI>
__device__ __forceinline__ uint32_t w19s_fp8x2_bf16x2(uint32_t x) {
    const w19s_f2 f = __builtin_amdgcn_cvt_pk_f32_fp8(x, HI);
    // All 256 FP8 E4M3 values have <= 3 mantissa bits, so FP32 bits [15:0] are identically 0.
    return __builtin_amdgcn_perm(__float_as_uint(f.y), __float_as_uint(f.x), 0x07060302u);
}
__device__ __forceinline__ uint32_t w19s_sort_key(uint32_t u) { return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u); }
__device__ __forceinline__ int32_t w19s_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = __hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w19s_skip(const int32_t* d_skip_flag) {
    return (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0);
}
__device__ __forceinline__ void w19s_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
template <int CTRL>
__device__ __forceinline__ uint32_t w19s_dpp_u(uint32_t v) { return __builtin_amdgcn_update_dpp(v, v, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w19s_perm16_u(uint32_t v, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w19s_permx16_u(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float w19s_sub8_sum(float v) {
    v += __uint_as_float(w19s_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w19s_dpp_u<0x4e>(__float_as_uint(v)));
    return v + __uint_as_float(w19s_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
}
__device__ __forceinline__ float w19s_wave_sum(float v) {
    v = w19s_sub8_sum(v);
    v += __uint_as_float(w19s_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w19s_permx16_u(__float_as_uint(v)));
}
__device__ __forceinline__ uint32_t w19s_wave_sum_u32(uint32_t v) {
    v += w19s_dpp_u<0xb1>(v); v += w19s_dpp_u<0x4e>(v);
    v += w19s_perm16_u(v, 0x32107654u, 0xba98fedcu);
    v += w19s_perm16_u(v, 0xfedcba98u, 0x76543210u);
    return v + w19s_permx16_u(v);
}
__device__ __forceinline__ float w19s_wave_max(float v) {
    v = fmaxf(v, __uint_as_float(w19s_dpp_u<0xb1>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w19s_dpp_u<0x4e>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w19s_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w19s_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, __uint_as_float(w19s_permx16_u(__float_as_uint(v))));
}
__device__ __forceinline__ int8_t w19s_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    return static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
}
__device__ __forceinline__ void w19s_find_hist_cutoff(
    const uint32_t* hist, uint32_t target, uint32_t init_cum, int tid, int wid, int lane,
    uint32_t* sh_wsum, uint32_t& out_bin, uint32_t& out_gt) {
    const int base = wid * 128 + lane * 4;
    const uint32_t ws = w19s_wave_sum_u32(hist[base] + hist[base + 1] + hist[base + 2] + hist[base + 3]);
    if (lane == 0) sh_wsum[wid] = ws;
    w19s_lds_barrier();
    if (tid == 0) {
        uint32_t cum = init_cum; int cw = 0;
        for (int w = 7; w >= 0; --w) { if (cum + sh_wsum[w] >= target) { cw = w; break; } cum += sh_wsum[w]; }
        uint32_t cb = 0;
        for (int b = cw * 128 + 127; b >= cw * 128; --b) { if (cum + hist[b] >= target) { cb = static_cast<uint32_t>(b); break; } cum += hist[b]; }
        out_bin = cb; out_gt = cum;
    }
}

}  // namespace

extern "C" {

// Wave 36B: Stage 1 Split-KV 8-lane/tok uint4 b128 L2-shared DSA scorer (fdot2_bf16, 0 sub16B_NT, 0 v_div).
__global__ void __launch_bounds__(256) tf_ml5_w19_dsa_indexer_splitkv_score(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights,
    const uint8_t* __restrict__ k_idx_cache, const float* __restrict__ k_idx_scale,
    float* __restrict__ scores_buf, uint32_t* __restrict__ part_hist, int32_t* __restrict__ topk_out,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim,
    int32_t topk, int32_t n_splits, int32_t indirect) {
    if (w19s_skip(d_skip_flag)) return;
    const int32_t r = static_cast<int32_t>(blockIdx.x), s = static_cast<int32_t>(blockIdx.y);
    const int32_t eff_rows = w19s_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows || s >= n_splits) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int32_t seq_len = ((indirect != 0) ? (d_meta[1] + start_pos) : start_pos) + r + 1;
    if (seq_len <= 0) return;
    if (seq_len <= topk) {
        if (s == 0) {
            int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
            for (int32_t i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1;
        }
        return;
    }

    const int32_t p_beg = static_cast<int32_t>((static_cast<int64_t>(seq_len) * s) / n_splits);
    const int32_t p_end = static_cast<int32_t>((static_cast<int64_t>(seq_len) * (s + 1)) / n_splits);
    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    float* scores = scores_buf + static_cast<int64_t>(r) * stride;
    const uint16_t* qr = q_idx + static_cast<int64_t>(r) * n_heads * idx_dim;
    const float* wr = weights + static_cast<int64_t>(r) * n_heads;
    const float scale = rsqrtf(static_cast<float>(idx_dim)) * __builtin_amdgcn_rcpf(static_cast<float>(n_heads));

    __shared__ uint32_t hist[1024];
#pragma unroll
    for (int32_t b = tid; b < 1024; b += 256) hist[b] = 0u;
    w19s_lds_barrier();

    if (n_heads == 8 && idx_dim == 128) {
        const int sub = lane & 7, t_in_w = lane >> 3;
        uint4 q_bf0[8], q_bf1[8];
        float w_reg[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const uint4* q4 = reinterpret_cast<const uint4*>(qr + h * 128 + sub * 16);
            q_bf0[h] = q4[0]; q_bf1[h] = q4[1];
            w_reg[h] = wr[h] * scale;
        }
        for (int32_t p = p_beg + wid * 4 + t_in_w; p < p_end; p += 32) {
            const uint4 kw = *reinterpret_cast<const uint4*>(k_idx_cache + static_cast<int64_t>(p) * 128 + sub * 16);
            const uint32_t kb0 = w19s_fp8x2_bf16x2<false>(kw.x), kb1 = w19s_fp8x2_bf16x2<true>(kw.x);
            const uint32_t kb2 = w19s_fp8x2_bf16x2<false>(kw.y), kb3 = w19s_fp8x2_bf16x2<true>(kw.y);
            const uint32_t kb4 = w19s_fp8x2_bf16x2<false>(kw.z), kb5 = w19s_fp8x2_bf16x2<true>(kw.z);
            const uint32_t kb6 = w19s_fp8x2_bf16x2<false>(kw.w), kb7 = w19s_fp8x2_bf16x2<true>(kw.w);
            const float ks = k_idx_scale[p];
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                float d = w19s_bf16_dot2(q_bf0[h].x, kb0, 0.0f);
                d = w19s_bf16_dot2(q_bf0[h].y, kb1, d); d = w19s_bf16_dot2(q_bf0[h].z, kb2, d); d = w19s_bf16_dot2(q_bf0[h].w, kb3, d);
                d = w19s_bf16_dot2(q_bf1[h].x, kb4, d); d = w19s_bf16_dot2(q_bf1[h].y, kb5, d);
                d = w19s_bf16_dot2(q_bf1[h].z, kb6, d); d = w19s_bf16_dot2(q_bf1[h].w, kb7, d);
                const float dot = w19s_sub8_sum(d) * ks;
                if (sub == 0) total = fmaf(w_reg[h], (dot > 0.0f ? dot : 0.0f), total);
            }
            if (sub == 0) {
                const float safe_v = isnan(total) ? -1e30f : total;
                scores[p] = safe_v;
                atomicAdd(&hist[w19s_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
            }
        }
    } else {
        for (int32_t p = p_beg + tid; p < p_end; p += 256) {
            const float ks = k_idx_scale[p];
            const uint8_t* kp = k_idx_cache + static_cast<int64_t>(p) * idx_dim;
            float total = 0.0f;
            for (int32_t h = 0; h < n_heads; ++h) {
                float dot = 0.0f;
                const uint16_t* qh = qr + static_cast<int64_t>(h) * idx_dim;
                for (int32_t d = 0; d < idx_dim; ++d) dot = fmaf(bf16_to_f32(qh[d]), fp8_e4m3_to_f32(kp[d]) * ks, dot);
                total = fmaf(wr[h] * scale, (dot > 0.0f ? dot : 0.0f), total);
            }
            const float safe_v = isnan(total) ? -1e30f : total;
            scores[p] = safe_v;
            atomicAdd(&hist[w19s_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
        }
    }
    w19s_lds_barrier();

    uint4* dst4 = reinterpret_cast<uint4*>(part_hist + (static_cast<int64_t>(r) * n_splits + s) * 1024);
    dst4[tid] = reinterpret_cast<const uint4*>(hist)[tid];
}

// Stage 2 Split-KV DSA histogram combine + vectorized float4 fine-pass radix top-K (SCOPE_AGENT guards).
__global__ void __launch_bounds__(256) tf_ml5_w19_dsa_indexer_splitkv_topk(
    const float* __restrict__ scores_buf, const uint32_t* __restrict__ part_hist, int32_t* __restrict__ topk_out,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t score_stride, int32_t topk, int32_t n_splits, int32_t indirect) {
    if (w19s_skip(d_skip_flag)) return;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t eff_rows = w19s_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int32_t seq_len = ((indirect != 0) ? (d_meta[1] + start_pos) : start_pos) + r + 1;
    if (seq_len <= topk) return;

    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    const float* scores = scores_buf + static_cast<int64_t>(r) * stride;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;

    __shared__ uint32_t hist[1024], sh_wsum[8], s_c1, s_gt1, s_cutoff20, s_out_cnt;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t* ph_row = part_hist + static_cast<int64_t>(r) * n_splits * 1024;
    for (int32_t s = 0; s < n_splits; ++s) {
        const uint4 v = reinterpret_cast<const uint4*>(ph_row + static_cast<int64_t>(s) * 1024)[tid];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    reinterpret_cast<uint4*>(hist)[tid] = acc;
    w19s_lds_barrier();

    w19s_find_hist_cutoff(hist, static_cast<uint32_t>(topk), 0u, tid, wid, lane, sh_wsum, s_c1, s_gt1);
    w19s_lds_barrier();
    reinterpret_cast<uint4*>(hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    w19s_lds_barrier();

    const uint32_t c1 = s_c1;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);
    const int32_t vec_n = aligned4 ? (seq_len >> 2) : 0;
    const float4* s4 = reinterpret_cast<const float4*>(scores);
    for (int32_t i = tid; i < vec_n; i += 256) {
        const float4 sv = s4[i];
        const uint32_t k0 = w19s_sort_key(__float_as_uint(sv.x)), k1 = w19s_sort_key(__float_as_uint(sv.y));
        const uint32_t k2 = w19s_sort_key(__float_as_uint(sv.z)), k3 = w19s_sort_key(__float_as_uint(sv.w));
        if ((k0 >> 22) == c1) atomicAdd(&hist[(k0 >> 12) & 1023u], 1u);
        if ((k1 >> 22) == c1) atomicAdd(&hist[(k1 >> 12) & 1023u], 1u);
        if ((k2 >> 22) == c1) atomicAdd(&hist[(k2 >> 12) & 1023u], 1u);
        if ((k3 >> 22) == c1) atomicAdd(&hist[(k3 >> 12) & 1023u], 1u);
    }
    for (int32_t p = (vec_n << 2) + tid; p < seq_len; p += 256) {
        const uint32_t key = w19s_sort_key(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    w19s_lds_barrier();

    uint32_t c2_tmp = 0u, dummy_gt = 0u;
    w19s_find_hist_cutoff(hist, static_cast<uint32_t>(topk), s_gt1, tid, wid, lane, sh_wsum, c2_tmp, dummy_gt);
    if (tid == 0) { s_cutoff20 = (c1 << 10) | c2_tmp; s_out_cnt = 0u; }
    w19s_lds_barrier();

    const uint32_t cutoff20 = s_cutoff20;
    for (int32_t i = tid; i < vec_n; i += 256) {
        const float4 sv = s4[i];
        const float fv[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((w19s_sort_key(__float_as_uint(fv[j])) >> 12) > cutoff20) {
                const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
                if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = i * 4 + j;
            }
        }
    }
    for (int32_t p = (vec_n << 2) + tid; p < seq_len; p += 256) {
        if ((w19s_sort_key(__float_as_uint(scores[p])) >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w19s_lds_barrier();

    for (int32_t i = tid; i < vec_n; i += 256) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const float4 sv = s4[i];
        const float fv[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((w19s_sort_key(__float_as_uint(fv[j])) >> 12) == cutoff20) {
                const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
                if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = i * 4 + j;
            }
        }
    }
    for (int32_t p = (vec_n << 2) + tid; p < seq_len; p += 256) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        if ((w19s_sort_key(__float_as_uint(scores[p])) >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w19s_lds_barrier();
    for (int32_t i = static_cast<int32_t>(s_out_cnt) + tid; i < topk; i += 256) out_idx[i] = -1;
}

// Wave 36B: Stage 1 FlashDecoding Split-KV Sparse MQA (single-inst uint4 K+V b128, 0 sub16B_NT, ds_store_b128).
__global__ void __launch_bounds__(256, 3) tf_ml5_w19_sparse_mqa_splitkv(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    int32_t n_splits, float scale, int32_t indirect) {
    if (w19s_skip(d_skip_flag)) return;
    const int r = static_cast<int>(blockIdx.x), h0 = static_cast<int>(blockIdx.y) * 8, s = static_cast<int>(blockIdx.z);
    const int32_t eff_rows = w19s_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows || h0 >= n_heads || s >= n_splits || head_dim != 256) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, l16 = lane & 15;
    const int nh_blk = min(8, n_heads - h0);
    __shared__ __align__(16) uint16_t sh_q[8 * 256];
    __shared__ __align__(16) union {
        uint4 kv[8][32];
        float acc[2][8 * 256];
    } sh;
    __shared__ float sh_m[2][8], sh_l[2][8];

    const uint16_t* qbase = q + (static_cast<int64_t>(r) * n_heads + h0) * 256;
    for (int i = tid; i < nh_blk * 32; i += 256) reinterpret_cast<uint4*>(sh_q)[i] = reinterpret_cast<const uint4*>(qbase)[i];

    const int32_t seq_len = ((indirect != 0) ? d_meta[1] : start_pos) + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + static_cast<int64_t>(r) * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int limit = use_tk ? topk : seq_len;
    const int p_beg = (limit * s) / n_splits, p_end = (limit * (s + 1)) / n_splits;
    const float sl = scale * 1.4426950408889634f;
    const uint8_t* kv_base = (half == 0) ? k_cache : v_cache;

    float m[8], l[8], acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }
    w19s_lds_barrier();

    for (int p = p_beg + wid; p < p_end; p += 8) {
        const int32_t kp = use_tk ? tk_row[p] : p;
        if (kp < 0 || kp >= seq_len) continue;
        // Single non-divergent 16B b128 load fetches K (half 0) + V (half 1) into wave-private LDS (0 barrier).
        sh.kv[wid][lane] = *reinterpret_cast<const uint4*>(kv_base + static_cast<int64_t>(kp) * 256 + l16 * 16);
        asm volatile("s_wait_dscnt 0" ::: "memory");
        const uint2 kr = reinterpret_cast<const uint2*>(sh.kv[wid])[lane];
        const uint2 vr = reinterpret_cast<const uint2*>(sh.kv[wid] + 16)[lane];
        const uint32_t kw[4] = {
            w19s_fp8x2_bf16x2<false>(kr.x), w19s_fp8x2_bf16x2<true>(kr.x),
            w19s_fp8x2_bf16x2<false>(kr.y), w19s_fp8x2_bf16x2<true>(kr.y)};
        const float ks = k_scale[kp], vs = v_scale[kp];
        const w19s_f2 v01 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.x, false), v23 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.x, true);
        const w19s_f2 v45 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.y, false), v67 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.y, true);
        const float vf[8] = {v01.x * vs, v01.y * vs, v23.x * vs, v23.y * vs, v45.x * vs, v45.y * vs, v67.x * vs, v67.y * vs};
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < nh_blk) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + h * 256 + lane * 8);
                float dot = w19s_bf16_dot2(qp.x, kw[0], 0.0f);
                dot = w19s_bf16_dot2(qp.y, kw[1], dot); dot = w19s_bf16_dot2(qp.z, kw[2], dot); dot = w19s_bf16_dot2(qp.w, kw[3], dot);
                const float score = w19s_wave_sum(dot) * ks * sl;
                if (score > m[h]) {
                    const float alpha = exp2f(m[h] - score);
                    m[h] = score; l[h] = l[h] * alpha + 1.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(alpha, acc[h][j], vf[j]);
                } else {
                    const float pw = exp2f(score - m[h]);
                    l[h] += pw;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(pw, vf[j], acc[h][j]);
                }
            }
        }
    }
    w19s_lds_barrier();

#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < nh_blk) {
            const int buf = h & 1;
            *reinterpret_cast<float4*>(&sh.acc[buf][wid * 256 + lane * 8 + 0]) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            *reinterpret_cast<float4*>(&sh.acc[buf][wid * 256 + lane * 8 + 4]) = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
            if (lane == 0) { sh_m[buf][wid] = m[h]; sh_l[buf][wid] = l[h]; }
            w19s_lds_barrier();
            float mx = -1e30f;
#pragma unroll
            for (int w = 0; w < 8; ++w) if (sh_l[buf][w] > 0.0f) mx = fmaxf(mx, sh_m[buf][w]);
            float lsum = 0.0f, asum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sh_l[buf][w] > 0.0f) {
                    const float sc = exp2f(sh_m[buf][w] - mx);
                    lsum = fmaf(sh_l[buf][w], sc, lsum);
                    asum = fmaf(sh.acc[buf][w * 256 + tid], sc, asum);
                }
            }
            const int64_t slot_idx = (static_cast<int64_t>(r) * n_heads + h0 + h) * n_splits + s;
            part_o[slot_idx * 256 + tid] = asum;
            if (tid == 0) { part_ml[slot_idx * 2 + 0] = mx; part_ml[slot_idx * 2 + 1] = lsum; }
        }
    }
}

// Stage 2 FlashDecoding Split-KV online-softmax reduction (+ optional i8_g32 quant, 0 v_div, SCOPE_AGENT).
__global__ void __launch_bounds__(256) tf_ml5_w19_sparse_mqa_reduce(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    uint16_t* __restrict__ out, int8_t* __restrict__ out_xq, float* __restrict__ out_xsc,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t n_heads, int32_t n_splits, int32_t indirect) {
    if (w19s_skip(d_skip_flag)) return;
    const int r = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y);
    const int32_t eff_rows = w19s_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows || h >= n_heads) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int64_t rh = static_cast<int64_t>(r) * n_heads + h;
    const int64_t base_slot = rh * n_splits;
    __shared__ float sh_m[32], sh_l[32];
    if (tid < n_splits) {
        sh_m[tid] = part_ml[(base_slot + tid) * 2 + 0];
        sh_l[tid] = part_ml[(base_slot + tid) * 2 + 1];
    }
    w19s_lds_barrier();

    float mx = -1e30f;
    for (int s = 0; s < n_splits; ++s) if (sh_l[s] > 0.0f) mx = fmaxf(mx, sh_m[s]);
    float lsum = 0.0f, asum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = sh_l[s];
        if (ls > 0.0f) {
            const float sc = exp2f(sh_m[s] - mx);
            lsum = fmaf(ls, sc, lsum);
            asum = fmaf(part_o[(base_slot + s) * 256 + tid], sc, asum);
        }
    }
    const uint16_t b = f32_to_bf16_rn(lsum > 0.0f ? asum * __builtin_amdgcn_rcpf(lsum) : 0.0f);
    if (out != nullptr) out[rh * 256 + tid] = b;
    if (out_xq != nullptr && out_xsc != nullptr) {
        const float v = bf16_to_f32(b), am = w19s_wave_max(fabsf(v));
        out_xq[rh * 256 + tid] = w19s_quant_i8(v, (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f);
        if (lane == 0) out_xsc[rh * 8 + wid] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    }
}

}  // extern "C"

namespace {

__device__ __forceinline__ void w32_copy_sys_to_vram_1(uint8_t* dst, const uint8_t* src, int64_t bytes) {
    if (dst == nullptr || src == nullptr || bytes <= 0) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    const size_t nbytes = static_cast<size_t>(bytes);
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 7u) == 0u) {
        uint64_t* d8 = reinterpret_cast<uint64_t*>(dst);
        const uint64_t* s8 = reinterpret_cast<const uint64_t*>(src);
        const size_t n8 = nbytes >> 3, off = n8 << 3;
        for (size_t i = tid; i < n8; i += stride) d8[i] = __hip_atomic_load(s8 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((nbytes & 4u) != 0u && tid == 0u)
            *reinterpret_cast<uint32_t*>(dst + off) = __hip_atomic_load(reinterpret_cast<const uint32_t*>(src + off), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = tid, n4 = nbytes >> 2; i < n4; i += stride) d4[i] = __hip_atomic_load(s4 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const size_t boff = nbytes & ~static_cast<size_t>(3u);
    if (tid < (nbytes - boff)) dst[boff + tid] = __hip_atomic_load(src + boff + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void w32_copy_vram_to_sys_1(uint8_t* dst, const uint8_t* src, int64_t bytes) {
    if (dst == nullptr || src == nullptr || bytes <= 0) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    const size_t nbytes = static_cast<size_t>(bytes);
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 7u) == 0u) {
        uint64_t* d8 = reinterpret_cast<uint64_t*>(dst);
        const uint64_t* s8 = reinterpret_cast<const uint64_t*>(src);
        const size_t n8 = nbytes >> 3, off = n8 << 3;
        for (size_t i = tid; i < n8; i += stride) __hip_atomic_store(d8 + i, s8[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((nbytes & 4u) != 0u && tid == 0u)
            __hip_atomic_store(reinterpret_cast<uint32_t*>(dst + off), *reinterpret_cast<const uint32_t*>(src + off), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = tid, n4 = nbytes >> 2; i < n4; i += stride) __hip_atomic_store(d4 + i, s4[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace

extern "C" {

// Wave 32A/36D: L2/MALL-coherent Host(SCOPE_SYS)->VRAM copy (1..4 regions); eliminates gfx1201 SDMA stale-L2 hazard.
__global__ void __launch_bounds__(256) tf_ml5_w32_copy_sys_to_vram(
    uint8_t* __restrict__ d0, const uint8_t* __restrict__ s0, int64_t b0,
    uint8_t* __restrict__ d1, const uint8_t* __restrict__ s1, int64_t b1,
    uint8_t* __restrict__ d2, const uint8_t* __restrict__ s2, int64_t b2,
    uint8_t* __restrict__ d3, const uint8_t* __restrict__ s3, int64_t b3) {
    w32_copy_sys_to_vram_1(d0, s0, b0); w32_copy_sys_to_vram_1(d1, s1, b1);
    w32_copy_sys_to_vram_1(d2, s2, b2); w32_copy_sys_to_vram_1(d3, s3, b3);
}

// Wave 32A/36D: L2/MALL-coherent VRAM->Host(SCOPE_SYS) copy (1..6 regions) with explicit gfx1201 SCOPE_SYS writeback.
__global__ void __launch_bounds__(256) tf_ml5_w32_copy_vram_to_sys(
    uint8_t* __restrict__ d0, const uint8_t* __restrict__ s0, int64_t b0,
    uint8_t* __restrict__ d1, const uint8_t* __restrict__ s1, int64_t b1,
    uint8_t* __restrict__ d2, const uint8_t* __restrict__ s2, int64_t b2,
    uint8_t* __restrict__ d3, const uint8_t* __restrict__ s3, int64_t b3,
    uint8_t* __restrict__ d4, const uint8_t* __restrict__ s4, int64_t b4,
    uint8_t* __restrict__ d5, const uint8_t* __restrict__ s5, int64_t b5) {
    w32_copy_vram_to_sys_1(d0, s0, b0); w32_copy_vram_to_sys_1(d1, s1, b1);
    w32_copy_vram_to_sys_1(d2, s2, b2); w32_copy_vram_to_sys_1(d3, s3, b3);
    w32_copy_vram_to_sys_1(d4, s4, b4); w32_copy_vram_to_sys_1(d5, s5, b5);
    asm volatile("global_wb scope:SCOPE_SYS\ns_wait_storecnt 0" ::: "memory");
}

}  // extern "C"
