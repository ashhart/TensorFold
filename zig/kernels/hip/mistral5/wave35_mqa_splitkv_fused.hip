// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 35A: Split-KV DSA/MQA fused & Batched MQA Quant (gfx1201).
#include "common.hpp"

namespace {

typedef __bf16 w35m_bf2 __attribute__((ext_vector_type(2)));
typedef float w35m_f2 __attribute__((ext_vector_type(2)));
typedef uint8_t __attribute__((address_space(1))) *w35m_gu8_ptr;
typedef float __attribute__((address_space(1))) *w35m_gf32_ptr;

__device__ __forceinline__ void w35m_lds_barrier() { asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w35m_store_lds_barrier() { asm volatile("s_wait_storecnt_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ void w35m_acq_dev_inv() { asm volatile("global_inv scope:SCOPE_DEV\ns_wait_loadcnt 0" ::: "memory"); }
__device__ __forceinline__ uint32_t w35m_dev_ld32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ float w35m_bf16_dot2(uint32_t w, uint32_t x, float acc) { return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w35m_bf2, w), __builtin_bit_cast(w35m_bf2, x), acc, false); }
template <bool HI>
__device__ __forceinline__ uint32_t w35m_fp8x2_bf16x2(uint32_t x) {
    const w35m_f2 f = __builtin_amdgcn_cvt_pk_f32_fp8(x, HI);
    const uint32_t a = __float_as_uint(f.x), b = __float_as_uint(f.y);
    return ((a + 0x7fffu + ((a >> 16) & 1u)) >> 16) | ((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
__device__ __forceinline__ uint32_t w35m_sort_key(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ int32_t w35m_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = static_cast<int32_t>(w35m_dev_ld32(d_actual_rows));
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w35m_is_skipped(const int32_t* d_skip_flag) {
    return (d_skip_flag != nullptr && w35m_dev_ld32(d_skip_flag) != 0u);
}
template <int CTRL>
__device__ __forceinline__ uint32_t w35m_dpp_u(uint32_t v) {
    return __builtin_amdgcn_update_dpp(v, v, CTRL, 0xf, 0xf, false);
}
__device__ __forceinline__ uint32_t w35m_perm16_u(uint32_t v, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w35m_permx16_u(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float w35m_grp4_max(float v) {
    v = fmaxf(v, __uint_as_float(w35m_dpp_u<0xb1>(__float_as_uint(v))));
    return fmaxf(v, __uint_as_float(w35m_dpp_u<0x4e>(__float_as_uint(v))));
}
__device__ __forceinline__ float w35m_wave_sum(float v) {
    v += __uint_as_float(w35m_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w35m_dpp_u<0x4e>(__float_as_uint(v)));
    v += __uint_as_float(w35m_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
    v += __uint_as_float(w35m_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w35m_permx16_u(__float_as_uint(v)));
}
__device__ __forceinline__ uint32_t w35m_wave_sum_u32(uint32_t v) {
    v += w35m_dpp_u<0xb1>(v); v += w35m_dpp_u<0x4e>(v);
    v += w35m_perm16_u(v, 0x32107654u, 0xba98fedcu);
    v += w35m_perm16_u(v, 0xfedcba98u, 0x76543210u);
    return v + w35m_permx16_u(v);
}
__device__ __forceinline__ float w35m_wave_max(float v) {
    v = w35m_grp4_max(v);
    v = fmaxf(v, __uint_as_float(w35m_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w35m_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, __uint_as_float(w35m_permx16_u(__float_as_uint(v))));
}
__device__ __forceinline__ int8_t w35m_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    return static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
}
__device__ __forceinline__ uint32_t w35m_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(w35m_quant_i8(a, inv))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(w35m_quant_i8(b, inv))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(w35m_quant_i8(c, inv))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(w35m_quant_i8(d, inv))) << 24);
}
__device__ __forceinline__ uint32_t w35m_pack_fp8_4(float a, float b, float c, float d) {
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), lo, true);
}
__device__ __forceinline__ void w35m_find_hist_cutoff(
    const uint32_t* hist, uint32_t target, uint32_t init_cum, int tid, int wid, int lane,
    uint32_t* sh_wsum, uint32_t& out_bin, uint32_t& out_gt) {
    const int base = wid * 128 + lane * 4;
    const uint32_t ws = w35m_wave_sum_u32(hist[base] + hist[base + 1] + hist[base + 2] + hist[base + 3]);
    if (lane == 0) sh_wsum[wid] = ws;
    w35m_lds_barrier();
    if (tid == 0) {
        uint32_t cum = init_cum;
        int cw = 0;
        for (int w = 7; w >= 0; --w) { if (cum + sh_wsum[w] >= target) { cw = w; break; } cum += sh_wsum[w]; }
        uint32_t cb = 0;
        for (int b = cw * 128 + 127; b >= cw * 128; --b) { if (cum + hist[b] >= target) { cb = static_cast<uint32_t>(b); break; } cum += hist[b]; }
        out_bin = cb; out_gt = cum;
    }
}
__device__ __forceinline__ void w35m_kv_quant_wave(
    const uint16_t* __restrict__ src, w35m_gu8_ptr dst_fp8, w35m_gf32_ptr dst_sc, int head_dim, int lane) {
    if (head_dim == 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + lane * 8);
        const float f0 = bf16_to_f32(raw.x & 0xffffu), f1 = bf16_to_f32(raw.x >> 16);
        const float f2 = bf16_to_f32(raw.y & 0xffffu), f3 = bf16_to_f32(raw.y >> 16);
        const float f4 = bf16_to_f32(raw.z & 0xffffu), f5 = bf16_to_f32(raw.z >> 16);
        const float f6 = bf16_to_f32(raw.w & 0xffffu), f7 = bf16_to_f32(raw.w >> 16);
        const float am = w35m_wave_max(fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                                             fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)))));
        const float sc = (am > 0.0f) ? (am / 448.0f) : 1.0f, inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
        if (lane == 0) *dst_sc = sc;
        *reinterpret_cast<uint2 __attribute__((address_space(1)))*>(dst_fp8 + lane * 8) =
            make_uint2(w35m_pack_fp8_4(f0 * inv, f1 * inv, f2 * inv, f3 * inv),
                       w35m_pack_fp8_4(f4 * inv, f5 * inv, f6 * inv, f7 * inv));
        return;
    }
    float am = 0.0f;
    for (int d = lane; d < head_dim; d += 32) am = fmaxf(am, fabsf(bf16_to_f32(src[d])));
    am = w35m_wave_max(am);
    const float sc = (am > 0.0f) ? (am / 448.0f) : 1.0f, inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    for (int d = lane; d < head_dim; d += 32) dst_fp8[d] = f32_to_fp8_e4m3(bf16_to_f32(src[d]) * inv);
}
__device__ __forceinline__ void w35m_idx_ln_quant_wave(
    const uint16_t* __restrict__ raw, const uint16_t* __restrict__ nw, const uint16_t* __restrict__ nb,
    w35m_gu8_ptr dst_fp8, w35m_gf32_ptr dst_sc, int idx_dim, float eps, int lane) {
    if (idx_dim == 128) {
        const uint2 xr = *reinterpret_cast<const uint2*>(raw + lane * 4);
        const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
        const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
        const float mean = w35m_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
        const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
        const float inv_std = rsqrtf(w35m_wave_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * (1.0f / 128.0f) + eps);
        const uint2 wr = *reinterpret_cast<const uint2*>(nw + lane * 4), br = *reinterpret_cast<const uint2*>(nb + lane * 4);
        const float y0 = bf16_to_f32(f32_to_bf16_rn(fmaf(d0 * inv_std, bf16_to_f32(wr.x & 0xffffu), bf16_to_f32(br.x & 0xffffu))));
        const float y1 = bf16_to_f32(f32_to_bf16_rn(fmaf(d1 * inv_std, bf16_to_f32(wr.x >> 16), bf16_to_f32(br.x >> 16))));
        const float y2 = bf16_to_f32(f32_to_bf16_rn(fmaf(d2 * inv_std, bf16_to_f32(wr.y & 0xffffu), bf16_to_f32(br.y & 0xffffu))));
        const float y3 = bf16_to_f32(f32_to_bf16_rn(fmaf(d3 * inv_std, bf16_to_f32(wr.y >> 16), bf16_to_f32(br.y >> 16))));
        const float am = w35m_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float sc = (am > 0.0f) ? (am / 448.0f) : 1.0f, inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
        if (lane == 0) *dst_sc = sc;
        *reinterpret_cast<uint32_t __attribute__((address_space(1)))*>(dst_fp8 + lane * 4) =
            w35m_pack_fp8_4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
        return;
    }
    float s = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) s += bf16_to_f32(raw[d]);
    const float mean = w35m_wave_sum(s) / static_cast<float>(idx_dim);
    float vs = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) { const float df = bf16_to_f32(raw[d]) - mean; vs = fmaf(df, df, vs); }
    const float inv_std = rsqrtf(w35m_wave_sum(vs) / static_cast<float>(idx_dim) + eps);
    float am = 0.0f;
    for (int d = lane; d < idx_dim; d += 32)
        am = fmaxf(am, fabsf(bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(raw[d]) - mean) * inv_std * bf16_to_f32(nw[d]) + bf16_to_f32(nb[d])))));
    am = w35m_wave_max(am);
    const float sc = (am > 0.0f) ? (am / 448.0f) : 1.0f, inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    for (int d = lane; d < idx_dim; d += 32)
        dst_fp8[d] = f32_to_fp8_e4m3(bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(raw[d]) - mean) * inv_std * bf16_to_f32(nw[d]) + bf16_to_f32(nb[d]))) * inv);
}

}  // namespace

extern "C" {

// Kernel 6: Single-launch Split-KV DSA Indexer + atomic last-CTA Radix Top-K (kills 11 launches/rd on B=1).
__global__ void __launch_bounds__(256) tf_ml5_w35_dsa_indexer_splitkv_fused(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights,
    const uint8_t* __restrict__ k_idx_cache, const float* __restrict__ k_idx_scale,
    float* __restrict__ scores_buf, uint32_t* __restrict__ part_hist, int32_t* __restrict__ topk_out,
    uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_meta,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim,
    int32_t topk, int32_t n_splits, int32_t indirect) {
    if (w35m_is_skipped(d_skip_flag)) return;
    const int32_t r = static_cast<int32_t>(blockIdx.x), s = static_cast<int32_t>(blockIdx.y);
    if (r >= w35m_clamp_rows(d_actual_rows, rows) || s >= n_splits) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int32_t seq_len = ((indirect != 0) ? (d_meta[1] + start_pos) : start_pos) + r + 1;
    if (seq_len <= 0) return;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) {
        if (s == 0) for (int32_t i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }

    const int32_t p_beg = static_cast<int32_t>((static_cast<int64_t>(seq_len) * s) / n_splits);
    const int32_t p_end = static_cast<int32_t>((static_cast<int64_t>(seq_len) * (s + 1)) / n_splits);
    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    float* scores = scores_buf + static_cast<int64_t>(r) * stride;
    const uint16_t* qr = q_idx + static_cast<int64_t>(r) * n_heads * idx_dim;
    const float* wr = weights + static_cast<int64_t>(r) * n_heads;
    const float scale = rsqrtf(static_cast<float>(idx_dim)) / static_cast<float>(n_heads);

    __shared__ uint32_t hist[1024], sh_wsum[8], s_prev, s_c1, s_gt1, s_cutoff20, s_out_cnt;
    reinterpret_cast<uint4*>(hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    w35m_lds_barrier();

    if (n_heads == 8 && idx_dim == 128) {
        float4 q_reg[8]; float w_reg[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const uint2 qraw = *reinterpret_cast<const uint2*>(qr + h * 128 + lane * 4);
            q_reg[h] = make_float4(bf16_to_f32(qraw.x & 0xffffu), bf16_to_f32(qraw.x >> 16),
                                   bf16_to_f32(qraw.y & 0xffffu), bf16_to_f32(qraw.y >> 16));
            w_reg[h] = wr[h] * scale;
        }
        for (int32_t p = p_beg + wid; p < p_end; p += 8) {
            const uint32_t kw = reinterpret_cast<const uint32_t*>(k_idx_cache + static_cast<int64_t>(p) * 128)[lane];
            const w35m_f2 k01 = __builtin_amdgcn_cvt_pk_f32_fp8(kw, false), k23 = __builtin_amdgcn_cvt_pk_f32_fp8(kw, true);
            const float ks = k_idx_scale[p];
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float d = fmaf(q_reg[h].x, k01.x, fmaf(q_reg[h].y, k01.y, fmaf(q_reg[h].z, k23.x, q_reg[h].w * k23.y)));
                const float dot = w35m_wave_sum(d) * ks;
                if (lane == 0) total = fmaf(w_reg[h], (dot > 0.0f ? dot : 0.0f), total);
            }
            if (lane == 0) {
                const float safe_v = isnan(total) ? -1e30f : total;
                scores[p] = safe_v;
                atomicAdd(&hist[w35m_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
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
            atomicAdd(&hist[w35m_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
        }
    }
    w35m_lds_barrier();

    uint32_t* ph_dst = part_hist + (static_cast<int64_t>(r) * n_splits + s) * 1024;
    reinterpret_cast<uint4*>(ph_dst)[tid] = reinterpret_cast<const uint4*>(hist)[tid];
    w35m_store_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[r], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w35m_lds_barrier();
    if (s_prev != static_cast<uint32_t>(n_splits - 1)) return;
    w35m_acq_dev_inv();
    if (tid == 0) __hip_atomic_store(&done_cnt[r], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t* ph_row = part_hist + static_cast<int64_t>(r) * n_splits * 1024;
    for (int32_t k = 0; k < n_splits; ++k) {
        const uint4 hv = reinterpret_cast<const uint4*>(ph_row + static_cast<int64_t>(k) * 1024)[tid];
        acc.x += hv.x; acc.y += hv.y; acc.z += hv.z; acc.w += hv.w;
    }
    reinterpret_cast<uint4*>(hist)[tid] = acc;
    w35m_lds_barrier();
    w35m_find_hist_cutoff(hist, static_cast<uint32_t>(topk), 0u, tid, wid, lane, sh_wsum, s_c1, s_gt1);
    w35m_lds_barrier();
    reinterpret_cast<uint4*>(hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    w35m_lds_barrier();

    const uint32_t c1 = s_c1;
    for (int32_t p = tid; p < seq_len; p += 256) {
        const uint32_t key = w35m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    w35m_lds_barrier();
    uint32_t c2_tmp = 0u, dummy_gt = 0u;
    w35m_find_hist_cutoff(hist, static_cast<uint32_t>(topk), s_gt1, tid, wid, lane, sh_wsum, c2_tmp, dummy_gt);
    if (tid == 0) { s_cutoff20 = (c1 << 10) | c2_tmp; s_out_cnt = 0u; }
    w35m_lds_barrier();

    const uint32_t cutoff20 = s_cutoff20;
    for (int32_t p = tid; p < seq_len; p += 256) {
        if ((w35m_sort_key(__float_as_uint(scores[p])) >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w35m_lds_barrier();
    for (int32_t p = tid; p < seq_len; p += 256) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        if ((w35m_sort_key(__float_as_uint(scores[p])) >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w35m_lds_barrier();
    for (int32_t i = static_cast<int32_t>(s_out_cnt) + tid; i < topk; i += 256) out_idx[i] = -1;
}

// Kernel 7 (Wave 41C): Wave 36B uint4 K+V b128 Split-KV Sparse MQA + 0-fence last-CTA Reduce + i8_g32 Quant.
__global__ void __launch_bounds__(256, 3) tf_ml5_w35_sparse_mqa_splitkv_fused(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    float* __restrict__ part_o, float* __restrict__ part_ml, uint16_t* __restrict__ out,
    int8_t* __restrict__ out_xq, float* __restrict__ out_xsc, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    int32_t n_splits, float scale, int32_t indirect) {
    if (w35m_is_skipped(d_skip_flag)) return;
    const int r = static_cast<int>(blockIdx.x), h_blk = static_cast<int>(blockIdx.y), h0 = h_blk * 8, s = static_cast<int>(blockIdx.z);
    if (r >= w35m_clamp_rows(d_actual_rows, rows) || h0 >= n_heads || s >= n_splits || head_dim != 256) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, l16 = lane & 15;
    const int nh_blk = min(8, n_heads - h0);
    __shared__ __align__(16) uint16_t sh_q[8 * 256];
    __shared__ __align__(16) union {
        uint4 kv[8][32];
        float acc[2][8 * 256];
    } sh;
    __shared__ float sh_m[2][8], sh_l[2][8];
    __shared__ uint32_t s_prev;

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
    for (int h = 0; h < 8; ++h) { m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }
    w35m_lds_barrier();

    for (int p = p_beg + wid; p < p_end; p += 8) {
        const int32_t kp = use_tk ? tk_row[p] : p;
        if (kp < 0 || kp >= seq_len) continue;
        sh.kv[wid][lane] = *reinterpret_cast<const uint4*>(kv_base + static_cast<int64_t>(kp) * 256 + l16 * 16);
        asm volatile("s_wait_dscnt 0" ::: "memory");
        const uint2 kr = reinterpret_cast<const uint2*>(sh.kv[wid])[lane];
        const uint2 vr = reinterpret_cast<const uint2*>(sh.kv[wid] + 16)[lane];
        const uint32_t kw[4] = {w35m_fp8x2_bf16x2<false>(kr.x), w35m_fp8x2_bf16x2<true>(kr.x),
                                w35m_fp8x2_bf16x2<false>(kr.y), w35m_fp8x2_bf16x2<true>(kr.y)};
        const float ks = k_scale[kp], vs = v_scale[kp];
        const w35m_f2 v01 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.x, false), v23 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.x, true);
        const w35m_f2 v45 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.y, false), v67 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.y, true);
        const float vf[8] = {v01.x * vs, v01.y * vs, v23.x * vs, v23.y * vs, v45.x * vs, v45.y * vs, v67.x * vs, v67.y * vs};
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < nh_blk) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + h * 256 + lane * 8);
                float dot = w35m_bf16_dot2(qp.x, kw[0], 0.0f);
                dot = w35m_bf16_dot2(qp.y, kw[1], dot); dot = w35m_bf16_dot2(qp.z, kw[2], dot); dot = w35m_bf16_dot2(qp.w, kw[3], dot);
                const float score = w35m_wave_sum(dot) * ks * sl;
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
    w35m_lds_barrier();

#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < nh_blk) {
            const int buf = h & 1;
            *reinterpret_cast<float4*>(&sh.acc[buf][wid * 256 + lane * 8 + 0]) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            *reinterpret_cast<float4*>(&sh.acc[buf][wid * 256 + lane * 8 + 4]) = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
            if (lane == 0) { sh_m[buf][wid] = m[h]; sh_l[buf][wid] = l[h]; }
            w35m_lds_barrier();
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

    const int gid = r * ((n_heads + 7) >> 3) + h_blk;
    w35m_store_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[gid], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    w35m_lds_barrier();
    if (s_prev != static_cast<uint32_t>(n_splits - 1)) return;
    w35m_acq_dev_inv();
    if (tid == 0) __hip_atomic_store(&done_cnt[gid], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    float* sh_rm = sh.acc[0];
    float* sh_rl = sh.acc[0] + 32;
    for (int h = 0; h < nh_blk; ++h) {
        const int64_t rh = static_cast<int64_t>(r) * n_heads + h0 + h, base_slot = rh * n_splits;
        if (tid < n_splits) {
            sh_rm[tid] = part_ml[(base_slot + tid) * 2 + 0];
            sh_rl[tid] = part_ml[(base_slot + tid) * 2 + 1];
        }
        w35m_lds_barrier();
        float mx = -1e30f;
        for (int k = 0; k < n_splits; ++k) if (sh_rl[k] > 0.0f) mx = fmaxf(mx, sh_rm[k]);
        float lsum = 0.0f, asum = 0.0f;
        for (int k = 0; k < n_splits; ++k) {
            const float ls = sh_rl[k];
            if (ls > 0.0f) {
                const float sc = exp2f(sh_rm[k] - mx);
                lsum = fmaf(ls, sc, lsum);
                asum = fmaf(part_o[(base_slot + k) * 256 + tid], sc, asum);
            }
        }
        const uint16_t b = f32_to_bf16_rn(lsum > 0.0f ? asum * __builtin_amdgcn_rcpf(lsum) : 0.0f);
        if (out != nullptr) out[rh * 256 + tid] = b;
        if (out_xq != nullptr && out_xsc != nullptr) {
            const float v = bf16_to_f32(b), am = w35m_wave_max(fabsf(v));
            out_xq[rh * 256 + tid] = w35m_quant_i8(v, (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f);
            if (lane == 0) out_xsc[rh * 8 + wid] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
        w35m_lds_barrier();
    }
}

// Kernel 8: Batched MQA idx-K LN + FP8 KV write + idx-Q LN + fused i8_g32 quant (kills 11 quant launches/rd on x8).
__global__ void __launch_bounds__(256) tf_ml5_w35_mqa_ln_kv_write_quant_batch(
    const uint16_t* __restrict__ mqa_k, const uint16_t* __restrict__ mqa_v,
    const uint16_t* __restrict__ idx_k_raw, const uint16_t* __restrict__ idx_k_nw, const uint16_t* __restrict__ idx_k_nb,
    const uint16_t* __restrict__ norm_in, const uint16_t* __restrict__ idx_q_nw, const uint16_t* __restrict__ idx_q_nb,
    uint16_t* __restrict__ idx_q_out, int8_t* __restrict__ idx_q_xq, float* __restrict__ idx_q_xsc,
    const uint64_t* __restrict__ cache_ptrs, const int32_t* __restrict__ pos_arr,
    int32_t rows, int32_t head_dim, int32_t idx_dim, int32_t dim, float eps) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (blockIdx.y == 0) {
        const int64_t pos = static_cast<int64_t>(pos_arr[r]);
        if (pos < 0) return;
        const uint64_t* cp = cache_ptrs + static_cast<int64_t>(r) * 6;
        if (wid == 0 && idx_k_raw != nullptr && cp[4] != 0 && cp[5] != 0)
            w35m_idx_ln_quant_wave(idx_k_raw + static_cast<int64_t>(r) * idx_dim, idx_k_nw, idx_k_nb,
                                   reinterpret_cast<w35m_gu8_ptr>(cp[4]) + pos * idx_dim,
                                   reinterpret_cast<w35m_gf32_ptr>(cp[5]) + pos, idx_dim, eps, lane);
        else if (wid == 1)
            w35m_kv_quant_wave(mqa_k + static_cast<int64_t>(r) * head_dim,
                               reinterpret_cast<w35m_gu8_ptr>(cp[0]) + pos * head_dim,
                               reinterpret_cast<w35m_gf32_ptr>(cp[1]) + pos, head_dim, lane);
        else if (wid == 2)
            w35m_kv_quant_wave(mqa_v + static_cast<int64_t>(r) * head_dim,
                               reinterpret_cast<w35m_gu8_ptr>(cp[2]) + pos * head_dim,
                               reinterpret_cast<w35m_gf32_ptr>(cp[3]) + pos, head_dim, lane);
        return;
    }

    if (norm_in == nullptr || (idx_q_out == nullptr && idx_q_xq == nullptr) || dim <= 0 || dim > 4096 || (dim & 31) != 0) return;
    const int n8 = dim >> 3, ng = dim >> 5;
    const int64_t roff = static_cast<int64_t>(r) * dim;
    const uint4* s4 = reinterpret_cast<const uint4*>(norm_in + roff);
    __shared__ float s_red[8];
    uint4 xv[2];
    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            xv[g] = s4[ch];
            sum += (bf16_to_f32(xv[g].x & 0xffffu) + bf16_to_f32(xv[g].x >> 16)) +
                   (bf16_to_f32(xv[g].y & 0xffffu) + bf16_to_f32(xv[g].y >> 16)) +
                   (bf16_to_f32(xv[g].z & 0xffffu) + bf16_to_f32(xv[g].z >> 16)) +
                   (bf16_to_f32(xv[g].w & 0xffffu) + bf16_to_f32(xv[g].w >> 16));
        }
    }
    const float wsum = w35m_wave_sum(sum);
    if (lane == 0) s_red[wid] = wsum;
    w35m_lds_barrier();
    const float mean = (((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) + ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]))) / static_cast<float>(dim);

    float vs = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const float d0 = bf16_to_f32(xv[g].x & 0xffffu) - mean, d1 = bf16_to_f32(xv[g].x >> 16) - mean;
            const float d2 = bf16_to_f32(xv[g].y & 0xffffu) - mean, d3 = bf16_to_f32(xv[g].y >> 16) - mean;
            const float d4 = bf16_to_f32(xv[g].z & 0xffffu) - mean, d5 = bf16_to_f32(xv[g].z >> 16) - mean;
            const float d6 = bf16_to_f32(xv[g].w & 0xffffu) - mean, d7 = bf16_to_f32(xv[g].w >> 16) - mean;
            vs += ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7));
        }
    }
    const float wvs = w35m_wave_sum(vs);
    if (lane == 0) s_red[wid] = wvs;
    w35m_lds_barrier();
    const float inv_std = rsqrtf((((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) + ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]))) / static_cast<float>(dim) + eps);

    const uint4* w4 = reinterpret_cast<const uint4*>(idx_q_nw);
    const uint4* b4 = reinterpret_cast<const uint4*>(idx_q_nb);
    uint4* d4 = (idx_q_out != nullptr) ? reinterpret_cast<uint4*>(idx_q_out + roff) : nullptr;
    uint2* q2 = (idx_q_xq != nullptr) ? reinterpret_cast<uint2*>(idx_q_xq + roff) : nullptr;
    const bool do_q = (q2 != nullptr && idx_q_xsc != nullptr);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const uint4 ww = w4[ch], bb = b4[ch];
            const float y0 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].x & 0xffffu) - mean) * inv_std * bf16_to_f32(ww.x & 0xffffu) + bf16_to_f32(bb.x & 0xffffu)));
            const float y1 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].x >> 16) - mean) * inv_std * bf16_to_f32(ww.x >> 16) + bf16_to_f32(bb.x >> 16)));
            const float y2 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].y & 0xffffu) - mean) * inv_std * bf16_to_f32(ww.y & 0xffffu) + bf16_to_f32(bb.y & 0xffffu)));
            const float y3 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].y >> 16) - mean) * inv_std * bf16_to_f32(ww.y >> 16) + bf16_to_f32(bb.y >> 16)));
            const float y4 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].z & 0xffffu) - mean) * inv_std * bf16_to_f32(ww.z & 0xffffu) + bf16_to_f32(bb.z & 0xffffu)));
            const float y5 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].z >> 16) - mean) * inv_std * bf16_to_f32(ww.z >> 16) + bf16_to_f32(bb.z >> 16)));
            const float y6 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].w & 0xffffu) - mean) * inv_std * bf16_to_f32(ww.w & 0xffffu) + bf16_to_f32(bb.w & 0xffffu)));
            const float y7 = bf16_to_f32(f32_to_bf16_rn((bf16_to_f32(xv[g].w >> 16) - mean) * inv_std * bf16_to_f32(ww.w >> 16) + bf16_to_f32(bb.w >> 16)));
            if (d4 != nullptr)
                d4[ch] = make_uint4(f32_to_bf16_rn(y0) | (f32_to_bf16_rn(y1) << 16), f32_to_bf16_rn(y2) | (f32_to_bf16_rn(y3) << 16),
                                    f32_to_bf16_rn(y4) | (f32_to_bf16_rn(y5) << 16), f32_to_bf16_rn(y6) | (f32_to_bf16_rn(y7) << 16));
            if (do_q) {
                const float lmax = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                         fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
                const float gmax = w35m_grp4_max(lmax);
                const float qinv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
                q2[ch] = make_uint2(w35m_pack_i8_4(y0, y1, y2, y3, qinv), w35m_pack_i8_4(y4, y5, y6, y7, qinv));
                if ((lane & 3) == 0) idx_q_xsc[static_cast<int64_t>(r) * ng + (ch >> 2)] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
            }
        }
    }
}

}  // extern "C"
