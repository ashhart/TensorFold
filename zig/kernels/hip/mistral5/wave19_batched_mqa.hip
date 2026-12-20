// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 19A/35C batched (B=2..16, B*M<=64) fused MQA & DSA HIP kernels.
#include "common.hpp"

namespace {

typedef __bf16 w19m_bf2 __attribute__((ext_vector_type(2)));
typedef float w19m_f2 __attribute__((ext_vector_type(2)));
typedef uint8_t __attribute__((address_space(1)))* w19m_gu8_ptr;
typedef const uint8_t __attribute__((address_space(1)))* w19m_gcu8_ptr;
typedef float __attribute__((address_space(1)))* w19m_gf32_ptr;
typedef const float __attribute__((address_space(1)))* w19m_gcf32_ptr;
typedef uint32_t __attribute__((address_space(1)))* w19m_gu32_ptr;
typedef uint2 __attribute__((address_space(1)))* w19m_gu2_ptr;
typedef const uint4 __attribute__((address_space(1)))* w19m_gcu4_ptr;

__device__ __forceinline__ void w19m_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ float w19m_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w19m_bf2, w), __builtin_bit_cast(w19m_bf2, x), acc, false);
}
template <int CTRL>
__device__ __forceinline__ uint32_t w19m_dpp_u(uint32_t v) { return __builtin_amdgcn_update_dpp(v, v, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w19m_perm16_u(uint32_t v, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w19m_permx16_u(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float w19m_permx16_f(float v) { return __uint_as_float(w19m_permx16_u(__float_as_uint(v))); }
__device__ __forceinline__ float w19m_sub8_sum(float v) {
    v += __uint_as_float(w19m_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w19m_dpp_u<0x4e>(__float_as_uint(v)));
    return v + __uint_as_float(w19m_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
}
__device__ __forceinline__ float w19m_sum16(float v) {
    v = w19m_sub8_sum(v);
    return v + __uint_as_float(w19m_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
}
__device__ __forceinline__ float w19m_wave_sum(float v) { return w19m_sum16(v) + w19m_permx16_f(w19m_sum16(v)); }
__device__ __forceinline__ uint32_t w19m_wave_sum_u32(uint32_t v) {
    v += w19m_dpp_u<0xb1>(v);
    v += w19m_dpp_u<0x4e>(v);
    v += w19m_perm16_u(v, 0x32107654u, 0xba98fedcu);
    v += w19m_perm16_u(v, 0xfedcba98u, 0x76543210u);
    return v + w19m_permx16_u(v);
}
__device__ __forceinline__ float w19m_wave_max(float v) {
    v = fmaxf(v, __uint_as_float(w19m_dpp_u<0xb1>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w19m_dpp_u<0x4e>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w19m_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w19m_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, w19m_permx16_f(v));
}
__device__ __forceinline__ int8_t w19m_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    return static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
}
__device__ __forceinline__ uint32_t w19m_pack_fp8x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
}
template <bool HI>
__device__ __forceinline__ uint32_t w19m_fp8x2_bf16x2(uint32_t x) {
    const w19m_f2 f = __builtin_amdgcn_cvt_pk_f32_fp8(x, HI);
    // All 256 FP8 E4M3 values have <= 3 mantissa bits, so FP32 bits [15:0] are identically 0.
    return __builtin_amdgcn_perm(__float_as_uint(f.y), __float_as_uint(f.x), 0x07060302u);
}
__device__ __forceinline__ uint32_t w19m_sort_key(uint32_t u) { return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u); }

__device__ __forceinline__ void w19m_kv_quant_wave(
    const uint16_t* src, w19m_gu8_ptr dst, w19m_gf32_ptr dst_scale, int32_t head_dim, int lane) {
    if (head_dim == 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + lane * 8);
        const float v0 = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xffffu)), v1 = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        const float v2 = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xffffu)), v3 = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        const float v4 = bf16_to_f32(static_cast<uint16_t>(raw.z & 0xffffu)), v5 = bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        const float v6 = bf16_to_f32(static_cast<uint16_t>(raw.w & 0xffffu)), v7 = bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = w19m_wave_max(fmaxf(am, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))));
        const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
        const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 1.0f;
        if (lane == 0) *dst_scale = sc;
        *reinterpret_cast<w19m_gu2_ptr>(dst + lane * 8) = make_uint2(
            w19m_pack_fp8x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv),
            w19m_pack_fp8x4(v4 * inv, v5 * inv, v6 * inv, v7 * inv));
        return;
    }
    float am = 0.0f;
    for (int d = lane; d < head_dim; d += 32) am = fmaxf(am, fabsf(bf16_to_f32(src[d])));
    const float am_max = w19m_wave_max(am);
    const float sc = (am_max > 0.0f) ? (am_max * (1.0f / 448.0f)) : 1.0f;
    const float inv = (am_max > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am_max)) : 1.0f;
    if (lane == 0) *dst_scale = sc;
    for (int d = lane; d < head_dim; d += 32) {
        const float q = fminf(fmaxf(bf16_to_f32(src[d]) * inv, -448.0f), 448.0f);
        dst[d] = static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(q, 0.0f, 0u, false) & 0xffu);
    }
}

__device__ __forceinline__ void w19m_idx_ln_quant_wave(
    const uint16_t* raw, const uint16_t* w, const uint16_t* b,
    w19m_gu8_ptr dst, w19m_gf32_ptr dst_scale, int32_t idx_dim, float eps, int lane) {
    if (idx_dim == 128) {
        const uint2 xr = *reinterpret_cast<const uint2*>(raw + lane * 4);
        const uint2 wr = *reinterpret_cast<const uint2*>(w + lane * 4);
        const uint2 br = *reinterpret_cast<const uint2*>(b + lane * 4);
        const float x0 = bf16_to_f32(static_cast<uint16_t>(xr.x & 0xffffu)), x1 = bf16_to_f32(static_cast<uint16_t>(xr.x >> 16));
        const float x2 = bf16_to_f32(static_cast<uint16_t>(xr.y & 0xffffu)), x3 = bf16_to_f32(static_cast<uint16_t>(xr.y >> 16));
        const float mean = w19m_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
        const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
        const float inv_s = rsqrtf(w19m_wave_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * (1.0f / 128.0f) + eps);
        const float y0 = bf16r(d0 * inv_s * bf16_to_f32(static_cast<uint16_t>(wr.x & 0xffffu)) + bf16_to_f32(static_cast<uint16_t>(br.x & 0xffffu)));
        const float y1 = bf16r(d1 * inv_s * bf16_to_f32(static_cast<uint16_t>(wr.x >> 16)) + bf16_to_f32(static_cast<uint16_t>(br.x >> 16)));
        const float y2 = bf16r(d2 * inv_s * bf16_to_f32(static_cast<uint16_t>(wr.y & 0xffffu)) + bf16_to_f32(static_cast<uint16_t>(br.y & 0xffffu)));
        const float y3 = bf16r(d3 * inv_s * bf16_to_f32(static_cast<uint16_t>(wr.y >> 16)) + bf16_to_f32(static_cast<uint16_t>(br.y >> 16)));
        const float am = w19m_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
        const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 1.0f;
        if (lane == 0) *dst_scale = sc;
        *reinterpret_cast<w19m_gu32_ptr>(dst + lane * 4) = w19m_pack_fp8x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
        return;
    }
    const float inv_id = __builtin_amdgcn_rcpf(static_cast<float>(idx_dim));
    float sum = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) sum += bf16_to_f32(raw[d]);
    const float mean = w19m_wave_sum(sum) * inv_id;
    float vs = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) { const float df = bf16_to_f32(raw[d]) - mean; vs = fmaf(df, df, vs); }
    const float inv_s = rsqrtf(w19m_wave_sum(vs) * inv_id + eps);
    float am = 0.0f;
    for (int d = lane; d < idx_dim; d += 32)
        am = fmaxf(am, fabsf(bf16r((bf16_to_f32(raw[d]) - mean) * inv_s * bf16_to_f32(w[d]) + bf16_to_f32(b[d]))));
    const float am_max = w19m_wave_max(am);
    const float sc = (am_max > 0.0f) ? (am_max * (1.0f / 448.0f)) : 1.0f;
    const float inv = (am_max > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am_max)) : 1.0f;
    if (lane == 0) *dst_scale = sc;
    for (int d = lane; d < idx_dim; d += 32) {
        const float y = bf16r((bf16_to_f32(raw[d]) - mean) * inv_s * bf16_to_f32(w[d]) + bf16_to_f32(b[d]));
        dst[d] = static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(y * inv, -448.0f), 448.0f), 0.0f, 0u, false) & 0xffu);
    }
}

__device__ __forceinline__ void w19m_find_hist_cutoff(
    const uint32_t* hist, uint32_t target, uint32_t init_cum, int tid, int wid, int lane,
    uint32_t* sh_wsum, uint32_t& out_bin, uint32_t& out_gt) {
    const int base = wid * 128 + lane * 4;
    const uint32_t ws = w19m_wave_sum_u32(hist[base] + hist[base + 1] + hist[base + 2] + hist[base + 3]);
    if (lane == 0) sh_wsum[wid] = ws;
    w19m_lds_barrier();
    if (tid == 0) {
        uint32_t cum = init_cum;
        int cw = 0;
        for (int w = 7; w >= 0; --w) {
            if (cum + sh_wsum[w] >= target) { cw = w; break; }
            cum += sh_wsum[w];
        }
        uint32_t cb = 0;
        for (int b = cw * 128 + 127; b >= cw * 128; --b) {
            if (cum + hist[b] >= target) { cb = static_cast<uint32_t>(b); break; }
            cum += hist[b];
        }
        out_bin = cb; out_gt = cum;
    }
}

}  // namespace

extern "C" {

// Fused batched MQA idx-K LN + idx-Q LN (+ optional i8_g32 quant) + native-FP8 K/V/K_idx cache write (0 v_div).
__global__ void __launch_bounds__(256) tf_ml5_w19_mqa_ln_kv_write_batch(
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
        if (wid == 0) {
            if (idx_k_raw != nullptr && cp[4] != 0 && cp[5] != 0) {
                w19m_idx_ln_quant_wave(idx_k_raw + static_cast<int64_t>(r) * idx_dim, idx_k_nw, idx_k_nb,
                                       reinterpret_cast<w19m_gu8_ptr>(cp[4]) + pos * idx_dim,
                                       reinterpret_cast<w19m_gf32_ptr>(cp[5]) + pos, idx_dim, eps, lane);
            }
        } else if (wid == 1) {
            w19m_kv_quant_wave(mqa_k + static_cast<int64_t>(r) * head_dim,
                               reinterpret_cast<w19m_gu8_ptr>(cp[0]) + pos * head_dim,
                               reinterpret_cast<w19m_gf32_ptr>(cp[1]) + pos, head_dim, lane);
        } else if (wid == 2) {
            w19m_kv_quant_wave(mqa_v + static_cast<int64_t>(r) * head_dim,
                               reinterpret_cast<w19m_gu8_ptr>(cp[2]) + pos * head_dim,
                               reinterpret_cast<w19m_gf32_ptr>(cp[3]) + pos, head_dim, lane);
        }
        return;
    }

    const bool want_q = (idx_q_xq != nullptr && idx_q_xsc != nullptr && (dim & 31) == 0);
    if ((idx_q_out == nullptr && !want_q) || norm_in == nullptr) return;
    const uint16_t* src = norm_in + static_cast<int64_t>(r) * dim;
    uint16_t* dst = (idx_q_out != nullptr) ? (idx_q_out + static_cast<int64_t>(r) * dim) : nullptr;
    __shared__ float s_red[8];
    const float inv_dim = __builtin_amdgcn_rcpf(static_cast<float>(dim));
    float sum = 0.0f;
    const int n8 = dim >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    if ((dim & 7) == 0) {
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = s4[i];
            const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k)
                sum += bf16_to_f32(static_cast<uint16_t>(vw[k] & 0xffffu)) + bf16_to_f32(static_cast<uint16_t>(vw[k] >> 16));
        }
    } else {
        for (int c = tid; c < dim; c += 256) sum += bf16_to_f32(src[c]);
    }
    const float wsum = w19m_wave_sum(sum);
    if (lane == 0) s_red[wid] = wsum;
    w19m_lds_barrier();
    float tot_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot_sum += s_red[i];
    const float mean = tot_sum * inv_dim;

    float vs = 0.0f;
    if ((dim & 7) == 0) {
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = s4[i];
            const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float d0 = bf16_to_f32(static_cast<uint16_t>(vw[k] & 0xffffu)) - mean;
                const float d1 = bf16_to_f32(static_cast<uint16_t>(vw[k] >> 16)) - mean;
                vs = fmaf(d0, d0, fmaf(d1, d1, vs));
            }
        }
    } else {
        for (int c = tid; c < dim; c += 256) { const float df = bf16_to_f32(src[c]) - mean; vs = fmaf(df, df, vs); }
    }
    const float wvs = w19m_wave_sum(vs);
    if (lane == 0) s_red[wid] = wvs;
    w19m_lds_barrier();
    float tot_var = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot_var += s_red[i];
    const float inv_std = rsqrtf(tot_var * inv_dim + eps);

    if (want_q) {
        const int ng = dim >> 5;
        int8_t* dq = idx_q_xq + static_cast<int64_t>(r) * dim;
        float* dsc = idx_q_xsc + static_cast<int64_t>(r) * ng;
        for (int g = wid; g < ng; g += 8) {
            const int c = (g << 5) + lane;
            const uint16_t b = f32_to_bf16_rn((bf16_to_f32(src[c]) - mean) * inv_std *
                                              bf16_to_f32(idx_q_nw[c]) + bf16_to_f32(idx_q_nb[c]));
            if (dst != nullptr) dst[c] = b;
            const float v = bf16_to_f32(b), am = w19m_wave_max(fabsf(v));
            dq[c] = w19m_quant_i8(v, (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f);
            if (lane == 0) dsc[g] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
    } else if ((dim & 7) == 0) {
        const uint4* w4 = reinterpret_cast<const uint4*>(idx_q_nw), *b4 = reinterpret_cast<const uint4*>(idx_q_nb);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = s4[i], ww = w4[i], bb = b4[i];
            const uint32_t vw[4] = {v.x, v.y, v.z, v.w}, wg[4] = {ww.x, ww.y, ww.z, ww.w}, bg[4] = {bb.x, bb.y, bb.z, bb.w};
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float y0 = (bf16_to_f32(static_cast<uint16_t>(vw[k] & 0xffffu)) - mean) * inv_std *
                                 bf16_to_f32(static_cast<uint16_t>(wg[k] & 0xffffu)) + bf16_to_f32(static_cast<uint16_t>(bg[k] & 0xffffu));
                const float y1 = (bf16_to_f32(static_cast<uint16_t>(vw[k] >> 16)) - mean) * inv_std *
                                 bf16_to_f32(static_cast<uint16_t>(wg[k] >> 16)) + bf16_to_f32(static_cast<uint16_t>(bg[k] >> 16));
                ow[k] = static_cast<uint32_t>(f32_to_bf16_rn(y0)) | (static_cast<uint32_t>(f32_to_bf16_rn(y1)) << 16);
            }
            d4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (int c = tid; c < dim; c += 256)
            dst[c] = f32_to_bf16_rn((bf16_to_f32(src[c]) - mean) * inv_std * bf16_to_f32(idx_q_nw[c]) + bf16_to_f32(idx_q_nb[c]));
    }
}

// Wave 35C: 8-lane/tok uint4 b128 L2-shared batched DSA indexer (32 toks/CTA/iter, fdot2_bf16, 0 sub16B_NT, 0 v_div).
__global__ void __launch_bounds__(256) tf_ml5_w19_dsa_indexer_topk_batch(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights,
    const uint64_t* __restrict__ cache_ptrs, const int32_t* __restrict__ pos_arr,
    float* __restrict__ scores_buf, int32_t* __restrict__ topk_out,
    int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim, int32_t topk) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int32_t seq_len = pos_arr[r] + 1;
    if (seq_len <= 0) return;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) {
        for (int32_t i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }

    const uint64_t* cp = cache_ptrs + static_cast<int64_t>(r) * 6;
    w19m_gcu8_ptr k_idx_cache = reinterpret_cast<w19m_gcu8_ptr>(cp[4]);
    w19m_gcf32_ptr k_idx_scale = reinterpret_cast<w19m_gcf32_ptr>(cp[5]);
    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    float* scores = scores_buf + static_cast<int64_t>(r) * stride;
    const uint16_t* qr = q_idx + static_cast<int64_t>(r) * n_heads * idx_dim;
    const float* wr = weights + static_cast<int64_t>(r) * n_heads;
    const float scale = rsqrtf(static_cast<float>(idx_dim)) * __builtin_amdgcn_rcpf(static_cast<float>(n_heads));

    __shared__ uint32_t hist[1024], sh_wsum[8], s_c1, s_gt1, s_cutoff20, s_out_cnt;
    for (int32_t b = tid; b < 1024; b += 256) hist[b] = 0;
    w19m_lds_barrier();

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
        for (int32_t p = wid * 4 + t_in_w; p < seq_len; p += 32) {
            const uint4 kw = *reinterpret_cast<w19m_gcu4_ptr>(k_idx_cache + static_cast<int64_t>(p) * 128 + sub * 16);
            const uint32_t kb0 = w19m_fp8x2_bf16x2<false>(kw.x), kb1 = w19m_fp8x2_bf16x2<true>(kw.x);
            const uint32_t kb2 = w19m_fp8x2_bf16x2<false>(kw.y), kb3 = w19m_fp8x2_bf16x2<true>(kw.y);
            const uint32_t kb4 = w19m_fp8x2_bf16x2<false>(kw.z), kb5 = w19m_fp8x2_bf16x2<true>(kw.z);
            const uint32_t kb6 = w19m_fp8x2_bf16x2<false>(kw.w), kb7 = w19m_fp8x2_bf16x2<true>(kw.w);
            const float ks = k_idx_scale[p];
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                float d = w19m_bf16_dot2(q_bf0[h].x, kb0, 0.0f);
                d = w19m_bf16_dot2(q_bf0[h].y, kb1, d);
                d = w19m_bf16_dot2(q_bf0[h].z, kb2, d);
                d = w19m_bf16_dot2(q_bf0[h].w, kb3, d);
                d = w19m_bf16_dot2(q_bf1[h].x, kb4, d);
                d = w19m_bf16_dot2(q_bf1[h].y, kb5, d);
                d = w19m_bf16_dot2(q_bf1[h].z, kb6, d);
                d = w19m_bf16_dot2(q_bf1[h].w, kb7, d);
                const float dot = w19m_sub8_sum(d) * ks;
                if (sub == 0) total = fmaf(w_reg[h], (dot > 0.0f ? dot : 0.0f), total);
            }
            if (sub == 0) {
                const float safe_v = isnan(total) ? -1e30f : total;
                scores[p] = safe_v;
                atomicAdd(&hist[w19m_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
            }
        }
    } else {
        for (int32_t p = tid; p < seq_len; p += 256) {
            const float ks = k_idx_scale[p];
            w19m_gcu8_ptr kp = k_idx_cache + static_cast<int64_t>(p) * idx_dim;
            float total = 0.0f;
            for (int32_t h = 0; h < n_heads; ++h) {
                float dot = 0.0f;
                const uint16_t* qh = qr + static_cast<int64_t>(h) * idx_dim;
                for (int32_t d = 0; d < idx_dim; ++d) dot = fmaf(bf16_to_f32(qh[d]), fp8_e4m3_to_f32(kp[d]) * ks, dot);
                total = fmaf(wr[h] * scale, (dot > 0.0f ? dot : 0.0f), total);
            }
            const float safe_v = isnan(total) ? -1e30f : total;
            scores[p] = safe_v;
            atomicAdd(&hist[w19m_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
        }
    }
    w19m_lds_barrier();

    w19m_find_hist_cutoff(hist, static_cast<uint32_t>(topk), 0u, tid, wid, lane, sh_wsum, s_c1, s_gt1);
    w19m_lds_barrier();
    for (int32_t b = tid; b < 1024; b += 256) hist[b] = 0;
    w19m_lds_barrier();

    const uint32_t c1 = s_c1;
    for (int32_t p = tid; p < seq_len; p += 256) {
        const uint32_t key = w19m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    w19m_lds_barrier();

    uint32_t c2_tmp = 0u, dummy_gt = 0u;
    w19m_find_hist_cutoff(hist, static_cast<uint32_t>(topk), s_gt1, tid, wid, lane, sh_wsum, c2_tmp, dummy_gt);
    if (tid == 0) { s_cutoff20 = (c1 << 10) | c2_tmp; s_out_cnt = 0; }
    w19m_lds_barrier();

    const uint32_t cutoff20 = s_cutoff20;
    for (int32_t p = tid; p < seq_len; p += 256) {
        const uint32_t key = w19m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w19m_lds_barrier();
    for (int32_t p = tid; p < seq_len; p += 256) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const uint32_t key = w19m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w19m_lds_barrier();
    for (int32_t i = static_cast<int32_t>(s_out_cnt) + tid; i < topk; i += 256) out_idx[i] = -1;
}

// Wave 35C: 4-head/blk 16-lane/tok uint4 b128 batched Sparse MQA (+ fused i8_g32 wo quant, 0 sub16B_NT, 0 v_div).
__global__ void __launch_bounds__(256, 4) tf_ml5_w19_sparse_mqa_batch(
    const uint16_t* __restrict__ q, const uint64_t* __restrict__ cache_ptrs,
    const int32_t* __restrict__ topk_indices, const int32_t* __restrict__ pos_arr,
    uint16_t* __restrict__ out, int8_t* __restrict__ out_xq, float* __restrict__ out_xsc,
    int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk, float scale) {
    const int r = static_cast<int>(blockIdx.x), h0 = static_cast<int>(blockIdx.y) * 4;
    if (r >= rows || h0 >= n_heads || head_dim != 256) return;
    const int32_t seq_len = pos_arr[r] + 1;
    if (seq_len <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, l16 = lane & 15;
    const int nh_blk = min(4, n_heads - h0);
    __shared__ __align__(16) uint4 sh_q4[4][2][16];
    __shared__ __align__(16) float sh_acc[2][8 * 256];
    __shared__ float sh_m[2][8], sh_l[2][8];

    const uint16_t* qbase = q + (static_cast<int64_t>(r) * n_heads + h0) * 256;
    if (tid < nh_blk * 32) {
        const int h = tid >> 5, i = tid & 31;
        sh_q4[h][i & 1][i >> 1] = reinterpret_cast<const uint4*>(qbase + h * 256)[i];
    }

    const uint64_t* cp = cache_ptrs + static_cast<int64_t>(r) * 6;
    w19m_gcu8_ptr k_cache = reinterpret_cast<w19m_gcu8_ptr>(cp[0]);
    w19m_gcf32_ptr k_scale = reinterpret_cast<w19m_gcf32_ptr>(cp[1]);
    w19m_gcu8_ptr v_cache = reinterpret_cast<w19m_gcu8_ptr>(cp[2]);
    w19m_gcf32_ptr v_scale = reinterpret_cast<w19m_gcf32_ptr>(cp[3]);
    const int32_t* tk_row = topk_indices ? (topk_indices + static_cast<int64_t>(r) * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int limit = use_tk ? topk : seq_len;
    const float sl = scale * 1.4426950408889634f;

    float m[4], l[4], acc[4][16];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[h][j] = 0.0f;
    }
    w19m_lds_barrier();

    for (int p = wid * 2 + half; p < limit; p += 16) {
        const int32_t kp = use_tk ? tk_row[p] : p;
        if (kp < 0 || kp >= seq_len) continue;
        const uint4 kr = *reinterpret_cast<w19m_gcu4_ptr>(k_cache + static_cast<int64_t>(kp) * 256 + l16 * 16);
        const float ks = k_scale[kp];
        const uint4 vr = *reinterpret_cast<w19m_gcu4_ptr>(v_cache + static_cast<int64_t>(kp) * 256 + l16 * 16);
        const float vs = v_scale[kp];
        const uint32_t kw0 = w19m_fp8x2_bf16x2<false>(kr.x), kw1 = w19m_fp8x2_bf16x2<true>(kr.x);
        const uint32_t kw2 = w19m_fp8x2_bf16x2<false>(kr.y), kw3 = w19m_fp8x2_bf16x2<true>(kr.y);
        const uint32_t kw4 = w19m_fp8x2_bf16x2<false>(kr.z), kw5 = w19m_fp8x2_bf16x2<true>(kr.z);
        const uint32_t kw6 = w19m_fp8x2_bf16x2<false>(kr.w), kw7 = w19m_fp8x2_bf16x2<true>(kr.w);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < nh_blk) {
                const uint4 qp0 = sh_q4[h][0][l16], qp1 = sh_q4[h][1][l16];
                float dot = w19m_bf16_dot2(qp0.x, kw0, 0.0f);
                dot = w19m_bf16_dot2(qp0.y, kw1, dot); dot = w19m_bf16_dot2(qp0.z, kw2, dot); dot = w19m_bf16_dot2(qp0.w, kw3, dot);
                dot = w19m_bf16_dot2(qp1.x, kw4, dot); dot = w19m_bf16_dot2(qp1.y, kw5, dot);
                dot = w19m_bf16_dot2(qp1.z, kw6, dot); dot = w19m_bf16_dot2(qp1.w, kw7, dot);
                const float score = w19m_sum16(dot) * ks * sl;
                float a_sc, v_sc;
                if (score > m[h]) {
                    a_sc = exp2f(m[h] - score); v_sc = vs;
                    m[h] = score; l[h] = l[h] * a_sc + 1.0f;
                } else {
                    const float pw = exp2f(score - m[h]);
                    a_sc = 1.0f; v_sc = pw * vs; l[h] += pw;
                }
                const uint32_t vw[4] = {vr.x, vr.y, vr.z, vr.w};
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const w19m_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(vw[q4], false);
                    const w19m_f2 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(vw[q4], true);
                    acc[h][q4 * 4 + 0] = fmaf(v_sc, f0.x, a_sc * acc[h][q4 * 4 + 0]);
                    acc[h][q4 * 4 + 1] = fmaf(v_sc, f0.y, a_sc * acc[h][q4 * 4 + 1]);
                    acc[h][q4 * 4 + 2] = fmaf(v_sc, f1.x, a_sc * acc[h][q4 * 4 + 2]);
                    acc[h][q4 * 4 + 3] = fmaf(v_sc, f1.y, a_sc * acc[h][q4 * 4 + 3]);
                }
            }
        }
    }

    const bool want_q = (out_xq != nullptr && out_xsc != nullptr);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < nh_blk) {
            const int buf = h & 1;
            const float m_o = w19m_permx16_f(m[h]), l_o = w19m_permx16_f(l[h]);
            const float mw = fmaxf(m[h], m_o);
            const float s0 = exp2f(m[h] - mw), s1 = exp2f(m_o - mw);
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const float r0 = fmaf(s0, acc[h][q4 * 4 + 0], s1 * w19m_permx16_f(acc[h][q4 * 4 + 0]));
                const float r1 = fmaf(s0, acc[h][q4 * 4 + 1], s1 * w19m_permx16_f(acc[h][q4 * 4 + 1]));
                const float r2 = fmaf(s0, acc[h][q4 * 4 + 2], s1 * w19m_permx16_f(acc[h][q4 * 4 + 2]));
                const float r3 = fmaf(s0, acc[h][q4 * 4 + 3], s1 * w19m_permx16_f(acc[h][q4 * 4 + 3]));
                if (half == 0) *reinterpret_cast<float4*>(&sh_acc[buf][wid * 256 + l16 * 16 + q4 * 4]) = make_float4(r0, r1, r2, r3);
            }
            if (lane == 0) { sh_m[buf][wid] = mw; sh_l[buf][wid] = fmaf(s0, l[h], s1 * l_o); }
            w19m_lds_barrier();
            float mx = sh_m[buf][0], lsum = 0.0f, asum = 0.0f;
#pragma unroll
            for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_m[buf][w]);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float sc = exp2f(sh_m[buf][w] - mx);
                lsum = fmaf(sh_l[buf][w], sc, lsum);
                asum = fmaf(sh_acc[buf][w * 256 + tid], sc, asum);
            }
            const int64_t h_idx = static_cast<int64_t>(r) * n_heads + h0 + h;
            const uint16_t b = f32_to_bf16_rn(lsum > 0.0f ? asum * __builtin_amdgcn_rcpf(lsum) : 0.0f);
            if (out != nullptr) out[h_idx * 256 + tid] = b;
            if (want_q) {
                const float v = bf16_to_f32(b), am = w19m_wave_max(fabsf(v));
                out_xq[h_idx * 256 + tid] = w19m_quant_i8(v, (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f);
                if (lane == 0) out_xsc[h_idx * 8 + wid] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            }
        }
    }
}

}  // extern "C"
