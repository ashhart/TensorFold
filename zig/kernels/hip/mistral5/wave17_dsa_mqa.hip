// SPDX-License-Identifier: Apache-2.0 | Mistral 5 W17A/36B: fused MQA LN+FP8-KV, b128 DSA & sparse MQA (0 bperm/div).
#include "common.hpp"

namespace {

typedef __bf16 w17m_bf2 __attribute__((ext_vector_type(2)));
typedef float w17m_f2 __attribute__((ext_vector_type(2)));
typedef uint32_t w17m_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float w17m_bf16_dot2(uint32_t w, uint32_t x, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w17m_bf2, w), __builtin_bit_cast(w17m_bf2, x), acc, false);
}
__device__ __forceinline__ float w17m_bf16_dot8(uint4 wv, uint4 xv, float acc) {
    acc = w17m_bf16_dot2(wv.x, xv.x, acc); acc = w17m_bf16_dot2(wv.y, xv.y, acc);
    acc = w17m_bf16_dot2(wv.z, xv.z, acc); return w17m_bf16_dot2(wv.w, xv.w, acc);
}
__device__ __forceinline__ uint4 w17m_nt_u4(const uint4* p) {
    const w17m_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w17m_u4v*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w17m_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
template <int CTRL>
__device__ __forceinline__ uint32_t w17m_dpp_u(uint32_t v) { return __builtin_amdgcn_update_dpp(v, v, CTRL, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t w17m_perm16_u(uint32_t v, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w17m_permx16_u(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float w17m_sub8_sum(float v) {
    v += __uint_as_float(w17m_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w17m_dpp_u<0x4e>(__float_as_uint(v)));
    return v + __uint_as_float(w17m_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
}
__device__ __forceinline__ float w17m_wave_sum(float v) {
    v = w17m_sub8_sum(v);
    v += __uint_as_float(w17m_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w17m_permx16_u(__float_as_uint(v)));
}
__device__ __forceinline__ uint32_t w17m_wave_sum_u32(uint32_t v) {
    v += w17m_dpp_u<0xb1>(v); v += w17m_dpp_u<0x4e>(v);
    v += w17m_perm16_u(v, 0x32107654u, 0xba98fedcu);
    v += w17m_perm16_u(v, 0xfedcba98u, 0x76543210u);
    return v + w17m_permx16_u(v);
}
__device__ __forceinline__ float w17m_wave_max(float v) {
    v = fmaxf(v, __uint_as_float(w17m_dpp_u<0xb1>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w17m_dpp_u<0x4e>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(w17m_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w17m_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, __uint_as_float(w17m_permx16_u(__float_as_uint(v))));
}
__device__ __forceinline__ int8_t w17m_quant_i8(float v, float inv) {
    int q = static_cast<int>(rintf(v * inv));
    return static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
}
__device__ __forceinline__ uint32_t w17m_pack_fp8x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
}
template <bool HI>
__device__ __forceinline__ uint32_t w17m_fp8x2_bf16x2(uint32_t x) {
    const w17m_f2 f = __builtin_amdgcn_cvt_pk_f32_fp8(x, HI);
    // All 256 FP8 E4M3 values have <= 3 mantissa bits, so FP32 bits [15:0] are identically 0.
    return __builtin_amdgcn_perm(__float_as_uint(f.y), __float_as_uint(f.x), 0x07060302u);
}
__device__ __forceinline__ uint32_t w17m_sort_key(uint32_t u) { return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u); }
__device__ __forceinline__ int32_t w17m_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = __hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w17m_skip(const int32_t* d_skip_flag) {
    return (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0);
}

__device__ __forceinline__ void w17m_kv_quant_wave(
    const uint16_t* src, uint8_t* dst, float* dst_scale, int32_t head_dim, int lane) {
    if (head_dim == 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + lane * 8);
        const float v0 = bf16_to_f32(raw.x & 0xffffu), v1 = bf16_to_f32(raw.x >> 16);
        const float v2 = bf16_to_f32(raw.y & 0xffffu), v3 = bf16_to_f32(raw.y >> 16);
        const float v4 = bf16_to_f32(raw.z & 0xffffu), v5 = bf16_to_f32(raw.z >> 16);
        const float v6 = bf16_to_f32(raw.w & 0xffffu), v7 = bf16_to_f32(raw.w >> 16);
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = w17m_wave_max(fmaxf(am, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))));
        const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
        const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 1.0f;
        if (lane == 0) *dst_scale = sc;
        *reinterpret_cast<uint2*>(dst + lane * 8) = make_uint2(
            w17m_pack_fp8x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv),
            w17m_pack_fp8x4(v4 * inv, v5 * inv, v6 * inv, v7 * inv));
        return;
    }
    float am = 0.0f;
    for (int d = lane; d < head_dim; d += 32) am = fmaxf(am, fabsf(bf16_to_f32(src[d])));
    am = w17m_wave_max(am);
    const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
    const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 1.0f;
    if (lane == 0) *dst_scale = sc;
    for (int d = lane; d < head_dim; d += 32) {
        const float q = fminf(fmaxf(bf16_to_f32(src[d]) * inv, -448.0f), 448.0f);
        dst[d] = static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(q, 0.0f, 0u, false) & 0xffu);
    }
}

__device__ __forceinline__ void w17m_idx_ln_quant_wave(
    const uint16_t* raw, const uint16_t* w, const uint16_t* b,
    uint8_t* dst, float* dst_scale, int32_t idx_dim, float eps, int lane) {
    if (idx_dim == 128) {
        const uint2 xr = *reinterpret_cast<const uint2*>(raw + lane * 4);
        const uint2 wr = *reinterpret_cast<const uint2*>(w + lane * 4);
        const uint2 br = *reinterpret_cast<const uint2*>(b + lane * 4);
        const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
        const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
        const float mean = w17m_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
        const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
        const float inv_s = rsqrtf(w17m_wave_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * (1.0f / 128.0f) + eps);
        const float y0 = bf16r(d0 * inv_s * bf16_to_f32(wr.x & 0xffffu) + bf16_to_f32(br.x & 0xffffu));
        const float y1 = bf16r(d1 * inv_s * bf16_to_f32(wr.x >> 16) + bf16_to_f32(br.x >> 16));
        const float y2 = bf16r(d2 * inv_s * bf16_to_f32(wr.y & 0xffffu) + bf16_to_f32(br.y & 0xffffu));
        const float y3 = bf16r(d3 * inv_s * bf16_to_f32(wr.y >> 16) + bf16_to_f32(br.y >> 16));
        const float am = w17m_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
        const float inv = (am > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am)) : 1.0f;
        if (lane == 0) *dst_scale = sc;
        *reinterpret_cast<uint32_t*>(dst + lane * 4) = w17m_pack_fp8x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
        return;
    }
    const float inv_id = __builtin_amdgcn_rcpf(static_cast<float>(idx_dim));
    float sum = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) sum += bf16_to_f32(raw[d]);
    const float mean = w17m_wave_sum(sum) * inv_id;
    float vs = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) { const float df = bf16_to_f32(raw[d]) - mean; vs = fmaf(df, df, vs); }
    const float inv_s = rsqrtf(w17m_wave_sum(vs) * inv_id + eps);
    float am = 0.0f;
    for (int d = lane; d < idx_dim; d += 32)
        am = fmaxf(am, fabsf(bf16r((bf16_to_f32(raw[d]) - mean) * inv_s * bf16_to_f32(w[d]) + bf16_to_f32(b[d]))));
    const float am_max = w17m_wave_max(am);
    const float sc = (am_max > 0.0f) ? (am_max * (1.0f / 448.0f)) : 1.0f;
    const float inv = (am_max > 0.0f) ? (448.0f * __builtin_amdgcn_rcpf(am_max)) : 1.0f;
    if (lane == 0) *dst_scale = sc;
    for (int d = lane; d < idx_dim; d += 32) {
        const float y = bf16r((bf16_to_f32(raw[d]) - mean) * inv_s * bf16_to_f32(w[d]) + bf16_to_f32(b[d]));
        dst[d] = static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(y * inv, -448.0f), 448.0f), 0.0f, 0u, false) & 0xffu);
    }
}

__device__ __forceinline__ void w17m_find_hist_cutoff(
    const uint32_t* hist, uint32_t target, uint32_t init_cum, int tid, int wid, int lane,
    uint32_t* sh_wsum, uint32_t& out_bin, uint32_t& out_gt) {
    const int base = wid * 128 + lane * 4;
    const uint32_t ws = w17m_wave_sum_u32(hist[base] + hist[base + 1] + hist[base + 2] + hist[base + 3]);
    if (lane == 0) sh_wsum[wid] = ws;
    w17m_lds_barrier();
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

// Fused MQA idx-K LN + idx-Q LN (+ optional i8_g32 quant) + FP8 KV write (0 ds_bpermute, 0 v_div, SCOPE_AGENT).
__global__ void __launch_bounds__(256) tf_ml5_w17_mqa_ln_kv_write_fused(
    const uint16_t* __restrict__ mqa_k, const uint16_t* __restrict__ mqa_v,
    const uint16_t* __restrict__ idx_k_raw, const uint16_t* __restrict__ idx_k_nw, const uint16_t* __restrict__ idx_k_nb,
    const uint16_t* __restrict__ norm_in, const uint16_t* __restrict__ idx_q_nw, const uint16_t* __restrict__ idx_q_nb,
    uint16_t* __restrict__ idx_q_out, int8_t* __restrict__ idx_q_xq, float* __restrict__ idx_q_xsc,
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache, float* __restrict__ v_scale,
    uint8_t* __restrict__ k_idx_cache, float* __restrict__ k_idx_scale,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t head_dim, int32_t idx_dim, int32_t dim, float eps, int32_t indirect) {
    if (w17m_skip(d_skip_flag)) return;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t eff_rows = w17m_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (blockIdx.y == 0) {
        const int64_t pos = static_cast<int64_t>((indirect != 0) ? d_meta[1] : start_pos) + r;
        if (wid == 0) {
            if (idx_k_raw != nullptr && k_idx_cache != nullptr && k_idx_scale != nullptr) {
                w17m_idx_ln_quant_wave(idx_k_raw + static_cast<int64_t>(r) * idx_dim, idx_k_nw, idx_k_nb,
                                       k_idx_cache + pos * idx_dim, k_idx_scale + pos, idx_dim, eps, lane);
            }
        } else if (wid == 1) {
            w17m_kv_quant_wave(mqa_k + static_cast<int64_t>(r) * head_dim, k_cache + pos * head_dim, k_scale + pos, head_dim, lane);
        } else if (wid == 2) {
            w17m_kv_quant_wave(mqa_v + static_cast<int64_t>(r) * head_dim, v_cache + pos * head_dim, v_scale + pos, head_dim, lane);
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
            for (int k = 0; k < 4; ++k) sum += bf16_to_f32(vw[k] & 0xffffu) + bf16_to_f32(vw[k] >> 16);
        }
    } else {
        for (int c = tid; c < dim; c += 256) sum += bf16_to_f32(src[c]);
    }
    const float wsum = w17m_wave_sum(sum);
    if (lane == 0) s_red[wid] = wsum;
    w17m_lds_barrier();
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
                const float d0 = bf16_to_f32(vw[k] & 0xffffu) - mean, d1 = bf16_to_f32(vw[k] >> 16) - mean;
                vs = fmaf(d0, d0, fmaf(d1, d1, vs));
            }
        }
    } else {
        for (int c = tid; c < dim; c += 256) { const float df = bf16_to_f32(src[c]) - mean; vs = fmaf(df, df, vs); }
    }
    const float wvs = w17m_wave_sum(vs);
    if (lane == 0) s_red[wid] = wvs;
    w17m_lds_barrier();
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
            const float v = bf16_to_f32(b), am = w17m_wave_max(fabsf(v));
            dq[c] = w17m_quant_i8(v, (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f);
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
                const float y0 = (bf16_to_f32(vw[k] & 0xffffu) - mean) * inv_std * bf16_to_f32(wg[k] & 0xffffu) + bf16_to_f32(bg[k] & 0xffffu);
                const float y1 = (bf16_to_f32(vw[k] >> 16) - mean) * inv_std * bf16_to_f32(wg[k] >> 16) + bf16_to_f32(bg[k] >> 16);
                ow[k] = static_cast<uint32_t>(f32_to_bf16_rn(y0)) | (static_cast<uint32_t>(f32_to_bf16_rn(y1)) << 16);
            }
            d4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (int c = tid; c < dim; c += 256)
            dst[c] = f32_to_bf16_rn((bf16_to_f32(src[c]) - mean) * inv_std * bf16_to_f32(idx_q_nw[c]) + bf16_to_f32(idx_q_nb[c]));
    }
}

// Single-launch exact-row BF16 GEMV for small-N projections (16-row Y-tiles for M=1..64, 0 bperm, SCOPE_AGENT).
__global__ void __launch_bounds__(256) tf_ml5_w17_bf16_gemv_small_n_exact(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, float* __restrict__ y,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t N, int32_t K) {
    if (w17m_skip(d_skip_flag)) return;
    const int n = static_cast<int>(blockIdx.x);
    const int32_t eff_rows = w17m_clamp_rows(d_actual_rows, rows);
    const int32_t r0 = static_cast<int32_t>(blockIdx.y) * 16;
    const int32_t rem = min(16, eff_rows - r0);
    if (n >= N || rem <= 0 || eff_rows > 64 || (K & 7) != 0) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nvec = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int i = tid; i < nvec; i += 256) {
        const uint4 wv = w17m_nt_u4(w4 + i);
        for (int r = 0; r < rem; ++r)
            acc[r] = w17m_bf16_dot8(wv, reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K)[i], acc[r]);
    }
    __shared__ float s_red[16 * 8];
    for (int r = 0; r < rem; ++r) {
        const float v = w17m_wave_sum(acc[r]);
        if (lane == 0) s_red[r * 8 + wid] = v;
    }
    w17m_lds_barrier();
    if (tid < rem) {
        float tot = 0.0f;
#pragma unroll
        for (int w0 = 0; w0 < 8; ++w0) tot += s_red[tid * 8 + w0];
        y[static_cast<int64_t>(r0 + tid) * N + n] = tot;
    }
}

// Wave 36B: 8-lane/tok uint4 b128 L2-shared DSA indexer + parallel-scan top-K (fdot2_bf16, 0 bperm/ginv/div/sub16B).
__global__ void __launch_bounds__(256) tf_ml5_w17_dsa_indexer_topk_exact(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, float* __restrict__ scores_buf, int32_t* __restrict__ topk_out,
    const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim,
    int32_t topk, int32_t indirect) {
    if (w17m_skip(d_skip_flag)) return;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t eff_rows = w17m_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows) return;
    if (indirect != 0 && d_meta[1] < 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int32_t seq_len = ((indirect != 0) ? (d_meta[1] + start_pos) : start_pos) + r + 1;
    if (seq_len <= 0) return;
    int32_t* out_idx = topk_out + static_cast<int64_t>(r) * topk;
    if (seq_len <= topk) {
        for (int32_t i = tid; i < topk; i += 256) out_idx[i] = (i < seq_len) ? i : -1;
        return;
    }

    const int64_t stride = (score_stride > 0) ? static_cast<int64_t>(score_stride) : static_cast<int64_t>(seq_len);
    float* scores = scores_buf + static_cast<int64_t>(r) * stride;
    const uint16_t* qr = q_idx + static_cast<int64_t>(r) * n_heads * idx_dim;
    const float* wr = weights + static_cast<int64_t>(r) * n_heads;
    const float scale = rsqrtf(static_cast<float>(idx_dim)) * __builtin_amdgcn_rcpf(static_cast<float>(n_heads));

    __shared__ uint32_t hist[1024], sh_wsum[8], s_c1, s_gt1, s_cutoff20, s_out_cnt;
    for (int32_t b = tid; b < 1024; b += 256) hist[b] = 0;
    w17m_lds_barrier();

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
            const uint4 kw = *reinterpret_cast<const uint4*>(k_idx_cache + static_cast<int64_t>(p) * 128 + sub * 16);
            const uint32_t kb0 = w17m_fp8x2_bf16x2<false>(kw.x), kb1 = w17m_fp8x2_bf16x2<true>(kw.x);
            const uint32_t kb2 = w17m_fp8x2_bf16x2<false>(kw.y), kb3 = w17m_fp8x2_bf16x2<true>(kw.y);
            const uint32_t kb4 = w17m_fp8x2_bf16x2<false>(kw.z), kb5 = w17m_fp8x2_bf16x2<true>(kw.z);
            const uint32_t kb6 = w17m_fp8x2_bf16x2<false>(kw.w), kb7 = w17m_fp8x2_bf16x2<true>(kw.w);
            const float ks = k_idx_scale[p];
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                float d = w17m_bf16_dot2(q_bf0[h].x, kb0, 0.0f);
                d = w17m_bf16_dot2(q_bf0[h].y, kb1, d); d = w17m_bf16_dot2(q_bf0[h].z, kb2, d); d = w17m_bf16_dot2(q_bf0[h].w, kb3, d);
                d = w17m_bf16_dot2(q_bf1[h].x, kb4, d); d = w17m_bf16_dot2(q_bf1[h].y, kb5, d);
                d = w17m_bf16_dot2(q_bf1[h].z, kb6, d); d = w17m_bf16_dot2(q_bf1[h].w, kb7, d);
                const float dot = w17m_sub8_sum(d) * ks;
                if (sub == 0) total = fmaf(w_reg[h], (dot > 0.0f ? dot : 0.0f), total);
            }
            if (sub == 0) {
                const float safe_v = isnan(total) ? -1e30f : total;
                scores[p] = safe_v;
                atomicAdd(&hist[w17m_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
            }
        }
    } else {
        for (int32_t p = tid; p < seq_len; p += 256) {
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
            atomicAdd(&hist[w17m_sort_key(__float_as_uint(safe_v)) >> 22], 1u);
        }
    }
    w17m_lds_barrier();

    w17m_find_hist_cutoff(hist, static_cast<uint32_t>(topk), 0u, tid, wid, lane, sh_wsum, s_c1, s_gt1);
    w17m_lds_barrier();
    for (int32_t b = tid; b < 1024; b += 256) hist[b] = 0;
    w17m_lds_barrier();

    const uint32_t c1 = s_c1;
    for (int32_t p = tid; p < seq_len; p += 256) {
        const uint32_t key = w17m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 22) == c1) atomicAdd(&hist[(key >> 12) & 1023u], 1u);
    }
    w17m_lds_barrier();

    uint32_t c2_tmp = 0u, dummy_gt = 0u;
    w17m_find_hist_cutoff(hist, static_cast<uint32_t>(topk), s_gt1, tid, wid, lane, sh_wsum, c2_tmp, dummy_gt);
    if (tid == 0) { s_cutoff20 = (c1 << 10) | c2_tmp; s_out_cnt = 0; }
    w17m_lds_barrier();

    const uint32_t cutoff20 = s_cutoff20;
    for (int32_t p = tid; p < seq_len; p += 256) {
        const uint32_t key = w17m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) > cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w17m_lds_barrier();
    for (int32_t p = tid; p < seq_len; p += 256) {
        if (s_out_cnt >= static_cast<uint32_t>(topk)) break;
        const uint32_t key = w17m_sort_key(__float_as_uint(scores[p]));
        if ((key >> 12) == cutoff20) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (idx < static_cast<uint32_t>(topk)) out_idx[idx] = p;
        }
    }
    w17m_lds_barrier();
    for (int32_t i = static_cast<int32_t>(s_out_cnt) + tid; i < topk; i += 256) out_idx[i] = -1;
}

// Wave 36B: Native-FP8 Sparse MQA (single-inst uint4 K+V b128, 0 sub16B_NT, 0 bperm, 0 ginv, 0 v_div).
__global__ void __launch_bounds__(256) tf_ml5_w17_sparse_mqa_exact(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, const int32_t* __restrict__ d_meta, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk, float scale, int32_t indirect) {
    if (w17m_skip(d_skip_flag)) return;
    const int r = static_cast<int>(blockIdx.x), h0 = static_cast<int>(blockIdx.y) * 8;
    const int32_t eff_rows = w17m_clamp_rows(d_actual_rows, rows);
    if (r >= eff_rows || h0 >= n_heads || head_dim != 256) return;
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
    const float sl = scale * 1.4426950408889634f;
    const uint8_t* kv_base = (half == 0) ? k_cache : v_cache;
    float m[8], l[8], acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }
    w17m_lds_barrier();

    for (int p = wid; p < limit; p += 8) {
        const int32_t kp = use_tk ? tk_row[p] : p;
        if (kp < 0 || kp >= seq_len) continue;
        // Single non-divergent 16B b128 load fetches K (half 0) + V (half 1) into wave-private LDS (0 barrier).
        sh.kv[wid][lane] = *reinterpret_cast<const uint4*>(kv_base + static_cast<int64_t>(kp) * 256 + l16 * 16);
        asm volatile("s_wait_dscnt 0" ::: "memory");
        const uint2 kr = reinterpret_cast<const uint2*>(sh.kv[wid])[lane];
        const uint2 vr = reinterpret_cast<const uint2*>(sh.kv[wid] + 16)[lane];
        const uint32_t kw[4] = {
            w17m_fp8x2_bf16x2<false>(kr.x), w17m_fp8x2_bf16x2<true>(kr.x),
            w17m_fp8x2_bf16x2<false>(kr.y), w17m_fp8x2_bf16x2<true>(kr.y)};
        const float ks = k_scale[kp], vs = v_scale[kp];
        const w17m_f2 v01 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.x, false), v23 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.x, true);
        const w17m_f2 v45 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.y, false), v67 = __builtin_amdgcn_cvt_pk_f32_fp8(vr.y, true);
        const float vf[8] = {v01.x * vs, v01.y * vs, v23.x * vs, v23.y * vs, v45.x * vs, v45.y * vs, v67.x * vs, v67.y * vs};
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < nh_blk) {
                const uint4 qp = *reinterpret_cast<const uint4*>(sh_q + h * 256 + lane * 8);
                float dot = w17m_bf16_dot2(qp.x, kw[0], 0.0f);
                dot = w17m_bf16_dot2(qp.y, kw[1], dot); dot = w17m_bf16_dot2(qp.z, kw[2], dot); dot = w17m_bf16_dot2(qp.w, kw[3], dot);
                const float score = w17m_wave_sum(dot) * ks * sl;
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
    w17m_lds_barrier();

#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < nh_blk) {
            const int buf = h & 1;
            *reinterpret_cast<float4*>(&sh.acc[buf][wid * 256 + lane * 8 + 0]) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            *reinterpret_cast<float4*>(&sh.acc[buf][wid * 256 + lane * 8 + 4]) = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
            if (lane == 0) { sh_m[buf][wid] = m[h]; sh_l[buf][wid] = l[h]; }
            w17m_lds_barrier();
            float mx = sh_m[buf][0], lsum = 0.0f, asum = 0.0f;
#pragma unroll
            for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_m[buf][w]);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float sc = exp2f(sh_m[buf][w] - mx);
                lsum = fmaf(sh_l[buf][w], sc, lsum);
                asum = fmaf(sh.acc[buf][w * 256 + tid], sc, asum);
            }
            out[(static_cast<int64_t>(r) * n_heads + h0 + h) * 256 + tid] =
                f32_to_bf16_rn(lsum > 0.0f ? asum * __builtin_amdgcn_rcpf(lsum) : 0.0f);
        }
    }
}

}  // extern "C"
