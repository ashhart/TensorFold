// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 35A: Fused MTP prep, Add+RMSNorm+Quant & Top2/Argmax (gfx1201).
#include "exl3_common.hpp"

namespace {

typedef float w35t_f4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void w35t_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ float4 w35t_nt_f4(const void* p) {
    const w35t_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w35t_f4v*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w35t_dev_st32(void* p, uint32_t v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ uint32_t w35t_dev_ld32(const void* p) {
    return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <int CTRL>
__device__ __forceinline__ uint32_t w35t_dpp_u(uint32_t u) {
    return __builtin_amdgcn_update_dpp(u, u, CTRL, 0xf, 0xf, false);
}
__device__ __forceinline__ uint32_t w35t_perm16_u(uint32_t u, uint32_t s0, uint32_t s1) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(static_cast<int>(u), static_cast<int>(u), s0, s1, false, false));
}
__device__ __forceinline__ uint32_t w35t_permx16_u(uint32_t u) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(u), static_cast<int>(u), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float w35t_grp4_max(float v) {
    v = fmaxf(v, __uint_as_float(w35t_dpp_u<0xb1>(__float_as_uint(v))));
    return fmaxf(v, __uint_as_float(w35t_dpp_u<0x4e>(__float_as_uint(v))));
}
__device__ __forceinline__ float w35t_wave_max(float v) {
    v = w35t_grp4_max(v);
    v = fmaxf(v, __uint_as_float(w35t_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu)));
    v = fmaxf(v, __uint_as_float(w35t_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u)));
    return fmaxf(v, __uint_as_float(w35t_permx16_u(__float_as_uint(v))));
}
__device__ __forceinline__ float w35t_wave_sum(float v) {
    v += __uint_as_float(w35t_dpp_u<0xb1>(__float_as_uint(v)));
    v += __uint_as_float(w35t_dpp_u<0x4e>(__float_as_uint(v)));
    v += __uint_as_float(w35t_perm16_u(__float_as_uint(v), 0x32107654u, 0xba98fedcu));
    v += __uint_as_float(w35t_perm16_u(__float_as_uint(v), 0xfedcba98u, 0x76543210u));
    return v + __uint_as_float(w35t_permx16_u(__float_as_uint(v)));
}
__device__ __forceinline__ void w35t_argmax_cmp(float& bv, int32_t& bi, float cv, int32_t ci) {
    if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
}
__device__ __forceinline__ void w35t_wave_argmax(float& bv, int32_t& bi) {
    w35t_argmax_cmp(bv, bi, __uint_as_float(w35t_dpp_u<0xb1>(__float_as_uint(bv))), static_cast<int32_t>(w35t_dpp_u<0xb1>(static_cast<uint32_t>(bi))));
    w35t_argmax_cmp(bv, bi, __uint_as_float(w35t_dpp_u<0x4e>(__float_as_uint(bv))), static_cast<int32_t>(w35t_dpp_u<0x4e>(static_cast<uint32_t>(bi))));
    w35t_argmax_cmp(bv, bi, __uint_as_float(w35t_perm16_u(__float_as_uint(bv), 0x32107654u, 0xba98fedcu)), static_cast<int32_t>(w35t_perm16_u(static_cast<uint32_t>(bi), 0x32107654u, 0xba98fedcu)));
    w35t_argmax_cmp(bv, bi, __uint_as_float(w35t_perm16_u(__float_as_uint(bv), 0xfedcba98u, 0x76543210u)), static_cast<int32_t>(w35t_perm16_u(static_cast<uint32_t>(bi), 0xfedcba98u, 0x76543210u)));
    w35t_argmax_cmp(bv, bi, __uint_as_float(w35t_permx16_u(__float_as_uint(bv))), static_cast<int32_t>(w35t_permx16_u(static_cast<uint32_t>(bi))));
}
struct W35Top2 { float v1, v2, lse; int32_t i1, i2; };

__device__ __forceinline__ float w35t_expf(float x) {
    return exp2f(x * 1.4426950408889634f);
}
__device__ __forceinline__ W35Top2 w35t_top2_insert(W35Top2 a, float cv, int32_t ci) {
    if (ci == 0x7fffffff || ci < 0 || ci == a.i1) return a;
    if (a.i1 == 0x7fffffff || a.i1 < 0 || cv > a.v1 || (cv == a.v1 && ci < a.i1)) {
        a.v2 = a.v1; a.i2 = a.i1; a.v1 = cv; a.i1 = ci;
    } else if (ci != a.i2 && (a.i2 == 0x7fffffff || a.i2 < 0 || cv > a.v2 || (cv == a.v2 && ci < a.i2))) {
        a.v2 = cv; a.i2 = ci;
    }
    return a;
}
__device__ __forceinline__ W35Top2 w35t_top2_combine(W35Top2 a, W35Top2 b) {
    if (b.i1 != 0x7fffffff && b.i1 >= 0) {
        if (a.i1 == 0x7fffffff || a.i1 < 0) a.lse = b.lse;
        else { const float mn = fmaxf(a.v1, b.v1); a.lse = a.lse * w35t_expf(a.v1 - mn) + b.lse * w35t_expf(b.v1 - mn); }
    }
    a = w35t_top2_insert(a, b.v1, b.i1);
    return w35t_top2_insert(a, b.v2, b.i2);
}
__device__ __forceinline__ W35Top2 w35t_wave_top2(W35Top2 a) {
    W35Top2 b;
    b = {__uint_as_float(w35t_dpp_u<0xb1>(__float_as_uint(a.v1))), __uint_as_float(w35t_dpp_u<0xb1>(__float_as_uint(a.v2))),
         __uint_as_float(w35t_dpp_u<0xb1>(__float_as_uint(a.lse))), static_cast<int32_t>(w35t_dpp_u<0xb1>(static_cast<uint32_t>(a.i1))),
         static_cast<int32_t>(w35t_dpp_u<0xb1>(static_cast<uint32_t>(a.i2)))};
    a = w35t_top2_combine(a, b);
    b = {__uint_as_float(w35t_dpp_u<0x4e>(__float_as_uint(a.v1))), __uint_as_float(w35t_dpp_u<0x4e>(__float_as_uint(a.v2))),
         __uint_as_float(w35t_dpp_u<0x4e>(__float_as_uint(a.lse))), static_cast<int32_t>(w35t_dpp_u<0x4e>(static_cast<uint32_t>(a.i1))),
         static_cast<int32_t>(w35t_dpp_u<0x4e>(static_cast<uint32_t>(a.i2)))};
    a = w35t_top2_combine(a, b);
    b = {__uint_as_float(w35t_perm16_u(__float_as_uint(a.v1), 0x32107654u, 0xba98fedcu)),
         __uint_as_float(w35t_perm16_u(__float_as_uint(a.v2), 0x32107654u, 0xba98fedcu)),
         __uint_as_float(w35t_perm16_u(__float_as_uint(a.lse), 0x32107654u, 0xba98fedcu)),
         static_cast<int32_t>(w35t_perm16_u(static_cast<uint32_t>(a.i1), 0x32107654u, 0xba98fedcu)),
         static_cast<int32_t>(w35t_perm16_u(static_cast<uint32_t>(a.i2), 0x32107654u, 0xba98fedcu))};
    a = w35t_top2_combine(a, b);
    b = {__uint_as_float(w35t_perm16_u(__float_as_uint(a.v1), 0xfedcba98u, 0x76543210u)),
         __uint_as_float(w35t_perm16_u(__float_as_uint(a.v2), 0xfedcba98u, 0x76543210u)),
         __uint_as_float(w35t_perm16_u(__float_as_uint(a.lse), 0xfedcba98u, 0x76543210u)),
         static_cast<int32_t>(w35t_perm16_u(static_cast<uint32_t>(a.i1), 0xfedcba98u, 0x76543210u)),
         static_cast<int32_t>(w35t_perm16_u(static_cast<uint32_t>(a.i2), 0xfedcba98u, 0x76543210u))};
    a = w35t_top2_combine(a, b);
    b = {__uint_as_float(w35t_permx16_u(__float_as_uint(a.v1))), __uint_as_float(w35t_permx16_u(__float_as_uint(a.v2))),
         __uint_as_float(w35t_permx16_u(__float_as_uint(a.lse))), static_cast<int32_t>(w35t_permx16_u(static_cast<uint32_t>(a.i1))),
         static_cast<int32_t>(w35t_permx16_u(static_cast<uint32_t>(a.i2)))};
    return w35t_top2_combine(a, b);
}
__device__ __forceinline__ uint2 w35t_pack_bf16_4(float a, float b, float c, float d) {
    return make_uint2(f32_to_bf16_rn(a) | (f32_to_bf16_rn(b) << 16), f32_to_bf16_rn(c) | (f32_to_bf16_rn(d) << 16));
}
__device__ __forceinline__ uint32_t w35t_pack_i8_4(float a, float b, float c, float d, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a * inv)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(b * inv)))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(c * inv)))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(d * inv)))) << 24);
}
__device__ __forceinline__ uint32_t w35t_pack_fp8_4(float a, float b, float c, float d) {
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), lo, true);
}
__device__ __forceinline__ uint64_t w35t_bf16x8_to_fp8x8(uint4 v, float inv) {
    const uint32_t lo = w35t_pack_fp8_4(bf16_to_f32(v.x & 0xffffu) * inv, bf16_to_f32(v.x >> 16) * inv,
                                        bf16_to_f32(v.y & 0xffffu) * inv, bf16_to_f32(v.y >> 16) * inv);
    const uint32_t hi = w35t_pack_fp8_4(bf16_to_f32(v.z & 0xffffu) * inv, bf16_to_f32(v.z >> 16) * inv,
                                        bf16_to_f32(v.w & 0xffffu) * inv, bf16_to_f32(v.w >> 16) * inv);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}
__device__ __forceinline__ float w35t_red8_sum(const float* s) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}
__device__ __forceinline__ float w35t_red8_max(const float* s) {
    return fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])), fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
}
__device__ __forceinline__ int32_t w35t_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = static_cast<int32_t>(w35t_dev_ld32(d_actual_rows));
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}
__device__ __forceinline__ bool w35t_is_skipped(const int32_t* d_skip_flag) {
    return (d_skip_flag != nullptr && w35t_dev_ld32(d_skip_flag) != 0u);
}
__device__ __forceinline__ void w35t_norm_write_quant8(
    uint4 mv, uint4 nw, float inv, int ch, int r, int ng, int lane,
    uint4* dst4, uint2* q2, float* q_sc, int q_mode, bool do_q, uint4& rv_out, float& row_amax) {
    const float v0 = bf16r(bf16_to_f32(mv.x & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu));
    const float v1 = bf16r(bf16_to_f32(mv.x >> 16) * inv * bf16_to_f32(nw.x >> 16));
    const float v2 = bf16r(bf16_to_f32(mv.y & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu));
    const float v3 = bf16r(bf16_to_f32(mv.y >> 16) * inv * bf16_to_f32(nw.y >> 16));
    const float v4 = bf16r(bf16_to_f32(mv.z & 0xffffu) * inv * bf16_to_f32(nw.z & 0xffffu));
    const float v5 = bf16r(bf16_to_f32(mv.z >> 16) * inv * bf16_to_f32(nw.z >> 16));
    const float v6 = bf16r(bf16_to_f32(mv.w & 0xffffu) * inv * bf16_to_f32(nw.w & 0xffffu));
    const float v7 = bf16r(bf16_to_f32(mv.w >> 16) * inv * bf16_to_f32(nw.w >> 16));
    const uint2 lo = w35t_pack_bf16_4(v0, v1, v2, v3), hi = w35t_pack_bf16_4(v4, v5, v6, v7);
    const uint4 ov = make_uint4(lo.x, lo.y, hi.x, hi.y);
    if (dst4 != nullptr) dst4[ch] = ov;
    if (do_q) {
        const float lmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                 fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        if (q_mode == 2) {
            const float gmax = w35t_grp4_max(lmax);
            const float qinv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
            q2[ch] = make_uint2(w35t_pack_i8_4(v0, v1, v2, v3, qinv), w35t_pack_i8_4(v4, v5, v6, v7, qinv));
            if ((lane & 3) == 0) q_sc[static_cast<int64_t>(r) * ng + (ch >> 2)] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
        } else if (q_mode == 1) {
            rv_out = ov;
            row_amax = fmaxf(row_amax, lmax);
        }
    }
}
__device__ __forceinline__ W35Top2 w35t_top2_push(W35Top2 a, float v, int32_t id) {
    if (a.i1 == 0x7fffffff) { a.v1 = v; a.i1 = id; a.lse = 1.0f; }
    else if (v > a.v1 || (v == a.v1 && id < a.i1)) { a.lse = a.lse * w35t_expf(a.v1 - v) + 1.0f; a.v2 = a.v1; a.i2 = a.i1; a.v1 = v; a.i1 = id; }
    else { a.lse += w35t_expf(v - a.v1); if (v > a.v2 || (v == a.v2 && id < a.i2)) { a.v2 = v; a.i2 = id; } }
    return a;
}

}  // namespace

extern "C" {

// Kernel 3: Fused MTP i8w32 embed + norm_e + norm_h + concat + optional i8_g32 quant (indirect or batched rows).
__global__ void __launch_bounds__(256) tf_ml5_w35_mtp_embed_norm_concat_quant(
    const int8_t* __restrict__ emb_qw, const uint16_t* __restrict__ emb_sc, const uint16_t* __restrict__ h_in,
    const uint16_t* __restrict__ norm_e, const uint16_t* __restrict__ norm_h, uint16_t* __restrict__ concat_out,
    int8_t* __restrict__ q_out, float* __restrict__ q_sc, const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ d_step_meta, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t dim, float eps, int32_t indirect) {
    if (w35t_is_skipped(d_skip_flag)) return;
    if (indirect != 0 && d_step_meta != nullptr && d_step_meta[1] < 0) return;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || dim <= 0 || dim > 4096 || (dim & 31) != 0) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n8 = dim >> 3, ng = dim >> 5;
    const int tok = (indirect != 0) ? d_step_meta[0] : tok_ids[r];
    const uint2* qrow2 = reinterpret_cast<const uint2*>(emb_qw + static_cast<int64_t>(tok) * dim);
    const __half* srow = reinterpret_cast<const __half*>(emb_sc) + static_cast<int64_t>(tok) * ng;
    const uint4* h4 = reinterpret_cast<const uint4*>(h_in + static_cast<int64_t>(r) * dim);
    const bool do_norm = (norm_e != nullptr && norm_h != nullptr);

    uint4 er[2], hr[2];
    float se = 0.0f, sh = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const uint2 qp = qrow2[ch];
            const float sc = __half2float(srow[ch >> 2]);
            const float e0 = bf16r(static_cast<float>(static_cast<int8_t>(qp.x & 0xffu)) * sc);
            const float e1 = bf16r(static_cast<float>(static_cast<int8_t>((qp.x >> 8) & 0xffu)) * sc);
            const float e2 = bf16r(static_cast<float>(static_cast<int8_t>((qp.x >> 16) & 0xffu)) * sc);
            const float e3 = bf16r(static_cast<float>(static_cast<int8_t>(qp.x >> 24)) * sc);
            const float e4 = bf16r(static_cast<float>(static_cast<int8_t>(qp.y & 0xffu)) * sc);
            const float e5 = bf16r(static_cast<float>(static_cast<int8_t>((qp.y >> 8) & 0xffu)) * sc);
            const float e6 = bf16r(static_cast<float>(static_cast<int8_t>((qp.y >> 16) & 0xffu)) * sc);
            const float e7 = bf16r(static_cast<float>(static_cast<int8_t>(qp.y >> 24)) * sc);
            const uint2 elo = w35t_pack_bf16_4(e0, e1, e2, e3), ehi = w35t_pack_bf16_4(e4, e5, e6, e7);
            er[g] = make_uint4(elo.x, elo.y, ehi.x, ehi.y);
            hr[g] = h4[ch];
            if (do_norm) {
                se += ((e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3)) + ((e4 * e4 + e5 * e5) + (e6 * e6 + e7 * e7));
                const float h0 = bf16_to_f32(hr[g].x & 0xffffu), h1 = bf16_to_f32(hr[g].x >> 16);
                const float h2 = bf16_to_f32(hr[g].y & 0xffffu), h3 = bf16_to_f32(hr[g].y >> 16);
                const float h4f = bf16_to_f32(hr[g].z & 0xffffu), h5 = bf16_to_f32(hr[g].z >> 16);
                const float h6 = bf16_to_f32(hr[g].w & 0xffffu), h7 = bf16_to_f32(hr[g].w >> 16);
                sh += ((h0 * h0 + h1 * h1) + (h2 * h2 + h3 * h3)) + ((h4f * h4f + h5 * h5) + (h6 * h6 + h7 * h7));
            }
        }
    }
    __shared__ float s_red[16];
    float ie = 1.0f, ih = 1.0f;
    if (do_norm) {
        se = w35t_wave_sum(se); sh = w35t_wave_sum(sh);
        if (lane == 0) { s_red[warp] = se; s_red[8 + warp] = sh; }
        w35t_lds_barrier();
        ie = rsqrtf(w35t_red8_sum(s_red) / static_cast<float>(dim) + eps);
        ih = rsqrtf(w35t_red8_sum(s_red + 8) / static_cast<float>(dim) + eps);
    }

    const int64_t cat_off = static_cast<int64_t>(r) * 2 * dim;
    uint4* dst_e = (concat_out != nullptr) ? reinterpret_cast<uint4*>(concat_out + cat_off) : nullptr;
    uint4* dst_h = (concat_out != nullptr) ? reinterpret_cast<uint4*>(concat_out + cat_off + dim) : nullptr;
    uint2* qe = (q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + cat_off) : nullptr;
    uint2* qh = (q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + cat_off + dim) : nullptr;
    const bool do_q = (qe != nullptr && q_sc != nullptr);
    const uint4* ne4 = do_norm ? reinterpret_cast<const uint4*>(norm_e) : nullptr;
    const uint4* nh4 = do_norm ? reinterpret_cast<const uint4*>(norm_h) : nullptr;
    const uint4 one_bf = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
    uint4 dummy_rv; float dummy_am = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            w35t_norm_write_quant8(er[g], do_norm ? ne4[ch] : one_bf, ie, ch, r * 2, ng, lane, dst_e, qe, q_sc, 2, do_q, dummy_rv, dummy_am);
            w35t_norm_write_quant8(hr[g], do_norm ? nh4[ch] : one_bf, ih, ch, r * 2 + 1, ng, lane, dst_h, qh, q_sc, 2, do_q, dummy_rv, dummy_am);
        }
    }
}

// Kernel 4: Batched multi-row fused BF16 residual add (io += delta) + RMSNorm + optional i8_g32/fp8 quant.
__global__ void __launch_bounds__(256) tf_ml5_w35_add_rms_norm_quant_rows(
    uint16_t* __restrict__ io, const uint16_t* __restrict__ delta, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    int32_t q_mode, int32_t rows, int32_t dim, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || dim <= 0 || dim > 4096 || (dim & 31) != 0) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n8 = dim >> 3, ng = dim >> 5;
    const int64_t roff = static_cast<int64_t>(r) * dim;
    uint4* io4 = reinterpret_cast<uint4*>(io + roff);
    const uint4* dl4 = reinterpret_cast<const uint4*>(delta + roff);
    uint4 rv[2];
    float ssq = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const uint4 a = io4[ch], b = dl4[ch];
            const float x0 = bf16r(bf16_to_f32(a.x & 0xffffu) + bf16_to_f32(b.x & 0xffffu));
            const float x1 = bf16r(bf16_to_f32(a.x >> 16) + bf16_to_f32(b.x >> 16));
            const float x2 = bf16r(bf16_to_f32(a.y & 0xffffu) + bf16_to_f32(b.y & 0xffffu));
            const float x3 = bf16r(bf16_to_f32(a.y >> 16) + bf16_to_f32(b.y >> 16));
            const float x4 = bf16r(bf16_to_f32(a.z & 0xffffu) + bf16_to_f32(b.z & 0xffffu));
            const float x5 = bf16r(bf16_to_f32(a.z >> 16) + bf16_to_f32(b.z >> 16));
            const float x6 = bf16r(bf16_to_f32(a.w & 0xffffu) + bf16_to_f32(b.w & 0xffffu));
            const float x7 = bf16r(bf16_to_f32(a.w >> 16) + bf16_to_f32(b.w >> 16));
            ssq += ((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3)) + ((x4 * x4 + x5 * x5) + (x6 * x6 + x7 * x7));
            const uint2 lo = w35t_pack_bf16_4(x0, x1, x2, x3), hi = w35t_pack_bf16_4(x4, x5, x6, x7);
            rv[g] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            io4[ch] = rv[g];
        }
    }
    __shared__ float s_red[8];
    ssq = w35t_wave_sum(ssq);
    if (lane == 0) s_red[warp] = ssq;
    w35t_lds_barrier();
    const float inv = rsqrtf(w35t_red8_sum(s_red) / static_cast<float>(dim) + eps);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* dst4 = (out != nullptr) ? reinterpret_cast<uint4*>(out + roff) : nullptr;
    uint2* q2 = (q_out != nullptr) ? reinterpret_cast<uint2*>(q_out + roff) : nullptr;
    const bool do_q = (q2 != nullptr && q_sc != nullptr && q_mode != 0);
    float row_amax = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) w35t_norm_write_quant8(rv[g], w4[ch], inv, ch, r, ng, lane, dst4, q2, q_sc, q_mode, do_q, rv[g], row_amax);
    }
    if (!do_q || q_mode != 1) return;
    row_amax = w35t_wave_max(row_amax);
    if (lane == 0) s_red[warp] = row_amax;
    w35t_lds_barrier();
    const float qtot = w35t_red8_max(s_red), qinv = (qtot > 0.0f) ? (448.0f / qtot) : 0.0f;
    if (tid == 0) q_sc[r] = (qtot > 0.0f) ? (qtot * (1.0f / 448.0f)) : 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ch = g * 256 + tid;
        if (ch < n8) {
            const uint64_t pk = w35t_bf16x8_to_fp8x8(rv[g], qinv);
            q2[ch] = make_uint2(static_cast<uint32_t>(pk), static_cast<uint32_t>(pk >> 32));
        }
    }
}

// Kernel 5: Single-launch 16B float4 NT exact-rows Argmax (mode=0) OR skip-aware Top2+LSE (mode=1), 0 scratch/bperm.
__global__ void __launch_bounds__(256) tf_ml5_w35_top2_argmax_fused(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t rows, int32_t vocab_size, int32_t idx_offset, int32_t n_blocks, int32_t mode) {
    if (w35t_is_skipped(d_skip_flag)) return;
    const int rb = static_cast<int>(blockIdx.x), row = static_cast<int>(blockIdx.y);
    const int eff_rows = (mode == 0) ? w35t_clamp_rows(d_actual_rows, rows) : rows;
    if (row >= eff_rows || rb >= n_blocks || n_blocks <= 0 || n_blocks > 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t begin = (static_cast<int64_t>(vocab_size) * rb) / n_blocks;
    const int64_t end = (static_cast<int64_t>(vocab_size) * (rb + 1)) / n_blocks;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;
    __shared__ float sv1[8], sv2[8], slse[8];
    __shared__ int32_t si1[8], si2[8];
    __shared__ uint32_t s_prev;

    if (mode == 0) {
        float bv = -3.4028234663852886e38f;
        int32_t bi = 0x7fffffff;
        if ((begin & 3) == 0 && (end & 3) == 0) {
            for (int64_t i = (begin >> 2) + tid; i < (end >> 2); i += 256) {
                const float4 f = w35t_nt_f4(lr + (i << 2));
                const int32_t c = static_cast<int32_t>(i << 2);
                w35t_argmax_cmp(bv, bi, f.x, c); w35t_argmax_cmp(bv, bi, f.y, c + 1);
                w35t_argmax_cmp(bv, bi, f.z, c + 2); w35t_argmax_cmp(bv, bi, f.w, c + 3);
            }
        } else {
            for (int64_t i = begin + tid; i < end; i += 256) w35t_argmax_cmp(bv, bi, lr[i], static_cast<int32_t>(i));
        }
        w35t_wave_argmax(bv, bi);
        if (lane == 0) { sv1[warp] = bv; si1[warp] = bi; }
        w35t_lds_barrier();
        if (tid == 0) {
            float wv = sv1[0]; int32_t wi = si1[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) w35t_argmax_cmp(wv, wi, sv1[w], si1[w]);
            if (n_blocks == 1) { out_vals[row] = wv; out_ids[row] = wi + idx_offset; }
            else {
                w35t_dev_st32(pvals + static_cast<int64_t>(row) * 64 + rb, __float_as_uint(wv));
                w35t_dev_st32(pids + static_cast<int64_t>(row) * 64 + rb, static_cast<uint32_t>(wi + idx_offset));
            }
        }
        if (n_blocks == 1) return;
        __threadfence(); w35t_lds_barrier();
        if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[row], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        w35t_lds_barrier();
        if (s_prev != static_cast<uint32_t>(n_blocks - 1)) return;
        if (tid == 0) __hip_atomic_store(&done_cnt[row], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (warp < 2) {
            float fv = -3.4028234663852886e38f; int32_t fi = 0x7fffffff;
            if (tid < n_blocks) {
                fv = __uint_as_float(w35t_dev_ld32(pvals + static_cast<int64_t>(row) * 64 + tid));
                fi = static_cast<int32_t>(w35t_dev_ld32(pids + static_cast<int64_t>(row) * 64 + tid));
            }
            w35t_wave_argmax(fv, fi);
            if (lane == 0) { sv1[warp] = fv; si1[warp] = fi; }
        }
        w35t_lds_barrier();
        if (tid == 0) {
            float wv = sv1[0]; int32_t wi = si1[0];
            if (n_blocks > 32) w35t_argmax_cmp(wv, wi, sv1[1], si1[1]);
            out_vals[row] = wv; out_ids[row] = wi;
        }
        return;
    }

    W35Top2 t = {-1e30f, -1e30f, 0.0f, 0x7fffffff, 0x7fffffff};
    if ((begin & 3) == 0 && (end & 3) == 0) {
        for (int64_t i = (begin >> 2) + tid; i < (end >> 2); i += 256) {
            const float4 f = w35t_nt_f4(lr + (i << 2));
            const int32_t c = static_cast<int32_t>(i << 2);
            t = w35t_top2_push(t, f.x, c); t = w35t_top2_push(t, f.y, c + 1);
            t = w35t_top2_push(t, f.z, c + 2); t = w35t_top2_push(t, f.w, c + 3);
        }
    } else {
        for (int64_t i = begin + tid; i < end; i += 256) t = w35t_top2_push(t, lr[i], static_cast<int32_t>(i));
    }
    t = w35t_wave_top2(t);
    if (lane == 0) { sv1[warp] = t.v1; si1[warp] = t.i1; sv2[warp] = t.v2; si2[warp] = t.i2; slse[warp] = t.lse; }
    w35t_lds_barrier();
    if (tid == 0) {
        W35Top2 b = {-1e30f, -1e30f, 0.0f, 0x7fffffff, 0x7fffffff};
        for (int w = 0; w < 8; ++w) b = w35t_top2_combine(b, {sv1[w], sv2[w], slse[w], si1[w], si2[w]});
        w35t_dev_st32(pvals + rb * 3 + 0, __float_as_uint(b.v1));
        w35t_dev_st32(pvals + rb * 3 + 1, __float_as_uint(b.v2));
        w35t_dev_st32(pvals + rb * 3 + 2, __float_as_uint(b.lse));
        w35t_dev_st32(pids + rb * 2 + 0, static_cast<uint32_t>((b.i1 == 0x7fffffff) ? -1 : (b.i1 + idx_offset)));
        w35t_dev_st32(pids + rb * 2 + 1, static_cast<uint32_t>((b.i2 == 0x7fffffff) ? -1 : (b.i2 + idx_offset)));
    }
    __threadfence(); w35t_lds_barrier();
    if (tid == 0) s_prev = __hip_atomic_fetch_add(&done_cnt[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    w35t_lds_barrier();
    if (s_prev != static_cast<uint32_t>(n_blocks - 1)) return;
    if (tid == 0) __hip_atomic_store(&done_cnt[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (warp < 2) {
        const int32_t fi1 = (tid < n_blocks) ? static_cast<int32_t>(w35t_dev_ld32(pids + tid * 2 + 0)) : -1;
        W35Top2 ft = {
            (tid < n_blocks) ? __uint_as_float(w35t_dev_ld32(pvals + tid * 3 + 0)) : -1e30f,
            (tid < n_blocks) ? __uint_as_float(w35t_dev_ld32(pvals + tid * 3 + 1)) : -1e30f,
            (tid < n_blocks && fi1 >= 0) ? __uint_as_float(w35t_dev_ld32(pvals + tid * 3 + 2)) : 0.0f,
            fi1, (tid < n_blocks) ? static_cast<int32_t>(w35t_dev_ld32(pids + tid * 2 + 1)) : -1};
        ft = w35t_wave_top2(ft);
        if (lane == 0) { sv1[warp] = ft.v1; si1[warp] = ft.i1; sv2[warp] = ft.v2; si2[warp] = ft.i2; slse[warp] = ft.lse; }
    }
    w35t_lds_barrier();
    if (tid == 0) {
        W35Top2 b = {-1e30f, -1e30f, 0.0f, -1, -1};
        const int nw = (n_blocks > 32) ? 2 : 1;
        for (int w = 0; w < nw; ++w) b = w35t_top2_combine(b, {sv1[w], sv2[w], slse[w], si1[w], si2[w]});
        out_vals[0] = b.v1; out_ids[0] = (b.i1 >= 0) ? b.i1 : 0;
        out_vals[1] = b.v2; out_ids[1] = b.i2; out_vals[2] = b.lse;
    }
}

}  // extern "C"
