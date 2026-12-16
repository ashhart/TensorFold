#pragma once

// gfx12 VREG1 WMMA reads K/V directly into wave32 fragments; each row, KV head and split is independent.

#include "../ops/common.hpp"

namespace {

__device__ __forceinline__ float vreg_ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)

typedef __fp16 vreg_v8hf __attribute__((ext_vector_type(8)));
typedef __fp16 vreg_v2hf __attribute__((ext_vector_type(2)));
typedef short vreg_v8s __attribute__((ext_vector_type(8)));
typedef float vreg_v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ vreg_v8hf vreg_mk(uint2 lo, uint2 hi) {
    union {
        uint32_t w[4];
        vreg_v8hf f;
    } u;
    u.w[0] = lo.x;
    u.w[1] = lo.y;
    u.w[2] = hi.x;
    u.w[3] = hi.y;
    return u.f;
}

__device__ __forceinline__ uint32_t vreg_pk_f16(float x, float y) {
    union {
        vreg_v2hf h;
        uint32_t u;
    } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(x, y);
    return q.u;
}

// BF16 cache values are narrowed to FP16 for f16 WMMA (magnitude >65504 saturates to +/-inf; KV range stays <<65504).
template <int kKind>
__device__ __forceinline__ uint32_t vreg_from_cache(uint32_t w) {
    if constexpr (kKind == 1) return w;
    union {
        vreg_v2hf h;
        uint32_t u;
    } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(__builtin_bit_cast(float, w << 16),
                                     __builtin_bit_cast(float, w & 0xffff0000u));
    return q.u;
}

__device__ __forceinline__ float vreg_swap16(float x) {
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(__float_as_uint(x)), static_cast<int>(__float_as_uint(x)), 0x76543210u, 0xFEDCBA98u, false,
        false)));
}

__device__ __forceinline__ float vreg_swap16_fi(float x) {
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(__float_as_uint(x)), static_cast<int>(__float_as_uint(x)), 0x76543210u, 0xFEDCBA98u, true,
        false)));
}

__device__ __forceinline__ uint2 vreg_swap16_u2(uint2 v) {
    return make_uint2(__builtin_bit_cast(uint32_t, vreg_swap16(__builtin_bit_cast(float, v.x))),
                      __builtin_bit_cast(uint32_t, vreg_swap16(__builtin_bit_cast(float, v.y))));
}

typedef __attribute__((address_space(1))) vreg_v8s* vreg_gv8s;
typedef __attribute__((address_space(1))) const uint4* vreg_gu4;

__device__ __forceinline__ uint4 vreg_load_tr_b128(const uint16_t* p) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_global_load_tr_b128_v8i16((vreg_gv8s)p));
}

// Grid (kv_heads, rows, parts), block (32): 1 wave per (kv_head, row, part), head_dim=256, gqa=8.
template <int kKind>
__device__ void sparse_vreg1_impl(const float* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                                  const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                                  const int* __restrict__ sparse, float* __restrict__ parts_o,
                                  float* __restrict__ parts_ms, int heads, int kv_heads, long long cap, float scale,
                                  int parts) {
    constexpr int kDim = 256;
    constexpr int kGqa = 8;
    constexpr int kNks = kDim / 16;  // 16
    constexpr float kGrow = 14.0f;   // 2^14 = 16384 < f16 max 65504

    const int lane = threadIdx.x & 31;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int vg = lane >> 3;
    const int vj = lane & 7;
    const int g = blockIdx.x, r = blockIdx.y, part = blockIdx.z;

    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int lo = static_cast<int>(static_cast<long long>(part) * n / parts);
    const int hi = static_cast<int>(static_cast<long long>(part + 1) * n / parts);

    vreg_v8f acc[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) acc[t] = vreg_v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (lo >= hi) {
        if (c < kGqa) {
            const long long out = (static_cast<long long>(r) * heads + g * kGqa + c) * parts + part;
            float* op = parts_o + out * kDim;
#pragma unroll
            for (int dt = 0; dt < kNks; ++dt) *reinterpret_cast<vreg_v8f*>(op + dt * 16 + 8 * h) = acc[dt];
            if (h == 0) {
                parts_ms[out * 2] = -INFINITY;
                parts_ms[out * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const float mul = scale * 1.44269504089f;
    const int qhead = g * kGqa + min(c, kGqa - 1);
    const float* qp = q + (static_cast<long long>(r) * heads + qhead) * kDim;
    vreg_v8hf qf[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) {
        const float4 lo4 = *reinterpret_cast<const float4*>(qp + 16 * t + 8 * h);
        const float4 hi4 = *reinterpret_cast<const float4*>(qp + 16 * t + 8 * h + 4);
        qf[t] = vreg_mk(make_uint2(vreg_pk_f16(lo4.x * mul, lo4.y * mul), vreg_pk_f16(lo4.z * mul, lo4.w * mul)),
                        make_uint2(vreg_pk_f16(hi4.x * mul, hi4.y * mul), vreg_pk_f16(hi4.z * mul, hi4.w * mul)));
    }

    const long long head_base = static_cast<long long>(g) * cap * kDim;
    const uint16_t* k16 = static_cast<const uint16_t*>(k);
    const uint16_t* v16 = static_cast<const uint16_t*>(v);

    float m_ref = -3.0e38f;
    float off = 3.0e38f;
    float l_i = 0.f;

    for (int t0 = lo; t0 < hi; t0 += 16) {
        const int tn = min(16, hi - t0);
        const int jk = min(c, tn - 1);
        const long long tok_k = listed ? ids[r * id_stride + t0 + jk] : (t0 + jk);
        const uint16_t* k_row = k16 + head_base + tok_k * kDim;

        vreg_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kg = 0; kg < kNks; kg += 2) {
            vreg_v8hf kb[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 u = *(vreg_gu4)(k_row + 16 * (kg + j) + 8 * h);
                kb[j] = vreg_mk(make_uint2(vreg_from_cache<kKind>(u.x), vreg_from_cache<kKind>(u.y)),
                                make_uint2(vreg_from_cache<kKind>(u.z), vreg_from_cache<kKind>(u.w)));
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kb[j], qf[kg + j], s);
            }
        }

        float sc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[e] = (8 * h + e < tn) ? s[e] : -INFINITY;

        float smax = sc[0];
#pragma unroll
        for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

        if (__builtin_amdgcn_ballot_w32(smax > m_ref + kGrow)) {
            const float rmax = fmaxf(smax, vreg_swap16(smax));
            const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
            const float alpha = vreg_ex2(m_ref - mnew);
#pragma unroll
            for (int dt = 0; dt < kNks; ++dt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
            }
            l_i *= alpha;
            m_ref = mnew;
            off = -mnew;
        }

        uint32_t pw[4];
        const vreg_v2hf one = {static_cast<__fp16>(1.0f), static_cast<__fp16>(1.0f)};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float p0 = vreg_ex2(sc[2 * e] + off);
            const float p1 = vreg_ex2(sc[2 * e + 1] + off);
            pw[e] = vreg_pk_f16(p0, p1);
            l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(vreg_v2hf, pw[e]), one, l_i, false);
        }
        const vreg_v8hf p16 = vreg_mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

        const int j0 = min(vj, tn - 1);
        const int j1 = min(8 + vj, tn - 1);
        const long long tok0 = listed ? ids[r * id_stride + t0 + j0] : (t0 + j0);
        const long long tok1 = listed ? ids[r * id_stride + t0 + j1] : (t0 + j1);
        const uint16_t* vp0 = v16 + head_base + tok0 * kDim + vg * 8;
        const uint16_t* vp1 = v16 + head_base + tok1 * kDim + vg * 8;

        uint4 v0 = vreg_load_tr_b128(vp0);
        uint4 v1 = vreg_load_tr_b128(vp1);
#pragma unroll
        for (int dg = 0; dg < kDim / 32; ++dg) {
            uint4 nv0, nv1;
            if (dg + 1 < kDim / 32) {
                nv0 = vreg_load_tr_b128(vp0 + (dg + 1) * 32);
                nv1 = vreg_load_tr_b128(vp1 + (dg + 1) * 32);
            }
            const uint2 s_lo = vreg_swap16_u2(h == 0 ? make_uint2(v1.x, v1.y) : make_uint2(v0.x, v0.y));
            const uint2 s_hi = vreg_swap16_u2(h == 0 ? make_uint2(v1.z, v1.w) : make_uint2(v0.z, v0.w));
            const uint2 a0 = (h == 0) ? make_uint2(v0.x, v0.y) : s_lo;
            const uint2 a1 = (h == 0) ? make_uint2(v0.z, v0.w) : s_hi;
            const uint2 b0 = (h == 0) ? s_lo : make_uint2(v1.x, v1.y);
            const uint2 b1 = (h == 0) ? s_hi : make_uint2(v1.z, v1.w);
            const vreg_v8hf vb0 = vreg_mk(make_uint2(vreg_from_cache<kKind>(a0.x), vreg_from_cache<kKind>(a0.y)),
                                          make_uint2(vreg_from_cache<kKind>(a1.x), vreg_from_cache<kKind>(a1.y)));
            const vreg_v8hf vb1 = vreg_mk(make_uint2(vreg_from_cache<kKind>(b0.x), vreg_from_cache<kKind>(b0.y)),
                                          make_uint2(vreg_from_cache<kKind>(b1.x), vreg_from_cache<kKind>(b1.y)));
            __builtin_amdgcn_sched_barrier(0);
            acc[2 * dg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb0, p16, acc[2 * dg]);
            acc[2 * dg + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb1, p16, acc[2 * dg + 1]);
            if (dg + 1 < kDim / 32) {
                v0 = nv0;
                v1 = nv1;
            }
        }
    }

    const float lrow = l_i + vreg_swap16_fi(l_i);
    if (c < kGqa) {
        const long long out = (static_cast<long long>(r) * heads + g * kGqa + c) * parts + part;
        float* op = parts_o + out * kDim;
#pragma unroll
        for (int dt = 0; dt < kNks; ++dt) *reinterpret_cast<vreg_v8f*>(op + dt * 16 + 8 * h) = acc[dt];
        if (h == 0) {
            parts_ms[out * 2] = m_ref;
            parts_ms[out * 2 + 1] = lrow;
        }
    }
}

#endif  // gfx12

extern "C" __global__ void __launch_bounds__(32)
tf_fn_sparse_vreg1_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                       const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                       long long cap, float scale, int parts) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    sparse_vreg1_impl<1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, cap, scale, parts);
#else
    (void)q; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse;
    (void)parts_o; (void)parts_ms; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)parts;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(32)
tf_fn_sparse_vreg1_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                        long long cap, float scale, int parts) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    sparse_vreg1_impl<2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, cap, scale, parts);
#else
    (void)q; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse;
    (void)parts_o; (void)parts_ms; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)parts;
    __builtin_trap();
#endif
}

// Combine splits in their declared order and optionally apply the sigmoid gate before storing each output.
extern "C" __global__ void __launch_bounds__(32)
tf_fn_sparse_merge_vec(const float* __restrict__ parts_o, const float* __restrict__ parts_ms,
                       const void* __restrict__ qg, void* __restrict__ out, int kind, int heads, int dims, int parts,
                       int base2) {
    const int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const long long at = (static_cast<long long>(r) * heads + h) * parts;

    if (dims == 256 && gridDim.z == 4) {
        const int d0 = static_cast<int>(blockIdx.z) * 64 + lane * 2;
        float total = 0.f, acc0 = 0.f, acc1 = 0.f;
        if (parts <= 32) {
            const float2 ml = lane < parts ? *reinterpret_cast<const float2*>(parts_ms + (at + lane) * 2)
                                           : make_float2(-INFINITY, 0.f);
            float top = ml.x;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
            const bool active = (lane < parts) && (ml.x > -3.0e38f);
            const float wp = active ? (base2 ? vreg_ex2(ml.x - top) : expf(ml.x - top)) : 0.f;
            const float lp = active ? ml.y * wp : 0.f;
#if TF_WAVE == 32
            uint32_t amask = __builtin_amdgcn_ballot_w32(active);
#else
            uint32_t amask = tf::subwave_ballot(active);
#endif
            while (amask != 0u) {
                const int p = __ffs(amask) - 1;
                amask &= amask - 1u;
                const float w = __shfl(wp, p, 32);
                total += __shfl(lp, p, 32);
                const float2 v = *reinterpret_cast<const float2*>(parts_o + (at + p) * 256 + d0);
                acc0 += v.x * w;
                acc1 += v.y * w;
            }
        } else {
            float top = -INFINITY;
            for (int p = 0; p < parts; ++p) top = fmaxf(top, parts_ms[(at + p) * 2]);
            for (int p = 0; p < parts; ++p) {
                const float mp = parts_ms[(at + p) * 2];
                if (mp <= -3.0e38f) continue;
                const float w = base2 ? vreg_ex2(mp - top) : expf(mp - top);
                total += parts_ms[(at + p) * 2 + 1] * w;
                const float2 v = *reinterpret_cast<const float2*>(parts_o + (at + p) * 256 + d0);
                acc0 += v.x * w;
                acc1 += v.y * w;
            }
        }
        const long long row_head = static_cast<long long>(r) * heads + h;
        const long long out_base = row_head * 256 + d0;
        const float v0 = total > 0.f ? acc0 / total : 0.f;
        const float v1 = total > 0.f ? acc1 / total : 0.f;
        if (qg == nullptr) {
            *reinterpret_cast<float2*>(static_cast<float*>(out) + out_base) = make_float2(v0, v1);
        } else if (kind == 2 &&
                   ((reinterpret_cast<uintptr_t>(qg) | reinterpret_cast<uintptr_t>(out)) & 3u) == 0u) {
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(qg) + row_head * 512 + 256 + d0);
            const float g0 = bf16_to_float(static_cast<uint16_t>(gw & 0xffffu));
            const float g1 = bf16_to_float(static_cast<uint16_t>(gw >> 16));
            const uint32_t ow = static_cast<uint32_t>(float_to_bf16(v0 * sigmoid(g0))) |
                                (static_cast<uint32_t>(float_to_bf16(v1 * sigmoid(g1))) << 16);
            *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(out) + out_base) = ow;
        } else {
            const long long g_base = row_head * 512 + 256 + d0;
            store(out, kind, out_base + 0, v0 * sigmoid(load(qg, kind, g_base + 0)));
            store(out, kind, out_base + 1, v1 * sigmoid(load(qg, kind, g_base + 1)));
        }
        return;
    }

    if (dims == 256) {
        const int d0 = lane * 8;
        float total = 0.f;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (parts <= 32) {
            const float2 ml = lane < parts ? *reinterpret_cast<const float2*>(parts_ms + (at + lane) * 2)
                                           : make_float2(-INFINITY, 0.f);
            float top = ml.x;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
            const bool active = (lane < parts) && (ml.x > -3.0e38f);
            const float wp = active ? (base2 ? vreg_ex2(ml.x - top) : expf(ml.x - top)) : 0.f;
            const float lp = active ? ml.y * wp : 0.f;
#if TF_WAVE == 32
            uint32_t amask = __builtin_amdgcn_ballot_w32(active);
#else
            uint32_t amask = tf::subwave_ballot(active);
#endif
            while (amask != 0u) {
                const int p = __ffs(amask) - 1;
                amask &= amask - 1u;
                const float w = __shfl(wp, p, 32);
                total += __shfl(lp, p, 32);
                const float* op = parts_o + (at + p) * 256 + d0;
                const float4 v0 = *reinterpret_cast<const float4*>(op);
                const float4 v1 = *reinterpret_cast<const float4*>(op + 4);
                acc[0] += v0.x * w;
                acc[1] += v0.y * w;
                acc[2] += v0.z * w;
                acc[3] += v0.w * w;
                acc[4] += v1.x * w;
                acc[5] += v1.y * w;
                acc[6] += v1.z * w;
                acc[7] += v1.w * w;
            }
        } else {
            float top = -INFINITY;
            for (int p = 0; p < parts; ++p) top = fmaxf(top, parts_ms[(at + p) * 2]);
            for (int p = 0; p < parts; ++p) {
                const float mp = parts_ms[(at + p) * 2];
                if (mp <= -3.0e38f) continue;
                const float w = base2 ? vreg_ex2(mp - top) : expf(mp - top);
                total += parts_ms[(at + p) * 2 + 1] * w;
                const float* op = parts_o + (at + p) * 256 + d0;
                const float4 v0 = *reinterpret_cast<const float4*>(op);
                const float4 v1 = *reinterpret_cast<const float4*>(op + 4);
                acc[0] += v0.x * w;
                acc[1] += v0.y * w;
                acc[2] += v0.z * w;
                acc[3] += v0.w * w;
                acc[4] += v1.x * w;
                acc[5] += v1.y * w;
                acc[6] += v1.z * w;
                acc[7] += v1.w * w;
            }
        }
        const long long row_head = static_cast<long long>(r) * heads + h;
        const long long out_base = row_head * 256 + d0;
        if (qg == nullptr) {
            float* dst = static_cast<float*>(out) + out_base;
            const float4 o0 = make_float4(total > 0.f ? acc[0] / total : 0.f, total > 0.f ? acc[1] / total : 0.f,
                                          total > 0.f ? acc[2] / total : 0.f, total > 0.f ? acc[3] / total : 0.f);
            const float4 o1 = make_float4(total > 0.f ? acc[4] / total : 0.f, total > 0.f ? acc[5] / total : 0.f,
                                          total > 0.f ? acc[6] / total : 0.f, total > 0.f ? acc[7] / total : 0.f);
            *reinterpret_cast<float4*>(dst) = o0;
            *reinterpret_cast<float4*>(dst + 4) = o1;
        } else if (kind == 2 &&
                   ((reinterpret_cast<uintptr_t>(qg) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
            const long long g_base = row_head * 512 + 256 + d0;
            const uint4 gv4 = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(qg) + g_base);
            const uint32_t gw[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float g0 = bf16_to_float(static_cast<uint16_t>(gw[k] & 0xffffu));
                const float g1 = bf16_to_float(static_cast<uint16_t>(gw[k] >> 16));
                const float v0 = total > 0.f ? acc[2 * k] / total : 0.f;
                const float v1 = total > 0.f ? acc[2 * k + 1] / total : 0.f;
                const uint16_t h0 = float_to_bf16(v0 * sigmoid(g0));
                const uint16_t h1 = float_to_bf16(v1 * sigmoid(g1));
                ow[k] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            }
            *reinterpret_cast<uint4*>(static_cast<uint16_t*>(out) + out_base) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            const long long g_base = row_head * 512 + 256 + d0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = total > 0.f ? acc[j] / total : 0.f;
                const float gv = load(qg, kind, g_base + j);
                store(out, kind, out_base + j, val * sigmoid(gv));
            }
        }
        return;
    }

    float top = -INFINITY;
    for (int p = 0; p < parts; ++p) top = fmaxf(top, parts_ms[(at + p) * 2]);
    const long long row_head = static_cast<long long>(r) * heads + h;
    for (int d = lane; d < dims; d += 32) {
        float total = 0.f, acc = 0.f;
        for (int p = 0; p < parts; ++p) {
            const float mp = parts_ms[(at + p) * 2];
            if (mp <= -3.0e38f) continue;
            const float w = base2 ? vreg_ex2(mp - top) : expf(mp - top);
            total += parts_ms[(at + p) * 2 + 1] * w;
            acc += parts_o[(at + p) * dims + d] * w;
        }
        const float val = total > 0.f ? acc / total : 0.f;
        if (qg == nullptr) {
            static_cast<float*>(out)[row_head * dims + d] = val;
        } else {
            const float gv = load(qg, kind, row_head * 2 * dims + dims + d);
            store(out, kind, row_head * dims + d, val * sigmoid(gv));
        }
    }
}

}  // namespace
