#pragma once

// Zero-LDS 128-bit-vectorized fused RMS-norm + RoPE (rotary=64, width in {128, 256}) writing 16-bit q16 / iq16 / kv.k. Lanes 0..3 hold cols 0..31 and lanes 4..7 hold cols 32..63; __shfl_xor(v, 4, 32) pairs RoPE halves with 0 LDS, 0 barriers, and 1x powf/cosf/sinf per wave (4 heads for D=256, 4 heads = 2 pairs for D=128). Exact rounding parity with tf_qk_rope (rounded to kind after RMS norm and after rotation).

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

typedef short tf_qsa_bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 tf_qsa_f16x8 __attribute__((ext_vector_type(8)));
typedef float tf_qsa_f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned tf_qsa_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned tf_qsa_u32x2 __attribute__((ext_vector_type(2)));

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* qsa_gl(const void* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

__device__ __forceinline__ void qsa_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void qsa_wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Streaming 4x8 transpose directly into XOR-swizzled sV (4 temp VGPRs instead of 16).
__device__ __forceinline__ void qsa_store_v_transposed(const tf_qsa_u32x4 in[4], tf_qsa_u32x4* sV, int t_d, int kg_st,
                                                       int half_st) {
    tf_qsa_u32x2* sVT = reinterpret_cast<tf_qsa_u32x2*>(sV);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        tf_qsa_u32x2 e0, e1;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const unsigned r0 = in[2 * g][c], r1 = in[2 * g + 1][c];
            e0[g] = __builtin_amdgcn_perm(r1, r0, 0x05040100u);
            e1[g] = __builtin_amdgcn_perm(r1, r0, 0x07060302u);
        }
        const int d0 = 8 * t_d + 2 * c, d1 = d0 + 1;
        sVT[(d0 * 4 + (kg_st ^ ((d0 >> 1) & 3) ^ ((d0 >> 3) & 3))) * 2 + half_st] = e0;
        sVT[(d1 * 4 + (kg_st ^ ((d1 >> 1) & 3) ^ ((d1 >> 3) & 3))) * 2 + half_st] = e1;
    }
}

template <int kKind>
struct QsaWmmaTraits;

template <>
struct QsaWmmaTraits<2> {
    using frag_t = tf_qsa_bf16x8;
    static __device__ __forceinline__ float unpack(uint16_t b) { return bf16_to_float(b); }
    static __device__ __forceinline__ uint16_t pack1(float v) { return float_to_bf16(v); }
    static __device__ __forceinline__ float round1(float v) { return bf16_to_float(float_to_bf16(v)); }
    static __device__ __forceinline__ tf_qsa_u32x4 pack8_rn(const float v[8]) {
        tf_qsa_u32x4 out;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            out[i] = static_cast<uint32_t>(float_to_bf16(v[2 * i])) |
                     (static_cast<uint32_t>(float_to_bf16(v[2 * i + 1])) << 16);
        return out;
    }
    static __device__ __forceinline__ frag_t pack8(const float v[8]) {
        tf_qsa_u32x4 out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned a = __float_as_uint(v[2 * i]) + 0x7FFFu;
            const unsigned b = __float_as_uint(v[2 * i + 1]) + 0x7FFFu;
            out[i] = __builtin_amdgcn_perm(b, a, 0x07060302u);
        }
        return __builtin_bit_cast(frag_t, out);
    }
    static __device__ __forceinline__ void split2(const float v[8], frag_t& hi, frag_t& lo) {
        float h[8], r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned u = __float_as_uint(v[i]);
            h[i] = __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
            r[i] = v[i] - h[i];
        }
        hi = pack8(h);
        lo = pack8(r);
    }
    static __device__ __forceinline__ tf_qsa_f32x8 mma(frag_t a, frag_t b, tf_qsa_f32x8 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
};

template <>
struct QsaWmmaTraits<1> {
    using frag_t = tf_qsa_f16x8;
    static __device__ __forceinline__ float unpack(uint16_t b) { return __half2float(__ushort_as_half(b)); }
    static __device__ __forceinline__ uint16_t pack1(float v) {
        return static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v)));
    }
    static __device__ __forceinline__ float round1(float v) { return __half2float(__float2half_rn(v)); }
    static __device__ __forceinline__ tf_qsa_u32x4 pack8_rn(const float v[8]) {
        tf_qsa_u32x4 out;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            out[i] = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[2 * i]))) |
                     (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[2 * i + 1]))) << 16);
        return out;
    }
    static __device__ __forceinline__ frag_t pack8(const float v[8]) {
        tf_qsa_u32x4 out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto p = __builtin_amdgcn_cvt_pkrtz(v[2 * i], v[2 * i + 1]);
            out[i] = __builtin_bit_cast(unsigned, p);
        }
        return __builtin_bit_cast(frag_t, out);
    }
    static __device__ __forceinline__ void split2(const float v[8], frag_t& hi, frag_t& lo) {
        float h[8], r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = __half2float(__float2half_rn(v[i]));
            r[i] = v[i] - h[i];
        }
        hi = pack8(h);
        lo = pack8(r);
    }
    static __device__ __forceinline__ tf_qsa_f32x8 mma(frag_t a, frag_t b, tf_qsa_f32x8 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
};

// In-register 8-point Walsh-Hadamard transform (unscaled).
__device__ __forceinline__ void qsa_fwht8(float& x0, float& x1, float& x2, float& x3, float& x4, float& x5, float& x6,
                                          float& x7) {
    float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    x0 = b0 + b4; x1 = b1 + b5; x2 = b2 + b6; x3 = b3 + b7;
    x4 = b0 - b4; x5 = b1 - b5; x6 = b2 - b6; x7 = b3 - b7;
}

// Wave-cooperative 128-point Walsh-Hadamard transform (4 values/lane, unscaled), matching exl3_common.hpp::fwht128.
__device__ __forceinline__ void qsa_fwht128_wave(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

// Write one (row, head) D=256 output: FP32 when qg == nullptr; else gated 16-bit (kKind), or pre-rotated EXL3 FP16 `xh = fp16((round1(O * inv_l * sigmoid(g)) * suh) H / sqrt(128))` when suh != nullptr (zero extra VGPRs / LDS).
template <int kKind>
__device__ __forceinline__ void qsa_store_row(tf_qsa_f32x8 (&O_acc)[16], float inv_l, const void* __restrict__ qg,
                                              const void* __restrict__ suh, void* __restrict__ out, int my_q, int head,
                                              int heads, int l_hi) {
    using T = QsaWmmaTraits<kKind>;
    constexpr float kHadScale = 0.08838834764831845f;
    const long long base = (static_cast<long long>(my_q) * heads + head) * 256;
    if (qg != nullptr && suh != nullptr) {
        const tf_qsa_u32x4* grow = reinterpret_cast<const tf_qsa_u32x4*>(
            static_cast<const uint16_t*>(qg) + ((static_cast<long long>(my_q) * heads + head) * 2 + 1) * 256);
        const tf_qsa_u32x4* srow = reinterpret_cast<const tf_qsa_u32x4*>(static_cast<const uint16_t*>(suh) + head * 256);
        tf_qsa_u32x4* orow = reinterpret_cast<tf_qsa_u32x4*>(static_cast<uint16_t*>(out) + base);
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int dt0 = 8 * blk;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int idx = 2 * (dt0 + t) + l_hi;
                const tf_qsa_u32x4 gv = qsa_gl<tf_qsa_u32x4>(grow)[idx];
                const tf_qsa_u32x4 sv = qsa_gl<tf_qsa_u32x4>(srow)[idx];
                float v0, v1, v2, v3, v4, v5, v6, v7;
                auto gated_suh = [&](int e, uint32_t gw, uint32_t sw, bool hi) __attribute__((always_inline)) -> float {
                    const uint16_t gb = static_cast<uint16_t>(hi ? (gw >> 16) : (gw & 0xFFFFu));
                    const uint16_t sb = static_cast<uint16_t>(hi ? (sw >> 16) : (sw & 0xFFFFu));
                    const float g = T::unpack(gb);
                    const float y = T::round1(O_acc[dt0 + t][e] * inv_l * __frcp_rn(1.0f + exp2f(-g * 1.4426950408889634f)));
                    return y * __half2float(__ushort_as_half(sb));
                };
                v0 = gated_suh(0, gv[0], sv[0], false); v1 = gated_suh(1, gv[0], sv[0], true);
                v2 = gated_suh(2, gv[1], sv[1], false); v3 = gated_suh(3, gv[1], sv[1], true);
                v4 = gated_suh(4, gv[2], sv[2], false); v5 = gated_suh(5, gv[2], sv[2], true);
                v6 = gated_suh(6, gv[3], sv[3], false); v7 = gated_suh(7, gv[3], sv[3], true);
                qsa_fwht8(v0, v1, v2, v3, v4, v5, v6, v7);
                O_acc[dt0 + t][0] = v0; O_acc[dt0 + t][1] = v1; O_acc[dt0 + t][2] = v2; O_acc[dt0 + t][3] = v3;
                O_acc[dt0 + t][4] = v4; O_acc[dt0 + t][5] = v5; O_acc[dt0 + t][6] = v6; O_acc[dt0 + t][7] = v7;
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float x = O_acc[dt0 + t][e];
                    const float o = __shfl_xor(x, 16, 32);
                    O_acc[dt0 + t][e] = l_hi ? (o - x) : (x + o);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float x0 = O_acc[dt0 + 0][e], x1 = O_acc[dt0 + 1][e], x2 = O_acc[dt0 + 2][e], x3 = O_acc[dt0 + 3][e];
                float x4 = O_acc[dt0 + 4][e], x5 = O_acc[dt0 + 5][e], x6 = O_acc[dt0 + 6][e], x7 = O_acc[dt0 + 7][e];
                qsa_fwht8(x0, x1, x2, x3, x4, x5, x6, x7);
                O_acc[dt0 + 0][e] = x0; O_acc[dt0 + 1][e] = x1; O_acc[dt0 + 2][e] = x2; O_acc[dt0 + 3][e] = x3;
                O_acc[dt0 + 4][e] = x4; O_acc[dt0 + 5][e] = x5; O_acc[dt0 + 6][e] = x6; O_acc[dt0 + 7][e] = x7;
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float ov[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) ov[e] = O_acc[dt0 + t][e] * kHadScale;
                orow[2 * (dt0 + t) + l_hi] = QsaWmmaTraits<1>::pack8_rn(ov);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    } else if (qg != nullptr) {
        const tf_qsa_u32x4* grow = reinterpret_cast<const tf_qsa_u32x4*>(
            static_cast<const uint16_t*>(qg) + ((static_cast<long long>(my_q) * heads + head) * 2 + 1) * 256);
        tf_qsa_u32x4* orow = reinterpret_cast<tf_qsa_u32x4*>(static_cast<uint16_t*>(out) + base);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const tf_qsa_u32x4 gv = qsa_gl<tf_qsa_u32x4>(grow)[2 * dt + l_hi];
            float ov[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float g0 = T::unpack(static_cast<uint16_t>(gv[i] & 0xFFFFu));
                const float g1 = T::unpack(static_cast<uint16_t>(gv[i] >> 16));
                ov[2 * i] = O_acc[dt][2 * i] * inv_l * __frcp_rn(1.0f + exp2f(-g0 * 1.4426950408889634f));
                ov[2 * i + 1] = O_acc[dt][2 * i + 1] * inv_l * __frcp_rn(1.0f + exp2f(-g1 * 1.4426950408889634f));
            }
            orow[2 * dt + l_hi] = T::pack8_rn(ov);
        }
    } else {
        float* orow = static_cast<float*>(out) + base;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float* dst = orow + 16 * dt + 8 * l_hi;
            *reinterpret_cast<float4*>(dst) =
                float4{O_acc[dt][0] * inv_l, O_acc[dt][1] * inv_l, O_acc[dt][2] * inv_l, O_acc[dt][3] * inv_l};
            *reinterpret_cast<float4*>(dst + 4) =
                float4{O_acc[dt][4] * inv_l, O_acc[dt][5] * inv_l, O_acc[dt][6] * inv_l, O_acc[dt][7] * inv_l};
        }
    }
}

// Grid: (ceil(rows * ceil(heads / (width == 256 ? 8 : 4)) / 8), 1, 1), Block: 256 threads (8 waves). When cache_cap == 0 writes contiguous [rows, heads, width]; else [heads, cache_cap, width] at pos[r].
template <int kKind>
__device__ void fn_qk_rope_q16_body(const void* __restrict__ src, long long s_row, int s_head,
                                    const float* __restrict__ weight, float eps, int rows, int heads, int width,
                                    float theta, const int* __restrict__ pos, void* __restrict__ out16,
                                    long long cache_cap) {
    using T = QsaWmmaTraits<kKind>;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int per_wave = (width == 256) ? 8 : 4;
    const int groups = (heads + per_wave - 1) / per_wave;
    const int gw = static_cast<int>(blockIdx.x) * 8 + wave;
    const int r = gw / groups;
    if (r >= rows) return;
    const int h0 = (gw - r * groups) * per_wave;
    const int h1 = min(heads, h0 + per_wave);
    const int p = __builtin_amdgcn_readfirstlane(pos[r]);
    const uint16_t* s16 = static_cast<const uint16_t*>(src);
    uint16_t* o16 = static_cast<uint16_t*>(out16);

    // All 32 lanes compute 1 RoPE frequency in parallel (8x fewer powf/cosf/sinf calls, bit-identical).
    const float freq = 1.0f / powf(theta, static_cast<float>(lane) / 32.0f);
    const float ang = static_cast<float>(p) * freq;
    const float c_f = cosf(ang), s_f = sinf(ang);
    float cs[8], sn[8];
    const int f0 = ((width == 256 ? lane : (lane & 15)) & 3) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        cs[i] = __shfl(c_f, f0 + i, 32);
        sn[i] = __shfl(s_f, f0 + i, 32);
    }

    if (width == 256) {
        const float4 wa = *qsa_gl<float4>(weight + 8 * lane), wb = *qsa_gl<float4>(weight + 8 * lane + 4);
        const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const bool is_rot = lane < 8;
        for (int h = h0; h < h1; ++h) {
            const long long soff = static_cast<long long>(r) * s_row + static_cast<long long>(h) * s_head + 8 * lane;
            const tf_qsa_u32x4 raw = *qsa_gl<tf_qsa_u32x4>(s16 + soff);
            float v[8], sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[2 * i] = T::unpack(static_cast<uint16_t>(raw[i] & 0xFFFFu));
                v[2 * i + 1] = T::unpack(static_cast<uint16_t>(raw[i] >> 16));
                sum += v[2 * i] * v[2 * i] + v[2 * i + 1] * v[2 * i + 1];
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor(sum, m, 32);
            const float inv = rsqrtf(__shfl(sum, 0, 32) / 256.0f + eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = T::round1(v[i] * inv * w[i]);
            if (is_rot) {
                const bool hi = lane >= 4;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor(v[i], 4, 32);
                    const float x1 = hi ? partner : v[i];
                    const float x2 = hi ? v[i] : partner;
                    v[i] = hi ? (x1 * sn[i] + x2 * cs[i]) : (x1 * cs[i] - x2 * sn[i]);
                }
            }
            const long long doff =
                cache_cap > 0 ? ((static_cast<long long>(h) * cache_cap + p) * 256 + 8 * lane)
                              : ((static_cast<long long>(r) * heads + h) * 256 + 8 * lane);
            *reinterpret_cast<tf_qsa_u32x4*>(o16 + doff) = T::pack8_rn(v);
        }
    } else {
        const int half_w = lane >> 4;
        const int l16 = lane & 15;
        const float4 wa = *qsa_gl<float4>(weight + 8 * l16), wb = *qsa_gl<float4>(weight + 8 * l16 + 4);
        const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const bool is_rot = l16 < 8;
        for (int pair = 0; pair < 2; ++pair) {
            const int h = h0 + 2 * pair + half_w;
            if (h >= h1) continue;
            const long long soff = static_cast<long long>(r) * s_row + static_cast<long long>(h) * s_head + 8 * l16;
            const tf_qsa_u32x4 raw = *qsa_gl<tf_qsa_u32x4>(s16 + soff);
            float v[8], sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[2 * i] = T::unpack(static_cast<uint16_t>(raw[i] & 0xFFFFu));
                v[2 * i + 1] = T::unpack(static_cast<uint16_t>(raw[i] >> 16));
                sum += v[2 * i] * v[2 * i] + v[2 * i + 1] * v[2 * i + 1];
            }
#pragma unroll
            for (int m = 8; m > 0; m >>= 1) sum += __shfl_xor(sum, m, 16);
            const float inv = rsqrtf(__shfl(sum, 0, 16) / 128.0f + eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = T::round1(v[i] * inv * w[i]);
            if (is_rot) {
                const bool hi = l16 >= 4;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor(v[i], 4, 32);
                    const float x1 = hi ? partner : v[i];
                    const float x2 = hi ? v[i] : partner;
                    v[i] = hi ? (x1 * sn[i] + x2 * cs[i]) : (x1 * cs[i] - x2 * sn[i]);
                }
            }
            const long long doff =
                cache_cap > 0 ? ((static_cast<long long>(h) * cache_cap + p) * 128 + 8 * l16)
                              : ((static_cast<long long>(r) * heads + h) * 128 + 8 * l16);
            *reinterpret_cast<tf_qsa_u32x4*>(o16 + doff) = T::pack8_rn(v);
        }
    }
}

// Fused RMS-norm + RoPE (rotary=64) of one raw D=256 Q vector straight into WMMA B fragments, bit-exact with the width-256 path above: the same per-8-column sums, the same xor-16/8/4/2/1 butterfly order, the same roundings. Lane (l_id, l_hi) owns columns 8 * (2ks + l_hi) .. +8; lanes with equal l_id & 8 share one row, so `p` (its position) must be equal across them.
template <int kKind>
__device__ __forceinline__ void qsa_rope_q_frags(const uint16_t* __restrict__ qraw, const float* __restrict__ weight,
                                                 float eps, float theta, int p, int l_id, int l_hi,
                                                 typename QsaWmmaTraits<kKind>::frag_t (&q_reg)[16]) {
    using T = QsaWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    const tf_qsa_u32x4* src = reinterpret_cast<const tf_qsa_u32x4*>(qraw);
    tf_qsa_u32x4 raw[16];
    float s[16];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        raw[ks] = qsa_gl<tf_qsa_u32x4>(src)[2 * ks + l_hi];
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = T::unpack(static_cast<uint16_t>(raw[ks][i] & 0xFFFFu));
            const float b = T::unpack(static_cast<uint16_t>(raw[ks][i] >> 16));
            sum += a * a + b * b;
        }
        s[ks] = sum;
    }
    float t1[8], t2[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) t1[j] = s[j] + s[j + 8];
#pragma unroll
    for (int j = 0; j < 4; ++j) t2[j] = t1[j] + t1[j + 4];
    const float t4 = (t2[0] + t2[2]) + (t2[1] + t2[3]);
    const float inv = rsqrtf((t4 + __shfl_xor(t4, 16, 32)) / 256.0f + eps);

    const int g = (l_id & 7) + 8 * l_hi;
    const float fa = 1.0f / powf(theta, static_cast<float>(2 * g) / 32.0f);
    const float fb = 1.0f / powf(theta, static_cast<float>(2 * g + 1) / 32.0f);
    const float ang_a = static_cast<float>(p) * fa, ang_b = static_cast<float>(p) * fb;
    const float ca = cosf(ang_a), sa = sinf(ang_a), cb = cosf(ang_b), sb = sinf(ang_b);

    float rot[4][8];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int col = 8 * (2 * ks + l_hi);
        const float4 wa = *qsa_gl<float4>(weight + col), wb = *qsa_gl<float4>(weight + col + 4);
        const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = T::round1(T::unpack(static_cast<uint16_t>(raw[ks][i] & 0xFFFFu)) * inv * w[2 * i]);
            v[2 * i + 1] = T::round1(T::unpack(static_cast<uint16_t>(raw[ks][i] >> 16)) * inv * w[2 * i + 1]);
        }
        if (ks < 4) {
#pragma unroll
            for (int i = 0; i < 8; ++i) rot[ks][i] = v[i];
        } else {
            q_reg[ks] = __builtin_bit_cast(frag_t, T::pack8_rn(v));
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src_lane = 4 * l_hi + (i >> 1) + (l_id & 8) + 16 * half;
            const float c = __shfl((i & 1) ? cb : ca, src_lane, 32);
            const float sn = __shfl((i & 1) ? sb : sa, src_lane, 32);
            const float x1 = rot[half][i], x2 = rot[half + 2][i];
            lo[i] = x1 * c - x2 * sn;
            hi[i] = x1 * sn + x2 * c;
        }
        q_reg[half] = __builtin_bit_cast(frag_t, T::pack8_rn(lo));
        q_reg[half + 2] = __builtin_bit_cast(frag_t, T::pack8_rn(hi));
    }
}

template <int kKind>
__device__ void qsa_pack_q16_body(const float* __restrict__ q32, uint16_t* __restrict__ q16, long long n_vec8) {
    using T = QsaWmmaTraits<kKind>;
    const long long i = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n_vec8) return;
    const float4 a = *qsa_gl<float4>(q32 + 8 * i);
    const float4 b = *qsa_gl<float4>(q32 + 8 * i + 4);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    *reinterpret_cast<tf_qsa_u32x4*>(q16 + 8 * i) = T::pack8_rn(v);
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256)
tf_fn_pack_q16_bf16(const float* __restrict__ q32, uint16_t* __restrict__ q16, long long n_vec8) {
#if TF_DEVICE_WMMA_GFX12
    qsa_pack_q16_body<2>(q32, q16, n_vec8);
#else
    (void)q32; (void)q16; (void)n_vec8;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_pack_q16_f16(const float* __restrict__ q32, uint16_t* __restrict__ q16, long long n_vec8) {
#if TF_DEVICE_WMMA_GFX12
    qsa_pack_q16_body<1>(q32, q16, n_vec8);
#else
    (void)q32; (void)q16; (void)n_vec8;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_qk_rope_q16_bf16(const void* __restrict__ src, long long s_row, int s_head, const float* __restrict__ weight,
                       float eps, int rows, int heads, int width, float theta, const int* __restrict__ pos,
                       void* __restrict__ out16, long long cache_cap) {
#if TF_DEVICE_WMMA_GFX12
    fn_qk_rope_q16_body<2>(src, s_row, s_head, weight, eps, rows, heads, width, theta, pos, out16, cache_cap);
#else
    (void)src; (void)s_row; (void)s_head; (void)weight; (void)eps; (void)rows; (void)heads; (void)width;
    (void)theta; (void)pos; (void)out16; (void)cache_cap;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_qk_rope_q16_f16(const void* __restrict__ src, long long s_row, int s_head, const float* __restrict__ weight,
                      float eps, int rows, int heads, int width, float theta, const int* __restrict__ pos,
                      void* __restrict__ out16, long long cache_cap) {
#if TF_DEVICE_WMMA_GFX12
    fn_qk_rope_q16_body<1>(src, s_row, s_head, weight, eps, rows, heads, width, theta, pos, out16, cache_cap);
#else
    (void)src; (void)s_row; (void)s_head; (void)weight; (void)eps; (void)rows; (void)heads; (void)width;
    (void)theta; (void)pos; (void)out16; (void)cache_cap;
    __builtin_trap();
#endif
}

}  // namespace
