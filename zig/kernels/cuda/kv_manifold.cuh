// ManifoldKV CUDA primitives: FWHT-256, 2/3/4/5-bit Lloyd-Max, P=16/M=4 anchor DC, NoPE guard, exact sinks.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "common/reduce.cuh"

namespace tf_kv_manifold {

constexpr int kHeadDim = 256;
constexpr int kNumSinks = 4;

using tf_common::warp_sum;

// Split-plane coalesced 32B-aligned payloads per 256-dim row (scales live in a separate FP16 array).
struct Payload2b { uint16_t lo[32]; };
struct Payload3b { uint16_t lo[32]; uint8_t hi[32]; };
struct Payload4b { uint32_t lo[32]; };
struct Payload5b { uint32_t lo[32]; uint8_t hi[32]; };

static_assert(sizeof(Payload2b) == 64, "Payload2b must be 64 bytes");
static_assert(sizeof(Payload3b) == 96, "Payload3b must be 96 bytes");
static_assert(sizeof(Payload4b) == 128, "Payload4b must be 128 bytes");
static_assert(sizeof(Payload5b) == 160, "Payload5b must be 160 bytes");

template <int BITS>
__host__ __device__ constexpr int payload_bytes() {
    if constexpr (BITS == 2) return 64;
    if constexpr (BITS == 3) return 96;
    if constexpr (BITS == 4) return 128;
    return 160;
}

__device__ __constant__ float kCb2[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f,
};

__device__ __constant__ float kCb3[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f,
};

__device__ __constant__ float kCb4[16] = {
    -2.7325926f, -2.0690169f, -1.6180494f, -1.2561598f,
    -0.9423438f, -0.6567580f, -0.3880492f, -0.1283978f,
     0.1283978f,  0.3880492f,  0.6567580f,  0.9423438f,
     1.2561598f,  1.6180494f,  2.0690169f,  2.7325926f,
};

__device__ __constant__ float kCb5[32] = {
    -3.2607325f, -2.6911196f, -2.3177394f, -2.0287284f,
    -1.7872332f, -1.5762281f, -1.3863403f, -1.2118044f,
    -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
    -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
     0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
     0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
     1.2118044f,  1.3863403f,  1.5762281f,  1.7872332f,
     2.0287284f,  2.3177394f,  2.6911196f,  3.2607325f,
};

template <int BITS>
__device__ __forceinline__ float centroid(int idx) {
    if constexpr (BITS == 2) return kCb2[idx];
    if constexpr (BITS == 3) return kCb3[idx];
    if constexpr (BITS == 4) return kCb4[idx];
    return kCb5[idx];
}

// Per-warp register codebook holding full centroids and positive-half midpoint thresholds.
template <int BITS>
struct WarpLut {
    static constexpr int kLevels = 1 << BITS;
    static constexpr int kHalf = kLevels >> 1;
    float cb;
    float pos_th;

    __device__ __forceinline__ explicit WarpLut(int lane) {
        cb = (lane < kLevels) ? centroid<BITS>(lane) : 0.0f;
        if (lane < kHalf - 1) {
            pos_th = 0.5f * (centroid<BITS>(kHalf + lane) + centroid<BITS>(kHalf + lane + 1));
        } else {
            pos_th = 1e30f;
        }
    }

    __device__ __forceinline__ float lookup(int code) const {
        return __shfl_sync(0xffffffffu, cb, code);
    }

    __device__ __forceinline__ int nearest(float u) const {
        const bool pos = (u >= 0.0f);
        const float a = fabsf(u);
        if constexpr (BITS == 2) {
            const int mag = (pos ? (a > 0.9815988f) : (a >= 0.9815988f)) ? 1 : 0;
            return pos ? (2 + mag) : (1 - mag);
        } else if constexpr (BITS == 3) {
            int mag;
            if (pos ? (a > 1.0499573f) : (a >= 1.0499573f)) {
                mag = (pos ? (a > 1.7479275f) : (a >= 1.7479275f)) ? 3 : 2;
            } else {
                mag = (pos ? (a > 0.50054975f) : (a >= 0.50054975f)) ? 1 : 0;
            }
            return pos ? (4 + mag) : (3 - mag);
        } else {
            int mag = 0;
#pragma unroll
            for (int step = kHalf >> 1; step > 0; step >>= 1) {
                const int mid = mag + step - 1;
                const float thresh = __shfl_sync(0xffffffffu, pos_th, mid);
                if (pos ? (a > thresh) : (a >= thresh)) mag += step;
            }
            return pos ? (kHalf + mag) : (kHalf - 1 - mag);
        }
    }
};

// Pre-rounded BF16 warp register LUT for zero-ALU deferred-scale Tensor Core staging.
template <int BITS>
struct WarpLutBf16 {
    static constexpr int kLevels = 1 << BITS;
    uint32_t entry;

    __device__ __forceinline__ explicit WarpLutBf16(int lane) {
        if constexpr (BITS == 2) {
            if (lane < 16) {
                const __nv_bfloat162 p = __floats2bfloat162_rn(kCb2[lane & 3], kCb2[(lane >> 2) & 3]);
                entry = *reinterpret_cast<const uint32_t*>(&p);
            } else {
                entry = 0u;
            }
        } else {
            entry = (lane < kLevels) ? (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(centroid<BITS>(lane))) : 0u;
        }
    }

    __device__ __forceinline__ uint32_t lookup_pair2(int pair4) const {
        return __shfl_sync(0xffffffffu, entry, pair4);
    }

    __device__ __forceinline__ uint32_t lookup_u16(int code) const {
        return __shfl_sync(0xffffffffu, entry, code);
    }
};

// Pre-rounded FP8 E4M3FN warp register LUT for zero-ALU Ada/Hopper/Blackwell FP8 Tensor Core staging.
template <int BITS>
struct WarpLutFp8 {
    static constexpr int kLevels = 1 << BITS;
    uint32_t entry;

    __device__ __forceinline__ explicit WarpLutFp8(int lane) {
        if constexpr (BITS == 2) {
            if (lane < 16) {
                const uint32_t b0 = (uint32_t)__nv_cvt_float_to_fp8(kCb2[lane & 3], __NV_SATFINITE, __NV_E4M3);
                const uint32_t b1 = (uint32_t)__nv_cvt_float_to_fp8(kCb2[(lane >> 2) & 3], __NV_SATFINITE, __NV_E4M3);
                entry = b0 | (b1 << 8);
            } else {
                entry = 0u;
            }
        } else {
            entry = (lane < kLevels)
                        ? (uint32_t)__nv_cvt_float_to_fp8(centroid<BITS>(lane), __NV_SATFINITE, __NV_E4M3)
                        : 0u;
        }
    }

    __device__ __forceinline__ uint32_t lookup_pair2(int pair4) const {
        return __shfl_sync(0xffffffffu, entry, pair4);
    }

    __device__ __forceinline__ uint32_t lookup_u8(int code) const {
        return __shfl_sync(0xffffffffu, entry, code);
    }
};

// ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing finite scale guards (never emit Inf/NaN).
__device__ __forceinline__ float erasure_zeroing_key_scale(float norm_sq, float g_xc, float k_mul = 1.0f) {
    float scale = (g_xc > 1e-12f * norm_sq)
                      ? ((norm_sq / g_xc) * k_mul)
                      : (norm_sq > 0.0f ? (sqrtf(norm_sq * (1.0f / 256.0f)) * k_mul) : 0.0f);
    if (!(scale > 0.0f)) return 0.0f;
    return (scale > 65504.0f) ? 65504.0f : scale;
}

__device__ __forceinline__ float erasure_zeroing_value_scale(float g_xc, float g_cc, float coherence_scale = 1.0f,
                                                             float k_mul = 1.0f) {
    const float c = (!(coherence_scale >= 1.0f)) ? 1.0f : (coherence_scale > 1.25f ? 1.25f : coherence_scale);
    float scale = (g_cc > 1e-12f) ? ((g_xc / g_cc) * c * k_mul) : 0.0f;
    if (!(scale > 0.0f)) return 0.0f;
    return (scale > 65504.0f) ? 65504.0f : scale;
}

// Unscaled in-register FWHT-256 across one warp (32 lanes x 8 floats; caller applies 1/16 if needed).
__device__ __forceinline__ void fwht256_warp_unscaled(float (&v)[8], int lane) {
    auto bfly = [](float& a, float& b) {
        const float x = a, y = b;
        a = x + y;
        b = x - y;
    };
    bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
    bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
    bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const bool hi = (lane & stride) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], stride);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
}

// Normalized in-register FWHT-256 across one warp (32 lanes x 8 floats, factor 1/16, self-inverse).
__device__ __forceinline__ void fwht256_warp(float (&v)[8], int lane) {
    fwht256_warp_unscaled(v, lane);
    constexpr float kInvSqrt256 = 0.0625f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kInvSqrt256;
}

template <int BITS>
__device__ __forceinline__ int nearest_code(float u) {
    constexpr int kLevels = 1 << BITS;
    int lo = 0, hi = kLevels - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const float thresh = 0.5f * (centroid<BITS>(mid) + centroid<BITS>(mid + 1));
        if (u > thresh) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Pack 8 lane codes into a 32B-aligned split-plane payload with coalesced warp stores.
template <int BITS>
__device__ __forceinline__ void store_codes8(const int (&codes)[8], int lane, uint8_t* qs) {
    if constexpr (BITS == 2) {
        const uint16_t p = (uint16_t)(
            codes[0] | (codes[1] << 2) | (codes[2] << 4) | (codes[3] << 6) |
            (codes[4] << 8) | (codes[5] << 10) | (codes[6] << 12) | (codes[7] << 14));
        reinterpret_cast<uint16_t*>(qs)[lane] = p;
    } else if constexpr (BITS == 3) {
        uint16_t lo = 0;
        uint8_t hi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo |= (uint16_t)((codes[i] & 3) << (i * 2));
            hi |= (uint8_t)(((codes[i] >> 2) & 1) << i);
        }
        reinterpret_cast<uint16_t*>(qs)[lane] = lo;
        qs[64 + lane] = hi;
    } else if constexpr (BITS == 4) {
        const uint32_t p = (uint32_t)codes[0] | ((uint32_t)codes[1] << 4) | ((uint32_t)codes[2] << 8) |
                           ((uint32_t)codes[3] << 12) | ((uint32_t)codes[4] << 16) | ((uint32_t)codes[5] << 20) |
                           ((uint32_t)codes[6] << 24) | ((uint32_t)codes[7] << 28);
        reinterpret_cast<uint32_t*>(qs)[lane] = p;
    } else {
        uint32_t lo = 0;
        uint8_t hi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo |= ((uint32_t)(codes[i] & 15) << (i * 4));
            hi |= (uint8_t)(((codes[i] >> 4) & 1) << i);
        }
        reinterpret_cast<uint32_t*>(qs)[lane] = lo;
        qs[128 + lane] = hi;
    }
}

// Quantize one 256-dim rotated row (scaled by kMul) into split-plane payload + separate FP16 scale.
template <int BITS, bool IS_KEY, bool APPLY_INV16 = false>
__device__ __forceinline__ void quant_row_rotated_impl(const float (&rot)[8], int lane, uint8_t* qs,
                                                       uint16_t* scale_out, int pos, uint16_t* sink_fp16,
                                                       uint32_t* sink_mask, const WarpLut<BITS>& lut) {
    constexpr float kMul = APPLY_INV16 ? 0.0625f : 1.0f;
    if (pos >= 0 && pos < kNumSinks && sink_fp16 != nullptr) {
        uint16_t* srow = sink_fp16 + (size_t)pos * kHeadDim + lane * 8;
        uint4 s4;
        uint32_t* sp = reinterpret_cast<uint32_t*>(&s4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __floats2half2_rn(rot[2 * i] * kMul, rot[2 * i + 1] * kMul);
            sp[i] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(srow) = s4;
        if (lane == 0 && sink_mask != nullptr) atomicOr(sink_mask, 1u << (unsigned)pos);
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum_sq = fmaf(rot[i], rot[i], sum_sq);
    const float norm_sq = warp_sum(sum_sq);
    const float inv_sigma = norm_sq > (APPLY_INV16 ? 6.5536e-20f : 2.56e-22f) ? rsqrtf(norm_sq * (1.0f / 256.0f)) : 0.0f;
    int codes[8];
    float dot_xc = 0.0f;
    float dot_cc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = lut.nearest(rot[i] * inv_sigma);
        codes[i] = c;
        const float cv = lut.lookup(c);
        dot_xc = fmaf(rot[i], cv, dot_xc);
        if constexpr (!IS_KEY) dot_cc = fmaf(cv, cv, dot_cc);
    }
    const float g_xc = warp_sum(dot_xc);
    float scale = 0.0f;
    if constexpr (IS_KEY) {
        scale = erasure_zeroing_key_scale(norm_sq, g_xc, kMul);
    } else {
        const float g_cc = warp_sum(dot_cc);
        scale = erasure_zeroing_value_scale(g_xc, g_cc, 1.0f, kMul);
    }
    if (lane == 0) *scale_out = __half_as_ushort(__float2half(scale));
    store_codes8<BITS>(codes, lane, qs);
}

// Quantize one normalized 256-dim rotated row with a preloaded warp LUT.
template <int BITS, bool IS_KEY>
__device__ __forceinline__ void quant_row_rotated(const float (&rot)[8], int lane, uint8_t* qs, uint16_t* scale_out,
                                                  int pos, uint16_t* sink_fp16, uint32_t* sink_mask,
                                                  const WarpLut<BITS>& lut) {
    quant_row_rotated_impl<BITS, IS_KEY, false>(rot, lane, qs, scale_out, pos, sink_fp16, sink_mask, lut);
}

// Quantize one normalized 256-dim rotated row (32 lanes x 8 values) into split-plane payload + FP16 scale.
template <int BITS, bool IS_KEY>
__device__ __forceinline__ void quant_row_rotated(const float (&rot)[8], int lane, uint8_t* qs, uint16_t* scale_out,
                                                  int pos, uint16_t* sink_fp16, uint32_t* sink_mask) {
    const WarpLut<BITS> lut(lane);
    quant_row_rotated_impl<BITS, IS_KEY, false>(rot, lane, qs, scale_out, pos, sink_fp16, sink_mask, lut);
}

// Vectorized BF16 load + unscaled FWHT-256 + quantize for prefill KV write (folds 1/16 into scale/sinks).
template <int BITS, bool IS_KEY>
__device__ __forceinline__ void quant_row_bf16(const __nv_bfloat16* src, int lane, uint8_t* qs, uint16_t* scale_out,
                                               int pos, uint16_t* sink_fp16, uint32_t* sink_mask,
                                               const WarpLut<BITS>& lut) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + lane * 8));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __bfloat1622float2(bp[i]);
        v[2 * i] = f2.x;
        v[2 * i + 1] = f2.y;
    }
    fwht256_warp_unscaled(v, lane);
    quant_row_rotated_impl<BITS, IS_KEY, true>(v, lane, qs, scale_out, pos, sink_fp16, sink_mask, lut);
}

// Prefetched split-plane payload for one lane's 8 elements (no 64-bit integer registers for any bit width).
template <int BITS>
struct RawPayload8 {
    uint32_t lo;
    uint8_t hi;
};

template <>
struct RawPayload8<2> { uint16_t lo; };

template <>
struct RawPayload8<3> { uint16_t lo; uint8_t hi; };

template <>
struct RawPayload8<4> { uint32_t lo; };

// Prefetched split-plane payload + FP32 scale for one lane's 8 elements.
template <int BITS>
struct RawLane8 {
    RawPayload8<BITS> pay;
    float scale;
};

// Fetch one lane's 8 packed codes via coalesced read-only cache loads.
template <int BITS>
__device__ __forceinline__ RawPayload8<BITS> fetch_payload8(const uint8_t* qs, int lane) {
    RawPayload8<BITS> p;
    if constexpr (BITS == 2) {
        p.lo = __ldg(reinterpret_cast<const uint16_t*>(qs) + lane);
    } else if constexpr (BITS == 3) {
        p.lo = __ldg(reinterpret_cast<const uint16_t*>(qs) + lane);
        p.hi = __ldg(qs + 64 + lane);
    } else if constexpr (BITS == 4) {
        p.lo = __ldg(reinterpret_cast<const uint32_t*>(qs) + lane);
    } else {
        p.lo = __ldg(reinterpret_cast<const uint32_t*>(qs) + lane);
        p.hi = __ldg(qs + 128 + lane);
    }
    return p;
}

// Fetch one lane's 8 packed codes and separate FP16 scale via read-only cache.
template <int BITS>
__device__ __forceinline__ RawLane8<BITS> fetch_row8(const uint8_t* qs, const uint16_t* scale_ptr, int lane) {
    RawLane8<BITS> r;
    r.pay = fetch_payload8<BITS>(qs, lane);
    r.scale = __half2float(__ushort_as_half(__ldg(scale_ptr)));
    return r;
}

// Extract element i in [0, 8) codebook index from a prefetched split-plane payload.
template <int BITS>
__device__ __forceinline__ int extract_code(const RawPayload8<BITS>& p, int i) {
    if constexpr (BITS == 2) {
        return (int)((p.lo >> (2 * i)) & 3u);
    } else if constexpr (BITS == 3) {
        return (int)(((p.lo >> (2 * i)) & 3u) | (((p.hi >> i) & 1u) << 2));
    } else if constexpr (BITS == 4) {
        return (int)((p.lo >> (4 * i)) & 15u);
    } else {
        return (int)(((p.lo >> (4 * i)) & 15u) | (((p.hi >> i) & 1u) << 4));
    }
}

// Decode a prefetched RawLane8 into 8 rotated floats using a preloaded WarpLut.
template <int BITS>
__device__ __forceinline__ void decode_row8(const RawLane8<BITS>& r, float (&out)[8], const WarpLut<BITS>& lut) {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = r.scale * lut.lookup(extract_code<BITS>(r.pay, i));
}

// Decode a prefetched RawLane8 into 8 rotated floats using a caller-staged shared-memory codebook.
template <int BITS>
__device__ __forceinline__ void decode_row8_smem(const RawLane8<BITS>& r, float (&out)[8], const float* s_cb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = r.scale * s_cb[extract_code<BITS>(r.pay, i)];
}

// Decode a prefetched RawLane8 directly into packed BF16 uint4 (8 x bf16) for Tensor Core staging.
template <int BITS>
__device__ __forceinline__ uint4 decode_row8_bf16(const RawLane8<BITS>& r, const WarpLut<BITS>& lut) {
    float f[8];
    decode_row8<BITS>(r, f, lut);
    uint4 w;
    uint32_t* o = reinterpret_cast<uint32_t*>(&w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
        o[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    return w;
}

// Decode a prefetched payload into unscaled BF16 uint4 (zero FP32 math; caller defers scale).
template <int BITS>
__device__ __forceinline__ uint4 decode_row8_bf16_unscaled(const RawPayload8<BITS>& p, const WarpLutBf16<BITS>& lut) {
    uint4 w;
    uint32_t* o = reinterpret_cast<uint32_t*>(&w);
    if constexpr (BITS == 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = lut.lookup_pair2((int)((p.lo >> (4 * i)) & 15u));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo16 = lut.lookup_u16(extract_code<BITS>(p, 2 * i));
            const uint32_t hi16 = lut.lookup_u16(extract_code<BITS>(p, 2 * i + 1));
            o[i] = lo16 | (hi16 << 16);
        }
    }
    return w;
}

// Decode a prefetched payload into unscaled FP8 E4M3FN uint2 (8 x fp8 = 8 B, half BF16 SMEM).
template <int BITS>
__device__ __forceinline__ uint2 decode_row8_fp8_unscaled(const RawPayload8<BITS>& p, const WarpLutFp8<BITS>& lut) {
    uint2 out;
    if constexpr (BITS == 2) {
        const uint32_t p0 = lut.lookup_pair2((int)(p.lo & 15u));
        const uint32_t p1 = lut.lookup_pair2((int)((p.lo >> 4) & 15u));
        const uint32_t p2 = lut.lookup_pair2((int)((p.lo >> 8) & 15u));
        const uint32_t p3 = lut.lookup_pair2((int)((p.lo >> 12) & 15u));
        out.x = p0 | (p1 << 16);
        out.y = p2 | (p3 << 16);
    } else {
        uint32_t lo4 = 0u, hi4 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo4 |= lut.lookup_u8(extract_code<BITS>(p, i)) << (8 * i);
            hi4 |= lut.lookup_u8(extract_code<BITS>(p, i + 4)) << (8 * i);
        }
        out.x = lo4;
        out.y = hi4;
    }
    return out;
}

__device__ __forceinline__ void load_sink8(const uint16_t* sink_fp16, int pos, int lane, float (&out)[8]) {
    const uint4 s4 = __ldg(reinterpret_cast<const uint4*>(sink_fp16 + (size_t)pos * kHeadDim + lane * 8));
    const __half2* hp = reinterpret_cast<const __half2*>(&s4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __half22float2(hp[i]);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

// Load one lane's 8 exact FP16 sink elements directly into packed BF16 uint4 for Tensor Core staging.
__device__ __forceinline__ uint4 load_sink8_bf16(const uint16_t* sink_fp16, int pos, int lane) {
    const uint4 s4 = __ldg(reinterpret_cast<const uint4*>(sink_fp16 + (size_t)pos * kHeadDim + lane * 8));
    const __half2* hp = reinterpret_cast<const __half2*>(&s4);
    uint4 w;
    uint32_t* o = reinterpret_cast<uint32_t*>(&w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __half22float2(hp[i]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
        o[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    return w;
}

// Dequantize one lane's 8 rotated elements using a preloaded WarpLut, reading exact sinks when set.
template <int BITS>
__device__ __forceinline__ void dequant_row8(const uint8_t* qs, const uint16_t* scale_ptr, int lane, float (&out)[8],
                                             int pos, const uint16_t* sink_fp16, uint32_t sink_mask_val,
                                             const WarpLut<BITS>& lut) {
    if (pos >= 0 && pos < kNumSinks && sink_fp16 != nullptr && ((sink_mask_val >> (unsigned)pos) & 1u) != 0u) {
        load_sink8(sink_fp16, pos, lane, out);
        return;
    }
    decode_row8<BITS>(fetch_row8<BITS>(qs, scale_ptr, lane), out, lut);
}

// Dequantize one lane's 8 rotated elements, reading exact FP16 sinks when pos < kNumSinks and mask set.
template <int BITS>
__device__ __forceinline__ void dequant_row8(const uint8_t* qs, const uint16_t* scale_ptr, int lane, float (&out)[8],
                                             int pos, const uint16_t* sink_fp16, const uint32_t* sink_mask) {
    const uint32_t mask_val = (pos >= 0 && pos < kNumSinks && sink_mask != nullptr) ? __ldg(sink_mask) : 0u;
    const WarpLut<BITS> lut(lane);
    dequant_row8<BITS>(qs, scale_ptr, lane, out, pos, sink_fp16, mask_val, lut);
}

// Dequantize one rotated element d in [0, 256) using an optional shared-memory codebook.
template <int BITS>
__device__ __forceinline__ float dequant_elem(const uint8_t* qs, const uint16_t* scale_ptr, int d, int pos,
                                              const uint16_t* sink_fp16, uint32_t sink_mask_val,
                                              const float* s_cb = nullptr) {
    if (pos >= 0 && pos < kNumSinks && sink_fp16 != nullptr && ((sink_mask_val >> (unsigned)pos) & 1u) != 0u) {
        return __half2float(__ushort_as_half(__ldg(sink_fp16 + (size_t)pos * kHeadDim + d)));
    }
    const float sc = __half2float(__ushort_as_half(__ldg(scale_ptr)));
    const int g = d >> 3, m = d & 7;
    int code;
    if constexpr (BITS == 2) {
        code = (int)((__ldg(reinterpret_cast<const uint16_t*>(qs) + g) >> (m * 2)) & 3u);
    } else if constexpr (BITS == 3) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(qs) + g);
        const uint8_t hi = __ldg(qs + 64 + g);
        code = (int)(((lo >> (m * 2)) & 3u) | (((hi >> m) & 1u) << 2));
    } else if constexpr (BITS == 4) {
        code = (int)((__ldg(reinterpret_cast<const uint32_t*>(qs) + g) >> (m * 4)) & 15u);
    } else {
        const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(qs) + g);
        const uint8_t hi = __ldg(qs + 128 + g);
        code = (int)(((lo >> (m * 4)) & 15u) | (((hi >> m) & 1u) << 4));
    }
    if (s_cb != nullptr) return sc * s_cb[code];
    if constexpr (BITS == 2) {
        const float mag = ((code ^ (code >> 1)) & 1) ? 0.4527800f : 1.5104176f;
        return sc * ((code & 2) ? mag : -mag);
    } else if constexpr (BITS == 3) {
        const int idx = (code & 4) ? (code & 3) : (3 - (code & 3));
        const float mag = (idx < 2) ? (idx ? 0.7560053f : 0.2450942f) : ((idx == 2) ? 1.3439093f : 2.1519457f);
        return sc * ((code & 4) ? mag : -mag);
    } else {
        return sc * centroid<BITS>(code);
    }
}

}  // namespace tf_kv_manifold

#include "kv_manifold_s4d.cuh"
