#pragma once

#include "common/arch.hpp"
// TensorFold TFQ v6 (1.5..6.0 bpw zero-LUT pure-ALU IH-4 SWAR) wave32 HIP device primitives and exact activation math.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf {
namespace rocm {

static constexpr uint32_t TFQ6_SEED = 0x9E375A5Au;
static constexpr uint32_t TFQ6_MASK = 0x3FFFFu;
static constexpr uint32_t TFQ6_MOE_BM = 8u;
static constexpr uint32_t TFQ6_NAN_F32 = 0x7FC00000u;
static constexpr uint16_t TFQ6_NAN_BF16 = 0x7FC0u;

// Matches core.tfq6_format.ExpertMeta byte for byte (80 bytes, 8-byte aligned).
struct Tfq6ExpertMeta {
    uint64_t gate_word_off, up_word_off, down_word_off;
    uint32_t gate_sc_off, up_sc_off, down_sc_off;
    uint32_t gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
    uint32_t gate_rate_x2, up_rate_x2, down_rate_x2, flags;
    uint32_t pad0;
};
static_assert(sizeof(Tfq6ExpertMeta) == 80 && alignof(Tfq6ExpertMeta) == 8, "Tfq6ExpertMeta ABI mismatch");

struct Tfq6LaneDesc {
    uint32_t p0, p1, b2, bias_swar, f_mask;
    float unit;
    __device__ __forceinline__ uint32_t tw() const { return p0 >> 24; }
};

__device__ __forceinline__ uint32_t tfq6_m0_ph(uint32_t ph) {
    return (ph & 2u) ? ((ph & 1u) ? 0xA54FF53Bu : 0x3C6EF373u) : ((ph & 1u) ? 0xBB67AE85u : 0x6A09E667u);
}

__device__ __forceinline__ uint32_t tfq6_m1_ph(uint32_t ph) {
    return (ph & 2u) ? ((ph & 1u) ? 0x5BE0CD19u : 0x1F83D9ABu) : ((ph & 1u) ? 0x9B05688Du : 0x510E527Fu);
}

__device__ __forceinline__ uint32_t tfq6_ror18_7(uint32_t x) { return ((x >> 7u) | (x << 11u)) & TFQ6_MASK; }

__device__ __forceinline__ uint32_t tfq6_fshl_hi(uint32_t hi, uint32_t lo, uint32_t off) {
    const uint64_t pair = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>((pair << (off & 31u)) >> 32);
}

__device__ __forceinline__ uint32_t tfq6_shfl_w(uint32_t w0, uint32_t w1, uint32_t idx) {
    const int src = static_cast<int>(idx & 31u);
    const uint32_t v0 = __shfl(w0, src, 32);
    const uint32_t v1 = __shfl(w1, src, 32);
    return (idx < 32u) ? v0 : v1;
}

__device__ __forceinline__ int32_t tfq6_sdot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);
#else
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
#endif
}

__device__ __forceinline__ float4 tfq6_unpack_i8_f4(uint32_t pk) {
    const int32_t p = static_cast<int32_t>(pk);
    return make_float4(static_cast<float>((p << 24) >> 24), static_cast<float>((p << 16) >> 24),
                       static_cast<float>((p << 8) >> 24), static_cast<float>(p >> 24));
}

__device__ __forceinline__ float tfq6_fma4_asc(float4 w, float4 x, float acc) {
    acc = fmaf(w.x, x.x, acc);
    acc = fmaf(w.y, x.y, acc);
    acc = fmaf(w.z, x.z, acc);
    return fmaf(w.w, x.w, acc);
}

__device__ __forceinline__ float tfq6_half_to_f32(uint16_t raw) {
    __half_raw hr;
    hr.x = raw;
    return __half2float(__half(hr));
}

__device__ __forceinline__ float tfq6_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ float tfq6_canonical_f32(float f) {
    return (f != f) ? __uint_as_float(TFQ6_NAN_F32) : f;
}

__device__ __forceinline__ uint16_t tfq6_f32_to_bf16_rn(float f) {
    if (f != f) return TFQ6_NAN_BF16;
    const uint32_t u = __float_as_uint(f);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ Tfq6LaneDesc tfq6_make_lane_desc(uint32_t r2, uint32_t lane) {
    static constexpr uint8_t kA[13] = {0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3};
    static constexpr uint8_t kB[13] = {0, 0, 0, 0, 0, 6, 5, 3, 5, 5, 5, 2, 2};
    static constexpr uint8_t kBias[13] = {0, 0, 0, 98, 98, 92, 93, 89, 53, 3, 3, 8, 8};
    static constexpr uint32_t kUnit[13] = {0u,          0u,          0u,          0x3DD1EB85u, 0x3DE56042u,
                                           0x3DC7AE14u, 0x3DD91687u, 0x3DCCCCCDu, 0x3D54FDF4u, 0x3CFDF3B6u,
                                           0x3CFDF3B6u, 0x3D1374BCu, 0x3D16BB99u};
    const uint32_t ks = (r2 & 1u) ? 6u : 8u;
    const uint32_t fb = (r2 - 3u) >> 1;
    const uint32_t wc = (r2 & 1u) ? 12u : 16u;
    const uint32_t b_lo = 14u + (lane + 1u) * ks;
    uint32_t fi_lo = wc, fi_hi = wc, f_sh = 0u, f_mask = 0u;
    if (fb == 1u) {
        fi_lo = wc + (lane >> 3);
        fi_hi = fi_lo + 4u;
        f_sh = lane & 7u;
        f_mask = 0x01010101u;
    } else if (fb == 2u) {
        fi_lo = wc + (lane >> 2);
        fi_hi = fi_lo + 8u;
        f_sh = (lane & 3u) * 2u;
        f_mask = 0x03030303u;
    } else if (fb == 3u) {
        fi_lo = wc + (lane >> 3);
        fi_hi = fi_lo + 4u;
        f_sh = lane & 7u;
        f_mask = 0x01010101u;
    } else if (fb == 4u) {
        fi_lo = wc + (lane >> 1);
        fi_hi = fi_lo + 16u;
        f_sh = (lane & 1u) * 4u;
        f_mask = 0x0F0F0F0Fu;
    }
    const uint32_t widx_lo = b_lo >> 5;
    const uint32_t p0 = widx_lo | ((widx_lo + ks) << 8) | ((b_lo & 31u) << 16) | ((4u * r2) << 24);
    const uint32_t p1 = fi_lo | (fi_hi << 8) | (f_sh << 16) | (static_cast<uint32_t>(kA[r2]) << 24);
    return {p0, p1, 2u * static_cast<uint32_t>(kB[r2]), static_cast<uint32_t>(kBias[r2]) * 0x01010101u, f_mask,
            __uint_as_float(kUnit[r2])};
}

// Burst-load four consecutive 16x16 packed TFQ6 tiles (RATE_KIND: 0=rate<=8, 1=rate9/36w, 2=rate>=10).
template <int RATE_KIND>
__device__ __forceinline__ void tfq6_load_tile4(const uint32_t* __restrict__ tile_p, uint64_t tw_step, uint32_t tw_n,
                                                uint32_t lane, uint32_t (&w0)[4], uint32_t (&w1)[4]) {
    if constexpr (RATE_KIND == 1) {
        constexpr uint64_t kStep = 288ull;
        const uint32_t* p = tile_p + lane;
        w0[0] = p[0];
        w0[1] = p[kStep];
        w0[2] = p[kStep * 2ull];
        w0[3] = p[kStep * 3ull];
        w1[0] = 0u;
        w1[1] = 0u;
        w1[2] = 0u;
        w1[3] = 0u;
        if (lane < 4u) {
            w1[0] = p[32u];
            w1[1] = p[kStep + 32u];
            w1[2] = p[kStep * 2ull + 32u];
            w1[3] = p[kStep * 3ull + 32u];
        }
    } else if constexpr (RATE_KIND == 2) {
        const uint32_t* p0 = tile_p;
        const uint32_t* p1 = tile_p + tw_step;
        const uint32_t* p2 = tile_p + tw_step * 2ull;
        const uint32_t* p3 = tile_p + tw_step * 3ull;
        w0[0] = p0[lane];
        w0[1] = p1[lane];
        w0[2] = p2[lane];
        w0[3] = p3[lane];
        w1[0] = 0u;
        w1[1] = 0u;
        w1[2] = 0u;
        w1[3] = 0u;
        if ((lane + 32u) < tw_n) {
            w1[0] = p0[32u + lane];
            w1[1] = p1[32u + lane];
            w1[2] = p2[32u + lane];
            w1[3] = p3[32u + lane];
        }
    } else {
        const uint32_t* p0 = tile_p;
        const uint32_t* p1 = tile_p + tw_step;
        const uint32_t* p2 = tile_p + tw_step * 2ull;
        const uint32_t* p3 = tile_p + tw_step * 3ull;
        w0[0] = 0u;
        w0[1] = 0u;
        w0[2] = 0u;
        w0[3] = 0u;
        w1[0] = 0u;
        w1[1] = 0u;
        w1[2] = 0u;
        w1[3] = 0u;
        if (lane < tw_n) {
            w0[0] = p0[lane];
            w0[1] = p1[lane];
            w0[2] = p2[lane];
            w0[3] = p3[lane];
        }
    }
}

// Decode a preloaded 16x16 TFQ6 tile into packed signed-int8 quarters (RATE_KIND: 0=<=8, 1=rate9, 2=>=10).
// The A8 strip already has the full tile in LDS. Gather there instead of loading one
// word per lane and shuffling it. The register path still reads the original two words.
template <int RATE_KIND, bool LDS>
__device__ __forceinline__ void tfq6_decode_i8(uint32_t w0, uint32_t w1, const uint32_t* tile,
                                              const Tfq6LaneDesc& d, uint32_t lane,
                                              uint32_t& pk_lo, uint32_t& pk_hi) {
    const auto lo = [&](uint32_t i) {
        if constexpr (LDS) return tile[i];
        else return __shfl(w0, static_cast<int>(i), 32);
    };
    const auto hi = [&](uint32_t i) {
        if constexpr (LDS) return tile[32u + i];
        else return __shfl(w1, static_cast<int>(i), 32);
    };
    const uint32_t widx_lo = d.p0 & 0xFFu;
    const uint32_t widx_hi = (d.p0 >> 8) & 0xFFu;
    const uint32_t off = (d.p0 >> 16) & 0xFFu;

    uint32_t t0_lo = lo(widx_lo > 0u ? widx_lo - 1u : 0u);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    const uint32_t t1_lo = lo(widx_lo);
    const uint32_t t0_hi = lo(widx_hi - 1u);
    // At rates 3 and 4 the last coarse window can end at the tile boundary.
    // The second word contributes no bits when the shift is at most 14.
    const uint32_t t1_hi = lo(LDS && RATE_KIND == 0 && widx_hi >= d.tw() ? 0u : widx_hi);
    const uint32_t x_lo = tfq6_fshl_hi(t0_lo, t1_lo, off) >> 14u;
    const uint32_t x_hi = tfq6_fshl_hi(t0_hi, t1_hi, off) >> 14u;

    const uint32_t ph = lane & 3u;
    const uint32_t m0 = tfq6_m0_ph(ph), m1 = tfq6_m1_ph(ph);
    const uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    const uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu) + (b_lo_w & 0x0F0F0F0Fu) +
                           ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    const uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    const uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu) + (b_hi_w & 0x0F0F0F0Fu) +
                           ((b_hi_w >> 4) & 0x0F0F0F0Fu);

    if constexpr (RATE_KIND == 1) {
        // Rate 9 (4.5 bpw, tw_n = 36): compile-time constants eliminate all v_cmpx branches and VGPR multipliers.
        const uint32_t fi_lo = 12u + (lane >> 3);
        const uint32_t fi_hi = fi_lo + 4u;
        const uint32_t f_sh = lane & 7u;
        uint32_t f_lo = (lo(fi_lo) >> f_sh) & 0x01010101u;
        uint32_t f_hi = (lo(fi_hi) >> f_sh) & 0x01010101u;
        f_lo |= (((lo(fi_lo + 8u) >> f_sh) & 0x01010101u) << 1) |
                (((lo(fi_lo + 16u) >> f_sh) & 0x01010101u) << 2);
        f_hi |= (((lo(fi_hi + 8u) >> f_sh) & 0x01010101u) << 1) |
                (((hi(lane >> 3) >> f_sh) & 0x01010101u) << 2);
        const uint32_t u_lo = s4_lo * 3u + f_lo * 10u;
        const uint32_t u_hi = s4_hi * 3u + f_hi * 10u;
        pk_lo = (u_lo + 0x03030303u) ^ 0x80808080u;
        pk_hi = (u_hi + 0x03030303u) ^ 0x80808080u;
    } else {
        const uint32_t tw_n = d.p0 >> 24;
        // Rates 3 and 4 have no fine bits. Their nominal fine index is one past the tile.
        const bool no_fine = LDS && d.f_mask == 0u;
        const uint32_t fi_lo = no_fine ? 0u : (d.p1 & 0xFFu);
        const uint32_t fi_hi = no_fine ? 0u : ((d.p1 >> 8) & 0xFFu);
        const uint32_t f_sh = (d.p1 >> 16) & 0xFFu;
        const uint32_t a_mul = d.p1 >> 24;
        uint32_t f_lo = (lo(fi_lo) >> f_sh) & d.f_mask;
        uint32_t f_hi;
        if constexpr (RATE_KIND == 0) {
            f_hi = (lo(fi_hi) >> f_sh) & d.f_mask;
        } else if (tw_n == 40u) {
            f_hi = (lo(fi_hi) >> f_sh) & d.f_mask;
            f_lo |= (((lo(fi_lo + 8u) >> f_sh) & 0x01010101u) << 1) |
                    (((hi((fi_lo + 16u) & 31u) >> f_sh) & 0x01010101u) << 2);
            f_hi |= (((lo(fi_hi + 8u) >> f_sh) & 0x01010101u) << 1) |
                    (((hi((fi_hi + 16u) & 31u) >> f_sh) & 0x01010101u) << 2);
        } else {
            f_hi = ((LDS ? tile[fi_hi] : tfq6_shfl_w(w0, w1, fi_hi)) >> f_sh) & d.f_mask;
        }
        const uint32_t u_lo = s4_lo * a_mul + f_lo * d.b2;
        const uint32_t u_hi = s4_hi * a_mul + f_hi * d.b2;
        pk_lo = (u_lo + d.bias_swar) ^ 0x80808080u;
        pk_hi = (u_hi + d.bias_swar) ^ 0x80808080u;
    }
}

template <int RATE_KIND>
__device__ __forceinline__ void tfq6_decode_loaded_i8(uint32_t w0, uint32_t w1, const Tfq6LaneDesc& d, uint32_t lane,
                                                      uint32_t& pk_lo, uint32_t& pk_hi) {
    tfq6_decode_i8<RATE_KIND, false>(w0, w1, nullptr, d, lane, pk_lo, pk_hi);
}

template <int RATE_KIND>
__device__ __forceinline__ void tfq6_decode_lds_i8(const uint32_t* tile, const Tfq6LaneDesc& d, uint32_t lane,
                                                   uint32_t& pk_lo, uint32_t& pk_hi) {
    tfq6_decode_i8<RATE_KIND, true>(0u, 0u, tile, d, lane, pk_lo, pk_hi);
}

__device__ __forceinline__ void tfq6_fwht128_simd4(float4& v, uint32_t lane) {
#pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
        const float ox = __shfl_xor(v.x, static_cast<int>(d), 32);
        const float oy = __shfl_xor(v.y, static_cast<int>(d), 32);
        const float oz = __shfl_xor(v.z, static_cast<int>(d), 32);
        const float ow = __shfl_xor(v.w, static_cast<int>(d), 32);
        const bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

// Per-128-element symmetric INT8 quantization (IEEE RNE, propagates any non-finite via NaN scale).
__device__ __forceinline__ void tfq6_quant_a8_wave(float4 v, uint32_t& out_pk, float& out_sc) {
    const bool lane_bad = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
    if (tf::subwave_ballot(lane_bad) != 0u) {
        out_sc = __uint_as_float(TFQ6_NAN_F32);
        out_pk = 0u;
        return;
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (uint32_t d = 16u; d >= 1u; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, static_cast<int>(d), 32));
    }
    if (amax > 0.0f) {
        const bool tiny = amax < 1.0e-34f;
        const float lift = tiny ? 0x1p32f : 1.0f;
        const float sc = (amax * lift) / 127.0f;
        const float inv_sc = 1.0f / sc;
        const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf((v.x * lift) * inv_sc), -127.0f), 127.0f));
        const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf((v.y * lift) * inv_sc), -127.0f), 127.0f));
        const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf((v.z * lift) * inv_sc), -127.0f), 127.0f));
        const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf((v.w * lift) * inv_sc), -127.0f), 127.0f));
        out_sc = tiny ? (sc * 0x1p-32f) : sc;
        out_pk = (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                 ((static_cast<uint32_t>(q2) & 0xFFu) << 16) | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    } else {
        out_sc = 0.0f;
        out_pk = 0u;
    }
}

__device__ __forceinline__ float4 tfq6_load4_x(const void* x, uint64_t row_base, uint32_t col, uint32_t in_f32) {
    if (in_f32) {
        const float* p = reinterpret_cast<const float*>(x) + row_base + col;
        return *reinterpret_cast<const float4*>(p);
    }
    const uint16_t* p = reinterpret_cast<const uint16_t*>(x) + row_base + col;
    return make_float4(tfq6_bf16_to_f32(p[0]), tfq6_bf16_to_f32(p[1]), tfq6_bf16_to_f32(p[2]),
                       tfq6_bf16_to_f32(p[3]));
}

__device__ __forceinline__ float4 tfq6_mul_su(float4 v, const uint16_t* su_sv, uint32_t base_off, uint32_t col,
                                              bool on) {
    if (!on) return v;
    if (!su_sv) __builtin_trap();
    const uint16_t* p = su_sv + base_off + col;
    return make_float4(v.x * tfq6_half_to_f32(p[0]), v.y * tfq6_half_to_f32(p[1]), v.z * tfq6_half_to_f32(p[2]),
                       v.w * tfq6_half_to_f32(p[3]));
}

__device__ __forceinline__ void tfq6_store4_y(void* out, uint64_t row_base, uint32_t col, float4 v, uint32_t out_f32) {
    if (out_f32) {
        float* p = reinterpret_cast<float*>(out) + row_base + col;
        *reinterpret_cast<float4*>(p) = make_float4(tfq6_canonical_f32(v.x), tfq6_canonical_f32(v.y),
                                                    tfq6_canonical_f32(v.z), tfq6_canonical_f32(v.w));
        return;
    }
    uint16_t* p = reinterpret_cast<uint16_t*>(out) + row_base + col;
    p[0] = tfq6_f32_to_bf16_rn(v.x);
    p[1] = tfq6_f32_to_bf16_rn(v.y);
    p[2] = tfq6_f32_to_bf16_rn(v.z);
    p[3] = tfq6_f32_to_bf16_rn(v.w);
}

// Deterministic Zig 0.17 f32 ldexp, exp, expm1, tanh (musl) for bit-exact GPU == host activation parity.
__device__ __forceinline__ float tfq6_zldexp(float x, int n) {
    const uint32_t repr = __float_as_uint(x);
    const uint32_t sign = repr & 0x80000000u;
    if (x != x || (repr & 0x7FFFFFFFu) == 0x7F800000u) return x;
    int exponent = static_cast<int>((repr << 1) >> 24);
    if (exponent == 0) exponent += 8 - __clz(static_cast<int>(repr << 1));
    if (n >= 0) {
        if (n > 254 - exponent) return __uint_as_float(0x7F800000u | sign);
        if (exponent + n <= 0) return __uint_as_float((repr << n) | sign);
        if (exponent <= 0) {
            uint32_t res = static_cast<uint32_t>(n + exponent) << 23;
            res |= (repr << (1 - exponent)) & 0x7FFFFFu;
            return __uint_as_float(res | sign);
        }
        return __uint_as_float(repr + (static_cast<uint32_t>(n) << 23));
    }
    if (n <= -exponent) {
        if (n < -(23 + exponent)) return __uint_as_float(sign);
        const int shift = (-n < -(exponent + n) + 1) ? -n : (-(exponent + n) + 1);
        const bool exact_tie = __builtin_ctz(repr) == shift - 1;
        uint32_t res = (repr & 0x7FFFFFu) | (static_cast<uint32_t>(exponent > 0) << 23);
        res >>= shift - 1;
        res = ((res + 1u) >> 1) & ~static_cast<uint32_t>(exact_tie);
        return __uint_as_float(res | sign);
    }
    return __uint_as_float(repr - (static_cast<uint32_t>(-n) << 23));
}

__device__ __forceinline__ float tfq6_zexp(float x) {
    const float half[2] = {0.5f, -0.5f};
    const float ln2hi = __uint_as_float(0x3F317200u), ln2lo = __uint_as_float(0x35BFBE8Eu);
    const float invln2 = __uint_as_float(0x3FB8AA3Bu), p1 = __uint_as_float(0x3E2AAA8Fu);
    const float p2 = __uint_as_float(0xBB355215u);
    uint32_t hx = __float_as_uint(x);
    const int sign = static_cast<int>(hx >> 31);
    hx &= 0x7FFFFFFFu;
    if (x != x) return x;
    if (hx >= 0x42AEAC50u) {
        if (hx > 0x7F800000u) return x;
        if (hx >= 0x42B17218u && sign == 0) return x * 0x1.0p127f;
        if (sign != 0 && hx >= 0x42CFF1B5u) return 0.0f;
    }
    int k;
    float hi, lo;
    if (hx > 0x3EB17218u) {
        k = hx > 0x3F851592u ? static_cast<int>(invln2 * x + half[sign]) : 1 - sign - sign;
        const float fk = static_cast<float>(k);
        hi = x - fk * ln2hi;
        lo = fk * ln2lo;
        x = hi - lo;
    } else if (hx > 0x39000000u) {
        k = 0;
        hi = x;
        lo = 0.0f;
    } else {
        return 1.0f + x;
    }
    const float xx = x * x;
    const float c = x - xx * (p1 + xx * p2);
    const float y = 1.0f + (x * c / (2.0f - c) - lo + hi);
    return k == 0 ? y : tfq6_zldexp(y, k);
}

__device__ __forceinline__ float tfq6_zexpm1(float x) {
    const float o_thr = __uint_as_float(0x42B17180u), ln2_hi = __uint_as_float(0x3F317180u);
    const float ln2_lo = __uint_as_float(0x3717F7D1u), invln2 = __uint_as_float(0x3FB8AA3Bu);
    const float q1 = __uint_as_float(0xBD088868u), q2 = __uint_as_float(0x3ACF3010u);
    if (x != x) return __uint_as_float(TFQ6_NAN_F32);
    const uint32_t ux = __float_as_uint(x);
    const uint32_t hx = ux & 0x7FFFFFFFu;
    const uint32_t sign = ux >> 31;
    if (ux == 0xFF800000u) return -1.0f;
    if (hx >= 0x4195B844u) {
        if (hx > 0x7F800000u) return x;
        if (sign != 0) return -1.0f;
        if (x > o_thr) return x * 0x1.0p127f;
    }
    float hi, lo, c = 0.0f;
    int k;
    if (hx > 0x3EB17218u) {
        if (hx < 0x3F851592u) {
            hi = sign == 0 ? x - ln2_hi : x + ln2_hi;
            lo = sign == 0 ? ln2_lo : -ln2_lo;
            k = sign == 0 ? 1 : -1;
        } else {
            float kf = invln2 * x;
            kf = sign != 0 ? kf - 0.5f : kf + 0.5f;
            k = static_cast<int>(kf);
            const float t = static_cast<float>(k);
            hi = x - t * ln2_hi;
            lo = t * ln2_lo;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if (hx < 0x33000000u) {
        return x;
    } else {
        k = 0;
    }
    const float hfx = 0.5f * x;
    const float hxs = x * hfx;
    const float r1 = 1.0f + hxs * (q1 + hxs * q2);
    const float t = 3.0f - r1 * hfx;
    float e = hxs * ((r1 - t) / (6.0f - x * t));
    if (k == 0) return x - (x * e - hxs);
    e = x * (e - c) - c;
    e -= hxs;
    if (k == -1) return 0.5f * (x - e) - 0.5f;
    if (k == 1) return x < -0.25f ? -2.0f * (e - (x + 0.5f)) : 1.0f + 2.0f * (x - e);
    const float twopk = __uint_as_float(static_cast<uint32_t>((0x7F + k) << 23));
    if (k < 0 || k > 56) {
        float y = x - e + 1.0f;
        y = k == 128 ? y * 2.0f * 0x1.0p127f : y * twopk;
        return y - 1.0f;
    }
    const float uf = __uint_as_float(static_cast<uint32_t>(0x7F - k) << 23);
    return k < 23 ? (x - e + (1.0f - uf)) * twopk : (x - (e + uf) + 1.0f) * twopk;
}

__device__ __forceinline__ float tfq6_ztanh(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t ux = u & 0x7FFFFFFFu;
    const float ax = __uint_as_float(ux);
    float t;
    if (ux > 0x3F0C9F54u) {
        if (ux > 0x41200000u) {
            t = 1.0f + 0.0f / x;
        } else {
            t = tfq6_zexpm1(2.0f * ax);
            t = 1.0f - 2.0f / (t + 2.0f);
        }
    } else if (ux > 0x3E82C578u) {
        t = tfq6_zexpm1(2.0f * ax);
        t = t / (t + 2.0f);
    } else if (ux >= 0x00800000u) {
        t = tfq6_zexpm1(-2.0f * ax);
        t = -t / (t + 2.0f);
    } else {
        t = ax;
    }
    return (u >> 31) != 0 ? -t : t;
}

__device__ __forceinline__ float tfq6_mul_sigmoid(float scale, float x, float u) {
    if (x >= 0.0f) return (scale / (1.0f + tfq6_zexp(-x))) * u;
    if (x < -80.0f) return ((scale * tfq6_zexp(x + 20.0f)) * u) * 2.061153622438558e-9f;
    const float e = tfq6_zexp(x);
    return (scale * (e / (1.0f + e))) * u;
}

__device__ __forceinline__ float tfq6_activate(float g, float u, uint32_t mode, float p0, float p1) {
    if (mode == 2u) {
        const float raw = tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(g));
        const float up = tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(u));
        const float gc = p0 * tfq6_ztanh(raw / p0);
        const float uc = p1 * tfq6_ztanh(up / p1);
        return tfq6_mul_sigmoid(gc, raw, uc);
    }
    float gv = g, uv = u;
    if (mode == 0u && p0 > 0.0f) {
        if (!isnan(gv)) gv = fminf(gv, p0);
        if (!isnan(uv)) uv = fminf(fmaxf(uv, -p0), p0);
    }
    return tfq6_mul_sigmoid(gv, gv, uv);
}

// Apply scalar exact activation across float4 with one rolled copy (keeps I-cache small, zero scratch).
__device__ __forceinline__ float4 tfq6_activate4(float4 vg, float4 vu, uint32_t act_mode, float p0, float p1) {
    float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float gi = (i == 0u) ? vg.x : ((i == 1u) ? vg.y : ((i == 2u) ? vg.z : vg.w));
        const float ui = (i == 0u) ? vu.x : ((i == 1u) ? vu.y : ((i == 2u) ? vu.z : vu.w));
        const float ai = tfq6_activate(gi, ui, act_mode, p0, p1);
        if (i == 0u) va.x = ai;
        else if (i == 1u) va.y = ai;
        else if (i == 2u) va.z = ai;
        else va.w = ai;
    }
    return va;
}

}  // namespace rocm
}  // namespace tf
