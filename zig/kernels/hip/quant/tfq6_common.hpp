#pragma once

// TensorFold TFQ v6 (1.5..6.0 bpw zero-LUT pure-ALU IH-4 SWAR) wave32 HIP device primitives and A8 MoE bodies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf {
namespace rocm {

static constexpr uint32_t TFQ6_SEED = 0x9E375A5Au;
static constexpr uint32_t TFQ6_MASK = 0x3FFFFu;
static constexpr uint32_t TFQ6_MOE_BM = 8u;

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

__device__ __forceinline__ float tfq6_half_to_f32(uint16_t raw) {
    __half_raw hr;
    hr.x = raw;
    return __half2float(__half(hr));
}

__device__ __forceinline__ float tfq6_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ uint16_t tfq6_f32_to_bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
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

// Wave32 cooperative zero-LUT IH-4 SWAR decode: s_lo = lane (row g, cols t*4..+3), s_hi = lane + 32 (row g + 8).
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_decode_steps_i8_dyn(const uint32_t* __restrict__ tw, const Tfq6LaneDesc& d,
                                                         uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi) {
    const uint32_t tw_n = d.p0 >> 24;
    const uint32_t widx_lo = d.p0 & 0xFFu;
    const uint32_t widx_hi = (d.p0 >> 8) & 0xFFu;
    const uint32_t off = (d.p0 >> 16) & 0xFFu;
    const uint32_t w0 = (HIGH_RATE || lane < tw_n) ? tw[lane] : 0u;
    uint32_t w1 = 0u;
    if constexpr (HIGH_RATE) {
        if ((lane + 32u) < tw_n) w1 = tw[32u + lane];
    }

    uint32_t t0_lo = __shfl(w0, static_cast<int>(widx_lo > 0u ? widx_lo - 1u : 0u), 32);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    const uint32_t t1_lo = __shfl(w0, static_cast<int>(widx_lo), 32);
    const uint32_t t0_hi = __shfl(w0, static_cast<int>(widx_hi - 1u), 32);
    const uint32_t t1_hi = __shfl(w0, static_cast<int>(widx_hi), 32);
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

    const uint32_t fi_lo = d.p1 & 0xFFu;
    const uint32_t fi_hi = (d.p1 >> 8) & 0xFFu;
    const uint32_t f_sh = (d.p1 >> 16) & 0xFFu;
    const uint32_t a_mul = d.p1 >> 24;
    uint32_t f_lo = (__shfl(w0, static_cast<int>(fi_lo), 32) >> f_sh) & d.f_mask;
    uint32_t f_hi;
    if constexpr (!HIGH_RATE) {
        f_hi = (__shfl(w0, static_cast<int>(fi_hi), 32) >> f_sh) & d.f_mask;
    } else {
        f_hi = (tfq6_shfl_w(w0, w1, fi_hi) >> f_sh) & d.f_mask;
        if (tw_n <= 40u) {
            f_lo |= (((__shfl(w0, static_cast<int>(fi_lo + 8u), 32) >> f_sh) & 0x01010101u) << 1) |
                    (((tfq6_shfl_w(w0, w1, fi_lo + 16u) >> f_sh) & 0x01010101u) << 2);
            f_hi |= (((__shfl(w0, static_cast<int>(fi_hi + 8u), 32) >> f_sh) & 0x01010101u) << 1) |
                    (((tfq6_shfl_w(w0, w1, fi_hi + 16u) >> f_sh) & 0x01010101u) << 2);
        }
    }
    const uint32_t u_lo = s4_lo * a_mul + f_lo * d.b2;
    const uint32_t u_hi = s4_hi * a_mul + f_hi * d.b2;
    pk_lo = (u_lo + d.bias_swar) ^ 0x80808080u;
    pk_hi = (u_hi + d.bias_swar) ^ 0x80808080u;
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
    if (__ballot(lane_bad) != 0u) {
        out_sc = __uint_as_float(0x7FC00000u);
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
        *reinterpret_cast<float4*>(p) = v;
        return;
    }
    uint16_t* p = reinterpret_cast<uint16_t*>(out) + row_base + col;
    p[0] = tfq6_f32_to_bf16_rn(v.x);
    p[1] = tfq6_f32_to_bf16_rn(v.y);
    p[2] = tfq6_f32_to_bf16_rn(v.z);
    p[3] = tfq6_f32_to_bf16_rn(v.w);
}

__device__ __forceinline__ float tfq6_mul_sigmoid(float scale, float x, float u) {
    if (x >= 0.0f) return (scale / (1.0f + expf(-x))) * u;
    if (x < -80.0f) return ((scale * expf(x + 20.0f)) * u) * 2.061153622438558e-9f;
    const float e = expf(x);
    return (scale * (e / (1.0f + e))) * u;
}

__device__ __forceinline__ float tfq6_activate(float g, float u, uint32_t mode, float p0, float p1) {
    if (mode == 2u) {
        const float raw = tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(g));
        const float up = tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(u));
        const float gc = p0 * tanhf(raw / p0);
        const float uc = p1 * tanhf(up / p1);
        return tfq6_mul_sigmoid(gc, raw, uc);
    }
    float gv = g, uv = u;
    if (mode == 0u && p0 > 0.0f) {
        if (!isnan(gv)) gv = fminf(gv, p0);
        if (!isnan(uv)) uv = fminf(fmaxf(uv, -p0), p0);
    }
    return tfq6_mul_sigmoid(gv, gv, uv);
}

// Shared LDS layout for 8-row batched or 8-block M=1 A8 Hadamard projection (5,152 B).
struct Tfq6MoeA8Sm {
    alignas(16) uint32_t a8[TFQ6_MOE_BM][32];
    alignas(16) float xsc[TFQ6_MOE_BM];
    alignas(16) float y[TFQ6_MOE_BM][128];
};

// Accumulate one 128-col block `bc` for `nb` rows (`1..TFQ6_MOE_BM`) in exact integer dot + ascending FP32 FMA order.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_a8_block_step(const uint32_t* __restrict__ row_w,
                                                   const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                   const Tfq6LaneDesc& d, const uint32_t (*a8)[32],
                                                   const float* xsc, uint32_t a8_base, uint32_t nb, uint32_t warp,
                                                   uint32_t lane, float (&acc_lo)[TFQ6_MOE_BM],
                                                   float (&acc_hi)[TFQ6_MOE_BM]) {
    const uint32_t t = lane & 3u;
    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(d.tw()) << 6);
    const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    int32_t d_lo[TFQ6_MOE_BM];
    int32_t d_hi[TFQ6_MOE_BM];
#pragma unroll
    for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
        d_lo[m] = 0;
        d_hi[m] = 0;
    }
#pragma unroll 1
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_steps_i8_dyn<HIGH_RATE>(blk_w + static_cast<uint64_t>(8u * tc8 + warp) * d.tw(), d, lane, pk_lo,
                                            pk_hi);
        const uint32_t xidx = tc8 * 4u + t;
        for (uint32_t m = 0u; m < nb; ++m) {
            const uint32_t xpk = a8[a8_base + m][xidx];
            d_lo[m] = tfq6_sdot4(pk_lo, xpk, d_lo[m]);
            d_hi[m] = tfq6_sdot4(pk_hi, xpk, d_hi[m]);
        }
    }
    for (uint32_t m = 0u; m < nb; ++m) {
        int32_t dl = d_lo[m];
        int32_t dh = d_hi[m];
        dl += __shfl_xor(dl, 1, 32);
        dl += __shfl_xor(dl, 2, 32);
        dh += __shfl_xor(dh, 1, 32);
        dh += __shfl_xor(dh, 2, 32);
        const float sc = fsc * xsc[a8_base + m];
        acc_lo[m] = fmaf(static_cast<float>(dl), sc, acc_lo[m]);
        acc_hi[m] = fmaf(static_cast<float>(dh), sc, acc_hi[m]);
    }
}

__device__ __forceinline__ void tfq6_a8_step(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                             uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                             const uint32_t (*a8)[32], const float* xsc, uint32_t a8_base, uint32_t nb,
                                             uint32_t warp, uint32_t lane, float (&acc_lo)[TFQ6_MOE_BM],
                                             float (&acc_hi)[TFQ6_MOE_BM]) {
    if (rate_x2 <= 8u) {
        tfq6_a8_block_step<false>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
    } else {
        tfq6_a8_block_step<true>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
    }
}

__device__ __forceinline__ void tfq6_a8_stage(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                              uint32_t in_f32, const uint16_t* __restrict__ su_sv, uint32_t su_off,
                                              bool use_su, Tfq6MoeA8Sm& sm, uint32_t slot, uint32_t lane) {
    float4 vx = tfq6_load4_x(x_in, x_base, col, in_f32);
    vx = tfq6_mul_su(vx, su_sv, su_off, col, use_su);
    tfq6_fwht128_simd4(vx, lane);
    uint32_t pk;
    float sc;
    tfq6_quant_a8_wave(vx, pk, sc);
    sm.a8[slot][lane] = pk;
    if (lane == 0u) sm.xsc[slot] = sc;
}

// Single-projection A8 step over `nb` rows (`1..8`), writing pre-FWHT accumulators to `y_out_sm`.
template <bool SKIP_SU>
__device__ __forceinline__ void tfq6_a8_proj_strip(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, const uint16_t* __restrict__ su_sv,
    uint32_t su_off, bool has_su, const void* __restrict__ x_in, uint32_t x_stride, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, uint32_t rate_x2, uint32_t nb, Tfq6MoeA8Sm& sm,
    float (*y_out_sm)[128], uint32_t warp, uint32_t lane) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    const bool use_su = SKIP_SU ? false : has_su;
    float acc_lo[TFQ6_MOE_BM], acc_hi[TFQ6_MOE_BM];
#pragma unroll
    for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    if (nb == 1u) {
        const uint64_t x_base = static_cast<uint64_t>(s_src[0]) * x_stride;
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += TFQ6_MOE_BM) {
            const uint32_t bc_w = bc_base + warp;
            if (bc_w < nbc) {
                tfq6_a8_stage(x_in, x_base, bc_w * 128u + lane * 4u, in_f32, su_sv, su_off, use_su, sm, warp, lane);
            }
            __syncthreads();
            const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
            for (uint32_t k = 0u; k < clen; ++k) {
                tfq6_a8_step(row_w, row_sc, bc_base + k, rate_x2, d, sm.a8, sm.xsc, k, 1u, warp, lane, acc_lo, acc_hi);
            }
            if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
        }
    } else {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            if (warp < nb) {
                tfq6_a8_stage(x_in, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u, in_f32,
                              su_sv, su_off, use_su, sm, warp, lane);
            }
            __syncthreads();
            tfq6_a8_step(row_w, row_sc, bc, rate_x2, d, sm.a8, sm.xsc, 0u, nb, warp, lane, acc_lo, acc_hi);
            if (bc + 1u < nbc) __syncthreads();
        }
    }

    __syncthreads();
    if (t == 0u) {
        for (uint32_t m = 0u; m < nb; ++m) {
            y_out_sm[m][warp * 16u + g] = acc_lo[m];
            y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m];
        }
    }
    __syncthreads();
}

// Fused gate + up + activation A8 Hadamard MoE body over HIP's (expert, first, nrows) items plan.
template <bool SKIP_SU>
__device__ __forceinline__ void tfq6_moe_gu_a8_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u || x_div == 0u || act_mode > 2u ||
        (act_mode == 2u && (!(param0 > 0.0f) || !(param1 > 0.0f)))) {
        __builtin_trap();
    }
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3];
    const int32_t first = items[item3 + 1ull];
    const int32_t nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ Tfq6MoeA8Sm sm;
    __shared__ alignas(16) float y_up[TFQ6_MOE_BM][128];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_src[TFQ6_MOE_BM];
    __shared__ uint32_t s_dst[TFQ6_MOE_BM];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();
    if (s_em.gate_rate_x2 < 3u || s_em.gate_rate_x2 > 12u || s_em.up_rate_x2 < 3u || s_em.up_rate_x2 > 12u) {
        __builtin_trap();
    }

    const uint32_t nbc = dims >> 7;
    const uint32_t in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u;
    const bool g_su = (s_em.flags & 1u) != 0u, g_sv = (s_em.flags & 2u) != 0u;
    const bool u_su = (s_em.flags & 4u) != 0u, u_sv = (s_em.flags & 8u) != 0u;
    const bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    const uint32_t* g_rw = words + s_em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.gate_rate_x2);
    const uint16_t* g_sc = scales + s_em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t* u_rw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
    const uint16_t* u_sc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_MOE_BM) {
        const uint32_t nb = (nrows - m0 < TFQ6_MOE_BM) ? (nrows - m0) : TFQ6_MOE_BM;
        if (tid < nb) {
            const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
            s_dst[tid] = pair;
            s_src[tid] = pair / x_div;
        }
        __syncthreads();

        if (same_su) {
            const uint32_t g = lane >> 2, t = lane & 3u;
            const Tfq6LaneDesc dg = tfq6_make_lane_desc(s_em.gate_rate_x2, lane);
            const Tfq6LaneDesc du = tfq6_make_lane_desc(s_em.up_rate_x2, lane);
            const bool use_su = SKIP_SU ? false : g_su;
            float glo[TFQ6_MOE_BM], ghi[TFQ6_MOE_BM], ulo[TFQ6_MOE_BM], uhi[TFQ6_MOE_BM];
#pragma unroll
            for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
                glo[m] = 0.0f;
                ghi[m] = 0.0f;
                ulo[m] = 0.0f;
                uhi[m] = 0.0f;
            }
            if (nb == 1u) {
                const uint64_t x_base = static_cast<uint64_t>(s_src[0]) * x_stride;
                for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += TFQ6_MOE_BM) {
                    const uint32_t bc_w = bc_base + warp;
                    if (bc_w < nbc) {
                        tfq6_a8_stage(x, x_base, bc_w * 128u + lane * 4u, in_f32, su_sv, s_em.gate_su_off, use_su, sm,
                                      warp, lane);
                    }
                    __syncthreads();
                    const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
                    for (uint32_t k = 0u; k < clen; ++k) {
                        tfq6_a8_step(g_rw, g_sc, bc_base + k, s_em.gate_rate_x2, dg, sm.a8, sm.xsc, k, 1u, warp, lane,
                                     glo, ghi);
                        tfq6_a8_step(u_rw, u_sc, bc_base + k, s_em.up_rate_x2, du, sm.a8, sm.xsc, k, 1u, warp, lane,
                                     ulo, uhi);
                    }
                    if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
                }
            } else {
                for (uint32_t bc = 0u; bc < nbc; ++bc) {
                    if (warp < nb) {
                        tfq6_a8_stage(x, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u, in_f32,
                                      su_sv, s_em.gate_su_off, use_su, sm, warp, lane);
                    }
                    __syncthreads();
                    tfq6_a8_step(g_rw, g_sc, bc, s_em.gate_rate_x2, dg, sm.a8, sm.xsc, 0u, nb, warp, lane, glo, ghi);
                    tfq6_a8_step(u_rw, u_sc, bc, s_em.up_rate_x2, du, sm.a8, sm.xsc, 0u, nb, warp, lane, ulo, uhi);
                    if (bc + 1u < nbc) __syncthreads();
                }
            }
            __syncthreads();
            if (t == 0u) {
                for (uint32_t m = 0u; m < nb; ++m) {
                    sm.y[m][warp * 16u + g] = glo[m];
                    sm.y[m][warp * 16u + g + 8u] = ghi[m];
                    y_up[m][warp * 16u + g] = ulo[m];
                    y_up[m][warp * 16u + g + 8u] = uhi[m];
                }
            }
            __syncthreads();
        } else {
            tfq6_a8_proj_strip<SKIP_SU>(g_rw, g_sc, su_sv, s_em.gate_su_off, g_su, x, x_stride, in_f32, s_src, nbc,
                                        s_em.gate_rate_x2, nb, sm, sm.y, warp, lane);
            tfq6_a8_proj_strip<SKIP_SU>(u_rw, u_sc, su_sv, s_em.up_su_off, u_su, x, x_stride, in_f32, s_src, nbc,
                                        s_em.up_rate_x2, nb, sm, y_up, warp, lane);
        }

        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vg = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            float4 vu = *reinterpret_cast<const float4*>(y_up[warp] + lane * 4u);
            tfq6_fwht128_simd4(vg, lane);
            tfq6_fwht128_simd4(vu, lane);
            vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, g_sv);
            vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, u_sv);
            const float4 va = make_float4(tfq6_activate(vg.x, vu.x, act_mode, param0, param1),
                                          tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
                                          tfq6_activate(vg.z, vu.z, act_mode, param0, param1),
                                          tfq6_activate(vg.w, vu.w, act_mode, param0, param1));
            tfq6_store4_y(act_out, static_cast<uint64_t>(s_dst[warp]) * inter, col, va, out_f32);
        }
        if (m0 + TFQ6_MOE_BM < nrows) __syncthreads();
    }
}

// Down-projection A8 Hadamard MoE over HIP's (expert, first, nrows) plan; zeroes invalid-expert rows.
template <bool SKIP_SV>
__device__ __forceinline__ void tfq6_moe_down_a8_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u) __builtin_trap();
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3];
    const int32_t first = items[item3 + 1ull];
    const int32_t nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        const uint32_t col = br * 128u + lane * 4u;
        for (uint32_t m = warp; m < nrows; m += 8u) {
            const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m)]);
            tfq6_store4_y(y_out, static_cast<uint64_t>(pair) * dims, col, make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                          out_f32);
        }
        return;
    }

    __shared__ Tfq6MoeA8Sm sm;
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_pair[TFQ6_MOE_BM];
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();
    if (s_em.down_rate_x2 < 3u || s_em.down_rate_x2 > 12u) __builtin_trap();

    const uint32_t nbc = inter >> 7;
    const bool d_su = (s_em.flags & 16u) != 0u;
    const bool d_sv = SKIP_SV ? false : ((s_em.flags & 32u) != 0u);
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_MOE_BM) {
        const uint32_t nb = (nrows - m0 < TFQ6_MOE_BM) ? (nrows - m0) : TFQ6_MOE_BM;
        if (tid < nb) s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
        __syncthreads();

        tfq6_a8_proj_strip<false>(d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, in_f32, s_pair, nbc,
                                  s_em.down_rate_x2, nb, sm, sm.y, warp, lane);
        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vy = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            tfq6_fwht128_simd4(vy, lane);
            vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, d_sv);
            tfq6_store4_y(y_out, static_cast<uint64_t>(s_pair[warp]) * dims, col, vy, out_f32);
        }
        if (m0 + TFQ6_MOE_BM < nrows) __syncthreads();
    }
}

}  // namespace rocm
}  // namespace tf
