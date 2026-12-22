// TensorFold TFQ v6 (TFQ, 1.5..6.0 bpw zero-LUT pure-ALU IH-4 SWAR) shared CUDA device primitives.
#pragma once
#include "common/cp_async.cuh"
#include "common/fclamp.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t TFQ6_SEED = 0x9E375A5Au;
static constexpr uint32_t TFQ6_MASK = 0x3FFFFu;
static constexpr uint32_t TFQ6_MOE_MID_BM = 8u;
static constexpr uint32_t TFQ6_MOE_PREFILL_BM = 16u;
static constexpr uint32_t TFQ6_MOE_MAX_EXPERTS = 1024u;
static constexpr uint32_t TFQ6_MOE_SKIP_EXPERT = 0xFFFFFFFFu;

struct Tfq6ExpertMeta {
    uint64_t gate_word_off, up_word_off, down_word_off;
    uint32_t gate_sc_off, up_sc_off, down_sc_off;
    uint32_t gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
    uint32_t gate_rate_x2, up_rate_x2, down_rate_x2, flags;
    uint32_t pad0;
};

struct Tfq6MoeTile {
    uint32_t expert, off, nb, pad0;
};

template <uint32_t RATE_X2>
struct Tfq6RateTraits;

#define TFQ6_DEF_RATE(R, KS, FB, AM, BM, BI, WC, WT, UNIT_HEX) \
template <> struct Tfq6RateTraits<R> { \
    static constexpr uint32_t kS_c = KS; \
    static constexpr uint32_t f_bits = FB; \
    static constexpr uint32_t a_mul = AM; \
    static constexpr uint32_t b_mul = BM; \
    static constexpr uint32_t bias_byte = BI; \
    static constexpr uint32_t w_c = WC; \
    static constexpr uint32_t w_tot = WT; \
    static constexpr uint32_t unit_u32 = UNIT_HEX; \
};

TFQ6_DEF_RATE(1u,  2u, 0u, 1u, 0u, 98u,  4u,  4u, 0x3D99999Au)
TFQ6_DEF_RATE(2u,  4u, 0u, 1u, 0u, 98u,  8u,  8u, 0x3DC28F5Cu)
TFQ6_DEF_RATE(3u,  6u, 0u, 1u, 0u, 98u, 12u, 12u, 0x3DD1EB85u)
TFQ6_DEF_RATE(4u,  8u, 0u, 1u, 0u, 98u, 16u, 16u, 0x3DE56042u)
TFQ6_DEF_RATE(5u,  6u, 1u, 1u, 6u, 92u, 12u, 20u, 0x3DC7AE14u)
TFQ6_DEF_RATE(6u,  8u, 1u, 1u, 5u, 93u, 16u, 24u, 0x3DD91687u)
TFQ6_DEF_RATE(7u,  6u, 2u, 1u, 3u, 89u, 12u, 28u, 0x3DCCCCCDu)
TFQ6_DEF_RATE(8u,  8u, 2u, 2u, 5u, 53u, 16u, 32u, 0x3D54FDF4u)
TFQ6_DEF_RATE(9u,  6u, 3u, 3u, 5u,  3u, 12u, 36u, 0x3CFDF3B6u)
TFQ6_DEF_RATE(10u, 8u, 3u, 3u, 5u,  3u, 16u, 40u, 0x3CFDF3B6u)
TFQ6_DEF_RATE(11u, 6u, 4u, 3u, 2u,  8u, 12u, 44u, 0x3D1374BCu)
TFQ6_DEF_RATE(12u, 8u, 4u, 3u, 2u,  8u, 16u, 48u, 0x3D16BB99u)
#undef TFQ6_DEF_RATE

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

__device__ __forceinline__ uint32_t tfq6_ror18_7(uint32_t x) {
    return ((x >> 7u) | (x << 11u)) & TFQ6_MASK;
}

__device__ __forceinline__ uint32_t tfq6_shfl_w(uint32_t w0, uint32_t w1, uint32_t idx) {
    uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w0, idx);
    uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w1, idx);
    return (idx < 32u) ? v0 : v1;
}

__device__ __forceinline__ Tfq6LaneDesc tfq6_make_lane_desc(uint32_t r2, uint32_t lane) {
    static constexpr uint8_t kA[13] = { 0, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3 };
    static constexpr uint8_t kB[13] = { 0, 0, 0, 0, 0, 6, 5, 3, 5, 5, 5, 2, 2 };
    static constexpr uint8_t kBias[13] = { 0, 98, 98, 98, 98, 92, 93, 89, 53, 3, 3, 8, 8 };
    static constexpr uint32_t kUnit[13] = {
        0u, 0x3D99999Au, 0x3DC28F5Cu, 0x3DD1EB85u, 0x3DE56042u, 0x3DC7AE14u, 0x3DD91687u, 0x3DCCCCCDu,
        0x3D54FDF4u, 0x3CFDF3B6u, 0x3CFDF3B6u, 0x3D1374BCu, 0x3D16BB99u
    };
    uint32_t ks = (r2 <= 2u) ? (r2 << 1u) : ((r2 & 1u) ? 6u : 8u);
    uint32_t fb = (r2 <= 2u) ? 0u : ((r2 - 3u) >> 1);
    uint32_t wc = ks << 1u;
    uint32_t b_lo = 14u + (lane + 1u) * ks;
    uint32_t fi_lo = wc, fi_hi = wc, f_sh = 0u, f_mask = 0u;
    if (fb == 1u) { fi_lo = wc + (lane >> 3); fi_hi = fi_lo + 4u; f_sh = lane & 7u; f_mask = 0x01010101u; }
    else if (fb == 2u) { fi_lo = wc + (lane >> 2); fi_hi = fi_lo + 8u; f_sh = (lane & 3u) * 2u; f_mask = 0x03030303u; }
    else if (fb == 3u) { fi_lo = wc + (lane >> 3); fi_hi = fi_lo + 4u; f_sh = lane & 7u; f_mask = 0x01010101u; }
    else if (fb == 4u) { fi_lo = wc + (lane >> 1); fi_hi = fi_lo + 16u; f_sh = (lane & 1u) * 4u; f_mask = 0x0F0F0F0Fu; }
    uint32_t widx_lo = b_lo >> 5;
    uint32_t p0 = widx_lo | ((widx_lo + ks) << 8) | ((b_lo & 31u) << 16) | ((4u * r2) << 24);
    uint32_t p1 = fi_lo | (fi_hi << 8) | (f_sh << 16) | (static_cast<uint32_t>(kA[r2]) << 24);
    return { p0, p1, 2u * static_cast<uint32_t>(kB[r2]), static_cast<uint32_t>(kBias[r2]) * 0x01010101u, f_mask, __uint_as_float(kUnit[r2]) };
}

// The words of tfq6_decode_steps_i8, loaded apart so a caller can issue several steps' loads first.
template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq6_load_steps(const uint32_t* __restrict__ tw, uint32_t lane, uint32_t& w0, uint32_t& w1) {
    using R = Tfq6RateTraits<RATE_X2>;
    w0 = (R::w_tot >= 32u || lane < R::w_tot) ? __ldg(tw + lane) : 0u;
    w1 = 0u;
    if constexpr (R::w_tot > 32u) {
        if (lane < (R::w_tot - 32u)) w1 = __ldg(tw + 32u + lane);
    }
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq6_decode_words_i8(uint32_t w0, uint32_t w1, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi);

// Warp-cooperative 1..2-LDG pure-ALU zero-LUT IH-4 SWAR decode (s_lo=lane, s_hi=lane+32, 0 scatter LDGs).
template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq6_decode_steps_i8(
    const uint32_t* __restrict__ tw, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi
) {
    uint32_t w0, w1;
    tfq6_load_steps<RATE_X2>(tw, lane, w0, w1);
    tfq6_decode_words_i8<RATE_X2>(w0, w1, lane, pk_lo, pk_hi);
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq6_decode_words_i8(uint32_t w0, uint32_t w1, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi) {
    using R = Tfq6RateTraits<RATE_X2>;

    uint32_t b_lo = 14u + (lane + 1u) * R::kS_c;
    uint32_t widx_lo = b_lo >> 5;
    uint32_t off = b_lo & 31u;
    uint32_t widx_hi = widx_lo + R::kS_c;

    uint32_t t0_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo - 1u);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    uint32_t t1_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo);
    uint32_t t0_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi - 1u);
    uint32_t t1_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi);
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;

    uint32_t ph = lane & 3u;
    uint32_t m0 = tfq6_m0_ph(ph), m1 = tfq6_m1_ph(ph);
    uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu)
                   + (b_lo_w & 0x0F0F0F0Fu) + ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu)
                   + (b_hi_w & 0x0F0F0F0Fu) + ((b_hi_w >> 4) & 0x0F0F0F0Fu);

    uint32_t u_lo = s4_lo * R::a_mul;
    uint32_t u_hi = s4_hi * R::a_mul;
    constexpr uint32_t b2 = 2u * R::b_mul;
    if constexpr (R::f_bits == 1u) {
        uint32_t wi = R::w_c + (lane >> 3), sh = lane & 7u;
        u_lo += ((__shfl_sync(0xFFFFFFFFu, w0, wi) >> sh) & 0x01010101u) * b2;
        u_hi += ((__shfl_sync(0xFFFFFFFFu, w0, wi + 4u) >> sh) & 0x01010101u) * b2;
    } else if constexpr (R::f_bits == 2u) {
        uint32_t wi = R::w_c + (lane >> 2), sh = (lane & 3u) * 2u;
        u_lo += ((__shfl_sync(0xFFFFFFFFu, w0, wi) >> sh) & 0x03030303u) * b2;
        u_hi += ((__shfl_sync(0xFFFFFFFFu, w0, wi + 8u) >> sh) & 0x03030303u) * b2;
    } else if constexpr (R::f_bits == 3u) {
        uint32_t wi = R::w_c + (lane >> 3), sh = lane & 7u;
        uint32_t f_lo = ((__shfl_sync(0xFFFFFFFFu, w0, wi) >> sh) & 0x01010101u)
                      | (((__shfl_sync(0xFFFFFFFFu, w0, wi + 8u) >> sh) & 0x01010101u) << 1)
                      | (((tfq6_shfl_w(w0, w1, wi + 16u) >> sh) & 0x01010101u) << 2);
        uint32_t f_hi = ((__shfl_sync(0xFFFFFFFFu, w0, wi + 4u) >> sh) & 0x01010101u)
                      | (((__shfl_sync(0xFFFFFFFFu, w0, wi + 12u) >> sh) & 0x01010101u) << 1)
                      | (((tfq6_shfl_w(w0, w1, wi + 20u) >> sh) & 0x01010101u) << 2);
        u_lo += f_lo * b2;
        u_hi += f_hi * b2;
    } else if constexpr (R::f_bits == 4u) {
        uint32_t wi = R::w_c + (lane >> 1), sh = (lane & 1u) * 4u;
        u_lo += ((__shfl_sync(0xFFFFFFFFu, w0, wi) >> sh) & 0x0F0F0F0Fu) * b2;
        u_hi += ((tfq6_shfl_w(w0, w1, wi + 16u) >> sh) & 0x0F0F0F0Fu) * b2;
    }
    constexpr uint32_t bias_swar = R::bias_byte * 0x01010101u;
    pk_lo = (u_lo + bias_swar) ^ 0x80808080u;
    pk_hi = (u_hi + bias_swar) ^ 0x80808080u;
}

// The words of tfq6_decode_steps_i8_dyn, loaded apart so a caller can issue several steps' loads first.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_load_steps_dyn(
    const uint32_t* __restrict__ tw, const Tfq6LaneDesc& d, uint32_t lane, uint32_t& w0, uint32_t& w1
) {
    uint32_t tw_n = d.p0 >> 24;
    w0 = (HIGH_RATE || lane < tw_n) ? __ldg(tw + lane) : 0u;
    w1 = 0u;
    if constexpr (HIGH_RATE) {
        if ((lane + 32u) < tw_n) w1 = __ldg(tw + 32u + lane);
    }
}

// Warp-cooperative runtime-rate pure-ALU zero-LUT IH-4 SWAR decode (HIGH_RATE=false: 1-LDG for 1.5..4.0 bpw).
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_decode_steps_i8_dyn(
    const uint32_t* __restrict__ tw, const Tfq6LaneDesc& d, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi
) {
    uint32_t tw_n = d.p0 >> 24, widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t w0 = (HIGH_RATE || lane < tw_n) ? __ldg(tw + lane) : 0u;
    uint32_t w1 = 0u;
    if constexpr (HIGH_RATE) {
        if ((lane + 32u) < tw_n) w1 = __ldg(tw + 32u + lane);
    }
    uint32_t t0_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo - 1u);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    uint32_t t1_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo);
    uint32_t t0_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi - 1u);
    uint32_t t1_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi);
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;

    uint32_t ph = lane & 3u, m0 = tfq6_m0_ph(ph), m1 = tfq6_m1_ph(ph);
    uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu)
                   + (b_lo_w & 0x0F0F0F0Fu) + ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu)
                   + (b_hi_w & 0x0F0F0F0Fu) + ((b_hi_w >> 4) & 0x0F0F0F0Fu);

    uint32_t fi_lo = d.p1 & 0xFFu, fi_hi = (d.p1 >> 8) & 0xFFu, f_sh = (d.p1 >> 16) & 0xFFu, a_mul = d.p1 >> 24;
    uint32_t f_lo = (__shfl_sync(0xFFFFFFFFu, w0, fi_lo) >> f_sh) & d.f_mask;
    uint32_t f_hi;
    if constexpr (!HIGH_RATE) {
        f_hi = (__shfl_sync(0xFFFFFFFFu, w0, fi_hi) >> f_sh) & d.f_mask;
    } else {
        f_hi = (tfq6_shfl_w(w0, w1, fi_hi) >> f_sh) & d.f_mask;
        if (tw_n <= 40u) {
            f_lo |= (((__shfl_sync(0xFFFFFFFFu, w0, fi_lo + 8u) >> f_sh) & 0x01010101u) << 1)
                 |  (((tfq6_shfl_w(w0, w1, fi_lo + 16u) >> f_sh) & 0x01010101u) << 2);
            f_hi |= (((__shfl_sync(0xFFFFFFFFu, w0, fi_hi + 8u) >> f_sh) & 0x01010101u) << 1)
                 |  (((tfq6_shfl_w(w0, w1, fi_hi + 16u) >> f_sh) & 0x01010101u) << 2);
        }
    }
    uint32_t u_lo = s4_lo * a_mul + f_lo * d.b2;
    uint32_t u_hi = s4_hi * a_mul + f_hi * d.b2;
    pk_lo = (u_lo + d.bias_swar) ^ 0x80808080u;
    pk_hi = (u_hi + d.bias_swar) ^ 0x80808080u;
}

// tfq6_decode_steps_i8_dyn on words already loaded; a copy, so main's kernels keep their own code.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_decode_words_i8_dyn(
    uint32_t w0, uint32_t w1, const Tfq6LaneDesc& d, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi
) {
    uint32_t widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t t0_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo - 1u);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    uint32_t t1_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo);
    uint32_t t0_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi - 1u);
    uint32_t t1_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi);
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;

    uint32_t ph = lane & 3u, m0 = tfq6_m0_ph(ph), m1 = tfq6_m1_ph(ph);
    uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu)
                   + (b_lo_w & 0x0F0F0F0Fu) + ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu)
                   + (b_hi_w & 0x0F0F0F0Fu) + ((b_hi_w >> 4) & 0x0F0F0F0Fu);

    uint32_t fi_lo = d.p1 & 0xFFu, fi_hi = (d.p1 >> 8) & 0xFFu, f_sh = (d.p1 >> 16) & 0xFFu, a_mul = d.p1 >> 24;
    uint32_t f_lo = (__shfl_sync(0xFFFFFFFFu, w0, fi_lo) >> f_sh) & d.f_mask;
    uint32_t f_hi;
    if constexpr (!HIGH_RATE) {
        f_hi = (__shfl_sync(0xFFFFFFFFu, w0, fi_hi) >> f_sh) & d.f_mask;
    } else {
        f_hi = (tfq6_shfl_w(w0, w1, fi_hi) >> f_sh) & d.f_mask;
        if ((d.p0 >> 24) <= 40u) {
            f_lo |= (((__shfl_sync(0xFFFFFFFFu, w0, fi_lo + 8u) >> f_sh) & 0x01010101u) << 1)
                 |  (((tfq6_shfl_w(w0, w1, fi_lo + 16u) >> f_sh) & 0x01010101u) << 2);
            f_hi |= (((__shfl_sync(0xFFFFFFFFu, w0, fi_hi + 8u) >> f_sh) & 0x01010101u) << 1)
                 |  (((tfq6_shfl_w(w0, w1, fi_hi + 16u) >> f_sh) & 0x01010101u) << 2);
        }
    }
    uint32_t u_lo = s4_lo * a_mul + f_lo * d.b2;
    uint32_t u_hi = s4_hi * a_mul + f_hi * d.b2;
    pk_lo = (u_lo + d.bias_swar) ^ 0x80808080u;
    pk_hi = (u_hi + d.bias_swar) ^ 0x80808080u;
}

__device__ __forceinline__ float4 tfq6_unpack_i8_f4(uint32_t pk) {
    int32_t p = static_cast<int32_t>(pk);
    return make_float4(
        static_cast<float>((p << 24) >> 24),
        static_cast<float>((p << 16) >> 24),
        static_cast<float>((p << 8) >> 24),
        static_cast<float>(p >> 24)
    );
}

__device__ __forceinline__ void tfq6_mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}

__device__ __forceinline__ void tfq6_fwht128_simd4(float4& v, uint32_t lane) {
    #pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

// Dynamic per-group-128 symmetric INT8 quantization (exact IEEE round-to-nearest-even matching FORMAT_V6.md).
__device__ __forceinline__ void tfq6_quant_a8_warp(float4 v, uint32_t& out_pk, float& out_sc) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (uint32_t d = 16u; d >= 1u; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    if (amax > 0.0f) {
        float sc = __fdiv_rn(amax, 127.0f);
        float inv_sc = __fdiv_rn(1.0f, sc);
        int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
        int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
        int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv_sc)));
        int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv_sc)));
        out_sc = sc;
        out_pk = (static_cast<uint32_t>(q0) & 0xFFu)
               | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
               | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
               | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    } else {
        out_sc = 0.0f;
        out_pk = 0u;
    }
}

__device__ __forceinline__ float4 tfq6_load4_x(const void* x, uint64_t row_base, uint32_t col, uint32_t orig_c, uint32_t in_f32) {
    if (col + 3u < orig_c && ((row_base + col) & 3u) == 0u) {
        if (in_f32) return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + row_base + col);
        uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + row_base + col);
        float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        return make_float4(fa.x, fa.y, fb.x, fb.y);
    }
    float tmp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (col + i < orig_c) {
            if (in_f32) tmp[i] = reinterpret_cast<const float*>(x)[row_base + col + i];
            else tmp[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x)[row_base + col + i]);
        }
    }
    return make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
}

__device__ __forceinline__ float4 tfq6_mul_half4(float4 v, const uint16_t* vec, uint32_t off) {
    if (!vec) return v;
    uint2 raw = *reinterpret_cast<const uint2*>(vec + off);
    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(v.x * fa.x, v.y * fa.y, v.z * fb.x, v.w * fb.y);
}

__device__ __forceinline__ float4 tfq6_mul_su(float4 v, const uint16_t* su_sv, uint32_t base_off, uint32_t col, bool on) {
    return (on && su_sv) ? tfq6_mul_half4(v, su_sv + base_off, col) : v;
}

__device__ __forceinline__ void tfq6_store4_y(void* out, uint64_t row_base, uint32_t col, uint32_t orig_n, float4 v, uint32_t out_f32) {
    if (col + 3u < orig_n && ((row_base + col) & 3u) == 0u) {
        if (out_f32) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + row_base + col) = v;
            return;
        }
        __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
        __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
        uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + row_base + col) = raw;
        return;
    }
    float tmp[4] = { v.x, v.y, v.z, v.w };
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (col + i < orig_n) {
            if (out_f32) reinterpret_cast<float*>(out)[row_base + col + i] = tmp[i];
            else reinterpret_cast<__nv_bfloat16*>(out)[row_base + col + i] = __float2bfloat16_rn(tmp[i]);
        }
    }
}

__device__ __forceinline__ float tfq6_load_norm_w(const void* w, uint64_t idx, bool is_bf16) {
    if (!w) return 1.0f;
    if (is_bf16) {
        uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(w) + idx);
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    }
    return __ldg(reinterpret_cast<const float*>(w) + idx);
}

__device__ __forceinline__ float tfq6_block_sum_256(float v, float* s_red, uint32_t warp, uint32_t lane) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    if (lane == 0u) s_red[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) wv += __shfl_xor_sync(0xFFFFFFFFu, wv, d);
        if (lane == 0u) s_red[0] = wv;
    }
    __syncthreads();
    float tot = s_red[0];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float tfq6_activate(float g, float u, uint32_t mode, float p0, float p1) {
    if (mode == 2u) {
        float raw = __bfloat162float(__float2bfloat16_rn(g));
        float up = __bfloat162float(__float2bfloat16_rn(u));
        float gc = p0 * tanhf(raw / p0);
        float uc = p1 * tanhf(up / p1);
        float sig = 1.0f / (1.0f + expf(-raw));
        return (gc * sig) * uc;
    }
    float gv = g, uv = u;
    if (mode == 0u && p0 > 0.0f) {
        gv = tf_clamp_hi(gv, p0);
        uv = tf_clamp_lo_hi(uv, -p0, p0);
    }
    return (gv / (1.0f + expf(-gv))) * uv;
}

__device__ __forceinline__ float tfq6_relu2_bf16_f32(float v) {
    float r = (v > 0.0f) ? v : 0.0f;
    return __bfloat162float(__float2bfloat16_rn(r * r));
}

// A column block's words into L2 ahead of its loads, a 128-byte line a thread (256 threads cover any rate).
__device__ __forceinline__ void tfq6m_prefetch_block(const uint32_t* __restrict__ blk_w, uint32_t blk_words, uint32_t tid) {
    if (tid * 32u < blk_words) asm volatile("prefetch.global.L2 [%0];" ::"l"(blk_w + tid * 32u));
}

constexpr uint32_t TFQ6M_AHEAD = 2u; // column blocks prefetched ahead of the one being summed
