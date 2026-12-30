// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace utq {

template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ constexpr uint8_t utq_rate_code() {
    return static_cast<uint8_t>((CB_ID << 4) | BPW_X2);
}

static constexpr uint32_t MUL_CONST = 0x6B859E4Du;
static constexpr float HAD128_INV = 0.08838834764831845f;
static constexpr float LUT_UNIT_SCALE = 1.0f / 128.0f;
struct UtqExpertTile {
    uint32_t expert;
    uint32_t m_start;
    uint32_t m_cnt;
    uint32_t pad;
};

struct UtqFusedDenseDesc {
    static constexpr uint32_t MAX_PROJS = 4u;
    const uint32_t* words[MAX_PROJS];
    const float* scales[MAX_PROJS];
    uint32_t rt_end[MAX_PROJS];
    uint32_t col_off[MAX_PROJS];
    uint32_t orig_n[MAX_PROJS];
    uint32_t num_projs;
    uint32_t total_n_rt;
    uint32_t K;
    uint32_t out_stride;
};

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t x = __float_as_uint(f);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    const uint32_t lsb = (x >> 16) & 1u;
    return static_cast<uint16_t>((x + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float bf16_to_f32_bits(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
    return bf16_to_f32_bits(f32_to_bf16_rne(f));
}

__device__ __forceinline__ float utq_swiglu_act(float gv, float uv, uint32_t act_mode, float limit, float linear_beta) {
    if (act_mode == 0u) return (gv / (1.0f + expf(-gv))) * uv;
    gv = bf16_round_f32(gv);
    uv = bf16_round_f32(uv);
    if (act_mode == 3u) {
        const float beta = (limit > 0.0f) ? limit : 1.0f;
        const float g_act = (beta * tanhf(gv / beta)) / (1.0f + expf(-gv));
        const float u_act = (linear_beta > 0.0f) ? (linear_beta * tanhf(uv / linear_beta)) : uv;
        return bf16_round_f32(g_act * u_act);
    }
    if (act_mode == 2u) {
        const float gc = fminf(gv, limit);
        const float uc = fminf(fmaxf(uv, -limit), limit);
        const float s = bf16_round_f32(1.0f / (1.0f + expf(-bf16_round_f32(gc * 1.702f))));
        const float glu = bf16_round_f32(gc * s);
        return bf16_round_f32(bf16_round_f32(uc + 1.0f) * glu);
    }
    if (act_mode == 1u && limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return bf16_round_f32((gv / (1.0f + expf(-gv))) * uv);
}

// Pure 32-bit warp-shuffle and funnel-shift LSB-first circular ring unpack for TILE_32x8.
template <uint32_t SH>
__device__ __forceinline__ uint32_t utq_ext16(uint32_t lo32, uint32_t hi32) {
    if constexpr (SH + 16u <= 32u) {
        (void)hi32;
        return (lo32 >> SH) & 0xFFFFu;
    } else if constexpr (SH >= 32u) {
        (void)lo32;
        return (hi32 >> (SH - 32u)) & 0xFFFFu;
    } else {
        return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
    }
}

template <uint32_t BPW_X2>
struct UtqLaneRingPlan {
    static constexpr uint32_t nwords = 4u * BPW_X2;
    static constexpr uint32_t k_even = BPW_X2 >> 1;
    static constexpr uint32_t k_odd = (BPW_X2 + 1u) >> 1;
    static constexpr bool TWO_WORD = (BPW_X2 == 3u || BPW_X2 == 4u || BPW_X2 == 5u || BPW_X2 == 6u || BPW_X2 == 8u);

    uint32_t off;
    int src0;
    int src1;
    int src2;
    bool valid1;
    bool valid2;
    bool hi0;
    bool hi1;
    bool hi2;

    __device__ __forceinline__ explicit UtqLaneRingPlan(uint32_t lane) {
        const uint32_t b0 = 16u + 4u * lane * BPW_X2 + k_even;
        const uint32_t widx = b0 >> 5;
        off = b0 & 31u;
        const uint32_t raw0 = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
        const uint32_t raw1 = widx;
        const uint32_t raw2 = widx + 1u;
        src0 = static_cast<int>(raw0 & 31u);
        src1 = static_cast<int>(raw1 & 31u);
        src2 = static_cast<int>(raw2 & 31u);
        valid1 = (BPW_X2 <= 4u) ? (widx + 1u <= nwords) : true;
        valid2 = (widx + 2u <= nwords);
        hi0 = (raw0 >= 32u);
        hi1 = (raw1 >= 32u);
        hi2 = (raw2 >= 32u);
    }

    __device__ __forceinline__ void unpack(uint32_t w_lo, uint32_t w_hi, uint32_t (&s)[8]) const {
        auto read_r = [&](int src, bool valid, bool is_hi) -> uint32_t {
            if constexpr (nwords <= 32u) {
                (void)w_hi;
                (void)is_hi;
                const uint32_t v = __shfl_sync(0xFFFFFFFFu, w_lo, src);
                return valid ? v : 0u;
            } else {
                const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w_lo, src);
                const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w_hi, src);
                return valid ? (is_hi ? v1 : v0) : 0u;
            }
        };

        const uint32_t t0 = read_r(src0, true, hi0);
        const uint32_t t1 = read_r(src1, valid1, hi1);
        const uint32_t lo32 = __funnelshift_r(t0, t1, off);
        uint32_t hi32;
        if constexpr (TWO_WORD) {
            hi32 = t1 >> off;
        } else {
            const uint32_t t2 = read_r(src2, valid2, hi2);
            hi32 = __funnelshift_r(t1, t2, off);
        }

        s[0] = utq_ext16<0u>(lo32, hi32);
        s[1] = utq_ext16<k_odd>(lo32, hi32);
        s[2] = utq_ext16<BPW_X2>(lo32, hi32);
        s[3] = utq_ext16<BPW_X2 + k_odd>(lo32, hi32);
        s[4] = utq_ext16<2u * BPW_X2>(lo32, hi32);
        s[5] = utq_ext16<2u * BPW_X2 + k_odd>(lo32, hi32);
        s[6] = utq_ext16<3u * BPW_X2>(lo32, hi32);
        s[7] = utq_ext16<3u * BPW_X2 + k_odd>(lo32, hi32);
    }
};

// Compact shared-memory int8 LUT (half-table with sign bit for cb=1 and cb=2).
template <uint32_t CB_ID>
struct UtqLutSmem {
    static constexpr uint32_t BYTES = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 256u : 512u);
    static constexpr uint32_t NVEC = BYTES / 16u;
    using ElemT = typename std::conditional<(CB_ID == 0u), int8_t, uint8_t>::type;

    alignas(16) ElemT data[BYTES];

    __device__ __forceinline__ void load(const int8_t* __restrict__ d_lut_i8, uint32_t tid) {
        if (tid < NVEC) {
            reinterpret_cast<uint4*>(data)[tid] = __ldg(reinterpret_cast<const uint4*>(d_lut_i8) + tid);
        }
    }

    __device__ __forceinline__ float lookup_i8_f32(uint32_t st16) const {
        const uint32_t h = st16 * MUL_CONST;
        if constexpr (CB_ID == 0u) {
            return static_cast<float>(data[h >> 25u]);
        } else if constexpr (CB_ID == 1u) {
            const float mag = static_cast<float>(data[(h >> 23u) & 255u]);
            return __uint_as_float(__float_as_uint(mag) | (h & 0x80000000u));
        } else {
            const float mag = static_cast<float>(data[(h >> 22u) & 511u]);
            return __uint_as_float(__float_as_uint(mag) | (h & 0x80000000u));
        }
    }
};

// Rate-specialized TILE_32x8 loader (1-shfl at bpw_x2=8, direct __ldg at bpw_x2>=9).
template <uint32_t BPW_X2>
struct UtqTileLoader {
    static constexpr uint32_t nwords = 4u * BPW_X2;
    static constexpr uint32_t k_even = BPW_X2 >> 1;
    static constexpr uint32_t k_odd = (BPW_X2 + 1u) >> 1;
    static constexpr bool DIRECT_LDG = (BPW_X2 >= 9u);
    static constexpr bool FAST_R8 = (BPW_X2 == 8u);
    static constexpr bool TWO_WORD = (BPW_X2 == 3u || BPW_X2 == 4u || BPW_X2 == 5u || BPW_X2 == 6u || BPW_X2 == 8u);

    struct Raw1 {
        uint32_t w0;
    };
    struct Raw3 {
        uint32_t w0;
        uint32_t w1;
        uint32_t w2;
    };
    using Raw = typename std::conditional<DIRECT_LDG, Raw3, Raw1>::type;

    uint32_t off;
    uint32_t r0;
    uint32_t r1;
    uint32_t r2;
    uint32_t flags;

    __device__ __forceinline__ explicit UtqTileLoader(uint32_t lane_id) {
        const uint32_t b0 = 16u + 4u * lane_id * BPW_X2 + k_even;
        const uint32_t widx = b0 >> 5;
        off = b0 & 31u;
        r0 = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
        r1 = widx;
        r2 = widx + 1u;
        const uint32_t v1 = (BPW_X2 <= 4u) ? (widx + 1u <= nwords ? 1u : 0u) : 1u;
        const uint32_t v2 = (widx + 2u <= nwords) ? 2u : 0u;
        const uint32_t ll = (lane_id < nwords) ? 4u : 0u;
        flags = v1 | v2 | ll;
    }

    __device__ __forceinline__ Raw prefetch(const uint32_t* __restrict__ tw_g) const {
        if constexpr (DIRECT_LDG) {
            return Raw3{ __ldg(tw_g + r0), __ldg(tw_g + r1), (flags & 2u) ? __ldg(tw_g + r2) : 0u };
        } else if constexpr (FAST_R8) {
            return Raw1{ __ldg(tw_g + (static_cast<uint32_t>(threadIdx.x) & 31u)) };
        } else {
            return Raw1{ (flags & 4u) ? __ldg(tw_g + (static_cast<uint32_t>(threadIdx.x) & 31u)) : 0u };
        }
    }

    __device__ __forceinline__ static Raw zero_raw() {
        if constexpr (DIRECT_LDG) {
            return Raw3{ 0u, 0u, 0u };
        } else {
            return Raw1{ 0u };
        }
    }

    __device__ __forceinline__ void unpack_lo_hi(const Raw& raw, uint32_t& lo32, uint32_t& hi32) const {
        if constexpr (DIRECT_LDG) {
            lo32 = __funnelshift_r(raw.w0, raw.w1, off);
            hi32 = __funnelshift_r(raw.w1, raw.w2, off);
        } else if constexpr (FAST_R8) {
            const uint32_t lane_id = static_cast<uint32_t>(threadIdx.x) & 31u;
            const uint32_t t1 = raw.w0;
            const uint32_t t0 = __shfl_sync(0xFFFFFFFFu, t1, static_cast<int>((lane_id + 31u) & 31u));
            lo32 = __funnelshift_r(t0, t1, 20u);
            hi32 = t1 >> 20u;
        } else {
            const uint32_t t0 = __shfl_sync(0xFFFFFFFFu, raw.w0, static_cast<int>(r0));
            const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, raw.w0, static_cast<int>(r1));
            const uint32_t t1 = (BPW_X2 <= 4u) ? ((flags & 1u) ? v1 : 0u) : v1;
            lo32 = __funnelshift_r(t0, t1, off);
            if constexpr (TWO_WORD) {
                hi32 = t1 >> off;
            } else {
                const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, raw.w0, static_cast<int>(r2));
                const uint32_t t2 = (flags & 2u) ? v2 : 0u;
                hi32 = __funnelshift_r(t1, t2, off);
            }
        }
    }

    __device__ __forceinline__ void unpack(const Raw& raw, uint32_t (&s)[8]) const {
        uint32_t lo32;
        uint32_t hi32;
        unpack_lo_hi(raw, lo32, hi32);
        s[0] = utq_ext16<0u>(lo32, hi32);
        s[1] = utq_ext16<k_odd>(lo32, hi32);
        s[2] = utq_ext16<BPW_X2>(lo32, hi32);
        s[3] = utq_ext16<BPW_X2 + k_odd>(lo32, hi32);
        s[4] = utq_ext16<2u * BPW_X2>(lo32, hi32);
        s[5] = utq_ext16<2u * BPW_X2 + k_odd>(lo32, hi32);
        s[6] = utq_ext16<3u * BPW_X2>(lo32, hi32);
        s[7] = utq_ext16<3u * BPW_X2 + k_odd>(lo32, hi32);
    }
};

__device__ __forceinline__ void utq_fwht128_warp(float4& v, int lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool lo = (lane & d) == 0;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    const float a0 = v.x + v.y;
    const float b0 = v.x - v.y;
    const float a1 = v.z + v.w;
    const float b1 = v.z - v.w;
    v.x = (a0 + a1) * HAD128_INV;
    v.y = (b0 + b1) * HAD128_INV;
    v.z = (a0 - a1) * HAD128_INV;
    v.w = (b0 - b1) * HAD128_INV;
}

__device__ __forceinline__ void utq_apply_su4(float4& v, const uint32_t* __restrict__ signs_e, int blk128, int lane) {
    const uint32_t su_w = signs_e[(blk128 << 2) + (lane >> 3)];
    const uint32_t sb = (su_w >> ((lane & 7) << 2)) & 0xFu;
    if (sb & 1u) v.x = -v.x;
    if (sb & 2u) v.y = -v.y;
    if (sb & 4u) v.z = -v.z;
    if (sb & 8u) v.w = -v.w;
}

__device__ __forceinline__ void utq_resolve_fused_words(
    const UtqFusedDenseDesc& desc,
    uint32_t g_rt,
    const uint32_t*& out_words,
    uint32_t& out_local_rt) {
    out_words = desc.words[0];
    out_local_rt = g_rt;
    if (desc.num_projs > 1u && g_rt >= desc.rt_end[0]) {
        out_words = desc.words[1];
        out_local_rt = g_rt - desc.rt_end[0];
    }
    if (desc.num_projs > 2u && g_rt >= desc.rt_end[1]) {
        out_words = desc.words[2];
        out_local_rt = g_rt - desc.rt_end[1];
    }
    if (desc.num_projs > 3u && g_rt >= desc.rt_end[2]) {
        out_words = desc.words[3];
        out_local_rt = g_rt - desc.rt_end[2];
    }
}

__device__ __forceinline__ void utq_resolve_fused_epilogue(
    const UtqFusedDenseDesc& desc,
    uint32_t g_rt,
    const float*& out_srow,
    uint32_t& out_col_off,
    uint32_t& out_orig_n,
    uint32_t& out_local_rt) {
    out_srow = desc.scales[0];
    out_col_off = desc.col_off[0];
    out_orig_n = desc.orig_n[0];
    out_local_rt = g_rt;
    if (desc.num_projs > 1u && g_rt >= desc.rt_end[0]) {
        out_srow = desc.scales[1];
        out_col_off = desc.col_off[1];
        out_orig_n = desc.orig_n[1];
        out_local_rt = g_rt - desc.rt_end[0];
    }
    if (desc.num_projs > 2u && g_rt >= desc.rt_end[1]) {
        out_srow = desc.scales[2];
        out_col_off = desc.col_off[2];
        out_orig_n = desc.orig_n[2];
        out_local_rt = g_rt - desc.rt_end[1];
    }
    if (desc.num_projs > 3u && g_rt >= desc.rt_end[2]) {
        out_srow = desc.scales[3];
        out_col_off = desc.col_off[3];
        out_orig_n = desc.orig_n[3];
        out_local_rt = g_rt - desc.rt_end[2];
    }
}

}
