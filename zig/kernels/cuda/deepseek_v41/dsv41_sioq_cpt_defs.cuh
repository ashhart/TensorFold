// DeepSeek-V4.1 SiOQ v0.9.3 CPT-I8 CurveTQ (ROT_NONE) + DynaMoE Hot MXFP4 CUDA kernels for sm_121a (GB10). Cold tier:
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "release_moe_tile.cuh"
#include "../common/l2_policy.cuh"
#include "../common/tfq5_mma.cuh"

// Per-local-slot hot MXFP4 pointer table entry (48 bytes). Null w1p/w2p indicates a cold CPT-I8 expert.
struct SioqHotExpertPtrs {
    const uint8_t* w1p;
    const uint8_t* w1s;
    const uint8_t* w3p;
    const uint8_t* w3s;
    const uint8_t* w2p;
    const uint8_t* w2s;
};

// Per-local-slot cold MixedK / elided-w2 metadata entry (16 bytes, L1-resident; 6 KiB/layer/proj at E=384). data_off
struct CptExpertMeta {
    uint64_t data_off;
    uint32_t scale_off;
    uint16_t rate_q4;
    uint16_t flags;
};
static_assert(sizeof(CptExpertMeta) == 16u, "CptExpertMeta must be 16 bytes");
static constexpr uint64_t CPT_EXPERT_ELIDED_OFF = ~0ull;

struct SioqCptUp {
    const uint32_t*          w1;
    const __half*            s1;
    const uint32_t*          w3;
    const __half*            s3;
    const __nv_bfloat16*     x;
    const float*             wts;
    const int*               pair_tok;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    const SioqHotExpertPtrs* hot_table;
    __nv_bfloat16*           act_out;
    uint64_t                 per_expert_data_w1;
    uint64_t                 per_expert_data_w3;
    uint32_t                 per_expert_scale_w1;
    uint32_t                 per_expert_scale_w3;
    uint32_t                 hidden;
    uint32_t                 inter;
    uint32_t                 nslots;
    uint32_t                 topk;
    uint32_t                 rate_q4_w1;
    uint32_t                 rate_q4_w3;
    uint32_t                 state_bits_w1;
    uint32_t                 state_bits_w3;
    uint32_t                 cb_w1;
    uint32_t                 cb_w3;
    float                    limit;
    uint32_t                 scale_modes_packed; // lo16=scale_mode_w1, hi16=scale_mode_w3 (0 or 1=tile128_fp16,
    uint8_t*                 hq_codes;           // [pairs, inter] E4M3 codes for cold-up -> hot-down bridge (null if
    uint8_t*                 hq_scales;          // [pairs, inter/32] UE8M0 scales for cold-up -> hot-down bridge
    const CptExpertMeta*     meta_w1;            // optional MixedK metadata[nslots] (null on uniform tier-6 packs)
    const CptExpertMeta*     meta_w3;            // optional MixedK metadata[nslots] (null on uniform tier-6 packs)
    float                    scale_mult_w1;      // forward-only de-shrink scalar (1.0 = zero overhead)
    float                    scale_mult_w3;      // forward-only de-shrink scalar (1.0 = zero overhead)
    const uint8_t*           xq_codes;           // optional [n_rows, hidden] E4M3 codes (pre-quantized by release_moe)
    const uint8_t*           xq_scales;          // optional [n_rows, hidden/32] UE8M0 scales
};
static_assert(sizeof(SioqCptUp) == 224u, "SioqCptUp must be 224 bytes");

struct SioqCptDown {
    const uint32_t*          w2;
    const __half*            s2;
    const __nv_bfloat16*     act;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    const SioqHotExpertPtrs* hot_table;
    __nv_bfloat16*           part;
    uint64_t                 per_expert_data;
    uint32_t                 per_expert_scale;
    uint32_t                 hidden;
    uint32_t                 inter;
    uint32_t                 nslots;
    uint32_t                 rate_q4;
    uint32_t                 state_bits;
    uint32_t                 cb;
    uint32_t                 scale_mode;         // 0 or 1=tile128_fp16, 17=row_u4_g128
    const CptExpertMeta*     meta_w2;            // optional MixedK / elided-w2 metadata[nslots] (null on uniform
    float                    scale_mult_w2;      // forward-only de-shrink scalar (1.0 = zero overhead)
    uint32_t                 pad0;
    const uint8_t*           act_q_codes;        // optional [pairs, inter] E4M3 codes (from cpt_gateup_fp8_cta)
    const uint8_t*           act_q_scales;       // optional [pairs, inter/32] UE8M0 scales
};
static_assert(sizeof(SioqCptDown) == 136u, "SioqCptDown must be 136 bytes");

struct SioqHotGateUp {
    const uint8_t*           x;
    long long                x_ld;
    const uint8_t*           xs;
    long long                xs_ld;
    const SioqHotExpertPtrs* hot_table;
    const float*             wts;
    const int*               pair_tok;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    uint8_t*                 codes;
    uint8_t*                 scales;
    int                      n;
    int                      k;
    int                      topk;
    int                      nslots;
};

struct SioqHotDown {
    const uint8_t*           x;
    const uint8_t*           xs;
    const SioqHotExpertPtrs* hot_table;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    __nv_bfloat16*           part;
    int                      n;
    int                      k;
    int                      nslots;
    int                      pad0;
};

struct SioqTally {
    const int* offs;
    const int* active;
    const int* nactive;
    uint32_t*  tally;
    uint32_t   layer;
    uint32_t   nslots;
};

namespace sioq_cpt {

__device__ __constant__ int8_t CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

// Exact v0.9.3/v0.9.6 SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8 = 2) 64-byte E4M3 Gaussian LUT Matching
__device__ __constant__ uint8_t CPT_LUT_FP8[64] = {
    0xDDu, 0xDCu, 0xDAu, 0xDAu, 0xD9u, 0xD8u, 0xD8u, 0xD7u,
    0xD6u, 0xD5u, 0xD5u, 0xD4u, 0xD3u, 0xD2u, 0xD2u, 0xD1u,
    0xD1u, 0xD0u, 0xCFu, 0xCEu, 0xCDu, 0xCBu, 0xCAu, 0xC9u,
    0xC8u, 0xC6u, 0xC4u, 0xC2u, 0xBEu, 0xBAu, 0xB2u, 0x00u,
    0x32u, 0x3Au, 0x3Eu, 0x42u, 0x44u, 0x46u, 0x48u, 0x49u,
    0x4Au, 0x4Bu, 0x4Du, 0x4Eu, 0x4Fu, 0x50u, 0x51u, 0x51u,
    0x52u, 0x52u, 0x53u, 0x54u, 0x55u, 0x55u, 0x56u, 0x57u,
    0x58u, 0x58u, 0x59u, 0x5Au, 0x5Au, 0x5Cu, 0x5Du, 0x00u
};

__device__ __forceinline__ int8_t eval_cpt_i8_smem(uint16_t state16, const int8_t* __restrict__ sh_cpt64) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return sh_cpt64[u1 + u2];
}

__device__ __forceinline__ uint8_t eval_cpt_fp8_smem(uint16_t state16, const uint8_t* __restrict__ sh_cpt64) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return sh_cpt64[u1 + u2];
}

__device__ __forceinline__ int8_t eval_cpt_i8(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return CPT_LUT_I8[u1 + u2];
}

__device__ __forceinline__ uint8_t eval_cpt_fp8(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return CPT_LUT_FP8[u1 + u2];
}

// Exact 3-op E4M3 -> FP32 for all entries of CPT_LUT_FP8 (0x00 or normal E4M3 with exp in 6..11).
__device__ __forceinline__ float cpt_fp8_to_f32(uint8_t b) {
    if (b == 0u) return 0.0f;
    const uint32_t s = ((uint32_t)(b & 0x80u)) << 24u;
    const uint32_t em = (uint32_t)(b & 0x7Fu) + (120u << 3u);
    return __uint_as_float(s | (em << 20u));
}

// Exact BF16 bit pattern of any CPT_LUT_FP8 value (all lower 16 FP32 mantissa bits are 0).
__device__ __forceinline__ uint16_t cpt_fp8_to_bf16_bits(uint8_t b) {
    return (uint16_t)(__float_as_uint(cpt_fp8_to_f32(b)) >> 16u);
}

__device__ __forceinline__ int8_t eval_pop25_i8(uint16_t state16) {
    const uint32_t m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    return (int8_t)((int)__popc(m) - 12);
}

// Exact BF16 bit pattern of any integer in [-128, 128] (all lower 16 FP32 mantissa bits are 0).
__device__ __forceinline__ uint16_t i8_to_bf16_bits(int8_t v) {
    return (uint16_t)(__float_as_uint((float)v) >> 16u);
}

__device__ __forceinline__ void rate_pat(uint32_t rq4, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    // Bit-exact match with sioq/src/encoder/sioq_trellis.c:sioq_rate_pattern()
    switch (rq4) {
        case  4u: p0=1; p1=1; p2=1; p3=1; break;
        case  5u: p0=1; p1=1; p2=1; p3=2; break;
        case  6u: p0=1; p1=2; p2=1; p3=2; break;
        case  7u: p0=1; p1=2; p2=2; p3=2; break;
        case  8u: p0=2; p1=2; p2=2; p3=2; break;
        case  9u: p0=2; p1=2; p2=2; p3=3; break;
        case 10u: p0=2; p1=3; p2=2; p3=3; break;
        case 11u: p0=2; p1=3; p2=3; p3=3; break;
        case 12u: p0=3; p1=3; p2=3; p3=3; break;
        case 13u: p0=3; p1=3; p2=3; p3=4; break;
        case 14u: p0=3; p1=4; p2=3; p3=4; break;
        case 16u: p0=4; p1=4; p2=4; p3=4; break;
        default:  __trap();
    }
}

__device__ __forceinline__ float ds_swiglu_weighted(float g_raw, float u_raw, float limit, float wt) {
    float g = __bfloat162float(__float2bfloat16_rn(g_raw));
    float u = __bfloat162float(__float2bfloat16_rn(u_raw));
    if (!isnan(g) && g > limit) g = limit;
    if (!isnan(u)) {
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    const float v = (g / (1.0f + expf(-g))) * u * wt;
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Fast 4 KiB shared int8_t LUT init using a 64-byte shared staging copy (zero constant-cache serialization).
template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_i8(int8_t* sh_lut12, int8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_I8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12);
#pragma unroll
    for (uint32_t i = tid; i < 1024u; i += NTHREADS) {
        const uint32_t s = i << 2u;
        const uint32_t b0 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64);
        const uint32_t b1 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64);
        const uint32_t b2 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 2u) << 4u), sh_cpt64);
        const uint32_t b3 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 3u) << 4u), sh_cpt64);
        dst[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}

// Fast 4 KiB shared uint8_t E4M3 LUT init for CPT-FP8 (cb == 2).
template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_fp8(uint8_t* sh_lut12_fp8, uint8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_FP8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12_fp8);
#pragma unroll
    for (uint32_t i = tid; i < 1024u; i += NTHREADS) {
        const uint32_t s = i << 2u;
        const uint32_t b0 = eval_cpt_fp8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64);
        const uint32_t b1 = eval_cpt_fp8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64);
        const uint32_t b2 = eval_cpt_fp8_smem((uint16_t)((s + 2u) << 4u), sh_cpt64);
        const uint32_t b3 = eval_cpt_fp8_smem((uint16_t)((s + 3u) << 4u), sh_cpt64);
        dst[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}

// Fast 8 KiB shared uint16_t exact BF16 LUT init using a 64-byte shared staging copy.
template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_bf16(uint16_t* sh_lut12_bf16, int8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_I8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12_bf16);
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += NTHREADS) {
        const uint32_t s = i << 1u;
        const uint32_t h0 = (uint32_t)i8_to_bf16_bits(eval_cpt_i8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64));
        const uint32_t h1 = (uint32_t)i8_to_bf16_bits(eval_cpt_i8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64));
        dst[i] = h0 | (h1 << 16u);
    }
}

// Fast 8 KiB shared uint16_t exact BF16 LUT init for CPT-FP8 (cb == 2) using a 64-byte shared staging copy.
template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_bf16_fp8(uint16_t* sh_lut12_bf16, uint8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_FP8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12_bf16);
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += NTHREADS) {
        const uint32_t s = i << 1u;
        const uint32_t h0 = (uint32_t)cpt_fp8_to_bf16_bits(eval_cpt_fp8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64));
        const uint32_t h1 = (uint32_t)cpt_fp8_to_bf16_bits(eval_cpt_fp8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64));
        dst[i] = h0 | (h1 << 16u);
    }
}

// Zero-stack-frame single word loader from packed super-group layout (used only by rare generic fallback).
__device__ __forceinline__ uint32_t load_sg_word(const uint32_t* __restrict__ sg_ptr, uint32_t nw, uint32_t lane, uint32_t wi) {
    const uint32_t q4 = nw & ~3u;
    if (wi < q4) {
        const uint32_t blk = wi >> 2u;
        return __ldg(sg_ptr + (blk << 7u) + lane * 4u + (wi & 3u));
    }
    const uint32_t q2 = nw & ~1u;
    if (wi < q2) {
        return __ldg(sg_ptr + (q4 << 5u) + lane * 2u + (wi & 1u));
    }
    return __ldg(sg_ptr + (q2 << 5u) + lane);
}

// Load NW packed uint32 words for one lane into register array w[NW] using L2::evict_first streaming hints.
template <uint32_t NW>
__device__ __forceinline__ void load_sg_words_reg(const uint32_t* __restrict__ sg_ptr, uint32_t lane, uint32_t (&w)[NW]) {
    const uint64_t l2_evict = tf_common::l2_evict_first_policy();
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        const uint4 v = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(sg_ptr + off + lane * 4u), l2_evict);
        w[s * 4u + 0u] = v.x;
        w[s * 4u + 1u] = v.y;
        w[s * 4u + 2u] = v.z;
        w[s * 4u + 3u] = v.w;
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint2 v;
        asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(sg_ptr + off + lane * 2u), "l"(l2_evict));
#else
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(sg_ptr + off + lane * 2u));
#endif
        w[(NW & ~3u) + 0u] = v.x;
        w[(NW & ~3u) + 1u] = v.y;
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t v;
        asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;\n"
                     : "=r"(v)
                     : "l"(sg_ptr + off + lane), "l"(l2_evict));
        w[NW - 1u] = v;
#else
        w[NW - 1u] = __ldg(sg_ptr + off + lane);
#endif
    }
}

}  // namespace sioq_cpt

// DECODE FAST PATH (RN in {1, 2, 4}): 0 stack frame, 0 spills, 4 KiB int8 LUT
