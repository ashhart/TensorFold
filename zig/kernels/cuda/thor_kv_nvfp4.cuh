// Thor (sm_110a) Native NVFP4 KV Cache (gs=16, E2M1 payload + E4M3 amax/6 scale, 144 B/head/tok, 16-byte aligned)
// and coalesced bit-exact QSA decode scoring.
// Included by thor_lane.cu (one fatbin image: thor_lane.fatbin).
//
// Layout per (token, kv_head) for head_dim = 256:
//   bytes [0..127]  : 256 packed E2M1 nibbles (byte b: lo nibble = dim 2*b, hi nibble = dim 2*b+1)
//   bytes [128..143]: 16 E4M3 scale bytes (byte g = scale for dims [16*g .. 16*g+15], sf8 = max(e4m3(amax/6), 1) if amax > 0)
// Total: 144 B/head/tok (exact multiple of 16B -> 3.556x smaller K+V vs 512 B BF16).
// IKC (256 B) and POOLED (64 B) remain exact BF16 for lossless QSA block recall up to 1,048,576 tokens.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

namespace thor_kv4 {

constexpr int HD = 256;
constexpr int KV4_B = 144;         // 128 B E2M1 codes + 16 B E4M3 scales per head per token
constexpr int KV4_CHUNKS16 = 9;    // 144 / 16 = 9 chunks of 16 bytes per head
constexpr int TK = 32;             // keys per attention tile (matches fn_attn_chunks for 100% Plain===MTP===DFlash2)
constexpr int QR = 16;             // query-head slots per KV head tile (G <= 16)
constexpr int DI = 128;            // indexer head dim

struct Pg {
    const int* pt;
    long long ps;   // page stride in 2-byte units (pageBytesOf / 2), so byte stride = ps * 2
    int ptok;
};

__device__ __forceinline__ long long page_row_bf16(const Pg& pg, int pos, int ptok, long long stride_elems) {
    const unsigned upos = static_cast<unsigned>(pos);
    const bool p2 = (ptok & (ptok - 1)) == 0;
    const int p = p2 ? static_cast<int>(upos >> (__ffs(ptok) - 1)) : (pos / ptok);
    const int o = p2 ? static_cast<int>(upos & static_cast<unsigned>(ptok - 1)) : (pos % ptok);
    return static_cast<long long>(__ldg(pg.pt + p)) * pg.ps +
           static_cast<long long>(o) * stride_elems;
}

__device__ __forceinline__ long long page_byte_kv4(const Pg& pg, int pos, int nkv) {
    const unsigned upos = static_cast<unsigned>(pos);
    const int ptok = pg.ptok;
    const bool p2 = (ptok & (ptok - 1)) == 0;
    const int p = p2 ? static_cast<int>(upos >> (__ffs(ptok) - 1)) : (pos / ptok);
    const int o = p2 ? static_cast<int>(upos & static_cast<unsigned>(ptok - 1)) : (pos % ptok);
    return static_cast<long long>(__ldg(pg.pt + p)) * (pg.ps * 2) +
           static_cast<long long>(o) * (static_cast<long long>(nkv) * KV4_B);
}

// ---- sm_110a hardware NVFP4 primitives ----
__device__ __forceinline__ uint32_t cvt_e2m1x2_f32(float hi_odd, float lo_even) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t q;
    asm("{\n\t.reg .b8 qb;\n\tcvt.rn.satfinite.e2m1x2.f32 qb, %1, %2;\n\tcvt.u32.u8 %0, qb;\n\t}"
        : "=r"(q) : "f"(hi_odd), "f"(lo_even));
    return q;
#else
    auto q1 = [](float v) -> uint32_t {
        const float a = fabsf(v);
        uint32_t c = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u : (a < 1.75f) ? 3u
                   : (a <= 2.5f) ? 4u : (a < 3.5f) ? 5u : (a <= 5.0f) ? 6u : 7u;
        return (v < 0.0f && c != 0u) ? (c | 8u) : c;
    };
    return q1(lo_even) | (q1(hi_odd) << 4);
#endif
}

__device__ __forceinline__ uint32_t unpack_e2m1x2_bf16x2(uint32_t byte_lo) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t bf2;
    asm("{\n\t.reg .b8 q0, q1, q2, q3;\n\tmov.b32 {q0, q1, q2, q3}, %1;\n\tcvt.rn.bf16x2.e2m1x2 %0, q0;\n\t}"
        : "=r"(bf2) : "r"(byte_lo));
    return bf2;
#else
    auto d1 = [](uint32_t nib) -> uint32_t {
        static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float v = (nib & 8u) ? -lut[nib & 7u] : lut[nib & 7u];
        return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(v)));
    };
    return d1(byte_lo & 0xFu) | (d1((byte_lo >> 4) & 0xFu) << 16);
#endif
}

__device__ __forceinline__ uint32_t e4m3_dup_bf16x2(uint32_t sf8) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t sh = static_cast<uint16_t>((sf8 & 0xFFu) | ((sf8 & 0xFFu) << 8));
    uint32_t sbf2;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sbf2) : "h"(sh));
    return sbf2;
#else
    const float f = tf_common::e4m3f(sf8 & 0xFFu);
    const uint32_t u = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f)));
    return u | (u << 16);
#endif
}

// Unpack 2 packed E4M3 bytes (low 16 bits of uint32) into 2 broadcast bf16x2 scale registers.
__device__ __forceinline__ void e4m3_pair_dup_bf16x2(uint32_t half2_bytes, uint32_t& s0, uint32_t& s1) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t h = static_cast<uint16_t>(half2_bytes);
    uint32_t p01;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(p01) : "h"(h));
    s0 = __byte_perm(p01, p01, 0x1010);
    s1 = __byte_perm(p01, p01, 0x3232);
#else
    s0 = e4m3_dup_bf16x2(half2_bytes & 0xFFu);
    s1 = e4m3_dup_bf16x2((half2_bytes >> 8) & 0xFFu);
#endif
}

// Unpack 4 packed E4M3 bytes (uint32) into 4 broadcast bf16x2 scale registers.
__device__ __forceinline__ void e4m3_quad_dup_bf16x2(uint32_t word4, uint32_t (&sdup)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t p01, p23;
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}"
        : "=r"(p01), "=r"(p23) : "r"(word4));
    sdup[0] = __byte_perm(p01, p01, 0x1010);
    sdup[1] = __byte_perm(p01, p01, 0x3232);
    sdup[2] = __byte_perm(p23, p23, 0x1010);
    sdup[3] = __byte_perm(p23, p23, 0x3232);
#else
    sdup[0] = e4m3_dup_bf16x2(word4 & 0xFFu);
    sdup[1] = e4m3_dup_bf16x2((word4 >> 8) & 0xFFu);
    sdup[2] = e4m3_dup_bf16x2((word4 >> 16) & 0xFFu);
    sdup[3] = e4m3_dup_bf16x2((word4 >> 24) & 0xFFu);
#endif
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
#if __CUDA_ARCH__ >= 900
    uint32_t c;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
    return c;
#else
    const float a0 = __uint_as_float(a << 16), a1 = __uint_as_float(a & 0xFFFF0000u);
    const float b0 = __uint_as_float(b << 16), b1 = __uint_as_float(b & 0xFFFF0000u);
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a0 * b0))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a1 * b1))) << 16);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_absmax(uint32_t a, uint32_t b) {
    const uint32_t aa = a & 0x7FFF7FFFu;
    const uint32_t bb = b & 0x7FFF7FFFu;
#if __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(aa), "r"(bb));
    return out;
#else
    const float a0 = __uint_as_float(aa << 16), a1 = __uint_as_float(aa & 0xFFFF0000u);
    const float b0 = __uint_as_float(bb << 16), b1 = __uint_as_float(bb & 0xFFFF0000u);
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(fmaxf(a0, b0)))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(fmaxf(a1, b1)))) << 16);
#endif
}

__device__ __forceinline__ uint32_t f4_to_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

__device__ __forceinline__ void kv4_unpack8_bf16_local(uint32_t qw, uint8_t sf8, uint32_t& b0, uint32_t& b1,
                                                       uint32_t& b2, uint32_t& b3) {
    const uint32_t sbf = e4m3_dup_bf16x2(sf8);
    b0 = mul_bf16x2(unpack_e2m1x2_bf16x2(qw & 0xFFu), sbf);
    b1 = mul_bf16x2(unpack_e2m1x2_bf16x2((qw >> 8) & 0xFFu), sbf);
    b2 = mul_bf16x2(unpack_e2m1x2_bf16x2((qw >> 16) & 0xFFu), sbf);
    b3 = mul_bf16x2(unpack_e2m1x2_bf16x2((qw >> 24) & 0xFFu), sbf);
}

// 8-step normalized FWHT H_256 (3 local register butterflies + 5 shfl_xor butterflies, 1/16 norm) + per-token E4M3 V.
// 100% causal (zero cross-token BOS pollution), bit-identical to thor_attn_d8::kv4_dequant_hv_fp8_impl.
__device__ __forceinline__ void quant_hv256_store_warp(unsigned char* __restrict__ v_fp8_dst,
                                                       float* __restrict__ v_sc_dst, uint32_t vb0, uint32_t vb1,
                                                       uint32_t vb2, uint32_t vb3, int lane) {
    float v[8] = {
        __uint_as_float(vb0 << 16), __uint_as_float(vb0 & 0xFFFF0000u),
        __uint_as_float(vb1 << 16), __uint_as_float(vb1 & 0xFFFF0000u),
        __uint_as_float(vb2 << 16), __uint_as_float(vb2 & 0xFFFF0000u),
        __uint_as_float(vb3 << 16), __uint_as_float(vb3 & 0xFFFF0000u),
    };
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = __fadd_rn(v[i], v[i + 1]);
        const float b = __fsub_rn(v[i], v[i + 1]);
        v[i] = a;
        v[i + 1] = b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float a = __fadd_rn(v[i + j], v[i + j + 2]);
            const float b = __fsub_rn(v[i + j], v[i + j + 2]);
            v[i + j] = a;
            v[i + j + 2] = b;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = __fadd_rn(v[j], v[j + 4]);
        const float b = __fsub_rn(v[j], v[j + 4]);
        v[j] = a;
        v[j + 4] = b;
    }
    constexpr unsigned FULL = 0xffffffffu;
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const bool hi = (lane & d) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(FULL, v[e], d);
            v[e] = hi ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
        }
    }
    float am_raw = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) am_raw = fmaxf(am_raw, fabsf(v[e]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am_raw = fmaxf(am_raw, __shfl_xor_sync(FULL, am_raw, o));
    const float am = __fmul_rn(am_raw, 0.0625f);
    const bool nz = (am > 1e-30f);
    const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
    const float inv = nz ? __fdiv_rn(448.0f, am_raw) : 0.0f;
    const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv),
                                     __fmul_rn(v[2], inv), __fmul_rn(v[3], inv));
    const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(v[4], inv), __fmul_rn(v[5], inv),
                                     __fmul_rn(v[6], inv), __fmul_rn(v[7], inv));
    *reinterpret_cast<uint2*>(v_fp8_dst) = make_uint2(q0, q1);
    if (lane == 0) *v_sc_dst = sc;
}

__device__ __forceinline__ void st_cs_v4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

__device__ __forceinline__ float inv_rms(float ss, int n, float eps) { return tf_common::rms_scale(ss, n, eps); }

__device__ __forceinline__ int partner(int d, int half) {
    return d < half ? d + half : (d < 2 * half ? d - half : d);
}

__device__ __forceinline__ float rope(float xn, float xpn, int d, int half, int pos, const float* __restrict__ inv) {
    if (d >= 2 * half) return xn;
    const int i = d < half ? d : d - half;
    const double ang = static_cast<double>(__fmul_rn(static_cast<float>(pos), inv[i]));
    const double q = rint(ang * 0.15915494309189533577);
    const float rem = static_cast<float>(fma(-q, 6.2831853071795864769, ang));
    float s, c;
    __sincosf(rem, &s, &c);
    return d < half ? __fsub_rn(__fmul_rn(xn, c), __fmul_rn(xpn, s)) : __fadd_rn(__fmul_rn(xpn, s), __fmul_rn(xn, c));
}

__device__ __forceinline__ int media_pos(int pos, int d, int half, const int* rope3, int n, int delta) {
    if (!rope3) return pos;
    const int axis = (d < half ? d : d - half) % 3;
    return pos < n ? rope3[axis * n + pos] : pos + delta;
}

__device__ __forceinline__ float slice_sum_vec8(const float (&ss)[8]) {
    constexpr unsigned FULL = 0xffffffffu;
    float u[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float t = __fadd_rn(ss[e], __shfl_xor_sync(FULL, ss[e], 2));
        u[e] = __fadd_rn(t, __shfl_xor_sync(FULL, t, 1));
    }
    const float v0 = __fadd_rn(u[0], u[4]);
    const float v1 = __fadd_rn(u[1], u[5]);
    const float v2 = __fadd_rn(u[2], u[6]);
    const float v3 = __fadd_rn(u[3], u[7]);
    const float wsum = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total = __fadd_rn(total, __shfl_sync(FULL, wsum, 4 * w));
    return total;
}

// Quantize & store one 256-dim head from a 32-lane warp (8 consecutive floats per lane) into 144 bytes at `dst`,
// returning the packed E2M1 word and E4M3 scale byte in registers for zero-reload direct HK-major emission.
__device__ __forceinline__ void quant_store_warp_ret(unsigned char* __restrict__ dst, const float (&v)[8], int lane,
                                                     uint32_t& qw_out, uint8_t& sf8_out) {
    constexpr unsigned FULL = 0xffffffffu;
    float am = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(v[e]));
    am = fmaxf(am, __shfl_xor_sync(FULL, am, 1));
    uint8_t sf8 = __nv_cvt_float_to_fp8(am * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    if (am > 0.0f && sf8 == 0) sf8 = 1;
    const float sf = __uint_as_float(e4m3_dup_bf16x2(sf8) << 16);
    const float inv = (sf != 0.0f) ? __fdividef(1.0f, sf) : 0.0f;
    const uint32_t q0 = cvt_e2m1x2_f32(v[1] * inv, v[0] * inv);
    const uint32_t q1 = cvt_e2m1x2_f32(v[3] * inv, v[2] * inv);
    const uint32_t q2 = cvt_e2m1x2_f32(v[5] * inv, v[4] * inv);
    const uint32_t q3 = cvt_e2m1x2_f32(v[7] * inv, v[6] * inv);
    const uint32_t qw = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    reinterpret_cast<uint32_t*>(dst)[lane] = qw;
    const uint32_t s_gather = __shfl_sync(FULL, static_cast<uint32_t>(sf8), (lane & 15) * 2);
    if (lane < 16) dst[128 + lane] = static_cast<uint8_t>(s_gather);
    qw_out = qw;
    sf8_out = sf8;
}

__device__ __forceinline__ void quant_store_warp(unsigned char* __restrict__ dst, const float (&v)[8], int lane) {
    uint32_t qw_unused;
    uint8_t sf8_unused;
    quant_store_warp_ret(dst, v, lane, qw_unused, sf8_unused);
}

// Bit-identical quantize & store for 256-thread block (1 thread per dim d = 0..255).
__device__ __forceinline__ void quant_store_256(unsigned char* __restrict__ dst, float v, int d) {
    constexpr unsigned FULL = 0xffffffffu;
    float am = fabsf(v);
    am = fmaxf(am, __shfl_xor_sync(FULL, am, 1));
    am = fmaxf(am, __shfl_xor_sync(FULL, am, 2));
    am = fmaxf(am, __shfl_xor_sync(FULL, am, 4));
    am = fmaxf(am, __shfl_xor_sync(FULL, am, 8));
    uint8_t sf8 = __nv_cvt_float_to_fp8(am * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    if (am > 0.0f && sf8 == 0) sf8 = 1;
    const float sf = __uint_as_float(e4m3_dup_bf16x2(sf8) << 16);
    const float inv = (sf != 0.0f) ? __fdividef(1.0f, sf) : 0.0f;
    const float vp = __shfl_xor_sync(FULL, v, 1);
    if ((d & 1) == 0) dst[d >> 1] = static_cast<uint8_t>(cvt_e2m1x2_f32(vp * inv, v * inv));
    if ((d & 15) == 0) dst[128 + (d >> 4)] = sf8;
}

// Vectorized 4-warp text prep writing Q/IQ/IKC in BF16 and K/V in 144 B/head NVFP4.
template <bool PAGED, bool LANES = false>
__device__ __forceinline__ void prep_vec_body(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                              const float* __restrict__ QW, const float* __restrict__ KW,
                                              const float* __restrict__ IW, const float* __restrict__ INV,
                                              __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                              unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                              __nv_bfloat16* __restrict__ IKC, float eps, int R, int PW, int NQ,
                                              int NKV, int NI, int IHD, int HALF, const Pg& pg,
                                              const unsigned long long* __restrict__ LP = nullptr,
                                              const int* __restrict__ LI = nullptr) {
    __shared__ float xs[4][256];
    __shared__ float rc[4][32];
    __shared__ float rs[4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= R) return;
    const int head = blockIdx.y;
    int pos;
    if constexpr (LANES) {
        const int l = __ldg(LI + 4 * 32 + r);
        pos = __ldg(LI + l) + r;
    } else {
        pos = __ldg(POS0) + r;
    }
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        __nv_bfloat16* const ikc_dst = LANES ? reinterpret_cast<__nv_bfloat16*>(__ldg(LP + 4 * __ldg(LI + 4 * 32 + r) + 2)) : IKC;
        const long long at = PAGED ? page_row_bf16(pg, pos, pg.ptok, IHD) : static_cast<long long>(pos) * IHD;
        const int d0 = lane * 8;
        if (d0 < IHD) {
            const uint4 v = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d0);
            st_cs_v4(ikc_dst + at + d0, v);
        }
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const int d0 = lane * 8;
    const bool live = d0 < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const bool fast_rope = (HALF == 32 && width >= 64);
    float x[8], ss[8];
    if (live) {
        const uint4 v = *reinterpret_cast<const uint4*>(P + src + d0);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(words[j] << 16);
            const float b = __uint_as_float(words[j] & 0xFFFF0000u);
            x[2 * j] = a;
            x[2 * j + 1] = b;
            ss[2 * j] = __fmul_rn(a, a);
            ss[2 * j + 1] = __fmul_rn(b, b);
            if (!fast_rope) {
                xs[warp][d0 + 2 * j] = a;
                xs[warp][d0 + 2 * j + 1] = b;
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    if (HALF <= 32) {
        if (lane < HALF) {
            const double ang = static_cast<double>(__fmul_rn(static_cast<float>(pos), __ldg(INV + lane)));
            const double q = rint(ang * 0.15915494309189533577);
            const float rem = static_cast<float>(fma(-q, 6.2831853071795864769, ang));
            float sv, cv;
            __sincosf(rem, &sv, &cv);
            rc[warp][lane] = cv;
            rs[warp][lane] = sv;
        }
    }
    __syncwarp();
    if (!live) return;

    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
    const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float out_f[8];
    if (HALF == 32 && width >= 64) {
        float xn_v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            xn_v[e] = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
        }
        if (lane < 8) {
            const int base_i = (lane & 3) * 8;
            const bool lo_half = lane < 4;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xpn = __shfl_xor_sync(0x000000ffu, xn_v[e], 4);
                const float cv = rc[warp][base_i + e];
                const float sv = rs[warp][base_i + e];
                out_f[e] = lo_half ? __fsub_rn(__fmul_rn(xn_v[e], cv), __fmul_rn(xpn, sv))
                                   : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn_v[e], cv));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) out_f[e] = xn_v[e];
        }
    } else if (HALF <= 32) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = d0 + e;
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            if (d >= 2 * HALF) {
                out_f[e] = xn;
            } else {
                const int p = partner(d, HALF);
                const int i = d < HALF ? d : d - HALF;
                const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
                const float cv = rc[warp][i];
                const float sv = rs[warp][i];
                out_f[e] = d < HALF ? __fsub_rn(__fmul_rn(xn, cv), __fmul_rn(xpn, sv))
                                    : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn, cv));
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = d0 + e;
            const int p = partner(d, HALF);
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
            out_f[e] = rope(xn, xpn, d, HALF, pos, INV);
        }
    }
    if (head < NQ) {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(Q + (static_cast<long long>(r) * NQ + head) * HD + d0, packed);
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = PAGED ? page_byte_kv4(pg, pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(pos) * NKV + hk) * KV4_B;
        unsigned char* const kc_dst = LANES ? reinterpret_cast<unsigned char*>(__ldg(LP + 4 * __ldg(LI + 4 * 32 + r) + 0)) : KC;
        unsigned char* const vc_dst = LANES ? reinterpret_cast<unsigned char*>(__ldg(LP + 4 * __ldg(LI + 4 * 32 + r) + 1)) : VC;
        quant_store_warp(kc_dst + off, out_f, lane);
        const uint4 vv = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + NKV * HD + hk * HD + d0);
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vf[2 * j] = __uint_as_float(vw[j] << 16);
            vf[2 * j + 1] = __uint_as_float(vw[j] & 0xFFFF0000u);
        }
        quant_store_warp(vc_dst + off, vf, lane);
    } else {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(IQ + (static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d0, packed);
    }
}

// Fast chunk-shared RoPE-LUT prep (HALF == 32, 0 FP64 trig, 0 SMEM) with optional direct Q_FP8 and HK-major KV output.
// Eliminates 220x/chunk redundant FP64 trig AND eliminates current-chunk KV4 dequant (0 dequant launches for pos0==0!).
// hk_mode: 0 = none, 1 = BF16 HK-major K+V, 2 = FP8 K + K_SC + BF16 V, 3 = FP8 K + K_SC only (all_pcv),
//          4 = FP8 K + K_SC + Hadamard-256 per-token FP8 V + V_SC (mxf8_hv).
template <bool PAGED>
__device__ __forceinline__ void prep_lut_body(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                              const float* __restrict__ QW, const float* __restrict__ KW,
                                              const float* __restrict__ IW, const float* __restrict__ COS_LUT,
                                              const float* __restrict__ SIN_LUT, __nv_bfloat16* __restrict__ Q,
                                              unsigned char* __restrict__ Q_FP8, float* __restrict__ Q_SC,
                                              unsigned char* __restrict__ KC, unsigned char* __restrict__ VC,
                                              void* __restrict__ K_HK, float* __restrict__ K_SC_HK,
                                              void* __restrict__ V_HK, float* __restrict__ V_SC_HK,
                                              __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC,
                                              float eps, int R, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
                                              int hk_mode, int hk_stride_toks, const Pg& pg) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= R) return;
    const int head = static_cast<int>(blockIdx.y);
    const int pos = __ldg(POS0) + r;
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        const long long at = PAGED ? page_row_bf16(pg, pos, pg.ptok, IHD) : static_cast<long long>(pos) * IHD;
        const int d0 = lane * 8;
        if (d0 < IHD) {
            const uint4 v = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d0);
            st_cs_v4(IKC + at + d0, v);
        }
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const int d0 = lane * 8;
    const bool live = d0 < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    float x[8], ss[8];
    if (live) {
        const uint4 v = *reinterpret_cast<const uint4*>(P + src + d0);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(words[j] << 16);
            const float b = __uint_as_float(words[j] & 0xFFFF0000u);
            x[2 * j] = a;
            x[2 * j + 1] = b;
            ss[2 * j] = __fmul_rn(a, a);
            ss[2 * j + 1] = __fmul_rn(b, b);
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    if (!live) return;

    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
    const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float xn_v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        xn_v[e] = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
    }
    float out_f[8];
    if (lane < 8) {
        const int base_i = (lane & 3) * 8;
        const long long lut_off = static_cast<long long>(r) * HALF + base_i;
        const float4 c0 = __ldg(reinterpret_cast<const float4*>(COS_LUT + lut_off));
        const float4 c1 = __ldg(reinterpret_cast<const float4*>(COS_LUT + lut_off + 4));
        const float4 s0 = __ldg(reinterpret_cast<const float4*>(SIN_LUT + lut_off));
        const float4 s1 = __ldg(reinterpret_cast<const float4*>(SIN_LUT + lut_off + 4));
        const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const bool lo_half = lane < 4;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float xpn = __shfl_xor_sync(0x000000ffu, xn_v[e], 4);
            out_f[e] = lo_half ? __fsub_rn(__fmul_rn(xn_v[e], cv[e]), __fmul_rn(xpn, sv[e]))
                               : __fadd_rn(__fmul_rn(xpn, sv[e]), __fmul_rn(xn_v[e], cv[e]));
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) out_f[e] = xn_v[e];
    }

    if (head < NQ) {
        const uint32_t p0 = pack_bf2(out_f[0], out_f[1]);
        const uint32_t p1 = pack_bf2(out_f[2], out_f[3]);
        const uint32_t p2 = pack_bf2(out_f[4], out_f[5]);
        const uint32_t p3 = pack_bf2(out_f[6], out_f[7]);
        const long long qh_idx = static_cast<long long>(r) * NQ + head;
        if (Q != nullptr) {
            st_cs_v4(Q + qh_idx * HD + d0, make_uint4(p0, p1, p2, p3));
        }
        if (Q_FP8 != nullptr && Q_SC != nullptr) {
            const uint32_t m01 = bf16x2_absmax(p0, p1);
            const uint32_t m23 = bf16x2_absmax(p2, p3);
            const uint32_t m = bf16x2_absmax(m01, m23);
            float am = fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const bool nz = (am > 1e-30f);
            const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
            const float inv = nz ? __fdiv_rn(448.0f, am) : 0.0f;
            const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(p0 << 16), inv),
                                             __fmul_rn(__uint_as_float(p0 & 0xFFFF0000u), inv),
                                             __fmul_rn(__uint_as_float(p1 << 16), inv),
                                             __fmul_rn(__uint_as_float(p1 & 0xFFFF0000u), inv));
            const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(p2 << 16), inv),
                                             __fmul_rn(__uint_as_float(p2 & 0xFFFF0000u), inv),
                                             __fmul_rn(__uint_as_float(p3 << 16), inv),
                                             __fmul_rn(__uint_as_float(p3 & 0xFFFF0000u), inv));
            *reinterpret_cast<uint2*>(Q_FP8 + qh_idx * HD + d0) = make_uint2(q0, q1);
            if (lane == 0) Q_SC[qh_idx] = sc;
        }
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = PAGED ? page_byte_kv4(pg, pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(pos) * NKV + hk) * KV4_B;
        uint32_t qw_k, qw_v;
        uint8_t sf8_k, sf8_v;
        quant_store_warp_ret(KC + off, out_f, lane, qw_k, sf8_k);
        const uint4 vv = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + NKV * HD + hk * HD + d0);
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vf[2 * j] = __uint_as_float(vw[j] << 16);
            vf[2 * j + 1] = __uint_as_float(vw[j] & 0xFFFF0000u);
        }
        quant_store_warp_ret(VC + off, vf, lane, qw_v, sf8_v);

        if (hk_mode != 0 && pos < hk_stride_toks) {
            const size_t flat_tok = static_cast<size_t>(hk) * hk_stride_toks + pos;
            uint32_t kb0, kb1, kb2, kb3;
            kv4_unpack8_bf16_local(qw_k, sf8_k, kb0, kb1, kb2, kb3);
            if (hk_mode == 1) {
                __nv_bfloat16* const kdst = reinterpret_cast<__nv_bfloat16*>(K_HK) + flat_tok * HD + d0;
                *reinterpret_cast<uint4*>(kdst) = make_uint4(kb0, kb1, kb2, kb3);
                uint32_t vb0, vb1, vb2, vb3;
                kv4_unpack8_bf16_local(qw_v, sf8_v, vb0, vb1, vb2, vb3);
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(V_HK) + flat_tok * HD + d0) =
                    make_uint4(vb0, vb1, vb2, vb3);
            } else {
                const uint32_t m01 = bf16x2_absmax(kb0, kb1);
                const uint32_t m23 = bf16x2_absmax(kb2, kb3);
                const uint32_t m = bf16x2_absmax(m01, m23);
                float am = fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const bool nz = (am > 1e-30f);
                const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
                const float inv = nz ? __fdiv_rn(448.0f, am) : 0.0f;
                const uint32_t kq0 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(kb0 << 16), inv),
                                                  __fmul_rn(__uint_as_float(kb0 & 0xFFFF0000u), inv),
                                                  __fmul_rn(__uint_as_float(kb1 << 16), inv),
                                                  __fmul_rn(__uint_as_float(kb1 & 0xFFFF0000u), inv));
                const uint32_t kq1 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(kb2 << 16), inv),
                                                  __fmul_rn(__uint_as_float(kb2 & 0xFFFF0000u), inv),
                                                  __fmul_rn(__uint_as_float(kb3 << 16), inv),
                                                  __fmul_rn(__uint_as_float(kb3 & 0xFFFF0000u), inv));
                *reinterpret_cast<uint2*>(reinterpret_cast<unsigned char*>(K_HK) + flat_tok * HD + d0) =
                    make_uint2(kq0, kq1);
                if (lane == 0) K_SC_HK[flat_tok] = sc;
                if (hk_mode == 2 && V_HK != nullptr) {
                    uint32_t vb0, vb1, vb2, vb3;
                    kv4_unpack8_bf16_local(qw_v, sf8_v, vb0, vb1, vb2, vb3);
                    *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(V_HK) + flat_tok * HD + d0) =
                        make_uint4(vb0, vb1, vb2, vb3);
                } else if (hk_mode == 4 && V_HK != nullptr && V_SC_HK != nullptr) {
                    uint32_t vb0, vb1, vb2, vb3;
                    kv4_unpack8_bf16_local(qw_v, sf8_v, vb0, vb1, vb2, vb3);
                    quant_hv256_store_warp(reinterpret_cast<unsigned char*>(V_HK) + flat_tok * HD + d0,
                                           V_SC_HK + flat_tok, vb0, vb1, vb2, vb3, lane);
                }
            }
        }
    } else {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(IQ + (static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d0, packed);
    }
}

// 256-thread prep (media M-RoPE and multi-lane decode), bit-exact with prep_vec_body.
template <bool PAGED>
__device__ __forceinline__ void prep_256_body(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                              const float* __restrict__ QW, const float* __restrict__ KW,
                                              const float* __restrict__ IW, const float* __restrict__ INV,
                                              __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                              unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                              __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                              int NI, int IHD, int HALF, const int* rope3, int n, int delta,
                                              const Pg& pg) {
    __shared__ float scratch[32];
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int pos = POS0[0] + r;
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        const long long at = PAGED ? page_row_bf16(pg, pos, pg.ptok, IHD) : static_cast<long long>(pos) * IHD;
        if (d < IHD) IKC[at + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const bool live = d < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const float x = live ? tf_glue::bf(P[src + d]) : 0.0f;
    const float rinv = inv_rms(tf_common::block_sum_serial(__fmul_rn(x, x), scratch), width, eps);
    if (!live) return;
    const int p = partner(d, HALF);
    const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x, rinv), w[d]));
    const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(tf_glue::bf(P[src + p]), rinv), w[p]));
    const float out_f = rope(xn, xpn, d, HALF, media_pos(pos, d, HALF, rope3, n, delta), INV);
    if (head < NQ) {
        Q[(static_cast<long long>(r) * NQ + head) * HD + d] = __float2bfloat16_rn(out_f);
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = PAGED ? page_byte_kv4(pg, pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(pos) * NKV + hk) * KV4_B;
        quant_store_256(KC + off, out_f, d);
        const float vf = tf_glue::bf(P[row + NQ * 2 * HD + NKV * HD + hk * HD + d]);
        quant_store_256(VC + off, vf, d);
    } else {
        IQ[(static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d] = __float2bfloat16_rn(out_f);
    }
}

// Shared lane metadata for 64-lane mixed contiguous + paged NVFP4 attention kernels.
struct LaneMeta64 {
    const int* pg_pt;  // nullptr: contiguous cache; non-null: page table
    long long pg_ps;   // page stride in 2-byte units
    int pg_ptok;       // tokens per page
    int shift;         // pos - row0
    int pos;           // first token position of lane
    int rows;          // rows in lane
    int row0;          // first row index in shared round
    int _pad;
};

#ifdef __NVCC__
#pragma nv_diag_suppress 550
#endif
__device__ __forceinline__ void mma_top8(float (&d)[2], const uint32_t (&a02)[2], uint32_t b0, uint32_t b1) {
    float d2, d3;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %10, %10};\n"
        : "+f"(d[0]), "+f"(d[1]), "=f"(d2), "=f"(d3)
        : "r"(a02[0]), "r"(0u), "r"(a02[1]), "r"(0u), "r"(b0), "r"(b1), "f"(0.0f));
}
#ifdef __NVCC__
#pragma nv_diag_default 550
#endif

// Double-buffered NVFP4 split-KV / fused attention (128 threads, <=30 KiB SMEM, 0 spills, exact fn_attn_chunks order).
// Guarantees 100% Plain === MTP === DFlash2 bit-exactness across all batch sizes and speculative lengths.
template <bool FUSE, bool PAGED, bool MIXED = false, bool G8 = false, int GRID_MODE = 0>
__device__ __forceinline__ void kv4_chunks_body(const __nv_bfloat16* __restrict__ Q,
                                                const unsigned char* __restrict__ KC,
                                                const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                                float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                float SCALE, int IDW, int QSA, Pg pg = {},
                                                const LaneMeta64* __restrict__ meta_ptr = nullptr) {
    constexpr int QR_ACT = G8 ? 8 : QR;
    constexpr int NH = G8 ? 1 : 2;
    constexpr int NACC = G8 ? 2 : 4;
    __shared__ __align__(16) __nv_bfloat16 qs[QR_ACT][HD + 8];
    __shared__ __align__(16) unsigned char ks[2][TK][KV4_B];
    __shared__ __align__(16) unsigned char vs[2][TK][KV4_B];
    __shared__ __align__(16) __nv_bfloat16 ps[QR_ACT][TK + 8];
    __shared__ float red_m[4][QR_ACT], red_l[4][QR_ACT];
    __shared__ int key_ids[2][TK];
    __shared__ long long key_at[PAGED ? 2 : 1][PAGED ? TK : 1];

    // GRID_MODE 0: (R, HK, chunks); 1: (chunks, HK, R); 2: (HK, R, chunks)
    const int r = (GRID_MODE == 1) ? blockIdx.z : ((GRID_MODE == 2) ? blockIdx.y : blockIdx.x);
    const int hk = (GRID_MODE == 2) ? blockIdx.x : blockIdx.y;
    const int c = (GRID_MODE == 1) ? blockIdx.x : blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n = (MIXED ? meta_ptr->shift : POS0[0]) + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    const int c_end = FUSE ? (n + CH - 1) / CH : c + 1;
    if (c * CH >= n) return;

    for (int e = tid; e < QR_ACT * (HD / 8); e += 128) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v,
                        i < G);
    }

    int start = c * CH;
    auto load_tile = [&](int t0, int buf) {
        if (tid < TK) {
            const int ki = start + t0 + tid;
            const int key = ki < n ? (sparse ? __ldg(IDS + static_cast<long long>(r) * IDW + ki) : ki) : -1;
            key_ids[buf][tid] = key;
            if constexpr (PAGED) {
                const int kpos = max(key, 0);
                if constexpr (MIXED) {
                    const int* pt = meta_ptr->pg_pt;
                    if (pt != nullptr) {
                        const Pg mpg{pt, meta_ptr->pg_ps, meta_ptr->pg_ptok};
                        key_at[buf][tid] = page_byte_kv4(mpg, kpos, HK) + static_cast<long long>(hk) * KV4_B;
                    } else {
                        key_at[buf][tid] = (static_cast<long long>(kpos) * HK + hk) * KV4_B;
                    }
                } else {
                    key_at[buf][tid] = page_byte_kv4(pg, kpos, HK) + static_cast<long long>(hk) * KV4_B;
                }
            }
        }
        __syncthreads();
        // Unified K + V cp.async pass (32 * 9 = 288 chunks of 16B each -> 1 commit group per tile)
        for (int e = tid; e < TK * KV4_CHUNKS16; e += 128) {
            const int k = e / KV4_CHUNKS16, ch16 = (e - k * KV4_CHUNKS16) * 16;
            const int key = key_ids[buf][k];
            const long long off = PAGED ? key_at[buf][k]
                                        : (static_cast<long long>(max(key, 0)) * HK + hk) * KV4_B;
            qmm_frag::cp16z(&ks[buf][k][ch16], KC + off + ch16, key >= 0);
            qmm_frag::cp16z(&vs[buf][k][ch16], VC + off + ch16, key >= 0);
        }
        qmm_frag::commit();
    };

    float mm[NH], ll[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) { mm[h] = -INFINITY; ll[h] = 0.0f; }
    float oo_ev[FUSE ? 4 : 1][NACC] = {};
    float oo_od[FUSE ? 4 : 1][NACC] = {};

    for (int cc = c; cc < c_end; ++cc) {
        start = cc * CH;
        float m[NH], l[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) { m[h] = -INFINITY; l[h] = 0.0f; }
        float o_ev[4][NACC] = {};
        float o_od[4][NACC] = {};
        const int tiles = min(n - start, CH);
        load_tile(0, 0);
        for (int t0 = 0, it = 0; t0 < tiles; t0 += TK, ++it) {
            const int buf = it & 1;
            const bool ahead = t0 + TK < tiles;
            if (ahead) load_tile(t0 + TK, buf ^ 1);
            if (ahead) qmm_frag::wait<1>();
            else qmm_frag::wait<0>();
            __syncthreads();

            // ---- QK MMA: warp scores keys [warp*8 .. warp*8+7], inline sm_110a NVFP4 -> bf16x2 ----
            float s[NACC] = {};
            const unsigned char* kr = ks[buf][warp * 8 + g];
            const uint4 ks_raw = *reinterpret_cast<const uint4*>(kr + 128);
            const uint32_t ksw[4] = {ks_raw.x, ks_raw.y, ks_raw.z, ks_raw.w};
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                uint32_t sdup[4];
                e4m3_quad_dup_bf16x2(ksw[q4], sdup);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kstep = q4 * 4 + j;
                    const uint32_t c0 = kr[8 * kstep + t];
                    const uint32_t c1 = kr[8 * kstep + 4 + t];
                    const uint32_t b0 = mul_bf16x2(unpack_e2m1x2_bf16x2(c0), sdup[j]);
                    const uint32_t b1 = mul_bf16x2(unpack_e2m1x2_bf16x2(c1), sdup[j]);
                    if constexpr (G8) {
                        uint32_t a02[2];
                        qmm_frag::ldmatrix2(a02, &qs[lane & 7][kstep * 16 + ((lane >> 3) & 1) * 8]);
                        mma_top8(s, a02, b0, b1);
                    } else {
                        uint32_t a[4];
                        qmm_frag::ldmatrix4(a, &qs[lane & 15][kstep * 16 + (lane >> 4) * 8]);
                        qmm_frag::mma(s, a, b0, b1);
                    }
                }
            }

            // ---- Online softmax (exact tf_exp order matching fn_attn_chunks) ----
            float tile_m[NH];
#pragma unroll
            for (int h = 0; h < NH; ++h) tile_m[h] = -INFINITY;
#pragma unroll
            for (int e = 0; e < NACC; ++e) {
                const bool valid = key_ids[buf][warp * 8 + 2 * t + (e & 1)] >= 0;
                s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[e]);
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();
            float next_m[NH], alpha[NH], rows_l[NH];
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rows_l[h] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < NACC; ++e) {
                const int h = e >> 1;
                const float p = s[e] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(s[e], next_m[h]));
                rows_l[h] = __fadd_rn(rows_l[h], p);
                ps[g + 8 * h][warp * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 1));
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 2));
                if (t == 0) red_l[warp][g + 8 * h] = rows_l[h];
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]),
                                            red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
#pragma unroll
                for (int e = 0; e < NACC; ++e) {
                    o_ev[g4][e] = __fmul_rn(o_ev[g4][e], alpha[e >> 1]);
                    o_od[g4][e] = __fmul_rn(o_od[g4][e], alpha[e >> 1]);
                }
            }

            // ---- PV MMA: warp accumulates 4 groups [warp*4 .. warp*4+3] via even/odd dim-pair packing ----
#pragma unroll
            for (int kk = 0; kk < TK / 16; ++kk) {
                uint32_t a_full[4];
                uint32_t a_top8[2];
                if constexpr (G8) {
                    qmm_frag::ldmatrix2(a_top8, &ps[lane & 7][kk * 16 + ((lane >> 3) & 1) * 8]);
                } else {
                    qmm_frag::ldmatrix4(a_full, &ps[lane & 15][kk * 16 + (lane >> 4) * 8]);
                }
                const int k0_v = kk * 16 + 2 * t;
                const int k1_v = k0_v + 1;
                const int k2_v = k0_v + 8;
                const int k3_v = k0_v + 9;
                const uint32_t sw0 = *reinterpret_cast<const uint32_t*>(&vs[buf][k0_v][128 + warp * 4]);
                const uint32_t sw1 = *reinterpret_cast<const uint32_t*>(&vs[buf][k1_v][128 + warp * 4]);
                const uint32_t sw2 = *reinterpret_cast<const uint32_t*>(&vs[buf][k2_v][128 + warp * 4]);
                const uint32_t sw3 = *reinterpret_cast<const uint32_t*>(&vs[buf][k3_v][128 + warp * 4]);
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    uint32_t s0[2], s1[2], s2[2], s3[2];
                    e4m3_pair_dup_bf16x2(sw0 >> (16 * h2), s0[0], s0[1]);
                    e4m3_pair_dup_bf16x2(sw1 >> (16 * h2), s1[0], s1[1]);
                    e4m3_pair_dup_bf16x2(sw2 >> (16 * h2), s2[0], s2[1]);
                    e4m3_pair_dup_bf16x2(sw3 >> (16 * h2), s3[0], s3[1]);
#pragma unroll
                    for (int g2 = 0; g2 < 2; ++g2) {
                        const int g4 = h2 * 2 + g2;
                        const int col_b = (warp * 4 + g4) * 8 + g;
                        const uint32_t p0 = mul_bf16x2(unpack_e2m1x2_bf16x2(vs[buf][k0_v][col_b]), s0[g2]);
                        const uint32_t p1 = mul_bf16x2(unpack_e2m1x2_bf16x2(vs[buf][k1_v][col_b]), s1[g2]);
                        const uint32_t p2 = mul_bf16x2(unpack_e2m1x2_bf16x2(vs[buf][k2_v][col_b]), s2[g2]);
                        const uint32_t p3 = mul_bf16x2(unpack_e2m1x2_bf16x2(vs[buf][k3_v][col_b]), s3[g2]);
                        const uint32_t ev0 = __byte_perm(p0, p1, 0x5410), ev1 = __byte_perm(p2, p3, 0x5410);
                        const uint32_t od0 = __byte_perm(p0, p1, 0x7632), od1 = __byte_perm(p2, p3, 0x7632);
                        if constexpr (G8) {
                            mma_top8(o_ev[g4], a_top8, ev0, ev1);
                            mma_top8(o_od[g4], a_top8, od0, od1);
                        } else {
                            qmm_frag::mma(o_ev[g4], a_full, ev0, ev1);
                            qmm_frag::mma(o_od[g4], a_full, od0, od1);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (FUSE) {
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const bool active = l[h] > 0.0f;
                const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
                const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
                const float bb = active ? tf_glue::tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        oo_ev[FUSE ? g4 : 0][2 * h + e] =
                            __fmaf_rn(o_ev[g4][2 * h + e], bb, __fmul_rn(oo_ev[FUSE ? g4 : 0][2 * h + e], a));
                        oo_od[FUSE ? g4 : 0][2 * h + e] =
                            __fmaf_rn(o_od[g4][2 * h + e], bb, __fmul_rn(oo_od[FUSE ? g4 : 0][2 * h + e], a));
                    }
                }
                ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
                mm[h] = next;
            }
        } else {
            // Write coalesced float4 partials [4 consecutive dims = (ev0, od0, ev1, od1)] into PO, plus PM & PL.
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const int i = g + 8 * h;
                if (i >= G) continue;
                const long long base = (static_cast<long long>(r) * NCH + cc) * H + hk * G + i;
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    const float4 v = make_float4(o_ev[g4][2 * h], o_od[g4][2 * h],
                                                 o_ev[g4][2 * h + 1], o_od[g4][2 * h + 1]);
                    *reinterpret_cast<float4*>(PO + base * HD + warp * 64 + g4 * 16 + 4 * t) = v;
                }
                if (warp == 0 && t == 0) {
                    PM[base] = m[h];
                    PL[base] = l[h];
                }
            }
        }
    }

    if constexpr (FUSE) {
        __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(PO);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const int i = g + 8 * h;
            if (i >= G) continue;
            const long long row = (static_cast<long long>(r) * H + hk * G + i) * HD;
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                const uint32_t p01 = pack_bf2(__fdiv_rn(oo_ev[g4][2 * h], ll[h]),
                                              __fdiv_rn(oo_od[g4][2 * h], ll[h]));
                const uint32_t p23 = pack_bf2(__fdiv_rn(oo_ev[g4][2 * h + 1], ll[h]),
                                              __fdiv_rn(oo_od[g4][2 * h + 1], ll[h]));
                *reinterpret_cast<uint2*>(OUT + row + warp * 64 + g4 * 16 + 4 * t) = make_uint2(p01, p23);
            }
        }
    }
}

// Coalesced 1-warp-per-block QSA decode scoring (100% bit-exact with qsa_tile::scores, 4x better DRAM efficiency).
// Grid: (cdiv(blocks, 4), 1, 1), Block: 128 (4 warps = 4 blocks per CTA). Works for rows in [1..16] (Plain/MTP/DFlash2).
template <bool PAGED, bool MIXED = false>
__device__ __forceinline__ void qsa_scores_dec_body(const __nv_bfloat16* __restrict__ IQ,
                                                    const __nv_bfloat16* __restrict__ POOLED,
                                                    const int* __restrict__ POS0, float* __restrict__ SC, int NB,
                                                    int RATIO, int TOP, int rows, Pg pg = {}) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = static_cast<int>(blockIdx.x) * 4 + warp;
    const int pos0 = __ldg(POS0);
    const int cmax = (pos0 + rows) / RATIO;
    if (cmax <= TOP || b >= cmax) return;
    const bool use_pg = PAGED && (!MIXED || pg.pt != nullptr);
    // Coalesced 256-byte warp load of POOLED[b, 0..127] (4 consecutive bf16 per lane)
    const long long k_off = use_pg ? page_row_bf16(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI;
    const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(POOLED + k_off + 4 * lane));
    const float k0 = __uint_as_float(kraw.x << 16);
    const float k1 = __uint_as_float(kraw.x & 0xFFFF0000u);
    const float k2 = __uint_as_float(kraw.y << 16);
    const float k3 = __uint_as_float(kraw.y & 0xFFFF0000u);
    const float scale = __fsqrt_rn(static_cast<float>(DI));
    for (int r = 0; r < rows; ++r) {
        const int complete = (pos0 + r + 1) / RATIO;
        if (complete <= TOP || b >= complete) continue;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                IQ + (static_cast<long long>(r) * 4 + h) * DI + 4 * lane));
            float part = 0.0f;
            part = __fmaf_rn(k0, __uint_as_float(qraw.x << 16), part);
            part = __fmaf_rn(k1, __uint_as_float(qraw.x & 0xFFFF0000u), part);
            part = __fmaf_rn(k2, __uint_as_float(qraw.y << 16), part);
            part = __fmaf_rn(k3, __uint_as_float(qraw.y & 0xFFFF0000u), part);
            // Exact warp_sum tree order matching qsa_tile::scores
            float s = part;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
            total = __fadd_rn(total, fmaxf(s, 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}

// Multi-lane table accessors matching flashnext_attn_lanes.cuh (fn_lanes::MAX = 32).
namespace lanes {
constexpr int MAX = 32;
__device__ __forceinline__ const int* shift(const int* LI, int l) { return LI + l; }
__device__ __forceinline__ int lane_of(const int* LI, int r) { return LI[4 * MAX + r]; }
__device__ __forceinline__ unsigned char* at_u8(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<unsigned char*>(LP[4 * l + k]);
}
__device__ __forceinline__ __nv_bfloat16* at_bf16(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<__nv_bfloat16*>(LP[4 * l + k]);
}
}  // namespace lanes

}  // namespace thor_kv4

// ---- Exported C kernels (thor_lane.fatbin) ----
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_prep(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0, const float* __restrict__ QW,
                     const float* __restrict__ KW, const float* __restrict__ IW, const float* __restrict__ INV,
                     __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC, unsigned char* __restrict__ VC,
                     __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int R, int PW,
                     int NQ, int NKV, int NI, int IHD, int HALF) {
    thor_kv4::prep_vec_body<false>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, R, PW, NQ, NKV, NI, IHD, HALF,
                                   thor_kv4::Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_prep_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                           const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                           const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                           unsigned char* __restrict__ KC, unsigned char* __restrict__ VC,
                           __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int R, int PW,
                           int NQ, int NKV, int NI, int IHD, int HALF, thor_kv4::Pg pg) {
    thor_kv4::prep_vec_body<true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, R, PW, NQ, NKV, NI, IHD, HALF,
                                  pg);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_prep_media(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                           const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                           const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                           unsigned char* __restrict__ KC, unsigned char* __restrict__ VC,
                           __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,
                           int NKV, int NI, int IHD, int HALF, const int* rope3, int n, int delta) {
    thor_kv4::prep_256_body<false>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF,
                                   rope3, n, delta, thor_kv4::Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_prep_media_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                 const float* __restrict__ QW, const float* __restrict__ KW,
                                 const float* __restrict__ IW, const float* __restrict__ INV,
                                 __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                 unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                 __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD,
                                 int HALF, const int* rope3, int n, int delta, thor_kv4::Pg pg) {
    thor_kv4::prep_256_body<true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF,
                                  rope3, n, delta, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_prep_lanes(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                           const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                           const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                           __nv_bfloat16* __restrict__ IQ, float eps, int R, int PW, int NQ, int NKV, int NI, int IHD,
                           int HALF) {
    thor_kv4::prep_vec_body<false, true>(P, nullptr, QW, KW, IW, INV, Q, nullptr, nullptr, IQ, nullptr, eps, R, PW, NQ,
                                         NKV, NI, IHD, HALF, thor_kv4::Pg{}, LP, LI);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                       const unsigned char* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,
                       float* __restrict__ PM, float* __restrict__ PL, const int* __restrict__ IDS,
                       const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                       float SCALE, int IDW, int QSA) {
    thor_kv4::kv4_chunks_body<false, false>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW,
                                            QSA);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                             const unsigned char* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,
                             float* __restrict__ PM, float* __restrict__ PL, const int* __restrict__ IDS,
                             const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G, int CH,
                             int NCH, float SCALE, int IDW, int QSA, thor_kv4::Pg pg) {
    thor_kv4::kv4_chunks_body<false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW,
                                           QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks_lanes(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                             const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM,
                             float* __restrict__ PL, const int* __restrict__ IDS, const int* __restrict__ NKR,
                             const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,
                             int QSA) {
    const int l = thor_kv4::lanes::lane_of(LI, blockIdx.x);
    thor_kv4::kv4_chunks_body<false, false>(Q, thor_kv4::lanes::at_u8(LP, l, 0), thor_kv4::lanes::at_u8(LP, l, 1),
                                            thor_kv4::lanes::shift(LI, l), PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH,
                                            SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_fused(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                      const unsigned char* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                      const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                      int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    thor_kv4::kv4_chunks_body<true, false>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1,
                                           SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_fused_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                            const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                            float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                            const int* __restrict__ SPR, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA,
                            thor_kv4::Pg pg) {
    thor_kv4::kv4_chunks_body<true, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1,
                                          SCALE, IDW, QSA, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_rope_lut(const int* __restrict__ POS0, const float* __restrict__ INV, float* __restrict__ COS_LUT,
                     float* __restrict__ SIN_LUT, int R, int HALF) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(R) * HALF;
    if (idx >= total) return;
    const int r = (HALF == 32) ? static_cast<int>(idx >> 5) : static_cast<int>(idx / HALF);
    const int i = (HALF == 32) ? static_cast<int>(idx & 31) : static_cast<int>(idx % HALF);
    const int pos = __ldg(POS0) + r;
    const double ang = static_cast<double>(__fmul_rn(static_cast<float>(pos), __ldg(INV + i)));
    const double q = rint(ang * 0.15915494309189533577);
    const float rem = static_cast<float>(fma(-q, 6.2831853071795864769, ang));
    float sv, cv;
    __sincosf(rem, &sv, &cv);
    COS_LUT[idx] = cv;
    SIN_LUT[idx] = sv;
}

// V16.6-B2: Multimodal interleaved 3-axis M-RoPE [11, 11, 10] chunk LUT (`TF_THOR_V166_MEDIA_KV4_LUT=1`).
// Bit-exact with `thor_kv4::media_pos` + `thor_kv4::rope`; feeds unmodified `tf_thor_kv4_prep_lut[_paged]`.
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_rope_lut_media(const int* __restrict__ POS0, const float* __restrict__ INV, float* __restrict__ COS_LUT,
                           float* __restrict__ SIN_LUT, int R, int HALF, const int* __restrict__ rope3, int n,
                           int delta) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(R) * HALF;
    if (idx >= total) return;
    const int r = (HALF == 32) ? static_cast<int>(idx >> 5) : static_cast<int>(idx / HALF);
    const int i = (HALF == 32) ? static_cast<int>(idx & 31) : static_cast<int>(idx % HALF);
    const int pos = __ldg(POS0) + r;
    int mpos = pos;
    if (rope3) {
        const int axis = static_cast<int>(static_cast<unsigned int>(i) % 3u);
        mpos = (pos < n) ? __ldg(rope3 + static_cast<long long>(axis) * n + pos) : (pos + delta);
    }
    const double ang = static_cast<double>(__fmul_rn(static_cast<float>(mpos), __ldg(INV + i)));
    const double q = rint(ang * 0.15915494309189533577);
    const float rem = static_cast<float>(fma(-q, 6.2831853071795864769, ang));
    float sv, cv;
    __sincosf(rem, &sv, &cv);
    COS_LUT[idx] = cv;
    SIN_LUT[idx] = sv;
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_prep_lut(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                         const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                         const float* __restrict__ COS_LUT, const float* __restrict__ SIN_LUT,
                         __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ Q_FP8, float* __restrict__ Q_SC,
                         unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, void* __restrict__ K_HK,
                         float* __restrict__ K_SC_HK, void* __restrict__ V_HK, float* __restrict__ V_SC_HK,
                         __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int R, int PW,
                         int NQ, int NKV, int NI, int IHD, int HALF, int hk_mode, int hk_stride_toks) {
    thor_kv4::prep_lut_body<false>(P, POS0, QW, KW, IW, COS_LUT, SIN_LUT, Q, Q_FP8, Q_SC, KC, VC, K_HK, K_SC_HK, V_HK,
                                   V_SC_HK, IQ, IKC, eps, R, PW, NQ, NKV, NI, IHD, HALF, hk_mode, hk_stride_toks,
                                   thor_kv4::Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_prep_lut_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                               const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                               const float* __restrict__ COS_LUT, const float* __restrict__ SIN_LUT,
                               __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ Q_FP8,
                               float* __restrict__ Q_SC, unsigned char* __restrict__ KC, unsigned char* __restrict__ VC,
                               void* __restrict__ K_HK, float* __restrict__ K_SC_HK, void* __restrict__ V_HK,
                               float* __restrict__ V_SC_HK, __nv_bfloat16* __restrict__ IQ,
                               __nv_bfloat16* __restrict__ IKC, float eps, int R, int PW, int NQ, int NKV, int NI,
                               int IHD, int HALF, int hk_mode, int hk_stride_toks, thor_kv4::Pg pg) {
    thor_kv4::prep_lut_body<true>(P, POS0, QW, KW, IW, COS_LUT, SIN_LUT, Q, Q_FP8, Q_SC, KC, VC, K_HK, K_SC_HK, V_HK,
                                  V_SC_HK, IQ, IKC, eps, R, PW, NQ, NKV, NI, IHD, HALF, hk_mode, hk_stride_toks, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_scores_dec(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                           const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    thor_kv4::qsa_scores_dec_body<false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_scores_dec_paged(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                 const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP,
                                 int rows, thor_kv4::Pg pg) {
    thor_kv4::qsa_scores_dec_body<true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}
