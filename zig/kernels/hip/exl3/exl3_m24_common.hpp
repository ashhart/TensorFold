#pragma once

// Shared EXL3 mul1 trellis decode, Hadamard transform, vectorized I/O, and gfx12 FP16 WMMA helpers.

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace tf {
namespace exl3 {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr float kHadScale = 0.08838834764831845f;  // 1 / sqrt(128), matching exl3.hip and CUDA HAD_SCALE
// Exact power-of-2 mul1 FP8 scale: all 65536 mul1 states in [-3.453, +3.348] map to [-442.0, +428.5] (normal E4M3FN).
constexpr float kFp8WScale = 128.0f;
constexpr float kFp8InvWScale = 1.0f / 128.0f;
constexpr float kMul1Fp8Scale = 0.8662109375f;     // 128 * fp16(0x1EEE), exact in fp32
constexpr float kMul1Fp8BiasAdj = -7266746.0f;     // 128*(1024*s+b) - 2^23*(128*s), exact in fp32
constexpr float kFp8Max = 448.0f;                  // OCP FP8 E4M3FN max finite value
constexpr float kFp8MinScale = 1e-12f;             // Lower floor preventing ratio overflow across 128-K blocks

// Prevents the compiler from folding fp32 multiply into fp16 rounding (keeps two roundings, matching exl3.hip).
__device__ __forceinline__ float opaque(float x) {
    asm volatile("" : "+v"(x));
    return x;
}

// Global address-space cast so global loads stay distinct from LDS operations.
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

// Promotes a block-uniform value or device pointer to SGPRs so LLVM keeps scalar addresses out of VGPRs.
__device__ __forceinline__ int uniform_i32(int v) { return __builtin_amdgcn_readfirstlane(v); }

template <typename T>
__device__ __forceinline__ const T* uniform_ptr(const T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    return reinterpret_cast<const T*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}

// Local-only workgroup barrier: orders LDS while keeping L0 cache intact (matches wmma12_step.hpp).
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Round-to-nearest-even BF16 bit pattern (NaN -> 0x7fc0), matching act.hip and CUDA exl3_plan.cuh.
__device__ __forceinline__ uint16_t bf16_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return (v != v) ? static_cast<uint16_t>(0x7fc0u)
                    : static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
}

__device__ __forceinline__ float bf16r(float v) {
    return __uint_as_float(static_cast<uint32_t>(bf16_bits(v)) << 16);
}

// Vectorized load of 4 elements from fp32 (kind 0), fp16 (kind 1), or bf16 (kind 2) into float[4].
__device__ __forceinline__ void load4(const void* ptr, int kind, long long idx, float (&v)[4]) {
    if (kind == 0) {
        const f32x4 u = *gl(reinterpret_cast<const f32x4*>(static_cast<const float*>(ptr) + idx));
        v[0] = u[0]; v[1] = u[1]; v[2] = u[2]; v[3] = u[3];
    } else if (kind == 1) {
        const h4 u = *gl(reinterpret_cast<const h4*>(static_cast<const _Float16*>(ptr) + idx));
        v[0] = static_cast<float>(u[0]); v[1] = static_cast<float>(u[1]);
        v[2] = static_cast<float>(u[2]); v[3] = static_cast<float>(u[3]);
    } else {
        const u32x2 u = *gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(ptr) + idx));
        v[0] = __uint_as_float((u[0] & 0xffffu) << 16);
        v[1] = __uint_as_float(u[0] & 0xffff0000u);
        v[2] = __uint_as_float((u[1] & 0xffffu) << 16);
        v[3] = __uint_as_float(u[1] & 0xffff0000u);
    }
}

// Vectorized load of 4 fp16 scales into float[4].
__device__ __forceinline__ void load4_f16(const __half* ptr, long long idx, float (&v)[4]) {
    const h4 u = *gl(reinterpret_cast<const h4*>(ptr + idx));
    v[0] = static_cast<float>(u[0]); v[1] = static_cast<float>(u[1]);
    v[2] = static_cast<float>(u[2]); v[3] = static_cast<float>(u[3]);
}

// Vectorized store of 4 fp16 values (after opaque rounding).
__device__ __forceinline__ void store4_f16(__half* ptr, long long idx, const float (&v)[4]) {
    const h4 o = {static_cast<_Float16>(__float2half_rn(opaque(v[0]))),
                  static_cast<_Float16>(__float2half_rn(opaque(v[1]))),
                  static_cast<_Float16>(__float2half_rn(opaque(v[2]))),
                  static_cast<_Float16>(__float2half_rn(opaque(v[3])))};
    *reinterpret_cast<h4*>(ptr + idx) = o;
}

// Vectorized store of 4 outputs in fp32 (kind 0), fp16 (kind 1), or bf16 (kind 2).
__device__ __forceinline__ void store4_out(void* ptr, int kind, long long idx, const float (&v)[4]) {
    if (kind == 0) {
        *reinterpret_cast<f32x4*>(static_cast<float*>(ptr) + idx) = f32x4{v[0], v[1], v[2], v[3]};
    } else if (kind == 1) {
        const h4 o = {static_cast<_Float16>(__float2half_rn(v[0])), static_cast<_Float16>(__float2half_rn(v[1])),
                      static_cast<_Float16>(__float2half_rn(v[2])), static_cast<_Float16>(__float2half_rn(v[3]))};
        *reinterpret_cast<h4*>(static_cast<_Float16*>(ptr) + idx) = o;
    } else {
        const uint32_t lo = static_cast<uint32_t>(bf16_bits(v[0])) | (static_cast<uint32_t>(bf16_bits(v[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(bf16_bits(v[2])) | (static_cast<uint32_t>(bf16_bits(v[3])) << 16);
        *reinterpret_cast<u32x2*>(static_cast<uint16_t*>(ptr) + idx) = u32x2{lo, hi};
    }
}

// Unscaled 128-point Walsh-Hadamard transform (4 values/lane, exact butterfly order; DPP/permlane on gfx11/gfx12).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#if defined(__GFX11__) || defined(__GFX12__)
    auto bfly = [&](int mask, auto xchg) {
        const bool neg = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __uint_as_float(xchg(__float_as_uint(v[j])));
            v[j] = neg ? (o - v[j]) : (v[j] + o);
        }
    };
    bfly(1, [](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    bfly(2, [](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    bfly(4, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    bfly(8, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    bfly(16, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
#else
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
#endif
}

// Wave-wide max/sum using 1-cycle DPP + permlane on gfx11/gfx12 (0 ds_bpermute / 0 s_wait_dscnt).
__device__ __forceinline__ float wave_max_f32(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) { v = fmaxf(v, __uint_as_float(xchg(__float_as_uint(v)))); };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor(v, m, 32));
#endif
    return v;
}

__device__ __forceinline__ int wave_sum_i32(int v) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) { v += static_cast<int>(xchg(static_cast<uint32_t>(v))); };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m, 32);
#endif
    return v;
}

__device__ __forceinline__ float wave_sum_f32(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m, 32);
#endif
    return v;
}

// Wave-32 inclusive prefix sum using DPP row_shr + readlane on gfx11/gfx12 (0 ds_bpermute).
__device__ __forceinline__ int wave_incl_scan_i32(int v, int lane) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int r = lane & 15;
    int d = __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, false);
    if (r >= 1) v += d;
    d = __builtin_amdgcn_mov_dpp(v, 0x112, 0xf, 0xf, false);
    if (r >= 2) v += d;
    d = __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, false);
    if (r >= 4) v += d;
    d = __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, false);
    if (r >= 8) v += d;
    const int lo_tot = __builtin_amdgcn_readlane(v, 15);
    if (lane >= 16) v += lo_tot;
#else
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int prev = __shfl_up(v, o, 32);
        if (lane >= o) v += prev;
    }
#endif
    return v;
}

__device__ __forceinline__ float wave_reduce_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

// Software OCP FP8 E4M3FN conversion (fallback off gfx12; gfx12 uses hardware v_cvt_pk_fp8_f32).
__device__ __forceinline__ uint8_t f32_to_fp8_sw(float v) {
    if (v != v) return 0x7fu;
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    const float a = fabsf(v);
    if (a >= kFp8Max) return sign | 0x7eu;
    if (a < 0.015625f) {
        const int q = static_cast<int>(rintf(a * 512.0f));
        return sign | static_cast<uint8_t>(q > 7 ? 7 : q);
    }
    const uint32_t u = __float_as_uint(a);
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
    const uint32_t frac = u & 0x7fffffu;
    uint32_t m = frac >> 20;
    const uint32_t rem = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) m += 1u;
    int e = exp + 7;
    if (m >= 8u) {
        m = 0u;
        e += 1;
    }
    if (e > 15 || (e == 15 && m >= 7u)) return sign | 0x7eu;
    return sign | static_cast<uint8_t>((e << 3) | m);
}

// Packs 4 floats scaled by `inv` into 4 OCP FP8 E4M3FN bytes.
__device__ __forceinline__ uint32_t pack4_fp8(float v0, float v1, float v2, float v3, float inv) {
    const float q0 = fminf(kFp8Max, fmaxf(-kFp8Max, v0 * inv));
    const float q1 = fminf(kFp8Max, fmaxf(-kFp8Max, v1 * inv));
    const float q2 = fminf(kFp8Max, fmaxf(-kFp8Max, v2 * inv));
    const float q3 = fminf(kFp8Max, fmaxf(-kFp8Max, v3 * inv));
#if TF_DEVICE_WMMA_GFX12
    const uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(q2, q3, p, true);
#else
    return static_cast<uint32_t>(f32_to_fp8_sw(q0)) | (static_cast<uint32_t>(f32_to_fp8_sw(q1)) << 8) |
           (static_cast<uint32_t>(f32_to_fp8_sw(q2)) << 16) | (static_cast<uint32_t>(f32_to_fp8_sw(q3)) << 24);
#endif
}

// Wave-wide per-128-element dynamic FP8 E4M3FN quant + coalesced store (4 elems/lane; xa_blk layout [nb_k, M]).
__device__ __forceinline__ void store4_fp8_blk128(uint8_t* xh_fp8, float* xa_blk, long long row_at,
                                                  long long sc_at, const float (&o4)[4], int lane) {
    float amax = fmaxf(fmaxf(fabsf(o4[0]), fabsf(o4[1])), fmaxf(fabsf(o4[2]), fabsf(o4[3])));
    amax = wave_reduce_max(amax);
    const float sc = fmaxf(amax * (1.0f / kFp8Max), kFp8MinScale);
    const float inv = amax > 0.0f ? (1.0f / sc) : 0.0f;
    *reinterpret_cast<uint32_t*>(xh_fp8 + row_at) = pack4_fp8(o4[0], o4[1], o4[2], o4[3], inv);
    if (lane == 0) xa_blk[sc_at] = sc;
}


__device__ __forceinline__ float dot2_f16(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}

__device__ __forceinline__ float partner16(float x) {
#if TF_WAVE == 32
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
#else
    return __shfl_xor(x, 16, 32);
#endif
}


#if TF_DEVICE_WMMA_GFX12
template <int LDA>
__device__ __forceinline__ f16x8 load_a_16x16(const _Float16* a_lds, int a_row0, int k_off, int lane) {
    const int h = lane >> 4;
    const int r = a_row0 + (lane & 15);
    return *reinterpret_cast<const f16x8*>(a_lds + r * LDA + k_off + 8 * h);
}

// Branchless pipelined gfx12 WMMA chunk over M-tiles [I0, I0 + N) with pre-decoded b0/b1.
template <int LDA, int I0, int N>
__device__ __forceinline__ void mma_chunk_gfx12(const _Float16* xs, int k_off, f16x8 b0, f16x8 b1, f32x8 (*acc)[2],
                                                int lane, f16x8 a_first) {
    f16x8 a_cur = a_first;
#pragma unroll
    for (int i = 0; i + 1 < N; ++i) {
        const f16x8 a_nxt = load_a_16x16<LDA>(xs, 16 * (I0 + i + 1), k_off, lane);
        acc[I0 + i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_cur, b0, acc[I0 + i][0]);
        acc[I0 + i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_cur, b1, acc[I0 + i][1]);
        a_cur = a_nxt;
    }
    acc[I0 + N - 1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_cur, b0, acc[I0 + N - 1][0]);
    acc[I0 + N - 1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_cur, b1, acc[I0 + N - 1][1]);
}

#endif

template <int LDA>
__device__ __forceinline__ void mma_pair_16x16x16(const _Float16* a_lds, int a_row0, int k_off, f16x8 b0, f16x8 b1,
                                                  f32x8& acc0, f32x8& acc1, int lane) {
    const int h = lane >> 4;
#if TF_DEVICE_WMMA_GFX12
    const int r = a_row0 + (lane & 15);
    const f16x8 a_frag = *reinterpret_cast<const f16x8*>(a_lds + r * LDA + k_off + 8 * h);
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b0, acc0);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b1, acc1);
#else
    const u32x4 bv0 = __builtin_bit_cast(u32x4, b0);
    const u32x4 bv1 = __builtin_bit_cast(u32x4, b1);
    float o0[8], o1[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const u32x4 x0 = *reinterpret_cast<const u32x4*>(a_lds + (a_row0 + e) * LDA + k_off + 8 * h);
        const u32x4 x1 = *reinterpret_cast<const u32x4*>(a_lds + (a_row0 + 8 + e) * LDA + k_off + 8 * h);
        float d00 = dot2_f16(x0[0], bv0[0], 0.f);
        d00 = dot2_f16(x0[1], bv0[1], d00);
        d00 = dot2_f16(x0[2], bv0[2], d00);
        d00 = dot2_f16(x0[3], bv0[3], d00);
        float d01 = dot2_f16(x1[0], bv0[0], 0.f);
        d01 = dot2_f16(x1[1], bv0[1], d01);
        d01 = dot2_f16(x1[2], bv0[2], d01);
        d01 = dot2_f16(x1[3], bv0[3], d01);
        const float s00 = d00 + partner16(d00);
        const float s01 = d01 + partner16(d01);
        o0[e] = acc0[e] + (h ? s01 : s00);

        float d10 = dot2_f16(x0[0], bv1[0], 0.f);
        d10 = dot2_f16(x0[1], bv1[1], d10);
        d10 = dot2_f16(x0[2], bv1[2], d10);
        d10 = dot2_f16(x0[3], bv1[3], d10);
        float d11 = dot2_f16(x1[0], bv1[0], 0.f);
        d11 = dot2_f16(x1[1], bv1[1], d11);
        d11 = dot2_f16(x1[2], bv1[2], d11);
        d11 = dot2_f16(x1[3], bv1[3], d11);
        const float s10 = d10 + partner16(d10);
        const float s11 = d11 + partner16(d11);
        o1[e] = acc1[e] + (h ? s11 : s10);
        __builtin_amdgcn_sched_barrier(0);
    }
    acc0 = (f32x8){o0[0], o0[1], o0[2], o0[3], o0[4], o0[5], o0[6], o0[7]};
    acc1 = (f32x8){o1[0], o1[1], o1[2], o1[3], o1[4], o1[5], o1[6], o1[7]};
#endif
}

// SwiGLU activation: 0=CUDA bf16, 1=fp32, 2=bf16-rounded act, 3=fp16-rounded act (matching tf_moe_act<__half>).
__device__ __forceinline__ float swiglu_act(float g, float u, float limit, int act_mode) {
    if (act_mode == 0) {
        g = bf16r(g);
        u = bf16r(u);
    }
    if (limit > 0.f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    float silu = g / (1.f + expf(-g));
    if (act_mode == 0) return bf16r(bf16r(silu) * u);
    const float prod = silu * u;
    if (act_mode == 2) return bf16r(prod);
    if (act_mode == 3) return static_cast<float>(__float2half_rn(prod));
    return prod;
}


typedef int i32x8 __attribute__((ext_vector_type(8)));

constexpr float kMul1Scale = 0.00676727294921875f;  // fp16 0x1eee
constexpr float kW8Scale = 4.0f * kMul1Scale;       // 0.027069091796875f
constexpr int kDenBM = 256;
constexpr int kDenLDE = 128 + 4;
constexpr int kDenBand = 4;
constexpr int kW8BM = 256;
constexpr int kW8MT = 16;
constexpr int kW8MoeBM = 256;
constexpr int kW8MoeMT = 16;
constexpr int kW8EpiRows = 16;
constexpr int kW8LDE = 128 + 4;
constexpr int kW8Band = 4;
constexpr int kW8MaxGroup = 4;
constexpr int kPtwGroupM = 8;
constexpr float kW8AccScale = 65536.0f;
constexpr float kW8AccInv = 1.0f / 65536.0f;
constexpr float kW8AccClamp = 1.0e17f;
constexpr float kW8FastLim8 = 268435440.0f;
constexpr uint32_t kW8OvfCap = 262144u;

__device__ __forceinline__ int x8_off32(int r, int u) { return r * 32 + 8 * (u ^ ((r >> 2) & 3)); }
__device__ __forceinline__ int i8c_a_off(int r, int h) { return r * 32 + 16 * (h ^ ((r >> 3) & 1)); }

__device__ __forceinline__ u32x4 swap_halves(u32x4 v, bool swap) {
    return swap ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

__device__ __forceinline__ void store_x32_swiz(int8_t* xs, int r, int xc, u32x4 v) {
    const int dst_c = xc ^ ((r >> 3) & 1);
    *reinterpret_cast<u32x4*>(xs + r * 32 + 16 * dst_c) = swap_halves(v, ((r >> 2) & 1) != 0);
}

__device__ __forceinline__ uint32_t quant4_i8(const float (&s)[4], float inv, int& qsum) {
    const int q0 = __float2int_rn(s[0] * inv);
    const int q1 = __float2int_rn(s[1] * inv);
    const int q2 = __float2int_rn(s[2] * inv);
    const int q3 = __float2int_rn(s[3] * inv);
    qsum += (q0 + q1) + (q2 + q3);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ void band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = (b / (kDenBand * cols)) * kDenBand;
    const int in_band = b - first * cols;
    const int height = min(kDenBand, rows - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

__device__ __forceinline__ void w8_band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = (b / (kW8Band * cols)) * kW8Band;
    const int in_band = b - first * cols;
    const int height = min(kW8Band, rows - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

__device__ __forceinline__ void ptw1_band_tile(int& bx, int& by) {
    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    if (m_tiles <= 1 || n_tiles <= 1) {
        bx = static_cast<int>(blockIdx.x);
        by = static_cast<int>(blockIdx.y);
        return;
    }
    const int linear = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
    const int group_size = kPtwGroupM * n_tiles;
    const int group_id = linear / group_size;
    const int first_m = group_id * kPtwGroupM;
    const int group_m = min(kPtwGroupM, m_tiles - first_m);
    const int in_group = linear - group_id * group_size;
    by = first_m + (in_group % group_m);
    bx = in_group / group_m;
}

__device__ __forceinline__ void ptw1_store4_nt(void* dst, int kind, long long off, const float (&o)[4]) {
    if (kind == 2) {
        const uint32_t lo = static_cast<uint32_t>(bf16_bits(o[0])) | (static_cast<uint32_t>(bf16_bits(o[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(bf16_bits(o[2])) | (static_cast<uint32_t>(bf16_bits(o[3])) << 16);
        __builtin_nontemporal_store(u32x2{lo, hi}, reinterpret_cast<u32x2*>(static_cast<uint16_t*>(dst) + off));
    } else {
        store4_out(dst, kind, off, o);
    }
}

}  // namespace exl3
}  // namespace tf
