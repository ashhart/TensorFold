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

// Unscaled 128-point Walsh-Hadamard transform, 4 values per lane (4 * lane + 0..3), exact butterfly order. On gfx11/gfx12 uses 1-cycle VALU DPP/permlane instructions (0 ds_bpermute / 0 s_wait_dscnt, bit-exact).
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

// E(p): one past the last stream bit of value p's 16-bit window (exl3_format.zig streamEnds).
template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

// Compact per-lane bit-window descriptor (1-2 VGPRs) for decoding a 16x16 trellis tile in gfx12 B-fragment layout.
template <int K2>
struct CompactWin {
    static constexpr int TW = 4 * K2;
    static constexpr int RING = 128 * K2;
    static constexpr int D = stream_end<K2>(1) - stream_end<K2>(0);
    int s0;
    int sh0;

    __device__ __forceinline__ explicit CompactWin(int lane) {
        const int c = lane & 15, h = lane >> 4;
        const int p0 = 32 * (c & 7) + 4 * (c >> 3) + 2 * h;
        s0 = (stream_end<K2>(p0) - 16 + RING) % RING;
        sh0 = (32 - (s0 & 31)) & 31;
    }
};

// Two consecutive mul1 codebook weights from 32 stream bits: fp16(0x6400 + bytesum(s * 0x83DCD12D)) fused.
template <int D>
__device__ __forceinline__ uint32_t decode_pair(uint32_t u) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t s0 = __builtin_amdgcn_sad_u8(w0 * 0x83DCD12Du, 0u, 0x64006400u);
    const uint32_t s = __builtin_amdgcn_sad_hi_u8(w1 * 0x83DCD12Du, 0u, s0);
    h2 hv = __builtin_bit_cast(h2, s);
    hv = __builtin_elementwise_fma(hv, __builtin_bit_cast(h2, 0x1eee1eeeu), __builtin_bit_cast(h2, 0xc931c931u));
    return __builtin_bit_cast(uint32_t, hv);
}

// Decodes lane l's 8 FP16 weights of tile `tw` (col = l & 15, rows 8*(l>>4) + 0..7) directly into a gfx12 f16x8 frag.
template <int K2>
__device__ __forceinline__ f16x8 decode_tile_b(const uint32_t* tw, const CompactWin<K2>& w) {
    constexpr int TW = CompactWin<K2>::TW;
    constexpr int RING = CompactWin<K2>::RING;
    constexpr int D = CompactWin<K2>::D;
    u32x4 own;
    if constexpr (K2 == 8) {
        const int hi0 = w.s0 >> 5;
        const uint32_t r0 = tw[hi0 & 31];
        const uint32_t r1 = tw[(hi0 + 1) & 31];
        const uint32_t r2 = tw[(hi0 + 2) & 31];
        const uint32_t r3 = tw[(hi0 + 3) & 31];
        const uint32_t r4 = tw[(hi0 + 4) & 31];
        own[0] = decode_pair<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        own[1] = decode_pair<D>(__builtin_amdgcn_alignbit(r1, r2, w.sh0));
        own[2] = decode_pair<D>(__builtin_amdgcn_alignbit(r2, r3, w.sh0));
        own[3] = decode_pair<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
    } else if constexpr (K2 == 12) {
        const int hi0 = w.s0 >> 5;
        const bool hi_half = (w.s0 & 31) >= 16;
        const int sh1 = (w.sh0 + 16) & 31;
        auto wrap48 = [](int x) -> int { return x >= 48 ? x - 48 : x; };
        const uint32_t r0 = tw[hi0];
        const uint32_t r1 = tw[wrap48(hi0 + 1)];
        const uint32_t r2 = tw[wrap48(hi0 + 2)];
        const uint32_t r3 = tw[wrap48(hi0 + 3)];
        own[0] = decode_pair<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        own[1] = decode_pair<D>(__builtin_amdgcn_alignbit(hi_half ? r2 : r1, hi_half ? r3 : r2, sh1));
        const uint32_t r4 = tw[wrap48(hi0 + 4)];
        const uint32_t r5 = tw[wrap48(hi0 + 5)];
        const uint32_t r6 = tw[wrap48(hi0 + 6)];
        own[2] = decode_pair<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
        own[3] = decode_pair<D>(__builtin_amdgcn_alignbit(hi_half ? r5 : r4, hi_half ? r6 : r5, sh1));
    } else if constexpr (K2 == 16) {
        const int hi0 = w.s0 >> 5;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t a = tw[(hi0 + 2 * q) & 63];
            const uint32_t b = tw[(hi0 + 2 * q + 1) & 63];
            own[q] = decode_pair<D>(__builtin_amdgcn_alignbit(a, b, w.sh0));
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int s = w.s0 + 4 * K2 * q;
            if (s >= RING) s -= RING;
            const int o = s & 31;
            const int hi = s >> 5;
            const int next = hi + 1 == TW ? 0 : hi + 1;
            const int lo = o ? next : hi;
            const int sh = (32 - o) & 31;
            const uint32_t u = __builtin_amdgcn_alignbit(tw[hi], tw[lo], sh);
            own[q] = decode_pair<D>(u);
        }
    }
    return __builtin_bit_cast(f16x8, own);
}

__device__ __forceinline__ float dot2_f16(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}

__device__ __forceinline__ float partner16(float x) {
#if TF_WAVE == 64 || defined(__gfx942__)
    return __shfl_xor(x, 16, 32);
#else
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
#endif
}

#if TF_DEVICE_WMMA_GFX12
// Two consecutive mul1 codebook weights directly to FP8 E4M3FN (scaled by kFp8WScale = 128) via sad_u8 + fma + cvt_pk.
template <int D, bool HI>
__device__ __forceinline__ uint32_t decode_pair_fp8(uint32_t u, uint32_t prev) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const float f0 = fmaf(__uint_as_float(__builtin_amdgcn_sad_u8(w0 * 0x83DCD12Du, 0u, 0x4B000000u)), kMul1Fp8Scale,
                          kMul1Fp8BiasAdj);
    const float f1 = fmaf(__uint_as_float(__builtin_amdgcn_sad_u8(w1 * 0x83DCD12Du, 0u, 0x4B000000u)), kMul1Fp8Scale,
                          kMul1Fp8BiasAdj);
    return __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, prev, HI);
}

// Decodes lane l's 8 FP8 weights of tile `tw` (col = l & 15, rows 8*(l>>4) + 0..7) directly into a gfx12 i32x2 frag.
template <int K2>
__device__ __forceinline__ i32x2 decode_tile_b_fp8(const uint32_t* tw, const CompactWin<K2>& w) {
    constexpr int TW = CompactWin<K2>::TW;
    constexpr int RING = CompactWin<K2>::RING;
    constexpr int D = CompactWin<K2>::D;
    uint32_t b0, b1;
    if constexpr (K2 == 8) {
        const int hi0 = w.s0 >> 5;
        const uint32_t r0 = tw[hi0 & 31];
        const uint32_t r1 = tw[(hi0 + 1) & 31];
        const uint32_t r2 = tw[(hi0 + 2) & 31];
        b0 = decode_pair_fp8<D, false>(__builtin_amdgcn_alignbit(r0, r1, w.sh0), 0u);
        b0 = decode_pair_fp8<D, true>(__builtin_amdgcn_alignbit(r1, r2, w.sh0), b0);
        const uint32_t r3 = tw[(hi0 + 3) & 31];
        const uint32_t r4 = tw[(hi0 + 4) & 31];
        b1 = decode_pair_fp8<D, false>(__builtin_amdgcn_alignbit(r2, r3, w.sh0), 0u);
        b1 = decode_pair_fp8<D, true>(__builtin_amdgcn_alignbit(r3, r4, w.sh0), b1);
    } else if constexpr (K2 == 12) {
        const int hi0 = w.s0 >> 5;
        const bool hi_half = (w.s0 & 31) >= 16;
        const int sh1 = (w.sh0 + 16) & 31;
        auto wrap48 = [](int x) -> int { return x >= 48 ? x - 48 : x; };
        const uint32_t r0 = tw[hi0];
        const uint32_t r1 = tw[wrap48(hi0 + 1)];
        const uint32_t r2 = tw[wrap48(hi0 + 2)];
        const uint32_t r3 = tw[wrap48(hi0 + 3)];
        b0 = decode_pair_fp8<D, false>(__builtin_amdgcn_alignbit(r0, r1, w.sh0), 0u);
        b0 = decode_pair_fp8<D, true>(__builtin_amdgcn_alignbit(hi_half ? r2 : r1, hi_half ? r3 : r2, sh1), b0);
        const uint32_t r4 = tw[wrap48(hi0 + 4)];
        const uint32_t r5 = tw[wrap48(hi0 + 5)];
        const uint32_t r6 = tw[wrap48(hi0 + 6)];
        b1 = decode_pair_fp8<D, false>(__builtin_amdgcn_alignbit(r3, r4, w.sh0), 0u);
        b1 = decode_pair_fp8<D, true>(__builtin_amdgcn_alignbit(hi_half ? r5 : r4, hi_half ? r6 : r5, sh1), b1);
    } else if constexpr (K2 == 16) {
        const int hi0 = w.s0 >> 5;
        b0 = decode_pair_fp8<D, false>(__builtin_amdgcn_alignbit(tw[hi0 & 63], tw[(hi0 + 1) & 63], w.sh0), 0u);
        b0 = decode_pair_fp8<D, true>(__builtin_amdgcn_alignbit(tw[(hi0 + 2) & 63], tw[(hi0 + 3) & 63], w.sh0), b0);
        b1 = decode_pair_fp8<D, false>(__builtin_amdgcn_alignbit(tw[(hi0 + 4) & 63], tw[(hi0 + 5) & 63], w.sh0), 0u);
        b1 = decode_pair_fp8<D, true>(__builtin_amdgcn_alignbit(tw[(hi0 + 6) & 63], tw[(hi0 + 7) & 63], w.sh0), b1);
    } else {
        auto fetch_u = [&](int q) -> uint32_t {
            int s = w.s0 + 4 * K2 * q;
            if (s >= RING) s -= RING;
            const int o = s & 31;
            const int hi = s >> 5;
            const int next = hi + 1 == TW ? 0 : hi + 1;
            const int lo = o ? next : hi;
            const int sh = (32 - o) & 31;
            return __builtin_amdgcn_alignbit(tw[hi], tw[lo], sh);
        };
        b0 = decode_pair_fp8<D, false>(fetch_u(0), 0u);
        b0 = decode_pair_fp8<D, true>(fetch_u(1), b0);
        b1 = decode_pair_fp8<D, false>(fetch_u(2), 0u);
        b1 = decode_pair_fp8<D, true>(fetch_u(3), b1);
    }
    return i32x2{static_cast<int>(b0), static_cast<int>(b1)};
}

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

// Branchless pipelined gfx12 WMMA step: overlaps a[0] LDS load with decode(b1) and a[i+1] load with wmma(i).
template <int K2, int LDA, int MT>
__device__ __forceinline__ void mma_step_gfx12(const _Float16* xs, int k_off, const uint32_t* wt,
                                               const CompactWin<K2>& win, f32x8 (*acc)[2], int lane) {
    constexpr int TW = 4 * K2;
    const f16x8 b0 = decode_tile_b<K2>(wt, win);
    const f16x8 a0 = load_a_16x16<LDA>(xs, 0, k_off, lane);
    const f16x8 b1 = decode_tile_b<K2>(wt + TW, win);
    mma_chunk_gfx12<LDA, 0, MT>(xs, k_off, b0, b1, acc, lane, a0);
}

// MoE gfx12 WMMA step: 4-tile branchless base + uniform scalar tail for m_tiles == 5 and 6..8 (0-spill, 1 loop).
template <int K2, int LDA>
__device__ __forceinline__ void mma_moe_gfx12(const _Float16* xs, int k_off, const uint32_t* wt,
                                              const CompactWin<K2>& win, f32x8 (*acc)[2], int lane, int m_tiles) {
    if constexpr (K2 <= 10) {
        constexpr int TW = 4 * K2;
        const f16x8 b0 = decode_tile_b<K2>(wt, win);
        const f16x8 a0 = load_a_16x16<LDA>(xs, 0, k_off, lane);
        const f16x8 b1 = decode_tile_b<K2>(wt + TW, win);
        mma_chunk_gfx12<LDA, 0, 4>(xs, k_off, b0, b1, acc, lane, a0);
        if (m_tiles > 4) {
            const f16x8 a4 = load_a_16x16<LDA>(xs, 64, k_off, lane);
            mma_chunk_gfx12<LDA, 4, 1>(xs, k_off, b0, b1, acc, lane, a4);
            if (m_tiles > 5) {
                const f16x8 a5 = load_a_16x16<LDA>(xs, 80, k_off, lane);
                mma_chunk_gfx12<LDA, 5, 3>(xs, k_off, b0, b1, acc, lane, a5);
            }
        }
    } else {
        mma_step_gfx12<K2, LDA, 8>(xs, k_off, wt, win, acc, lane);
    }
}
#endif

// 16x32x16 FP16->FP32 paired tile multiply (loads A once for b0 and b1): gfx12 WMMA, or 0-spill fdot2 off gfx12.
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

}  // namespace exl3
}  // namespace tf
