// Thor (sm_110a) prompt-row dense lane: the lane matmul's packed weights (qmmf.zig's MXFP8 and BF16 modes) back to
// row-major bf16 [n, k], exactly, so prompt passes multiply them on cuBLASLt's tcgen05 kernels (thor_lane.zig).
// MXFP8: an e4m3 code times its UE8M0 group-32 scale (a power of two) has at most four significant bits, so the bf16
// value is the exact product. On sm_110a: native hardware cvt.rn.bf16x2.e4m3x2 + mul.rn.bf16x2 + 4-shuffle warp
// transpose -> one coalesced 128-bit store per thread (8 consecutive threads = 128-byte cache line).
// BF16: the packed words are the checkpoint's own bits, only moved.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "common/rht4.cuh"

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define TF_TL_F2FP 1
#else
#define TF_TL_F2FP 0
#endif

namespace thor_lane {

constexpr int G = 64;  // qmmf.group: inputs a packed k tile holds

// fp8.zig kin(): the k of byte `b` of `lane` inside a k32 half step.
__device__ __forceinline__ int kin(int lane, int b) {
    const int p = 16 * (b / 4) + 4 * (lane % 4) + b % 4;
    return 16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2);
}

// e4m3fn (OCP) times 2^(e - 127), exact in fp32 and in bf16; e = 255 or the NaN code give NaN.
__device__ __forceinline__ float mx(uint32_t code, uint32_t e) {
    const uint32_t ex = (code >> 3) & 0xFu, man = code & 7u;
    float v;
    if (ex == 0) v = ldexpf(static_cast<float>(man), -9);
    else if (ex == 15 && man == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf(static_cast<float>(8 + man), static_cast<int>(ex) - 10);
    if (e == 255) v = __int_as_float(0x7fc00000);
    else v = ldexpf(v, static_cast<int>(e) - 127);
    return (code & 0x80u) ? -v : v;
}

#if TF_TL_F2FP
__device__ __forceinline__ void e4m3_to_bf16x2_pair(uint32_t word, uint32_t& p0, uint32_t& p1) {
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}"
        : "=r"(p0), "=r"(p1) : "r"(word));
}

__device__ __forceinline__ uint32_t scale_bf16x2_slow(uint32_t bf2, uint32_t e) {
    if (e == 255u) return 0x7fc07fc0u;
    const int sh = static_cast<int>(e) - 127;
    const float a = ldexpf(__uint_as_float(bf2 << 16), sh);
    const float b = ldexpf(__uint_as_float(bf2 & 0xFFFF0000u), sh);
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
#endif

}  // namespace thor_lane

// codes [npad/64][k/64][8][32][2][8] (fp8.packCodes), scales [npad/64][k/64][64][2] (mxfp8.packScales) -> out [n, k].
// One thread a packed 8-byte run (one row, eight k of one half step); rows past n are padding and skipped.
extern "C" __global__ void __launch_bounds__(256) tf_thor_lane_unpack_mxfp8(const uint8_t* __restrict__ codes,
                                                                          const uint8_t* __restrict__ scales,
                                                                          __nv_bfloat16* __restrict__ out, int n, int k,
                                                                          long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int h = static_cast<int>(r & 1);
        const int lane = static_cast<int>((r >> 1) & 31);
        const int a = static_cast<int>((r >> 6) & 7);
        const long long tg = r >> 9;  // t * kg + g
        const int g = static_cast<int>(tg % kg);
        const long long t = tg / kg;
        const long long row = t * 64 + a * 8 + (lane >> 2);
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        const uint32_t e = scales[((tg * 64) + (row & 63)) * 2 + h];
#if TF_TL_F2FP
        uint32_t r0, r1, r2, r3;
        e4m3_to_bf16x2_pair(w.x, r0, r1);
        e4m3_to_bf16x2_pair(w.y, r2, r3);
        if (e >= 10u && e <= 246u) {
            const uint32_t sc2 = (e << 7) | (e << 23);
            asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(sc2));
            asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(sc2));
            asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(sc2));
            asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(sc2));
        } else {
            r0 = scale_bf16x2_slow(r0, e);
            r1 = scale_bf16x2_slow(r1, e);
            r2 = scale_bf16x2_slow(r2, e);
            r3 = scale_bf16x2_slow(r3, e);
        }
        // 4x4 transpose across q = lane & 3 (all 32 warp lanes stay active until store; codes/scales are npad-padded).
        const int q = lane & 3;
        const unsigned mask = 0xffffffffu;
        const uint32_t u0 = __shfl_xor_sync(mask, (q & 1) ? r0 : r1, 2);
        const uint32_t u2 = __shfl_xor_sync(mask, (q & 1) ? r2 : r3, 2);
        if (q & 1) { r0 = u0; r2 = u2; } else { r1 = u0; r3 = u2; }
        const uint32_t v0 = __shfl_xor_sync(mask, (q & 2) ? r0 : r2, 4);
        const uint32_t v1 = __shfl_xor_sync(mask, (q & 2) ? r1 : r3, 4);
        if (q & 2) { r0 = v0; r1 = v1; } else { r2 = v0; r3 = v1; }
        if (row < n) *reinterpret_cast<uint4*>(out + row * k + g * G + h * 32 + q * 8) = make_uint4(r0, r1, r2, r3);
#else
        if (row >= n) continue;
        __nv_bfloat16* o = out + row * k + g * G + h * 32;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t byte = ((b < 4 ? w.x : w.y) >> (8 * (b % 4))) & 0xFFu;
            o[kin(lane, b)] = __float2bfloat16_rn(mx(byte, e));
        }
#endif
    }
}

// packed [npad/64][k/64][8][4][32][4] (qmmf.packBf16) -> out [n, k]; one thread a packed 4-value run (one row).
extern "C" __global__ void __launch_bounds__(256) tf_thor_lane_unpack_bf16(const uint16_t* __restrict__ packed,
                                                                         uint16_t* __restrict__ out, int n, int k,
                                                                         long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int lane = static_cast<int>(r % 32);
        const int kt = static_cast<int>((r / 32) % 4);
        const int jj = static_cast<int>((r / 128) % 8);
        const long long tg = r / 1024;
        const long long row = (tg / kg) * 64 + jj * 8 + lane / 4;
        if (row >= n) continue;
        const uint2 w = reinterpret_cast<const uint2*>(packed)[r];
        uint16_t* o = out + row * k + (tg % kg) * G + kt * 16 + 2 * (lane % 4);
        o[0] = static_cast<uint16_t>(w.x & 0xFFFFu);  // e = 0
        o[1] = static_cast<uint16_t>(w.x >> 16);      // e = 1
        o[8] = static_cast<uint16_t>(w.y & 0xFFFFu);  // e = 2
        o[9] = static_cast<uint16_t>(w.y >> 16);      // e = 3
    }
}

namespace thor_lane {

// Swizzled 128x4 scale-factor byte offset matching cuBLASLt VEC32_UE8M0 / CUTLASS SfAtom layout.
__device__ __forceinline__ size_t sf_swizzle_off(long long row, int col, int cp) {
    return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
            ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}

__device__ __forceinline__ uint16_t f2_to_e4m3x2(float a, float b) {
#if TF_TL_F2FP
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a), "f"(b));
    return h;
#else
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
#if TF_TL_F2FP
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ float blk8_bf16_absmax(const uint4& raw) {
#if TF_TL_F2FP
    uint32_t m0, m1, m;
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m0) : "r"(raw.x & 0x7FFF7FFFu), "r"(raw.y & 0x7FFF7FFFu));
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m1) : "r"(raw.z & 0x7FFF7FFFu), "r"(raw.w & 0x7FFF7FFFu));
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m) : "r"(m0), "r"(m1));
    return fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#else
    const float a0 = fmaxf(fabsf(__uint_as_float(raw.x << 16)), fabsf(__uint_as_float(raw.x & 0xFFFF0000u)));
    const float a1 = fmaxf(fabsf(__uint_as_float(raw.y << 16)), fabsf(__uint_as_float(raw.y & 0xFFFF0000u)));
    const float a2 = fmaxf(fabsf(__uint_as_float(raw.z << 16)), fabsf(__uint_as_float(raw.z & 0xFFFF0000u)));
    const float a3 = fmaxf(fabsf(__uint_as_float(raw.w << 16)), fabsf(__uint_as_float(raw.w & 0xFFFF0000u)));
    return fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
#endif
}

__device__ __forceinline__ uint32_t cvt_e4m3_byte(float v) {
#if TF_TL_F2FP
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h) : "f"(0.0f), "f"(v));
    return static_cast<uint32_t>(h & 0xFFu);
#else
    return static_cast<uint32_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint32_t b) {
#if TF_TL_F2FP
    const uint16_t h = static_cast<uint16_t>(b & 0xFFu);
    uint32_t bf2;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(h));
    return __uint_as_float(bf2 << 16);
#else
    return tf_common::e4m3f(b & 0xFFu);
#endif
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_f32(float lo_val, float hi_val) {
#if TF_TL_F2FP
    uint32_t out;
    asm("{\n\t.reg .b8 q;\n\tcvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\tcvt.u32.u8 %0, q;\n\t}\n"
        : "=r"(out)
        : "f"(hi_val), "f"(lo_val));
    return out;
#else
    auto q1 = [](float v) -> uint32_t {
        const float a = fabsf(v);
        uint32_t c = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u : (a < 1.75f) ? 3u
                   : (a <= 2.5f) ? 4u : (a < 3.5f) ? 5u : (a <= 5.0f) ? 6u : 7u;
        return (v < 0.0f && c != 0u) ? (c | 8u) : c;
    };
    return q1(lo_val) | (q1(hi_val) << 4);
#endif
}

// Exact FP32 lookup table for (e4m3_to_f32(b) != 0 ? 4.0f / e4m3_to_f32(b) : 0.0f) for non-negative E4M3FN b in [0..127].
// Matches thor_experts_w4a4.cuh W4_INV_E4M3 bit-for-bit; eliminates MUFU.RCP and e4m3 decode on the activation quant hot path.
static __device__ __constant__ const float W4_INV_E4M3[128] = {
    0.0f,         2048.0f,       1024.0f,       682.6667f,     512.0f,        409.6f,        341.333344f,   292.571442f,
    256.0f,       227.555557f,   204.8f,        186.181824f,   170.666672f,   157.538467f,   146.285721f,   136.53334f,
    128.0f,       113.777779f,   102.4f,        93.09091f,     85.3333359f,   78.76923f,     73.14286f,     68.26667f,
    64.0f,        56.88889f,     51.2f,         46.5454559f,   42.6666679f,   39.3846169f,   36.57143f,     34.1333351f,
    32.0f,        28.4444447f,   25.6f,         23.272728f,    21.333334f,    19.6923084f,   18.2857151f,   17.0666676f,
    16.0f,        14.2222223f,   12.8f,         11.636364f,    10.666667f,    9.846154f,     9.142858f,     8.533334f,
    8.0f,         7.111111f,     6.4f,          5.818182f,     5.33333349f,   4.923077f,     4.571429f,     4.266667f,
    4.0f,         3.55555558f,   3.2f,          2.909091f,     2.66666675f,   2.46153855f,   2.28571439f,   2.13333344f,
    2.0f,         1.77777779f,   1.6f,          1.4545455f,    1.33333337f,   1.23076928f,   1.14285719f,   1.06666672f,
    1.0f,         0.8888889f,    0.8f,          0.727272749f,  0.6666667f,    0.615384638f,  0.5714286f,    0.533333361f,
    0.5f,         0.444444448f,  0.4f,          0.363636374f,  0.333333343f,  0.307692319f,  0.2857143f,    0.266666681f,
    0.25f,        0.222222224f,  0.2f,          0.181818187f,  0.166666672f,  0.15384616f,   0.142857149f,  0.13333334f,
    0.125f,       0.111111112f,  0.1f,          0.09090909f,   0.0833333358f, 0.07692308f,   0.0714285746f, 0.06666667f,
    0.0625f,      0.055555556f,  0.05f,         0.0454545468f, 0.0416666679f, 0.03846154f,   0.0357142873f, 0.0333333351f,
    0.03125f,     0.027777778f,  0.025f,        0.0227272734f, 0.020833334f,  0.01923077f,   0.0178571437f, 0.0166666675f,
    0.015625f,    0.013888889f,  0.0125f,       0.0113636367f, 0.010416667f,  0.009615385f,  0.008928572f,  0.0f,
};

// Bit-exact nibble de-interleave of one qmmf / nvfp4.packWords uint32 word (offs = {0, 8, 16, 24, 1, 9, 17, 25}):
// Input nibbles [p7 p6 p5 p4 | p3 p2 p1 p0] -> 4 packed E2M1 bytes [(p7,p3), (p6,p2), (p5,p1), (p4,p0)]
// corresponding to row-major byte offsets (0+c, 4+c, 8+c, 12+c) inside a 32-element half-step.
__device__ __forceinline__ uint32_t unpack_k32_word(uint32_t w) {
    uint32_t e = __byte_perm(w, 0u, 0x4140u);
    uint32_t o = __byte_perm(w, 0u, 0x4342u);
    e = (e | (e << 4)) & 0x0F0F0F0Fu;
    o = (o | (o << 4)) & 0x0F0F0F0Fu;
    return e | (o << 4);
}

}  // namespace thor_lane

// Repack qmmf-packed MXFP8 weights (codes + scales) into row-major E4M3 [n, k] + swizzled 128x4 UE8M0 scales
// for native Blackwell cuBLASLt block-scaled MXFP8xMXFP8 matmul (half the output bytes, zero FP dequant).
// Caller launches runs = rp(n) * k / 8 where rp(n) = (n + 127) & ~127; rows >= npad only fill scale padding (127).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_repack_mxfp8(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                              uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int n, int npad, int k,
                              long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    const int cp = ((k >> 5) + 3) & ~3;
    const unsigned mask = 0xffffffffu;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int h = static_cast<int>(r & 1);
        const int lane = static_cast<int>((r >> 1) & 31);
        const int a = static_cast<int>((r >> 6) & 7);
        const long long tg = r >> 9;
        const int g = static_cast<int>(tg % kg);
        const long long t = tg / kg;
        const long long row = t * 64 + a * 8 + (lane >> 2);
        const int q = lane & 3;
        // All 32 lanes of a warp share the same 8-row block inside tile t (npad is a multiple of 64), so warp-uniform.
        if (row >= npad) {
            if (q == 0) out_sf[sf_swizzle_off(row, g * 2 + h, cp)] = static_cast<uint8_t>(127u);
            continue;
        }
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        uint32_t p0 = w.x & 0xFFFFu, p1 = w.x >> 16;
        uint32_t p2 = w.y & 0xFFFFu, p3 = w.y >> 16;
        // 4x4 transpose across q = lane & 3 (adjacent q are 2 threads apart because h is bit 0)
        const uint32_t t0 = __shfl_xor_sync(mask, (q & 1) ? p0 : p1, 2);
        const uint32_t t2 = __shfl_xor_sync(mask, (q & 1) ? p2 : p3, 2);
        if (q & 1) { p0 = t0; p2 = t2; } else { p1 = t0; p3 = t2; }
        uint32_t w_lo = p0 | (p1 << 16);
        uint32_t w_hi = p2 | (p3 << 16);
        const uint32_t u = __shfl_xor_sync(mask, (q & 2) ? w_lo : w_hi, 4);
        if (q & 2) { w_lo = u; } else { w_hi = u; }
        if (row < n) {
            *reinterpret_cast<uint2*>(out_q + row * k + g * G + h * 32 + q * 8) = make_uint2(w_lo, w_hi);
        }
        if (q == 0) {
            const uint8_t e = (row < n) ? scales[((tg * 64) + (row & 63)) * 2 + h] : static_cast<uint8_t>(127u);
            out_sf[sf_swizzle_off(row, g * 2 + h, cp)] = e;
        }
    }
}

// Dynamic MXFP8 activation quantization: BF16 X [m, k] (stride ldx) -> row-major E4M3 [m, k] + swizzled 128x4 UE8M0.
// 4 consecutive lanes process one 32-element block (8 bf16 = 1 streaming uint4 load -> 8 e4m3 = 1 uint2 store/thread).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_quant_mxfp8(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                             uint8_t* __restrict__ out_sf, int m, int k, int ldx) {
    using namespace thor_lane;
    const int k32 = k >> 5;
    const bool p2 = (k32 & (k32 - 1)) == 0;
    const int ksh = __ffs(k32) - 1;
    const unsigned kmask = static_cast<unsigned>(k32 - 1);
    const int cp = (k32 + 3) & ~3;
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k32 * 4;
    const unsigned mask = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int q = static_cast<int>(tid & 3);
        const long long blk = tid >> 2;
        const int col = p2 ? static_cast<int>(static_cast<unsigned long long>(blk) & kmask)
                           : static_cast<int>(blk % k32);
        const long long row = p2 ? (blk >> ksh) : (blk / k32);
        const bool valid = row < m;
        const uint4 raw = valid ? ld_cs_v4(x + row * ldx + col * 32 + q * 8) : make_uint4(0u, 0u, 0u, 0u);
        float amax = blk8_bf16_absmax(raw);
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        uint32_t e = 127u;
        float inv_scale = 1.0f;
        if (valid && amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
        }
        if (valid) {
            const uint16_t p0 = f2_to_e4m3x2(__uint_as_float(raw.x << 16) * inv_scale,
                                             __uint_as_float(raw.x & 0xFFFF0000u) * inv_scale);
            const uint16_t p1 = f2_to_e4m3x2(__uint_as_float(raw.y << 16) * inv_scale,
                                             __uint_as_float(raw.y & 0xFFFF0000u) * inv_scale);
            const uint16_t p2_q = f2_to_e4m3x2(__uint_as_float(raw.z << 16) * inv_scale,
                                               __uint_as_float(raw.z & 0xFFFF0000u) * inv_scale);
            const uint16_t p3 = f2_to_e4m3x2(__uint_as_float(raw.w << 16) * inv_scale,
                                             __uint_as_float(raw.w & 0xFFFF0000u) * inv_scale);
            *reinterpret_cast<uint2*>(out_q + row * k + col * 32 + q * 8) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2_q) | (static_cast<uint32_t>(p3) << 16));
        }
        if (q == 0) out_sf[sf_swizzle_off(row, col, cp)] = static_cast<uint8_t>(e);
    }
}

// Unpack RHT-NVFP4 (codes [npad/64][k/64][8][32][2] uint32, scales [npad/64][k/64][64][4] uint8, row_scales [npad])
// with in-register 64-pt inverse RHT + 4x4 transpose -> coalesced row-major BF16 [n, k] for cuBLASLt prefill.
// runs = npad * (k / 64) * 4 (4 consecutive lanes per (row, g); every warp covers 8 rows x 64 K elements).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_unpack_rht4_bf16(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                  const float* __restrict__ row_scales, __nv_bfloat16* __restrict__ out,
                                  int n, int k, long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int lane = static_cast<int>(r & 31);
        const int c = lane & 3;
        const int a = static_cast<int>((r >> 5) & 7);
        const long long tg = r >> 8;
        const int g = static_cast<int>(tg % kg);
        const long long t = tg / kg;
        const long long row = t * 64 + a * 8 + (lane >> 2);
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(scales)[tg * 64 + (row & 63)];
        const float rs = (row < n) ? row_scales[row] : 0.0f;
        uint4 out0, out1;
        tf_rht4::unpack_inv_rht64_4lane_bf16(w, sc4, rs, g, c, out0, out1);
        if (row < n) {
            *reinterpret_cast<uint4*>(out + row * k + g * G + c * 8) = out0;
            *reinterpret_cast<uint4*>(out + row * k + g * G + 32 + c * 8) = out1;
        }
    }
}

// Repack RHT-NVFP4 with in-register 64-pt inverse RHT directly into row-major E4M3 [n, k] + swizzled 128x4 UE8M0
// for native Blackwell cuBLASLt block-scaled MXFP8xMXFP8 prefill.
// runs = rp(n) * (k / 64) * 4 where rp(n) = (n + 127) & ~127; rows >= npad only fill scale padding (127).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_repack_rht4_mx8(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                 const float* __restrict__ row_scales, uint8_t* __restrict__ out_q,
                                 uint8_t* __restrict__ out_sf, int n, int npad, int k, long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    const int cp = ((k >> 5) + 3) & ~3;
    const unsigned full = 0xffffffffu;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int lane = static_cast<int>(r & 31);
        const int c = lane & 3;
        const int a = static_cast<int>((r >> 5) & 7);
        const long long tg = r >> 8;
        const int g = static_cast<int>(tg % kg);
        const long long t = tg / kg;
        const long long row = t * 64 + a * 8 + (lane >> 2);
        // Warp-uniform check (npad is a multiple of 64; each warp spans 8 rows in one 64-row tile).
        if (row >= npad) {
            if (c == 0) {
                out_sf[sf_swizzle_off(row, g * 2 + 0, cp)] = static_cast<uint8_t>(127u);
                out_sf[sf_swizzle_off(row, g * 2 + 1, cp)] = static_cast<uint8_t>(127u);
            }
            continue;
        }
        const bool valid = row < n;
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(scales)[tg * 64 + (row & 63)];
        const float rs = valid ? row_scales[row] : 0.0f;
        float h0[8], h1[8];
        tf_rht4::unpack_inv_rht64_4lane(w, sc4, rs, g, c, h0, h1);
        auto emit_half = [&](int h, const float (&f)[8]) {
            float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                               fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(full, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(full, amax, 2));
            uint32_t e = 127u;
            float inv_scale = 1.0f;
            if (valid && amax > 0.0f) {
                const float ratio = amax * (1.0f / 448.0f);
                const uint32_t bits = __float_as_uint(ratio);
                e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
                if (e < 1u) e = 1u;
                if (e > 254u) e = 254u;
                inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
            }
            if (valid) {
                const uint16_t p0 = f2_to_e4m3x2(f[0] * inv_scale, f[1] * inv_scale);
                const uint16_t p1 = f2_to_e4m3x2(f[2] * inv_scale, f[3] * inv_scale);
                const uint16_t p2 = f2_to_e4m3x2(f[4] * inv_scale, f[5] * inv_scale);
                const uint16_t p3 = f2_to_e4m3x2(f[6] * inv_scale, f[7] * inv_scale);
                *reinterpret_cast<uint2*>(out_q + row * k + g * G + h * 32 + c * 8) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            }
            if (c == 0) out_sf[sf_swizzle_off(row, g * 2 + h, cp)] = static_cast<uint8_t>(e);
        };
        emit_half(0, h0);
        emit_half(1, h1);
    }
}

// Repack RHT-NVFP4 directly in its rotated basis (zero inverse RHT!) into row-major CUDA_R_4F_E2M1 [n, k/2] +
// 128x4 swizzled VEC16_UE4M3 scales for native sm_110a cuBLASLt NVFP4 (472.5 TF) prefill.
// inv_w_global = 1.0f / max_row_scale (so row_scales[row] * inv_w_global <= 1.0f, guaranteed no E4M3 overflow).
// runs = rp(n) * (k / 64) * 4 where rp(n) = (n + 127) & ~127.
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_repack_rht4_nvfp4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                   const float* __restrict__ row_scales, uint8_t* __restrict__ out_q,
                                   uint8_t* __restrict__ out_sf, float inv_w_global, int n, int npad, int k,
                                   long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    const int cp = ((k >> 4) + 3) & ~3;
    const unsigned full = 0xffffffffu;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int lane = static_cast<int>(r & 31);
        const int c = lane & 3;
        const int a = static_cast<int>((r >> 5) & 7);
        const long long tg = r >> 8;
        const int g = static_cast<int>(tg % kg);
        const long long t = tg / kg;
        const long long row = t * 64 + a * 8 + (lane >> 2);
        if (row >= npad) {
            out_sf[sf_swizzle_off(row, g * 4 + c, cp)] = 0u;
            continue;
        }
        const bool valid = row < n;
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(scales)[tg * 64 + (row & 63)];
        const float rs_norm = valid ? (row_scales[row] * inv_w_global) : 0.0f;
        float sc[4];
        tf_rht4::e4m3_quad_f32(sc4, sc);
        const int base_lane = lane & ~3;
        uint32_t my_w0 = 0u, my_w1 = 0u, my_sf = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float eff = sc[q] * rs_norm;
            const uint32_t sf8 = valid ? cvt_e4m3_byte(eff) : 0u;
            const float sff = e4m3_byte_to_f32(sf8);
            const float ratio = (valid && sff > 0.0f) ? __fdividef(eff, sff) : 0.0f;
            const uint32_t word = (q < 2) ? w.x : w.y;
            const int sh = (q & 1) * 8;
            const uint32_t p0 = tf_common::fp4pair(word, sh);
            const uint32_t p1 = tf_common::fp4pair(word, sh + 4);
            const uint32_t qb0 = cvt_e2m1x2_f32(__uint_as_float(p0 << 16) * ratio,
                                                __uint_as_float(p0 & 0xFFFF0000u) * ratio);
            const uint32_t qb1 = cvt_e2m1x2_f32(__uint_as_float(p1 << 16) * ratio,
                                                __uint_as_float(p1 & 0xFFFF0000u) * ratio);
            const uint32_t w0 = __shfl_sync(full, qb0, base_lane + 0) |
                                (__shfl_sync(full, qb0, base_lane + 1) << 8) |
                                (__shfl_sync(full, qb0, base_lane + 2) << 16) |
                                (__shfl_sync(full, qb0, base_lane + 3) << 24);
            const uint32_t w1 = __shfl_sync(full, qb1, base_lane + 0) |
                                (__shfl_sync(full, qb1, base_lane + 1) << 8) |
                                (__shfl_sync(full, qb1, base_lane + 2) << 16) |
                                (__shfl_sync(full, qb1, base_lane + 3) << 24);
            if (c == q) {
                my_w0 = w0;
                my_w1 = w1;
                my_sf = sf8;
            }
        }
        if (valid) {
            *reinterpret_cast<uint2*>(out_q + row * (k >> 1) + g * 32 + c * 8) = make_uint2(my_w0, my_w1);
        }
        out_sf[sf_swizzle_off(row, g * 4 + c, cp)] = static_cast<uint8_t>(my_sf);
    }
}

// Vectorized 8-lane x 8-elem fused online Block-64 forward RHT + NVFP4 quantization:
// 1 warp processes 4 consecutive 64-element blocks (512B coalesced uint4 loads -> 128B coalesced uint32 stores across
// all 32 lanes, in-register 8-pt + 3-shuffle warp 64-pt FWHT, 1-shuffle gs=16 amax, zero pack shuffles, zero 64b divs).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_quant_rht4_nvfp4(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                                  uint8_t* __restrict__ out_sf, float act_gs, int m, int k, int ldx) {
    using namespace thor_lane;
    const int kg = k >> 6;
    const bool p2 = (kg & (kg - 1)) == 0;
    const int ksh = __ffs(kg) - 1;
    const unsigned kmask = static_cast<unsigned>(kg - 1);
    const int cp = ((k >> 4) + 3) & ~3;
    const int rp = (m + 127) & ~127;
    const long long total_warps = (static_cast<long long>(rp) * kg) >> 2;
    const int lane = threadIdx.x & 31;
    const int sub_blk = lane >> 3;
    const int l8 = lane & 7;
    const long long wid0 = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5;
    const long long wstep = ((long long)gridDim.x * blockDim.x) >> 5;
    const unsigned full = 0xffffffffu;
    const float gs_div6 = act_gs * (1.0f / 6.0f);
    for (long long wid = wid0; wid < total_warps; wid += wstep) {
        const long long bid = (wid << 2) + sub_blk;
        const int g = p2 ? static_cast<int>(static_cast<unsigned long long>(bid) & kmask)
                         : static_cast<int>(bid % kg);
        const long long row = p2 ? (bid >> ksh) : (bid / kg);
        const bool valid = row < m;
        const uint4 raw = valid ? ld_cs_v4(x + row * ldx + g * 64 + l8 * 8) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t smask = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2 + (l8 >> 2))) >> ((l8 & 3) * 8);
        float v[8];
        v[0] = __uint_as_float((raw.x << 16) ^ (((smask >> 0) & 1u) << 31));
        v[1] = __uint_as_float((raw.x & 0xFFFF0000u) ^ (((smask >> 1) & 1u) << 31));
        v[2] = __uint_as_float((raw.y << 16) ^ (((smask >> 2) & 1u) << 31));
        v[3] = __uint_as_float((raw.y & 0xFFFF0000u) ^ (((smask >> 3) & 1u) << 31));
        v[4] = __uint_as_float((raw.z << 16) ^ (((smask >> 4) & 1u) << 31));
        v[5] = __uint_as_float((raw.z & 0xFFFF0000u) ^ (((smask >> 5) & 1u) << 31));
        v[6] = __uint_as_float((raw.w << 16) ^ (((smask >> 6) & 1u) << 31));
        v[7] = __uint_as_float((raw.w & 0xFFFF0000u) ^ (((smask >> 7) & 1u) << 31));
        // Local 8-pt FWHT (bits 0, 1, 2 in registers)
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float a = v[i] + v[i + 1], b = v[i] - v[i + 1];
            v[i] = a; v[i + 1] = b;
        }
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float a = v[i + j] + v[i + j + 2], b = v[i + j] - v[i + j + 2];
                v[i + j] = a; v[i + j + 2] = b;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j] + v[j + 4], b = v[j] - v[j + 4];
            v[j] = a; v[j + 4] = b;
        }
        // Cross-lane 8-pt FWHT (bits 3, 4, 5 within each 8-lane sub-block)
#pragma unroll
        for (int d = 1; d <= 4; d <<= 1) {
            const bool hi = (l8 & d) != 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float o = __shfl_xor_sync(full, v[e], d);
                v[e] = hi ? (o - v[e]) : (v[e] + o);
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] *= 0.125f;
            amax = fmaxf(amax, fabsf(v[e]));
        }
        // gs = 16 spans 2 adjacent lanes (l8 and l8 ^ 1)
        amax = fmaxf(amax, __shfl_xor_sync(full, amax, 1));
        uint32_t sf8 = valid ? cvt_e4m3_byte(amax * gs_div6) : 0u;
        if (valid && amax > 0.0f && sf8 == 0u) sf8 = 1u;
        const float sff = e4m3_byte_to_f32(sf8);
        const float mul = (valid && sff > 0.0f) ? __fdividef(act_gs, sff) : 0.0f;
        if (valid) {
            const uint32_t q0 = cvt_e2m1x2_f32(v[0] * mul, v[1] * mul);
            const uint32_t q1 = cvt_e2m1x2_f32(v[2] * mul, v[3] * mul);
            const uint32_t q2 = cvt_e2m1x2_f32(v[4] * mul, v[5] * mul);
            const uint32_t q3 = cvt_e2m1x2_f32(v[6] * mul, v[7] * mul);
            *reinterpret_cast<uint32_t*>(out_q + row * (k >> 1) + g * 32 + l8 * 4) =
                q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if ((l8 & 1) == 0) {
            out_sf[sf_swizzle_off(row, g * 4 + (l8 >> 1), cp)] = static_cast<uint8_t>(sf8);
        }
    }
}

// 100% BIT-LOSSLESS permutation of qmmf .fp4 tiles (nvfp4.packWords + nvfp4.packScales) into row-major
// CUDA_R_4F_E2M1 [n, k/2] + 128x4 swizzled VEC16_UE4M3 scales for native sm_110a cuBLASLt NVFP4 (1,035 TF ootst).
// Pure integer PRMT + 3-shuffle warp transpose (zero FP math, zero scale re-quantization, zero SMEM, zero spills).
// runs = rp(n) * (k / 64) * 4 where rp(n) = (n + 127) & ~127; rows >= npad only zero-fill scale padding.
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_repack_fp4_nvfp4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                  uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                  int n, int npad, int k, long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    const bool p2 = (kg & (kg - 1)) == 0;
    const int ksh = __ffs(kg) - 1;
    const unsigned kmask = static_cast<unsigned>(kg - 1);
    const int cp = ((k >> 4) + 3) & ~3;
    const unsigned full = 0xffffffffu;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int lane = static_cast<int>(r & 31);
        const int c = lane & 3;
        const int a = static_cast<int>((r >> 5) & 7);
        const uint32_t tg = static_cast<uint32_t>(r >> 8);
        const int g = p2 ? static_cast<int>(tg & kmask) : static_cast<int>(tg % static_cast<uint32_t>(kg));
        const long long t = p2 ? static_cast<long long>(tg >> ksh) : static_cast<long long>(tg / static_cast<uint32_t>(kg));
        const long long row = t * 64 + a * 8 + (lane >> 2);
        // Warp-uniform check (npad is a multiple of 64; each warp spans 8 rows in one 64-row tile).
        if (row >= npad) {
            if (c == 0) *reinterpret_cast<uint32_t*>(out_sf + sf_swizzle_off(row, g << 2, cp)) = 0u;
            continue;
        }
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        const uint32_t u0 = unpack_k32_word(w.x);
        const uint32_t u1 = unpack_k32_word(w.y);
        uint32_t p0 = u0 & 0xFFFFu, p1 = u0 >> 16;
        uint32_t p2_h = u1 & 0xFFFFu, p3 = u1 >> 16;
        // 4x4 byte-pair transpose across c = lane & 3 (only 3 shuffles total for 64 FP4 elements!)
        const uint32_t t0 = __shfl_xor_sync(full, (c & 1) ? p0 : p1, 1);
        const uint32_t t2 = __shfl_xor_sync(full, (c & 1) ? p2_h : p3, 1);
        if (c & 1) { p0 = t0; p2_h = t2; } else { p1 = t0; p3 = t2; }
        uint32_t lo = __byte_perm(p0, p1, 0x5140u);
        uint32_t hi = __byte_perm(p2_h, p3, 0x5140u);
        const uint32_t sw = __shfl_xor_sync(full, (c & 2) ? lo : hi, 2);
        if (c & 2) { lo = sw; } else { hi = sw; }
        const uint32_t my_w0 = __byte_perm(lo, hi, 0x5410u);
        const uint32_t my_w1 = __byte_perm(lo, hi, 0x7632u);
        if (row < n) {
            *reinterpret_cast<uint2*>(out_q + row * (k >> 1) + g * 32 + c * 8) = make_uint2(my_w0, my_w1);
        }
        if (c == 0) {
            const uint32_t sc4 = (row < n) ? reinterpret_cast<const uint32_t*>(scales)[static_cast<size_t>(tg) * 64 + (row & 63)] : 0u;
            *reinterpret_cast<uint32_t*>(out_sf + sf_swizzle_off(row, g << 2, cp)) = sc4;
        }
    }
}

// Plain (NO FWHT) vectorized dynamic NVFP4 activation quantizer:
// BF16 X [m, k] (stride ldx, k % 64 == 0) -> row-major CUDA_R_4F_E2M1 [m, k/2] + 128x4 swizzled VEC16_UE4M3 scales.
// 2 adjacent lanes process one gs=16 block (coalesced 128B uint4 loads -> coalesced 128B uint32 stores across all 32 lanes);
// uses exact __constant__ W4_INV_E4M3 LUT (zero MUFU.RCP), 4-byte packed swizzled SF stores, zero SMEM, zero spills.
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_quant_fp4_nvfp4(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                                 uint8_t* __restrict__ out_sf, float act_gs, int m, int k, int ldx) {
    using namespace thor_lane;
    const int k64 = k >> 6;
    const bool p2 = (k64 & (k64 - 1)) == 0;
    const int ksh = __ffs(k64) - 1;
    const unsigned kmask = static_cast<unsigned>(k64 - 1);
    const int cp = ((k >> 4) + 3) & ~3;
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k64 * 8;
    const unsigned full = 0xffffffffu;
    const float gs_div6 = act_gs * (1.0f / 6.0f);
    const float act_gs_ratio = act_gs * 0.25f;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int l8 = static_cast<int>(tid & 7);
        const uint32_t g4 = static_cast<uint32_t>(tid >> 3);
        const int g = p2 ? static_cast<int>(g4 & kmask) : static_cast<int>(g4 % static_cast<uint32_t>(k64));
        const long long row = p2 ? static_cast<long long>(g4 >> ksh) : static_cast<long long>(g4 / static_cast<uint32_t>(k64));
        const bool valid = row < m;
        const uint4 raw = valid ? ld_cs_v4(x + row * ldx + g * 64 + l8 * 8) : make_uint4(0u, 0u, 0u, 0u);
        float amax = blk8_bf16_absmax(raw);
        amax = fmaxf(amax, __shfl_xor_sync(full, amax, 1));
        uint32_t sf8 = valid ? cvt_e4m3_byte(amax * gs_div6) : 0u;
        if (valid && amax > 0.0f && sf8 == 0u) sf8 = 1u;
        const float mul = valid ? (W4_INV_E4M3[sf8 & 127u] * act_gs_ratio) : 0.0f;
        if (valid) {
            const uint32_t q0 = cvt_e2m1x2_f32(__uint_as_float(raw.x << 16) * mul,
                                               __uint_as_float(raw.x & 0xFFFF0000u) * mul);
            const uint32_t q1 = cvt_e2m1x2_f32(__uint_as_float(raw.y << 16) * mul,
                                               __uint_as_float(raw.y & 0xFFFF0000u) * mul);
            const uint32_t q2 = cvt_e2m1x2_f32(__uint_as_float(raw.z << 16) * mul,
                                               __uint_as_float(raw.z & 0xFFFF0000u) * mul);
            const uint32_t q3 = cvt_e2m1x2_f32(__uint_as_float(raw.w << 16) * mul,
                                               __uint_as_float(raw.w & 0xFFFF0000u) * mul);
            *reinterpret_cast<uint32_t*>(out_q + row * (k >> 1) + g * 32 + l8 * 4) =
                q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        const uint32_t s1 = __shfl_down_sync(full, sf8, 2);
        const uint32_t s2 = __shfl_down_sync(full, sf8, 4);
        const uint32_t s3 = __shfl_down_sync(full, sf8, 6);
        if (l8 == 0) {
            const uint32_t sf4 = (sf8 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
            *reinterpret_cast<uint32_t*>(out_sf + sf_swizzle_off(row, g << 2, cp)) = sf4;
        }
    }
}

#include "thor_draft_head2.cuh"
#include "thor_kv_nvfp4.cuh"
#include "thor_attn_lanes64.cuh"
#include "thor_gdn_recover.cuh"

