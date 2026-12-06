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
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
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
// 4 consecutive lanes process one 32-element block (8 bf16 = 1 uint4 load -> 8 e4m3 = 1 uint2 store per thread).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_quant_mxfp8(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                             uint8_t* __restrict__ out_sf, int m, int k, int ldx) {
    using namespace thor_lane;
    const int k32 = k >> 5;
    const int cp = (k32 + 3) & ~3;
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k32 * 4;
    const unsigned mask = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int q = static_cast<int>(tid & 3);
        const long long blk = tid >> 2;
        const int col = static_cast<int>(blk % k32);
        const long long row = blk / k32;
        const bool valid = row < m;
        const uint4 raw = valid ? *reinterpret_cast<const uint4*>(x + row * ldx + col * 32 + q * 8) : make_uint4(0u, 0u, 0u, 0u);
        float f[8];
        f[0] = __uint_as_float(raw.x << 16);        f[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        f[2] = __uint_as_float(raw.y << 16);        f[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        f[4] = __uint_as_float(raw.z << 16);        f[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        f[6] = __uint_as_float(raw.w << 16);        f[7] = __uint_as_float(raw.w & 0xFFFF0000u);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                           fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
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
            const uint16_t p0 = f2_to_e4m3x2(f[0] * inv_scale, f[1] * inv_scale);
            const uint16_t p1 = f2_to_e4m3x2(f[2] * inv_scale, f[3] * inv_scale);
            const uint16_t p2 = f2_to_e4m3x2(f[4] * inv_scale, f[5] * inv_scale);
            const uint16_t p3 = f2_to_e4m3x2(f[6] * inv_scale, f[7] * inv_scale);
            *reinterpret_cast<uint2*>(out_q + row * k + col * 32 + q * 8) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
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
// for native Blackwell cuBLASLt block-scaled MXFP8xMXFP8 prefill on wide N >= 4096 (half the weight read bandwidth!).
// runs = npad * (k / 64) * 4 (npad is already a multiple of 128 == rp(n)).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_repack_rht4_mx8(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                 const float* __restrict__ row_scales, uint8_t* __restrict__ out_q,
                                 uint8_t* __restrict__ out_sf, int n, int k, long long runs) {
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

#include "thor_draft_head2.cuh"
#include "thor_kv_nvfp4.cuh"
#include "thor_attn_lanes64.cuh"
#include "thor_gdn_recover.cuh"

