// Thor (sm_110a) prompt-row dense lane: the lane matmul's packed weights (qmmf.zig's MXFP8 and BF16 modes) back to
// row-major bf16 [n, k], exactly, so prompt passes multiply them on cuBLASLt's tcgen05 kernels (thor_lane.zig).
// MXFP8: an e4m3 code times its UE8M0 group-32 scale (a power of two) has at most four significant bits, so the bf16
// value is the exact product. On sm_110a: native hardware cvt.rn.bf16x2.e4m3x2 + mul.rn.bf16x2 + 4-shuffle warp
// transpose -> one coalesced 128-bit store per thread (8 consecutive threads = 128-byte cache line).
// BF16: the packed words are the checkpoint's own bits, only moved.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/rht4.cuh"
#include "common/rht4_epi.cuh"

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

// Re-export canonical 0-spill epilogue primitives from common/rht4_epi.cuh (single source of truth across F1/F2/F3).
using rht4_epi::blk8_bf16_absmax;
using rht4_epi::cvt_e2m1x2_f32;
using rht4_epi::cvt_e4m3_byte;
using rht4_epi::e4m3_byte_to_f32;
using rht4_epi::W4_INV_E4M3;

__device__ __forceinline__ size_t sf_swizzle_off(long long row, int col, int cp) {
    return rht4_epi::sf_swizzle_128x4(row, col, cp);
}

__device__ __forceinline__ uint16_t f2_to_e4m3x2(float a, float b) {
    return rht4_epi::cvt_e4m3x2_f32(a, b);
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

// Bit-exact match to flashnext_hc.cu::fn_shared_swiglu_vec (`bf16(silu(gate) * up)` with IEEE-exact boundary guard).
__device__ __forceinline__ float rbf_silu_fast(float x) {
    const float e = __expf(-x);
    const float s = __fdividef(x, __fadd_rn(1.0f, e));
    const int low = static_cast<int>(__float_as_uint(s) & 0xFFFFu);
    if (!(fabsf(x) <= 16.0f) || abs(low - 0x8000) <= 64 || (x != x)) return tf_glue::rbf(tf_glue::tf_silu(x));
    return tf_glue::rbf(s);
}

__device__ __forceinline__ uint32_t pack_bf2_rn(float a, float b) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint4 swiglu_bf16x8(const uint4& gv, const uint4& uv) {
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t uw[4] = {uv.x, uv.y, uv.z, uv.w};
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g0 = __uint_as_float(gw[j] << 16);
        const float g1 = __uint_as_float(gw[j] & 0xFFFF0000u);
        const float u0 = __uint_as_float(uw[j] << 16);
        const float u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
        out[j] = pack_bf2_rn(__fmul_rn(rbf_silu_fast(g0), u0), __fmul_rn(rbf_silu_fast(g1), u1));
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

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
        rht4_epi::quant_block32_mxfp8_4lane_bf16x8_emit(raw, row, col, q, out_q, out_sf, k, cp, valid, mask);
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
        rht4_epi::quant_block32_mxfp8_4lane_emit(h0, row, g * 2 + 0, c, out_q, out_sf, k, cp, valid, full);
        rht4_epi::quant_block32_mxfp8_4lane_emit(h1, row, g * 2 + 1, c, out_q, out_sf, k, cp, valid, full);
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
// all 32 lanes, in-register 8-pt + 3-shuffle warp 64-pt FWHT, W4_INV_E4M3 LUT, 4B packed SF stores, 0 SMEM, 0 spills).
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
    for (long long wid = wid0; wid < total_warps; wid += wstep) {
        const long long bid = (wid << 2) + sub_blk;
        const int g = p2 ? static_cast<int>(static_cast<unsigned long long>(bid) & kmask)
                         : static_cast<int>(bid % kg);
        const long long row = p2 ? (bid >> ksh) : (bid / kg);
        const bool valid = row < m;
        const uint4 raw = valid ? ld_cs_v4(x + row * ldx + g * 64 + l8 * 8) : make_uint4(0u, 0u, 0u, 0u);
        rht4_epi::quant_block64_rht4_nvfp4_bf16x8_emit(raw, row, g, l8, act_gs, out_q, out_sf, k, cp, valid, full);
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
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int l8 = static_cast<int>(tid & 7);
        const uint32_t g4 = static_cast<uint32_t>(tid >> 3);
        const int g = p2 ? static_cast<int>(g4 & kmask) : static_cast<int>(g4 % static_cast<uint32_t>(k64));
        const long long row = p2 ? static_cast<long long>(g4 >> ksh) : static_cast<long long>(g4 / static_cast<uint32_t>(k64));
        const bool valid = row < m;
        const uint4 raw = valid ? ld_cs_v4(x + row * ldx + g * 64 + l8 * 8) : make_uint4(0u, 0u, 0u, 0u);
        rht4_epi::quant_block64_plain_nvfp4_bf16x8_emit(raw, row, g, l8, act_gs, out_q, out_sf, k, cp, valid, full);
    }
}

// V13-F1 / V15-P5 Fused Shared-Expert SwiGLU + Block-64 RHT + NVFP4 quantization (0 B SMEM, 0 spills).
// INTERLEAVED=false: separate gate/up [m, k]; INTERLEAVED=true: stitched gate_up [m, 2*k] (gate in [0..k), up in [k..2*k)).
namespace thor_lane {
template <bool INTERLEAVED = false>
__device__ __forceinline__ void shared_swiglu_rht4_nvfp4_impl(const __nv_bfloat16* __restrict__ gate,
                                                              const __nv_bfloat16* __restrict__ up,
                                                              uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                                              float act_gs, int m, int k) {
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
    for (long long wid = wid0; wid < total_warps; wid += wstep) {
        const long long bid = (wid << 2) + sub_blk;
        const int g = p2 ? static_cast<int>(static_cast<unsigned long long>(bid) & kmask)
                         : static_cast<int>(bid % kg);
        const long long row = p2 ? (bid >> ksh) : (bid / kg);
        const bool valid = row < m;
        uint4 act = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            const long long col_off = static_cast<long long>(g) * 64 + l8 * 8;
            if constexpr (INTERLEAVED) {
                const long long row_base = row * (static_cast<long long>(k) << 1) + col_off;
                act = swiglu_bf16x8(ld_cs_v4(gate + row_base), ld_cs_v4(gate + row_base + k));
            } else {
                const long long off = row * k + col_off;
                act = swiglu_bf16x8(ld_cs_v4(gate + off), ld_cs_v4(up + off));
            }
        }
        rht4_epi::quant_block64_rht4_nvfp4_bf16x8_emit(act, row, g, l8, act_gs, out_q, out_sf, k, cp, valid, full);
    }
}

template <bool INTERLEAVED = false>
__device__ __forceinline__ void shared_swiglu_fp4_nvfp4_impl(const __nv_bfloat16* __restrict__ gate,
                                                             const __nv_bfloat16* __restrict__ up,
                                                             uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                                             float act_gs, int m, int k) {
    const int k64 = k >> 6;
    const bool p2 = (k64 & (k64 - 1)) == 0;
    const int ksh = __ffs(k64) - 1;
    const unsigned kmask = static_cast<unsigned>(k64 - 1);
    const int cp = ((k >> 4) + 3) & ~3;
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k64 * 8;
    const unsigned full = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int l8 = static_cast<int>(tid & 7);
        const uint32_t g4 = static_cast<uint32_t>(tid >> 3);
        const int g = p2 ? static_cast<int>(g4 & kmask) : static_cast<int>(g4 % static_cast<uint32_t>(k64));
        const long long row = p2 ? static_cast<long long>(g4 >> ksh) : static_cast<long long>(g4 / static_cast<uint32_t>(k64));
        const bool valid = row < m;
        uint4 act = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            const long long col_off = static_cast<long long>(g) * 64 + l8 * 8;
            if constexpr (INTERLEAVED) {
                const long long row_base = row * (static_cast<long long>(k) << 1) + col_off;
                act = swiglu_bf16x8(ld_cs_v4(gate + row_base), ld_cs_v4(gate + row_base + k));
            } else {
                const long long off = row * k + col_off;
                act = swiglu_bf16x8(ld_cs_v4(gate + off), ld_cs_v4(up + off));
            }
        }
        rht4_epi::quant_block64_plain_nvfp4_bf16x8_emit(act, row, g, l8, act_gs, out_q, out_sf, k, cp, valid, full);
    }
}

template <bool INTERLEAVED = false>
__device__ __forceinline__ void shared_swiglu_mxfp8_impl(const __nv_bfloat16* __restrict__ gate,
                                                         const __nv_bfloat16* __restrict__ up,
                                                         uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                                         int m, int k) {
    const int k32 = k >> 5;
    const bool p2 = (k32 & (k32 - 1)) == 0;
    const int ksh = __ffs(k32) - 1;
    const unsigned kmask = static_cast<unsigned>(k32 - 1);
    const int cp = (k32 + 3) & ~3;
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k32 * 4;
    const unsigned full = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int q = static_cast<int>(tid & 3);
        const long long blk = tid >> 2;
        const int col = p2 ? static_cast<int>(static_cast<unsigned long long>(blk) & kmask)
                           : static_cast<int>(blk % k32);
        const long long row = p2 ? (blk >> ksh) : (blk / k32);
        const bool valid = row < m;
        uint4 act = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            const long long col_off = static_cast<long long>(col) * 32 + q * 8;
            if constexpr (INTERLEAVED) {
                const long long row_base = row * (static_cast<long long>(k) << 1) + col_off;
                act = swiglu_bf16x8(ld_cs_v4(gate + row_base), ld_cs_v4(gate + row_base + k));
            } else {
                const long long off = row * k + col_off;
                act = swiglu_bf16x8(ld_cs_v4(gate + off), ld_cs_v4(up + off));
            }
        }
        rht4_epi::quant_block32_mxfp8_4lane_bf16x8_emit(act, row, col, q, out_q, out_sf, k, cp, valid, full);
    }
}
}  // namespace thor_lane

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_shared_swiglu_rht4_nvfp4(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                     uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, float act_gs,
                                     int m, int k) {
    thor_lane::shared_swiglu_rht4_nvfp4_impl<false>(gate, up, out_q, out_sf, act_gs, m, k);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_shared_swiglu_rht4_nvfp4_gu(const __nv_bfloat16* __restrict__ gu, uint8_t* __restrict__ out_q,
                                        uint8_t* __restrict__ out_sf, float act_gs, int m, int k) {
    thor_lane::shared_swiglu_rht4_nvfp4_impl<true>(gu, nullptr, out_q, out_sf, act_gs, m, k);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_shared_swiglu_fp4_nvfp4(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, float act_gs,
                                    int m, int k) {
    thor_lane::shared_swiglu_fp4_nvfp4_impl<false>(gate, up, out_q, out_sf, act_gs, m, k);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_shared_swiglu_fp4_nvfp4_gu(const __nv_bfloat16* __restrict__ gu, uint8_t* __restrict__ out_q,
                                       uint8_t* __restrict__ out_sf, float act_gs, int m, int k) {
    thor_lane::shared_swiglu_fp4_nvfp4_impl<true>(gu, nullptr, out_q, out_sf, act_gs, m, k);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_shared_swiglu_mxfp8(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int m, int k) {
    thor_lane::shared_swiglu_mxfp8_impl<false>(gate, up, out_q, out_sf, m, k);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_shared_swiglu_mxfp8_gu(const __nv_bfloat16* __restrict__ gu, uint8_t* __restrict__ out_q,
                                   uint8_t* __restrict__ out_sf, int m, int k) {
    thor_lane::shared_swiglu_mxfp8_impl<true>(gu, nullptr, out_q, out_sf, m, k);
}


namespace thor_lane {
// V19 Load-time bit-exact row-permutation mapping for GDN 2D G=4 (`W_in_proj` 12352x2048 -> 4x3072 W_qkvz + W_ab)
// and DSA `W_qkv` split (`9856x2048` -> 4096 W_gate + 5760 W_qkv_idx). Returns -1 for zero-padded rows.
__device__ __forceinline__ int v19_split_src_row(int map_kind, int g, int r) {
    if (map_kind == 0) {
        // GDN W_qkvz[g] (N=3072, g in 0..3): [Q_g(512) | K_g(512) | V_g(1024) | Z_g(1024)]
        if (r < 512) return g * 512 + r;
        if (r < 1024) return 2048 + g * 512 + (r - 512);
        if (r < 2048) return 4096 + g * 1024 + (r - 1024);
        if (r < 3072) return 8192 + g * 1024 + (r - 2048);
        return -1;
    }
    if (map_kind == 1) {
        // GDN W_ab (real rows 0..63 = [b(32) | a(32)] from 12288..12351; rows >= 64 zero-padded)
        return (r < 64) ? (12288 + r) : -1;
    }
    if (map_kind == 2) {
        // DSA W_gate (N=4096): contiguous [GATE_0(256) | ... | GATE_15(256)] from interleaved [Q_h(256)|GATE_h(256)]
        return (r < 4096) ? ((r >> 8) * 512 + 256 + (r & 255)) : -1;
    }
    if (map_kind == 3) {
        // DSA W_qkv_idx (N=5760): [Q_0..Q_15(4096) | K(512) | V(512) | IQ(512) | IK(128)]
        if (r < 4096) return (r >> 8) * 512 + (r & 255);
        if (r < 5760) return 8192 + (r - 4096);
        return -1;
    }
    if (map_kind == 4) {
        // GDN W_qkvz_g2[g] (N=6144, g in 0..1): [Q_g(1024) | K_g(1024) | V_g(2048) | Z_g(2048)]
        if (r < 1024) return g * 1024 + r;
        if (r < 2048) return 2048 + g * 1024 + (r - 1024);
        if (r < 4096) return 4096 + g * 2048 + (r - 2048);
        if (r < 6144) return 8192 + g * 2048 + (r - 4096);
        return -1;
    }
    return -1;
}
}  // namespace thor_lane

// V19 bit-exact NVFP4 cached weight row-gather: src_q [src_n, k/2] + swizzled 128x4 UE4M3 src_sf
// -> dst_q [dst_n, k/2] + swizzled 128x4 UE4M3 dst_sf (grid.x = rp_dst = (dst_n + 127) & ~127, block.x = 256).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_gather_nvfp4(const uint8_t* __restrict__ src_q, const uint8_t* __restrict__ src_sf,
                              uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf,
                              int map_kind, int group_idx, int dst_n, int k) {
    using namespace thor_lane;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int src_row = (row < dst_n) ? v19_split_src_row(map_kind, group_idx, row) : -1;
    if (row < dst_n) {
        const int q_v4 = k >> 5;  // (k / 2) / 16
        const uint4* sq = reinterpret_cast<const uint4*>(src_q);
        uint4* dq = reinterpret_cast<uint4*>(dst_q);
        const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(q_v4);
        const size_t src_off = (src_row >= 0) ? (static_cast<size_t>(src_row) * static_cast<size_t>(q_v4)) : 0u;
        for (int i = tid; i < q_v4; i += 256) {
            dq[dst_off + i] = (src_row >= 0) ? sq[src_off + i] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int cp = ((k >> 4) + 3) & ~3;
    const int cp4 = cp >> 2;
    for (int c4 = tid; c4 < cp4; c4 += 256) {
        const uint32_t sv = (src_row >= 0)
                                ? *reinterpret_cast<const uint32_t*>(src_sf + sf_swizzle_off(src_row, c4 << 2, cp))
                                : 0u;
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_off(row, c4 << 2, cp)) = sv;
    }
}

// V19 bit-exact MXFP8 cached weight row-gather: src_q [src_n, k] + swizzled 128x4 UE8M0 src_sf
// -> dst_q [dst_n, k] + swizzled 128x4 UE8M0 dst_sf (padding scale = 127 = 2^0, code = 0).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_lane_gather_mx8(const uint8_t* __restrict__ src_q, const uint8_t* __restrict__ src_sf,
                            uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf,
                            int map_kind, int group_idx, int dst_n, int k) {
    using namespace thor_lane;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int src_row = (row < dst_n) ? v19_split_src_row(map_kind, group_idx, row) : -1;
    if (row < dst_n) {
        const int q_v4 = k >> 4;  // k / 16
        const uint4* sq = reinterpret_cast<const uint4*>(src_q);
        uint4* dq = reinterpret_cast<uint4*>(dst_q);
        const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(q_v4);
        const size_t src_off = (src_row >= 0) ? (static_cast<size_t>(src_row) * static_cast<size_t>(q_v4)) : 0u;
        for (int i = tid; i < q_v4; i += 256) {
            dq[dst_off + i] = (src_row >= 0) ? sq[src_off + i] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int cp = ((k >> 5) + 3) & ~3;
    const int cp4 = cp >> 2;
    for (int c4 = tid; c4 < cp4; c4 += 256) {
        const uint32_t sv = (src_row >= 0)
                                ? *reinterpret_cast<const uint32_t*>(src_sf + sf_swizzle_off(src_row, c4 << 2, cp))
                                : 0x7F7F7F7Fu;
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_off(row, c4 << 2, cp)) = sv;
    }
}

#include "thor_draft_head2.cuh"
#include "thor_kv_nvfp4.cuh"
#include "thor_attn_lanes64.cuh"
#include "thor_gdn_recover.cuh"

