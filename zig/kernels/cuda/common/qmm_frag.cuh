// Shared device primitives: cp.async, ldmatrix (x2, x4, x4 .trans), bf16 mma, int4 and e2m1 pair decoding, swizzle.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "fp_pairs.cuh"
#include "cp_async.cuh"

namespace qmm_frag {

template <int GS, int BM, int BN, int WM, int WN, int STAGES>
struct LaneTile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;               // m16 tiles a warp
    static constexpr int NT = BN / WN / 8;                // n8 tiles a warp
    static constexpr int ROW = GS * 2;                    // bytes of one input row a group
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;                    // stage bytes: inputs,
    static constexpr int W = BN * GS / 2;                 // weights,
    static constexpr int S = BN * 2;                      // scales, biases (bf16),
    static constexpr int XS = BM * 4;                     // and input sums (fp32)
    static constexpr int STAGE = X + W + 2 * S + XS;
    static constexpr int PARTIALS = MT * NT * 4 * THREADS * 4;   // a K slice's partial, parked for the cluster sum
    static constexpr int SMEM = STAGES * STAGE > PARTIALS ? STAGES * STAGE : PARTIALS;
};

using tf_common::smem;

using tf_common::cp16;

using tf_common::cp16z;

using tf_common::cp8;

using tf_common::cp4;

using tf_common::ld_nc;

__device__ __forceinline__ void commit() { tf_common::cp_commit(); }

template <int N>
__device__ __forceinline__ void wait() { tf_common::cp_wait<N>(); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
// Exact sm_70 software implementations of ldmatrix and mma.m16n8k16 (BF16/FP16 -> FP32).
__device__ __forceinline__ void ldmatrix_sm70(uint32_t* r, unsigned a, int count) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < count) {
            const uint32_t row_addr = __shfl_sync(0xffffffffu, a, m * 8 + g);
            asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(r[m]) : "r"(row_addr + static_cast<uint32_t>(t * 4)));
        }
    }
}

__device__ __forceinline__ void ldmatrix4t_sm70(uint32_t* r, unsigned a) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t addr0 = __shfl_sync(0xffffffffu, a, m * 8 + 2 * t);
        const uint32_t addr1 = __shfl_sync(0xffffffffu, a, m * 8 + 2 * t + 1);
        uint16_t lo, hi;
        asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(lo) : "r"(addr0 + static_cast<uint32_t>(g * 2)));
        asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(hi) : "r"(addr1 + static_cast<uint32_t>(g * 2)));
        r[m] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

template <bool ZERO>
__device__ __forceinline__ void mma_bf16_sm70(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int a_base = g << 2, b0_base = t << 3, b1_base = b0_base | 4;
    float p0, p1, p2, p3, u0, u1, u2, u3;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t sa0 = __shfl_sync(0xffffffffu, a0, a_base | s);
        const uint32_t sa1 = __shfl_sync(0xffffffffu, a1, a_base | s);
        const uint32_t sa2 = __shfl_sync(0xffffffffu, a2, a_base | s);
        const uint32_t sa3 = __shfl_sync(0xffffffffu, a3, a_base | s);
        const uint32_t sb00 = __shfl_sync(0xffffffffu, b0, b0_base | s);
        const uint32_t sb01 = __shfl_sync(0xffffffffu, b1, b0_base | s);
        const uint32_t sb10 = __shfl_sync(0xffffffffu, b0, b1_base | s);
        const uint32_t sb11 = __shfl_sync(0xffffffffu, b1, b1_base | s);
        const float fa0l = __uint_as_float(sa0 << 16), fa0h = __uint_as_float(sa0 & 0xFFFF0000u);
        const float fa1l = __uint_as_float(sa1 << 16), fa1h = __uint_as_float(sa1 & 0xFFFF0000u);
        const float fa2l = __uint_as_float(sa2 << 16), fa2h = __uint_as_float(sa2 & 0xFFFF0000u);
        const float fa3l = __uint_as_float(sa3 << 16), fa3h = __uint_as_float(sa3 & 0xFFFF0000u);
        const float fb00l = __uint_as_float(sb00 << 16), fb00h = __uint_as_float(sb00 & 0xFFFF0000u);
        const float fb01l = __uint_as_float(sb01 << 16), fb01h = __uint_as_float(sb01 & 0xFFFF0000u);
        const float fb10l = __uint_as_float(sb10 << 16), fb10h = __uint_as_float(sb10 & 0xFFFF0000u);
        const float fb11l = __uint_as_float(sb11 << 16), fb11h = __uint_as_float(sb11 & 0xFFFF0000u);
        const float q0 = fmaf(fa0l, fb00l, fmaf(fa0h, fb00h, fmaf(fa2l, fb01l, __fmul_rn(fa2h, fb01h))));
        const float q1 = fmaf(fa0l, fb10l, fmaf(fa0h, fb10h, fmaf(fa2l, fb11l, __fmul_rn(fa2h, fb11h))));
        const float q2 = fmaf(fa1l, fb00l, fmaf(fa1h, fb00h, fmaf(fa3l, fb01l, __fmul_rn(fa3h, fb01h))));
        const float q3 = fmaf(fa1l, fb10l, fmaf(fa1h, fb10h, fmaf(fa3l, fb11l, __fmul_rn(fa3h, fb11h))));
        if (s == 0) {
            p0 = q0; p1 = q1; p2 = q2; p3 = q3;
        } else if (s == 1) {
            p0 = __fadd_rn(p0, q0); p1 = __fadd_rn(p1, q1); p2 = __fadd_rn(p2, q2); p3 = __fadd_rn(p3, q3);
        } else if (s == 2) {
            u0 = q0; u1 = q1; u2 = q2; u3 = q3;
        } else {
            p0 = __fadd_rn(p0, __fadd_rn(u0, q0));
            p1 = __fadd_rn(p1, __fadd_rn(u1, q1));
            p2 = __fadd_rn(p2, __fadd_rn(u2, q2));
            p3 = __fadd_rn(p3, __fadd_rn(u3, q3));
        }
    }
    if constexpr (ZERO) {
        d[0] = p0; d[1] = p1; d[2] = p2; d[3] = p3;
    } else {
        d[0] = __fadd_rn(d[0], p0);
        d[1] = __fadd_rn(d[1], p1);
        d[2] = __fadd_rn(d[2], p2);
        d[3] = __fadd_rn(d[3], p3);
    }
}

__device__ __forceinline__ void mma_f16_sm70(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int a_base = g << 2, b0_base = t << 3, b1_base = b0_base | 4;
    auto hlo = [](uint32_t u) { return __half2float(__ushort_as_half(static_cast<unsigned short>(u))); };
    auto hhi = [](uint32_t u) { return __half2float(__ushort_as_half(static_cast<unsigned short>(u >> 16))); };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t sa0 = __shfl_sync(0xffffffffu, a0, a_base | s);
        const uint32_t sa1 = __shfl_sync(0xffffffffu, a1, a_base | s);
        const uint32_t sa2 = __shfl_sync(0xffffffffu, a2, a_base | s);
        const uint32_t sa3 = __shfl_sync(0xffffffffu, a3, a_base | s);
        const uint32_t sb00 = __shfl_sync(0xffffffffu, b0, b0_base | s);
        const uint32_t sb01 = __shfl_sync(0xffffffffu, b1, b0_base | s);
        const uint32_t sb10 = __shfl_sync(0xffffffffu, b0, b1_base | s);
        const uint32_t sb11 = __shfl_sync(0xffffffffu, b1, b1_base | s);
        const float fa0l = hlo(sa0), fa0h = hhi(sa0), fa1l = hlo(sa1), fa1h = hhi(sa1);
        const float fa2l = hlo(sa2), fa2h = hhi(sa2), fa3l = hlo(sa3), fa3h = hhi(sa3);
        const float fb00l = hlo(sb00), fb00h = hhi(sb00), fb01l = hlo(sb01), fb01h = hhi(sb01);
        const float fb10l = hlo(sb10), fb10h = hhi(sb10), fb11l = hlo(sb11), fb11h = hhi(sb11);
        d[0] = fmaf(fa0l, fb00l, fmaf(fa0h, fb00h, fmaf(fa2l, fb01l, fmaf(fa2h, fb01h, d[0]))));
        d[1] = fmaf(fa0l, fb10l, fmaf(fa0h, fb10h, fmaf(fa2l, fb11l, fmaf(fa2h, fb11h, d[1]))));
        d[2] = fmaf(fa1l, fb00l, fmaf(fa1h, fb00h, fmaf(fa3l, fb01l, fmaf(fa3h, fb01h, d[2]))));
        d[3] = fmaf(fa1l, fb10l, fmaf(fa1h, fb10h, fmaf(fa3l, fb11l, fmaf(fa3h, fb11h, d[3]))));
    }
}
#endif

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    ldmatrix_sm70(r, smem(p), 4);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
#endif
}

__device__ __forceinline__ void ldmatrix2(uint32_t (&r)[2], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    ldmatrix_sm70(r, smem(p), 2);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem(p)));
#endif
}

__device__ __forceinline__ void ldmatrix4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    ldmatrix4t_sm70(r, smem(p));
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem(p)));
#endif
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_bf16_sm70<false>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_bf16_sm70<true>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#endif
}

__device__ __forceinline__ uint32_t pair(uint32_t w, int s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t v = (w >> s) & 0x000F000Fu;
    return (__float_as_uint(static_cast<float>(v & 0xFu)) >> 16) |
           (__float_as_uint(static_cast<float>(v >> 16)) & 0xFFFF0000u);
#else
    const uint32_t t = ((w >> s) & 0x000F000Fu) | 0x43004300u;
    uint32_t r;
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x43004300u));
#else
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(0xC300C300u));
#endif
    return r;
#endif
}

using tf_common::fp4pair;

__device__ __forceinline__ void grid_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void grid_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ int2 tile_of(int b, int M, int N, int BM, int BN, int group) {
    const int rows_t = (M + BM - 1) / BM, cols_t = (N + BN - 1) / BN, band = group * cols_t;
    const int first = b / band * group, in_band = b % band, height = min(group, rows_t - first);
    return make_int2((first + in_band % height) * BM, in_band / height * BN);
}

template <int CHUNKS>
__device__ __forceinline__ int swz(int r, int c) { return c ^ (r % CHUNKS); }

__device__ __forceinline__ void ldmatrix4(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  ldmatrix_sm70(r, a, 4);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#endif
}

__device__ __forceinline__ void ldmatrix2(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  ldmatrix_sm70(r, a, 2);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#endif
}

__device__ __forceinline__ void ldmatrix4t(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  ldmatrix4t_sm70(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#endif
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_bf16_sm70<false>(d, a0, a1, a2, a3, b0, b1);
#else
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma0(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_bf16_sm70<true>(d, a0, a1, a2, a3, b0, b1);
#else
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
#endif
}

__device__ __forceinline__ void mma_v(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  mma_bf16_sm70<false>(c, a[0], a[1], a[2], a[3], b[0], b[1]);
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  mma_f16_sm70(d, a[0], a[1], a[2], a[3], b0, b1);
#else
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_f16_sm70(d, a[0], a[1], a[2], a[3], b[0], b[1]);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ uint32_t pairm(uint32_t w, int s, uint32_t mask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t v = (w >> s) & mask;
    const __nv_bfloat162 r = __floats2bfloat162_rn(static_cast<float>(v & 0xFFFFu), static_cast<float>(v >> 16));
    return *reinterpret_cast<const uint32_t*>(&r);
#else
    const uint32_t t = ((w >> s) & mask) | 0x43004300u;
    uint32_t r;
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x43004300u));
#else
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(0xC300C300u));
#endif
    return r;
#endif
}

} // namespace qmm_frag
