// Blackwell sm_120a / sm_121a block-scaled MXFP8 and MXFP4 m16n8k32 MMA PTX primitives.
#pragma once

#include <stdint.h>

namespace tf_common {

// Block-scaled MXFP8 (e4m3 x e4m3) m16n8k32 MMA with per-32 UE8M0 scales.
__device__ __forceinline__ void mma_mxf8_e4m3_ptx(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                  uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z),
          "h"(z));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sa;
    (void)sb;
    __trap();
#endif
}

// Block-scaled MXFP8 x MXFP4 (e4m3 x e2m1) m16n8k32 MMA with per-32 UE8M0 scales.
__device__ __forceinline__ void mma_mxf8_e2m1_ptx(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                  uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z),
          "h"(z));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sa;
    (void)sb;
    __trap();
#endif
}

}  // namespace tf_common
