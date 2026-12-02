// Shared FP8 (e4m3 x e4m3 -> f32) m16n8k32 MMA primitive for TFQ5 prefill on sm_89+.
#pragma once

#include <stdint.h>

namespace tf_tfq5_mma {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// GeForce Blackwell's half-rate plain FP8 MMA: the unit-scale mxf8f6f4 kind is bit-identical, full rate.
__device__ __forceinline__ void mma_e4m3_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    constexpr uint32_t kUnitScale = 0x7F7F7F7Fu;
    constexpr uint16_t kBid = 0;
    constexpr uint16_t kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(kUnitScale), "h"(kBid), "h"(kTid), "r"(kUnitScale), "h"(kBid), "h"(kTid)
    );
}
#elif __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_e4m3_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}
#endif

} // namespace tf_tfq5_mma
