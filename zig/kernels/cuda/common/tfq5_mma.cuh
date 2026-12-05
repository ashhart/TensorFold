// Shared FP8 (e4m3 x e4m3 -> f32) m16n8k32 MMA primitive for TFQ5 prefill on sm_89+.
#pragma once

#include <stdint.h>

namespace tf_tfq5_mma {

#if __CUDA_ARCH__ >= 890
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
