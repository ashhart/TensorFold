// Streaming 128-bit non-allocating load with L1::evict_first and L2::256B prefetch hint (sm_90+).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace tf_common {

__device__ __forceinline__ uint4 ld_stream_v4(const uint4* p) {
    uint4 r;
#if __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(pol));
#else
    r = __ldg(p);
#endif
    return r;
}

}  // namespace tf_common
