// L2 cache eviction policies, cache-hinted loads/stores/copies, line discard, and Hopper+ PDL helpers.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace tf_common {

// L2 cache policy marking streaming lines for early eviction (sm_80+, 0 on older arch).
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0;
#endif
}

// L2 cache policy pinning reused lines in L2 (sm_80+, 0 on older arch).
__device__ __forceinline__ uint64_t l2_evict_last_policy() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy = 0;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0;
#endif
}

// 16-byte global load carrying an L2 cache policy when nonzero.
__device__ __forceinline__ uint4 ld_global_l2(const uint4* ptr, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    if (policy) {
        uint4 r;
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(policy));
        return r;
    }
#else
    (void)policy;
#endif
    return *ptr;
}

// 16-byte global store carrying an L2 cache policy when nonzero.
__device__ __forceinline__ void st_global_l2(uint4* ptr, uint4 val, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    if (policy) {
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                     :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(policy)
                     : "memory");
        return;
    }
#else
    (void)policy;
#endif
    *ptr = val;
}

// Predicated 16-byte cp.async with L2 cache hint when policy is nonzero, falling back to L2::128B prefetch.
__device__ __forceinline__ void cp16_l2(void* dst, const void* src, bool pred, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    const int n = pred ? 16 : 0;
    if (policy) {
        // Explicit volatile cvta prevents ptxas 13.0 sm_121a from folding extern __shared__ UR into LDGSTS desc[UR].
        uint64_t d64;
        asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d64) : "l"(dst));
        const uint32_t d = static_cast<uint32_t>(d64);
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                     :: "r"(d), "l"(src), "r"(n), "l"(policy));
    } else {
        const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
    }
#else
    (void)policy;
    *reinterpret_cast<uint4*>(dst) = pred ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Drop a dead 128-byte-aligned L2 cache line without writing it back to memory (sm_80+).
__device__ __forceinline__ void discard_l2_128(void* ptr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

// Signal Hopper+ programmatic dependent launch for the next grid in the stream.
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Wait for the prior grid to finish before reading its outputs under Hopper+ PDL.
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

}  // namespace tf_common
