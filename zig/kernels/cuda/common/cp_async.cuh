// cp.async groups: commit the copies issued so far as one group, wait until at most N groups are still in flight.
#pragma once

#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#include <stdint.h>
#endif

namespace tf_common {

#if defined(__CUDACC__) || defined(__CUDA__)

__device__ __forceinline__ uint32_t smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem(dst)), "l"(src));
#endif
}

__device__ __forceinline__ void cp16_cg_l2_128b(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(smem(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void cp16_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void cp16z(void* dst, const void* src, bool read) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *reinterpret_cast<uint4*>(dst) = read ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem(dst)), "l"(src), "r"(read ? 16 : 0));
#endif
}

__device__ __forceinline__ float4 ldcs_f4(const float* p) {
    float4 v;
    asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_f4(float* p, float4 v) {
    asm("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void cp8(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem(dst)), "l"(src));
#endif
}

__device__ __forceinline__ void cp8z(void* dst, const void* src, bool read) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *reinterpret_cast<uint2*>(dst) = read ? *reinterpret_cast<const uint2*>(src) : make_uint2(0u, 0u);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem(dst)), "l"(src), "r"(read ? 8 : 0));
#endif
}

__device__ __forceinline__ void cp4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem(dst)), "l"(src));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// One bulk copy that counts its bytes toward the mbarrier transaction the caller armed at bar (arrive.expect_tx).
__device__ __forceinline__ void cp_bulk_tx(void* dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem(dst)), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
#endif

__device__ __forceinline__ uint4 ld_nc(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __ldg(p);
#else
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ uint64_t ld_nc_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_nc_evict(const uint4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(p);
#endif
}

#endif

__device__ __forceinline__ void cp_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

#if defined(__CUDACC__) || defined(__CUDA__)
__device__ __forceinline__ void cp16z(unsigned d, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  const uint4 v = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(d), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
#endif
}

__device__ __forceinline__ uint2 ld_nc2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __ldg(reinterpret_cast<const uint2*>(p));
#else
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ uint32_t ld_nc32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#else
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ uint4 ld_nc_evict_first(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return ld_nc_evict(p, ld_nc_evict_pol());
#else
    return ld_nc(p);
#endif
}

__device__ __forceinline__ uint32_t ld_nc_evict_first32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t r;
    const uint64_t pol = ld_nc_evict_pol();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "l"(pol));
    return r;
#else
    return ld_nc32(p);
#endif
}

__device__ __forceinline__ uint32_t ld_nc_evict_last32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    uint32_t r;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "l"(pol));
    return r;
#else
    uint32_t r;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ uint2 ld_u2_evict_last(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    uint2 r;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol) : "memory");
    return r;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ float4 ld_f4_evict_last(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    float4 r;
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p), "l"(pol) : "memory");
    return r;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ uint2 ld_u2_nc_evict_first(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint64_t pol = ld_nc_evict_pol();
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
#else
    return ld_nc2(p);
#endif
}

__device__ __forceinline__ void st_u2_evict_last(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

#endif

} // namespace tf_common
