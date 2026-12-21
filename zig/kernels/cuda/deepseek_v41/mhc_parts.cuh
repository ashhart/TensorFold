// What mhc_cuda.cu's decode boundary and mhc_pf.cu's prefill site share: loads, bf16 rounding, post, read-out step.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "common/cp_async.cuh"

namespace dsv41_mhcp {

__device__ __forceinline__ uint4 ld_stream(const void* p) { return tf_common::ld_nc(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ uint4 ld_plain(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void widen8(const uint4 v, float (&f)[8]) {     // 8 bf16, column ascending -> fp32
    f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t bfbits(float f) {      // cvt.rn.bf16.f32: Triton's .to(tl.bfloat16)
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float bfr(float f) { return __uint_as_float(bfbits(f) << 16); }
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {               // values already bf16: exact
    return make_uint4(bfbits(f[0]) | (bfbits(f[1]) << 16), bfbits(f[2]) | (bfbits(f[3]) << 16),
                      bfbits(f[4]) | (bfbits(f[5]) << 16), bfbits(f[6]) | (bfbits(f[7]) << 16));
}
__device__ __forceinline__ void load8f(const void* p, bool bf, float (&f)[8]) {   // 8 bf16 or 8 fp32, read-only
    if (bf) {
        widen8(ld_stream(p), f);
    } else {
        const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
        f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
    }
}
__device__ __forceinline__ void cp16(void* s, const void* g) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

// X'_i of 8 columns of row r: the post expression, one rounding an operation (A: either kernel's Args)
template <class A>
__device__ __forceinline__ void post1(const A& a, int r, int i, const float (&br)[8], const float (&x)[4][8],
                                      float (&y)[8]) {
    const float p = __ldg(a.post + r * 4 + i);
    const float c0 = __ldg(a.comb + r * 16 + i), c1 = __ldg(a.comb + r * 16 + 4 + i);
    const float c2 = __ldg(a.comb + r * 16 + 8 + i), c3 = __ldg(a.comb + r * 16 + 12 + i);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float m = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, x[0][k]), __fmul_rn(c1, x[1][k])),
                                            __fmul_rn(c2, x[2][k])), __fmul_rn(c3, x[3][k]));
        y[k] = bfr(__fadd_rn(__fmul_rn(p, br[k]), m));
    }
}

// One 8-column step of a read-out chain: acc + v[0] w[0], then v[1] w[1], ..., one fma each, columns ascending
__device__ __forceinline__ float dot8(const float (&v)[8], const float (&w)[8], float acc) {
#pragma unroll
    for (int k = 0; k < 8; ++k) acc = __fmaf_rn(v[k], w[k], acc);
    return acc;
}

}  // namespace dsv41_mhcp
