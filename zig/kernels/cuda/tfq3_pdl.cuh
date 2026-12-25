#pragma once
// Opt-in TFQ3 helpers (TF_GLM_TFQ3_GROUPED_MOE): PDL, L2 cache policy loads, and a SwiGLU with a GLM dense mode.
#include "tfq3_common.cuh"
#if defined(__CUDACC__) || defined(__CUDA__)
#include "common/cp_async.cuh"
#include "common/l2_policy.cuh"
#endif

__device__ __forceinline__ void tfq3_pdl_wait() {
#if __CUDA_ARCH__ >= 900
    tf_common::pdl_wait();
#endif
}

__device__ __forceinline__ void tfq3_pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    tf_common::pdl_launch();
#endif
}

__device__ __forceinline__ uint64_t tfq3_l2_evict_first() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(p) : "f"(1.0f));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t tfq3_l2_evict_last() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(p) : "f"(1.0f));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t tfq3_l2_evict_normal() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;\n" : "=l"(p) : "f"(1.0f));
    return p;
#else
    return 0ull;
#endif
}

// Non-coherent weight loads use the shared helpers' architecture-specific cache hints.
__device__ __forceinline__ uint4 tfq3_ldg_u4_l2(const uint4* p, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    return tf_common::ld_nc_evict(p, pol);
#else
    (void)pol;
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t tfq3_ldg_u32_l2(const uint32_t* p, uint64_t pol) {
    (void)pol;
#if __CUDA_ARCH__ >= 800
    return tf_common::ld_nc32(p);
#else
    return __ldg(p);
#endif
}

// Coherent activation load with L2 cache eviction policy (safe with PDL griddepcontrol.wait).
__device__ __forceinline__ uint4 tfq3_ld_u4_l2(const uint4* p, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
    return r;
#else
    (void)pol;
    return *p;
#endif
}

// SwiGLU activation: mode 0 (GLM MoE / Qwen3.5), mode 1 (Flash Next mid-bf16), mode 2 (GLM dense clamp + mid-bf16).
__device__ __forceinline__ float tfq3_opt_glu(float g, float u, float lim, uint32_t act_mode) {
    float gv = __bfloat162float(__float2bfloat16(g));
    float uv = __bfloat162float(__float2bfloat16(u));
    if (act_mode != 1u && lim > 0.0f) {
        float fl = (act_mode == 2u) ? lim : __bfloat162float(__float2bfloat16(lim));
        gv = tf_clamp_hi(gv, fl);
        uv = tf_clamp_lo_hi(uv, -fl, fl);
    }
    float sg = gv / (1.0f + __expf(-gv));
    sg = __bfloat162float(__float2bfloat16(sg));
    return __bfloat162float(__float2bfloat16(sg * uv));
}

__device__ __forceinline__ void tfq3_opt_dot1_acc(
    __half2 q0a, __half2 q0b, __half2 q1a, __half2 q1b,
    const __half* xr, uint32_t cb, float& b0, float& b1
) {
    uint2 raw = *reinterpret_cast<const uint2*>(xr + cb);
    __half2 xa = tfq3_u32_to_h2(raw.x), xb = tfq3_u32_to_h2(raw.y);
    float2 fa = __half22float2(xa), fb = __half22float2(xb);
    float2 g0a = __half22float2(q0a), g0b = __half22float2(q0b);
    float2 g1a = __half22float2(q1a), g1b = __half22float2(q1b);
    b0 = fmaf(g0a.x, fa.x, fmaf(g0a.y, fa.y, fmaf(g0b.x, fb.x, fmaf(g0b.y, fb.y, b0))));
    b1 = fmaf(g1a.x, fa.x, fmaf(g1a.y, fa.y, fmaf(g1b.x, fb.x, fmaf(g1b.y, fb.y, b1))));
}

template <uint32_t BITS>
__device__ __forceinline__ void tfq3_opt_mv_range1(
    const uint32_t* __restrict__ w_base, const __half* __restrict__ sc_base,
    uint32_t bc0, uint32_t bc1, const Tfq3Tables* __restrict__ T,
    const __half* xr, uint32_t lane, int2 home, float& acc0, float& acc1
) {
    uint32_t st = tfq3_init_st<BITS>(w_base, bc0, lane);
    uint64_t w_pol = tfq3_l2_evict_first();
    acc0 = 0.0f; acc1 = 0.0f;
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        float ba0 = 0.0f, ba1 = 0.0f;
        __half2 q0a, q0b, q1a, q1b;
        if constexpr (BITS == 4u) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_base);
            uint32_t cb = (bc << 7) + static_cast<uint32_t>(home.x);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                uint4 v = tfq3_ldg_u4_l2(&w4[(bc * 2u + h) * 32u + lane], w_pol);
                uint32_t ch = cb + (h << 6);
                tfq3_q8_4b(st, v.x, T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, ch +  0u, ba0, ba1);
                tfq3_q8_4b(st, v.y, T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, ch + 16u, ba0, ba1);
                tfq3_q8_4b(st, v.z, T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, ch + 32u, ba0, ba1);
                tfq3_q8_4b(st, v.w, T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, ch + 48u, ba0, ba1);
            }
        } else if constexpr (BITS == 3u) {
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t* blk = w_base + (static_cast<uint64_t>(bc) * 6ull + h * 3ull) * 32ull + lane;
                uint32_t a0 = tfq3_ldg_u32_l2(&blk[0], w_pol);
                uint32_t a1 = tfq3_ldg_u32_l2(&blk[32], w_pol);
                uint32_t a2 = tfq3_ldg_u32_l2(&blk[64], w_pol);
                uint32_t cb = (bc << 7) + (h << 6) + static_cast<uint32_t>(home.x);
                tfq3_q8_3b(st, a0 >> 8,                               T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb +  0u, ba0, ba1);
                tfq3_q8_3b(st, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb + 16u, ba0, ba1);
                tfq3_q8_3b(st, ((a1 <<  8) | (a2 >> 24)) & 0xFFFFFFu, T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb + 32u, ba0, ba1);
                tfq3_q8_3b(st, a2 & 0xFFFFFFu,                        T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb + 48u, ba0, ba1);
            }
        } else {
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t* blk = w_base + (static_cast<uint64_t>(bc) * 10ull + h * 5ull) * 32ull + lane;
                uint32_t w0 = tfq3_ldg_u32_l2(&blk[0], w_pol);
                uint32_t w1 = tfq3_ldg_u32_l2(&blk[32], w_pol);
                uint32_t w2 = tfq3_ldg_u32_l2(&blk[64], w_pol);
                uint32_t w3 = tfq3_ldg_u32_l2(&blk[96], w_pol);
                uint32_t w4 = tfq3_ldg_u32_l2(&blk[128], w_pol);
                uint32_t cb = (bc << 7) + (h << 6) + static_cast<uint32_t>(home.x);
                tfq3_q8_5b(st, w0 >> 24,          (w0 <<  8) | (w1 >> 24), T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb +  0u, ba0, ba1);
                tfq3_q8_5b(st, (w1 >> 16) & 255u, (w1 << 16) | (w2 >> 16), T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb + 16u, ba0, ba1);
                tfq3_q8_5b(st, (w2 >>  8) & 255u, (w2 << 24) | (w3 >>  8), T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb + 32u, ba0, ba1);
                tfq3_q8_5b(st, w3 & 255u,          w4,                     T, q0a, q0b, q1a, q1b); tfq3_opt_dot1_acc(q0a, q0b, q1a, q1b, xr, cb + 48u, ba0, ba1);
            }
        }
        float sc = __half2float(__ldg(&sc_base[bc]));
        acc0 = fmaf(ba0, sc, acc0);
        acc1 = fmaf(ba1, sc, acc1);
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 8);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 8);
}

__device__ __forceinline__ void tfq3_opt_mv1_dispatch(
    uint32_t bits, const uint32_t* __restrict__ w_base, const __half* __restrict__ sc_base,
    uint32_t n_bc, const Tfq3Tables* __restrict__ T, const __half* xr,
    uint32_t lane, int2 home, float& a0, float& a1
) {
    if (bits == 4u) {
        tfq3_opt_mv_range1<4u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    } else if (bits == 3u) {
        tfq3_opt_mv_range1<3u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    } else {
        tfq3_opt_mv_range1<5u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    }
}
