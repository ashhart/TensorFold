// Jetson AGX Thor (sm_110a) EXL3 FP8 Tensor Core Prefill Kernels (Iter-4 v2 NCU-Guided 2-CTA/SM Roofline):
//   - ZERO SMEM LUT: pure conflict-free register ALU decode (decode4_e4m3_mul1_alu), freeing 64 KiB SMEM/CTA
//   - Dense prefill:  2-CTA/SM tcgen05.mma.cta_group::1.kind::f8f6f4 (BM=256, 3-stage overlapped cp_wait<1>, group=16)
//   - Routed MoE EP:  2-CTA/SM E4M3 Expert-Persistent v2 (TF_THOR_EXL3_MOE_EP=1 default):
//                     tf_thor_exl3_quant_x_e4m3 + tf_thor_exl3_expert_spans
//                     + tf_thor_exl3_moe_gu_ep_k{5,7,8} (Warp-specialized 3-stage mbarrier ring, 0 inner __syncthreads,
//                       SWIZZLE_64B conflict-free cp.async, persistent H_128, real L2::evict_last TMA, FastDivU31)
//                     + tf_thor_exl3_moe_down_ep_k{5,7,8} (I==512 TMEM-staged direct-to-SMEM W_d 0 DRAM bounce,
//                       SWIZZLE_128B conflict-free cp.async, b=0..3 pipelined drain+prefetch, direct 64B STG, 0 e_buf)
//   - Routed MoE MX8: OCP MXFP8 gs=32 UE8M0 opt-in (TF_THOR_EXL3_MOE_EP=2, 1 CTA/SM):
//                     tf_thor_exl3_quant_x_mxfp8 + tf_thor_exl3_moe_gu_mx8_k{5,7,8} + tf_thor_exl3_moe_down_mx8_k{5,7,8}
//   - Routed MoE L2:  Iter-2 per-item Hadamard fallback (TF_THOR_EXL3_MOE_EP=0, M<256, or mixed K2):
//                     tf_thor_exl3_moe_rot_fp8 + tf_thor_exl3_moe_gu_fp8_k{5,7,8} + tf_thor_exl3_moe_down_fp8_k{5,7,8}
//   - Load-time dequant: tf_thor_exl3_dequant_bf16 (lossless EXL3 mul1 -> [N, K] BF16 for Head1b)
//   - Exact EXL3 Hadamard scale convention (HAD_SCALE = 1/sqrt(128) on input rot & output epilogue).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "exl3_decode.cuh"
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_THOR_EXL3_TC 1
#else
#define TF_THOR_EXL3_TC 0
#endif

namespace tf_thor_exl3 {

using tf_exl3::CB_MUL1;
using tf_exl3::HAD_SCALE;
using tf_exl3::decode2;
using tf_exl3::decode_lane;
using tf_exl3::fwht128;
using tf_exl3::lane_start;
using tf_exl3::lane_words;
using tf_exl3::ldg_lane_words;
using tf_exl3::stream_end;
using tf_exl3::tile_words;
using tf_exl3::value_col;
using tf_exl3::value_row;
using tf_exl3::window16;
using tf_common::cp_commit;
using tf_common::cp_wait;

[[maybe_unused]] constexpr int MAX_CTA_SMEM = 113 * 1024;  // 115,712 B ceiling for 2 CTAs/SM on Thor's 227 KiB SMEM
[[maybe_unused]] constexpr int MAX_1SM_SMEM = 227 * 1024;  // 232,448 B ceiling for 1 CTA/SM on Thor's 227 KiB SMEM
[[maybe_unused]] constexpr int EP_STRIDE = 132;            // 128 + 4 floats per row in epilogue SMEM
[[maybe_unused]] constexpr int DEQUANT_STRIDE = 129;       // 128 + 1 floats/row in dequant SMEM (66,048 B)
[[maybe_unused]] constexpr float HAD_SCALE_SQ = 1.0f / 128.0f;  // HAD_SCALE^2 exact power-of-2
[[maybe_unused]] constexpr float W_E4M3_SCALE = 32.0f;     // E4M3 normal headroom up to |M_tilde| = 14.0 (448/32)
[[maybe_unused]] constexpr float W_E4M3_INV_SCALE = 1.0f / 32.0f;

__device__ __forceinline__ uint32_t su32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float bf16r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float upTo(float x, float l) { return x > l ? l : x; }
__device__ __forceinline__ float within(float x, float l) { return x > l ? l : (x < -l ? -l : x); }

__device__ __forceinline__ void st_global_cs_f32(void* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ void st_global_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_global_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_global_cs_f4(void* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// Pack 4 already-scaled FP32 values into natural-order E4M3 bytes [v0, v1, v2, v3] (0 shuffles).
__device__ __forceinline__ uint32_t pack4_e4m3_direct(float v0, float v1, float v2, float v3) {
    const __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p01 | ((uint32_t)p23 << 16);
}

// Pack 4 FP32 values scaled by inv_s into natural-order E4M3 bytes [v0, v1, v2, v3] (0 shuffles).
__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3, float inv_s) {
    return pack4_e4m3_direct(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
}

__device__ __forceinline__ void cp_async16_l2(void* dst, const void* src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(su32(dst)), "l"(src) : "memory");
#else
    tf_common::cp16(dst, src);
#endif
}

__device__ __forceinline__ void cp_async16_l2_z(uint32_t dst_u32, const void* src, bool valid) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(dst_u32), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
    (void)dst_u32; (void)src; (void)valid;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_last() {
#if __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
#if __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

// Note: plain cp.async.cg without L2::cache_hint avoids the nvcc 13.2 cp.async.cg+cache_hint bug;
// L2 cache policy is applied on TMA bulk loads (tma_bulk_hint) and 128-bit global stores (st_global_u4_hint).
__device__ __forceinline__ void cp_async16_l2_hint(void* dst, const void* src, uint64_t) {
    cp_async16_l2(dst, src);
}

__device__ __forceinline__ void cp_async16_hint(void* dst, const void* src, uint64_t) {
    tf_common::cp16(dst, src);
}

__device__ __forceinline__ void st_global_u4_hint(void* p, uint4 v, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
#else
    (void)policy;
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

// Exact OCP MXFP8 UE8M0 power-of-2 scale from block amax (scale = 2^(e - 127), inv_s = 1 / scale, clamped [1, 254]).
__device__ __forceinline__ uint8_t mxfp8_scale_inv(float amax, float& inv_s) {
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        uint32_t e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
        return static_cast<uint8_t>(e);
    }
    inv_s = 1.0f;
    return static_cast<uint8_t>(127u);
}

// Exact fast unsigned integer division for 0 <= m < 2^31 and 1 <= d < 2^31 (eliminates inner-loop / slots).
struct FastDivU31 {
    uint32_t mul;
    uint32_t shr;
    bool is_pow2;
};

__device__ __forceinline__ FastDivU31 make_fast_div_u31(int d_in) {
    const uint32_t d = (uint32_t)(d_in > 0 ? d_in : 1);
    if ((d & (d - 1u)) == 0u) {
        return { 0u, (uint32_t)__ffs((int)d) - 1u, true };
    }
    const uint32_t sh = 32u - (uint32_t)__clz(d - 1u);
    const uint32_t mul = (uint32_t)(((1ull << (32u + sh - 1u)) + (uint64_t)d - 1ull) / (uint64_t)d);
    return { mul, sh - 1u, false };
}

__device__ __forceinline__ int fast_div_u31(int m, const FastDivU31& fd) {
    const uint32_t u = (uint32_t)m;
    return fd.is_pow2 ? (int)(u >> fd.shr) : (int)(__umulhi(u, fd.mul) >> fd.shr);
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, bool valid) {
    tf_common::cp16z(dst, src, valid);
}

// Pack 4 FP32 values per lane into k16-permuted E4M3 (order [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15])
// matching EXL3's value_row(lane, j) so decoded weight tiles multiply with zero inner-loop shuffles.
__device__ __forceinline__ uint32_t pack_k16_perm_e4m3(const float (&v)[4], float inv_s, int lane) {
    const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(v[0] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(v[1] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(v[2] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(v[3] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const uint32_t p = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    const int q = lane & 3, base = lane & ~3;
    const uint32_t pa = __shfl_sync(0xffffffffu, p, base | (q >> 1));
    const uint32_t pb = __shfl_sync(0xffffffffu, p, base | ((q >> 1) + 2));
    return (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
}

// Exact CB_MUL1 -> E4M3 conversion for 4 trellis states on the INT32/FP16 ALU pipe (0 SMEM bank conflicts).
__device__ __forceinline__ uint32_t decode4_e4m3_mul1_alu(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    const uint32_t h01 = decode2<CB_MUL1>(s0, s1);
    const uint32_t h23 = decode2<CB_MUL1>(s2, s3);
#if __CUDA_ARCH__ >= 890
    uint16_t f01, f23;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f01) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f23) : "r"(h23));
    return (uint32_t)f01 | ((uint32_t)f23 << 16);
#else
    (void)h01; (void)h23;
    return 0u;
#endif
}

// Pure conflict-free register ALU EXL3 tile decode: BOTH s[0..3] and s[4..7] via decode4_e4m3_mul1_alu!
template <int K2>
__device__ __forceinline__ void decode_tile_e4m3_alu(
        const uint32_t* __restrict__ tile,
        int lword, int w1, int w2, int loff, uint32_t& out0, uint32_t& out1) {
    constexpr int LW = lane_words<K2>();
    const uint32_t a0 = tile[lword];
    const uint32_t a1 = tile[w1];
    const uint32_t a2 = (LW > 2) ? tile[w2] : 0u;
    const uint32_t hi = __funnelshift_l(a1, a0, loff);
    const uint32_t mid = (LW > 2) ? __funnelshift_l(a2, a1, loff) : (a1 << loff);
    const uint32_t lo = (LW > 2) ? (a2 << loff) : 0u;
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
    }
    out0 = decode4_e4m3_mul1_alu(s[0], s[1], s[2], s[3]);
    out1 = decode4_e4m3_mul1_alu(s[4], s[5], s[6], s[7]);
}

// Decode 32 EXL3 tiles (4 k16-steps x 8 n16-tiles = 128 x 64 E4M3) from compressed s_w into no-swizzle K-major s_a.
// Warp w owns n16-tile w across all 4 kk steps; lane = 4*g + t writes 32 consecutive uint32 words (0 bank conflicts).
template <int K2>
__device__ __forceinline__ void decode_stage_w_to_a(
        const uint32_t* __restrict__ w_stage,
        uint32_t* __restrict__ a_stage_u32, int warp, int lane, int lword, int w1, int w2, int loff) {
    constexpr int TW = tile_words<K2>();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t u0, u1;
        decode_tile_e4m3_alu<K2>(w_stage + (kk * 8 + warp) * TW, lword, w1, w2, loff, u0, u1);
        const int base = kk * 512 + warp * 64;
        a_stage_u32[base + lane] = u0;
        a_stage_u32[base + 32 + lane] = u1;
    }
}

// tcgen05 (sm_110a) instruction & shared-memory descriptors for kind::f8f6f4 (D=F32, A=E4M3 K-major, B=E4M3 K-major).
__host__ __device__ constexpr uint32_t idesc_e4m3(uint32_t n) {
    return (1u << 4) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}

// No-swizzle K-major descriptor for [4 K16-chunks][rows][16 bytes] E4M3 SMEM at K-step k_step in {0, 1} (K=32 bytes).
__device__ __forceinline__ uint64_t kdesc_e4m3(uint32_t base, int rows, int k_step) {
    const uint32_t addr = base + (uint32_t)k_step * (uint32_t)(rows * 32);
    const uint32_t lbo = (uint32_t)(rows * 16);
    constexpr uint32_t sbo = 128u;
    return (uint64_t)((addr & 0x3FFFFu) >> 4)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ull << 46);
}

// SWIZZLE_64B K-major descriptor for [rows][64 B] E4M3 SMEM (1024B-aligned base, k_step in {0, 1} -> +0/+32 B).
__device__ __forceinline__ uint64_t kdesc_e4m3_sw64(uint32_t base, int k_step) {
    const uint32_t addr = base + (uint32_t)(k_step * 32);
    return (uint64_t)((addr & 0x3FFFFu) >> 4)
         | (1ull << 16)
         | ((uint64_t)(512u >> 4) << 32)
         | (1ull << 46)
         | (4ull << 61);
}

// SWIZZLE_128B K-major descriptor for [rows][128 B] E4M3 SMEM (1024B-aligned base, k_step in {0, 1, 2, 3} -> +0..+96 B).
__device__ __forceinline__ uint64_t kdesc_e4m3_sw128(uint32_t base, int k_step) {
    const uint32_t addr = base + (uint32_t)(k_step * 32);
    return (uint64_t)((addr & 0x3FFFFu) >> 4)
         | (1ull << 16)
         | ((uint64_t)(1024u >> 4) << 32)
         | (1ull << 46)
         | (2ull << 61);
}

#if TF_THOR_EXL3_TC
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_init_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}\n"
                 :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(b) : "memory");
}
__device__ __forceinline__ void tma_bulk_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t b, uint64_t policy) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(dst), "l"(src), "r"(bytes), "r"(b), "l"(policy) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
            : "=r"(ok) : "r"(b), "r"(parity) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void proxy_fence() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void proxy_fence_global() {
    asm volatile("fence.proxy.async;\n" ::: "memory");
}
__device__ __forceinline__ void tc_before() {
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
}
__device__ __forceinline__ void tc_after() {
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}
__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(dst), "r"(cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(t), "r"(cols) : "memory");
}
__device__ __forceinline__ void ld32x32x8(uint32_t t, uint32_t (&v)[8]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(t) : "memory");
    asm volatile(
        "tcgen05.wait::ld.sync.aligned;\n"
        : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7])
        :: "memory");
}
__device__ __forceinline__ void ld32x32x16(uint32_t t, uint32_t (&v)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
          "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
        : "r"(t) : "memory");
    asm volatile(
        "tcgen05.wait::ld.sync.aligned;\n"
        : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7]),
          "+r"(v[8]), "+r"(v[9]), "+r"(v[10]), "+r"(v[11]), "+r"(v[12]), "+r"(v[13]), "+r"(v[14]), "+r"(v[15])
        :: "memory");
}
__device__ __forceinline__ void mma_e4m3(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\t"
        "elect.sync _|e, 0xffffffff;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void ld32x32x32(uint32_t t, uint32_t (&v)[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
          "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]),
          "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
          "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
        : "r"(t) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st32x32x16(uint32_t t, const uint32_t (&v)[16]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};\n"
        :: "r"(t),
           "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
           "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
        : "memory");
}
__device__ __forceinline__ void st32x32x8(uint32_t t, const uint32_t (&v)[8]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "r"(t),
           "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
        : "memory");
}
__device__ __forceinline__ void tm_st_wait() {
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}
__host__ __device__ constexpr uint32_t idesc_f16(uint32_t n) {
    return (1u << 4) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
__device__ __forceinline__ uint64_t kdesc_f16(uint32_t base, int rows, int k_step) {
    const uint32_t addr = base + (uint32_t)k_step * (uint32_t)(rows * 32);
    const uint32_t lbo = (uint32_t)(rows * 16);
    constexpr uint32_t sbo = 128u;
    return (uint64_t)((addr & 0x3FFFFu) >> 4)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ull << 46);
}
__device__ __forceinline__ void mma_f16_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\t"
        "elect.sync _|e, 0xffffffff;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_f16_t(uint32_t d, uint32_t a_tm, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\t"
        "elect.sync _|e, 0xffffffff;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
        "}\n"
        :: "r"(d), "r"(a_tm), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__host__ __device__ constexpr uint32_t idesc_mxf8(uint32_t n, uint32_t sf_id) {
    return ((sf_id & 3u) << 4) | ((n >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) | ((sf_id & 3u) << 29);
}
__device__ __forceinline__ uint64_t sdesc_sf(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFFu) >> 4)
         | ((uint64_t)(128u >> 4) << 16)
         | ((uint64_t)(128u >> 4) << 32)
         | (1ull << 46);
}
__device__ __forceinline__ void cp_sf_e(uint32_t tmem_col, uint64_t sdesc) {
    asm volatile(
        "{\n\t.reg .pred e;\n\t"
        "elect.sync _|e, 0xffffffff;\n\t"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t"
        "}\n"
        :: "r"(tmem_col), "l"(sdesc) : "memory");
}
__device__ __forceinline__ void mma_mxf8(
        uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\t"
        "elect.sync _|e, 0xffffffff;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc) : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
    asm volatile(
        "{\n\t.reg .pred e;\n\t"
        "elect.sync _|e, 0xffffffff;\n\t"
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(b) : "memory");
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// 1. Dense Input Rotation: x [M, K] BF16 (stride x_ld) * suh [K] -> fwht128 * HAD_SCALE -> k16-perm E4M3 + xs [M]
//    Specialized for nblks <= 16 (K <= 2048, buf[2][4] = 8 regs -> max occupancy, 0 spills); K > 2048 two-pass.
// ---------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_exl3_rot_in_fp8(
        const __nv_bfloat16* __restrict__ x,
        const half* __restrict__ suh,
        uint8_t* __restrict__ xh8,
        float* __restrict__ xs,
        int M, int K, int x_ld) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblks = K >> 7;
    __shared__ float sm[8];

    if (nblks <= 16) {
        // Low-register single-pass path for K <= 2048 (float buf[2][4] -> ~32 regs/thread, max occupancy).
        float buf[2][4];
        float amax = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = warp + bi * 8;
            if (blk < nblks) {
                const int col = blk * 128 + 4 * lane;
                const uint2 xr2 = tf_common::ld_nc2(x + (size_t)row * x_ld + col);
                const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh + col));
                const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
                const half* hs = reinterpret_cast<const half*>(&s2);
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(hs[j]);
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] *= HAD_SCALE;
                    buf[bi][j] = v[j];
                    amax = fmaxf(amax, fabsf(v[j]));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m, 1e-12f) / 448.0f;
                sm[0] = 1.0f / sc;
                xs[row] = sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = warp + bi * 8;
            if (blk < nblks) {
                const int col = blk * 128 + 4 * lane;
                st_global_cs_u32(xh8 + (size_t)row * K + col, pack_k16_perm_e4m3(buf[bi], inv_s, lane));
            }
        }
        return;
    }

    // General K > 2048 path (L1-resident two-pass, 0 spills, keeps CTA register footprint minimal).
    float amax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int col = blk * 128 + 4 * lane;
        const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_ld + col);
        const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh + col));
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
        const half* hs = reinterpret_cast<const half*>(&s2);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(hs[j]);
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * HAD_SCALE));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            sm[0] = 1.0f / sc;
            xs[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[0];
    for (int blk = warp; blk < nblks; blk += 8) {
        const int col = blk * 128 + 4 * lane;
        const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_ld + col);
        const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh + col));
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
        const half* hs = reinterpret_cast<const half*>(&s2);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(hs[j]);
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        st_global_cs_u32(xh8 + (size_t)row * K + col, pack_k16_perm_e4m3(v, inv_s, lane));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Dense Prefill: Persistent 2-CTA/SM tcgen05.kind::f8f6f4, BM=256, 3-stage overlapped cp_wait<1>, 256 TMEM cols
//    Pure ALU decode (0 SMEM LUT, 0 bank conflicts), default L2 swizzle group=16 (K2 in {5,6,7,8,9,10,12})
// ---------------------------------------------------------------------------------------------------------------

struct ThorDenseArgs {
    const uint8_t* xh8;
    const float* xs;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const half* svh;
    const half* bias;
    void* y;
    int M, K, N, y_ld;
    int y_f32;
    int group;
};
static_assert(sizeof(ThorDenseArgs) == 88, "ThorDenseArgs ABI size mismatch with Zig");

template <int K2>
__host__ __device__ constexpr int dense_smem_bytes() {
    constexpr int A_BYTES = 2 * 128 * 64;             // 16,384 B (2 stages decoded E4M3 W)
    constexpr int B_BYTES = 3 * 256 * 64;             // 49,152 B (3 stages E4M3 X: B_lo | B_hi)
    constexpr int W_BYTES = 3 * 32 * 4 * K2 * 4;      // 1,536 * K2 B (3 stages compressed W)
    return A_BYTES + B_BYTES + W_BYTES;               // 73,216 B (K2=5) .. 83,968 B (K2=12) <= 113 KiB
}

template <int K2>
__device__ __forceinline__ void dense_fp8_body(const ThorDenseArgs a) {
#if TF_THOR_EXL3_TC
    static_assert(dense_smem_bytes<K2>() + 2048 <= MAX_CTA_SMEM, "Dense CTA SMEM must fit 2 CTAs/SM on Thor");
    constexpr int BM = 256, BM_HALF = 128, BK = 64, TW = tile_words<K2>();
    constexpr int A_STAGE = 128 * 64;         //  8,192 B
    constexpr int B_HALF  = BM_HALF * BK;     //  8,192 B (128 x 64)
    constexpr int B_STAGE = BM * BK;          // 16,384 B (B_lo [0..8191] | B_hi [8192..16383])
    constexpr int W_STAGE = 32 * TW * 4;      //  512 * K2 B
    constexpr int A_OFF = 0;
    constexpr int B_OFF = A_OFF + 2 * A_STAGE;
    constexpr int W_OFF = B_OFF + 3 * B_STAGE;
    constexpr int W_TOTAL = 32 * K2;
    constexpr int W_ITERS = (W_TOTAL + 255) / 256;

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t mma_bar[2];
    __shared__ uint32_t tslot;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    uint8_t* s_a_base = smem + A_OFF;
    uint8_t* s_b_base = smem + B_OFF;
    uint8_t* s_w_base = smem + W_OFF;
    const uint32_t bar0 = su32(&mma_bar[0]);
    const uint32_t bar1 = su32(&mma_bar[1]);

    if (tid == 0) {
        bar_init(bar0, 1);
        bar_init(bar1, 1);
        bar_init_fence();
    }
    if (warp == 0) tm_alloc(su32(&tslot), 256);  // 256 cols = 128 (B_lo) + 128 (B_hi) -> 2 CTAs/SM in 512 cols
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = tslot;

    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);

    const int nm_tiles = (a.M + BM - 1) / BM;
    const int nb_tiles = a.N >> 7;
    const int total_tiles = nm_tiles * nb_tiles;
    const int S = a.K >> 6;  // K / 64 (K % 128 == 0 => S >= 2)
    const int grp = a.group > 0 ? a.group : 16;
    const int per = grp * nb_tiles;
    const size_t w_stage_stride = (size_t)4 * (size_t)a.stride_k;
    const bool has_bias = a.bias != nullptr;

    uint32_t par0 = 0u, par1 = 0u;

    // Precompute per-thread static offsets for each 128x64 B half (512 x 16B = 2 pieces/thread) and W (32*K2 x 16B).
    uint32_t b_dst[2];
    int b_r[2], b_c[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        b_r[u] = idx >> 2;  // 0..63 (u=0), 64..127 (u=1)
        b_c[u] = idx & 3;
        b_dst[u] = (uint32_t)(b_c[u] * (BM_HALF * 16) + b_r[u] * 16);
    }
    int w_kk[W_ITERS], w_rem[W_ITERS];
    uint32_t w_dst_u32[W_ITERS];
    bool w_live[W_ITERS];
#pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int idx = tid + u * 256;
        w_live[u] = idx < W_TOTAL;
        if (w_live[u]) {
            w_kk[u] = idx / (8 * K2);
            w_rem[u] = idx % (8 * K2);
            w_dst_u32[u] = (uint32_t)(w_kk[u] * 8 * TW + w_rem[u] * 4);
        } else {
            w_kk[u] = 0; w_rem[u] = 0; w_dst_u32[u] = 0;
        }
    }

    for (int pid = blockIdx.x; pid < total_tiles; pid += gridDim.x) {
        const int first_m = (pid / per) * grp;
        const int rows_g = min(nm_tiles - first_m, grp);
        const int in_band = pid % per;
        const int pm = first_m + (in_band % rows_g);
        const int pn = in_band / rows_g;
        const int m0 = pm * BM;
        const int tile_rows = min(BM, a.M - m0);
        const int lo_rows = min(BM_HALF, tile_rows);
        const int nm_lo = (lo_rows + 15) & ~15;
        const bool has_hi = tile_rows > BM_HALF;
        const int hi_rows = has_hi ? (tile_rows - BM_HALF) : 0;
        const int nm_hi = has_hi ? ((hi_rows + 15) & ~15) : 0;
        const uint32_t idesc_lo = idesc_e4m3((uint32_t)nm_lo);
        const uint32_t idesc_hi = has_hi ? idesc_e4m3((uint32_t)nm_hi) : 0u;
        const uint32_t* Tb = a.T + (size_t)pn * (size_t)a.stride_nb;

        const uint8_t* b_src_lo[2];
        const uint8_t* b_src_hi[2];
        bool b_ok_lo[2], b_ok_hi[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int rl = m0 + b_r[u];
            b_ok_lo[u] = rl < a.M;
            b_src_lo[u] = a.xh8 + (size_t)(b_ok_lo[u] ? rl : 0) * a.K + b_c[u] * 16;
            const int rh = m0 + BM_HALF + b_r[u];
            b_ok_hi[u] = rh < a.M;
            b_src_hi[u] = a.xh8 + (size_t)(b_ok_hi[u] ? rh : 0) * a.K + b_c[u] * 16;
        }
        const uint32_t* w_src[W_ITERS];
#pragma unroll
        for (int u = 0; u < W_ITERS; ++u) {
            w_src[u] = Tb + (size_t)w_kk[u] * (size_t)a.stride_k + w_rem[u] * 4;
        }

        auto load_stage = [&](int s, int slot) {
            uint8_t* bd_lo = s_b_base + slot * B_STAGE;
            const int k0 = s * BK;
            if (b_r[0] < nm_lo) {
                if (b_ok_lo[0]) cp_async16_l2(bd_lo + b_dst[0], b_src_lo[0] + k0);
                else cp_async16_z(bd_lo + b_dst[0], b_src_lo[0], false);
            }
            if (nm_lo > 64 && b_r[1] < nm_lo) {
                if (b_ok_lo[1]) cp_async16_l2(bd_lo + b_dst[1], b_src_lo[1] + k0);
                else cp_async16_z(bd_lo + b_dst[1], b_src_lo[1], false);
            }
            if (has_hi) {
                uint8_t* bd_hi = bd_lo + B_HALF;
                if (b_r[0] < nm_hi) {
                    if (b_ok_hi[0]) cp_async16_l2(bd_hi + b_dst[0], b_src_hi[0] + k0);
                    else cp_async16_z(bd_hi + b_dst[0], b_src_hi[0], false);
                }
                if (nm_hi > 64 && b_r[1] < nm_hi) {
                    if (b_ok_hi[1]) cp_async16_l2(bd_hi + b_dst[1], b_src_hi[1] + k0);
                    else cp_async16_z(bd_hi + b_dst[1], b_src_hi[1], false);
                }
            }
            uint32_t* wd = reinterpret_cast<uint32_t*>(s_w_base + slot * W_STAGE);
            const size_t woff = (size_t)s * w_stage_stride;
#pragma unroll
            for (int u = 0; u < W_ITERS; ++u) {
                if (w_live[u]) cp_async16_l2(wd + w_dst_u32[u], w_src[u] + woff);
            }
            cp_commit();
        };

        // Prologue: issue stage 0 & stage 1 cp.async, wait stage 0 (cp_wait<1>), decode W[0] -> A[0].
        load_stage(0, 0);
        if (S > 1) {
            load_stage(1, 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        decode_stage_w_to_a<K2>(
            reinterpret_cast<const uint32_t*>(s_w_base),
            reinterpret_cast<uint32_t*>(s_a_base), warp, lane, lword, w1_idx, w2_idx, loff);
        proxy_fence();
        __syncthreads();

        int cur_bw = 0, nxt_bw = 1, pref_bw = 2;

#pragma unroll 1
        for (int s = 0; s < S; ++s) {
            const int cur_a = s & 1, nxt_a = cur_a ^ 1;
            const uint32_t cur_bar = cur_a ? bar1 : bar0;
            const uint32_t nxt_bar = nxt_a ? bar1 : bar0;

            // 1. Issue MMA s asynchronously on A[cur_a], B[cur_bw] -> commit cur_bar.
            if (warp == 0) {
                tc_after();
                const uint32_t a_addr = su32(s_a_base + cur_a * A_STAGE);
                const uint32_t b_lo_addr = su32(s_b_base + cur_bw * B_STAGE);
                const uint32_t acc_f = (s > 0) ? 1u : 0u;
                mma_e4m3(tm, kdesc_e4m3(a_addr, 128, 0), kdesc_e4m3(b_lo_addr, BM_HALF, 0), idesc_lo, acc_f);
                mma_e4m3(tm, kdesc_e4m3(a_addr, 128, 1), kdesc_e4m3(b_lo_addr, BM_HALF, 1), idesc_lo, 1u);
                if (has_hi) {
                    const uint32_t b_hi_addr = b_lo_addr + B_HALF;
                    mma_e4m3(tm + 128u, kdesc_e4m3(a_addr, 128, 0), kdesc_e4m3(b_hi_addr, BM_HALF, 0), idesc_hi, acc_f);
                    mma_e4m3(tm + 128u, kdesc_e4m3(a_addr, 128, 1), kdesc_e4m3(b_hi_addr, BM_HALF, 1), idesc_hi, 1u);
                }
                commit_e(cur_bar);
            }

            // 2. Wait ONLY on previous MMA (s-1 -> nxt_bar), freeing A[nxt_a] and B[pref_bw] while MMA s runs!
            if (s >= 1) {
                const uint32_t nxt_par = nxt_a ? par1 : par0;
                bar_wait(nxt_bar, nxt_par);
                if (nxt_a) par1 ^= 1u; else par0 ^= 1u;
            }

            // 3. Overlapped with MMA s: issue prefetch s+2 -> pref_bw, wait s+1, decode W[nxt_bw] -> A[nxt_a].
            if (s + 1 < S) {
                if (s + 2 < S) {
                    load_stage(s + 2, pref_bw);
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                __syncthreads();
                decode_stage_w_to_a<K2>(
                    reinterpret_cast<const uint32_t*>(s_w_base + nxt_bw * W_STAGE),
                    reinterpret_cast<uint32_t*>(s_a_base + nxt_a * A_STAGE), warp, lane, lword, w1_idx, w2_idx, loff);
                proxy_fence();
                __syncthreads();
            }

            const int tmp_bw = cur_bw;
            cur_bw = nxt_bw;
            nxt_bw = pref_bw;
            pref_bw = tmp_bw;
        }

        // Wait final MMA (S-1) before draining TMEM.
        {
            const int last_a = (S - 1) & 1;
            const uint32_t last_bar = last_a ? bar1 : bar0;
            const uint32_t last_par = last_a ? par1 : par0;
            bar_wait(last_bar, last_par);
            if (last_a) par1 ^= 1u; else par0 ^= 1u;
        }
        __syncthreads();
        tc_after();

        // Epilogue: reuse smem[0..] (16,896 B), 32 rows/iter across all tile_rows <= 256 (tm+0..127 & tm+128..255).
        float* E = reinterpret_cast<float*>(smem);
        const int col_n = pn * 128 + 4 * lane;
        const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(a.svh + col_n));
        const half* hsv = reinterpret_cast<const half*>(&sv2);
        float fsv[4], fbb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) fsv[j] = __half2float(hsv[j]) * HAD_SCALE;
        if (has_bias) {
            const uint2 b2 = __ldg(reinterpret_cast<const uint2*>(a.bias + col_n));
            const half* hbb = reinterpret_cast<const half*>(&b2);
#pragma unroll
            for (int j = 0; j < 4; ++j) fbb[j] = __half2float(hbb[j]);
        }

        for (int g32 = 0; g32 < tile_rows; g32 += 32) {
            if (g32 > 0) __syncthreads();
            const int col_base = g32 + sub * 16;
            if (col_base < tile_rows) {
                uint32_t v[16];
                ld32x32x16(tm + ((uint32_t)(32 * q) << 16) + (uint32_t)col_base, v);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    E[(size_t)(sub * 16 + r) * EP_STRIDE + 32 * q + lane] = __uint_as_float(v[r]);
                }
            }
            __syncthreads();
            const int rem = min(32, tile_rows - g32);
            for (int r = warp; r < rem; r += 8) {
                const int grow = m0 + g32 + r;
                const float rsc = a.xs[grow];
                const float4 e4 = *reinterpret_cast<const float4*>(E + (size_t)r * EP_STRIDE + 4 * lane);
                float outv[4] = { e4.x, e4.y, e4.z, e4.w };
                fwht128(outv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = fsv[j] * rsc;
                    outv[j] = has_bias ? __fmaf_rn(outv[j], sc, fbb[j]) : __fmul_rn(outv[j], sc);
                }
                const size_t at = (size_t)grow * a.y_ld + col_n;
                if (a.y_f32) {
                    *reinterpret_cast<float4*>(static_cast<float*>(a.y) + at) = make_float4(outv[0], outv[1], outv[2], outv[3]);
                } else {
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(outv[0], outv[1]);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(outv[2], outv[3]);
                    uint2 u;
                    u.x = *reinterpret_cast<uint32_t*>(&b0);
                    u.y = *reinterpret_cast<uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(a.y) + at) = u;
                }
            }
        }
        tc_before();
        __syncthreads();
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 256);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_DENSE_ENTRY(K2)                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 2)                                            \
    tf_thor_exl3_dense_fp8_k##K2(const ThorDenseArgs a) {                                           \
        dense_fp8_body<K2>(a);                                                                      \
    }

TF_THOR_DENSE_ENTRY(5)
TF_THOR_DENSE_ENTRY(6)
TF_THOR_DENSE_ENTRY(7)
TF_THOR_DENSE_ENTRY(8)
TF_THOR_DENSE_ENTRY(9)
TF_THOR_DENSE_ENTRY(10)
TF_THOR_DENSE_ENTRY(12)
#undef TF_THOR_DENSE_ENTRY

// ---------------------------------------------------------------------------------------------------------------
// 3. Plan-Grouped Routed MoE Input Rotation: x [M, D] BF16 -> contiguous k16-perm E4M3 xg8/xu8 + FP32 xgs/xus
//    - shared_input == 1: grid = (M, 1, 1), rotates M rows once into xg8[row] / xgs[row].
//    - shared_input == 0: grid = (4, max_items, 1) (up to 32 rows/CTA of 128-row item), caches suh_g[e] & suh_u[e]
//                         ONCE in SMEM (for D <= 4096), writes contiguously to xg8[first+r]/xu8[first+r]!
//    - Specialized for nblks <= 16 (D <= 2048, bg[2][4], bu[2][4] -> low register pressure, high occupancy).
// ---------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_exl3_moe_rot_fp8(
        const __nv_bfloat16* __restrict__ x, int x_stride,
        const int* __restrict__ items,
        const int* __restrict__ counts,
        const int* __restrict__ members,
        const half* __restrict__ suh_g, const half* __restrict__ suh_u,
        uint8_t* __restrict__ xg8, uint8_t* __restrict__ xu8,
        float* __restrict__ xgs, float* __restrict__ xus,
        int M, int D, int slots, int experts, int skip_id, int shared_input) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblks = D >> 7;
    __shared__ float sm_g[2][8], sm_u[2][8];

    if (shared_input) {
        const int row = blockIdx.x;
        if (row >= M) return;
        if (nblks <= 16) {
            float bg[2][4];
            float amax = 0.0f;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int blk = warp + bi * 8;
                if (blk < nblks) {
                    const int col = blk * 128 + 4 * lane;
                    const uint2 xr2 = tf_common::ld_nc2(x + (size_t)row * x_stride + col);
                    const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh_g + col));
                    const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
                    const half* hs = reinterpret_cast<const half*>(&s2);
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(hs[j]);
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] *= HAD_SCALE;
                        bg[bi][j] = v[j];
                        amax = fmaxf(amax, fabsf(v[j]));
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (lane == 0) sm_g[0][warp] = amax;
            __syncthreads();
            if (warp == 0) {
                float m = (lane < 8) ? sm_g[0][lane] : 0.0f;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
                if (lane == 0) {
                    const float sc = fmaxf(m, 1e-12f) / 448.0f;
                    sm_g[0][0] = 1.0f / sc;
                    xgs[row] = sc;
                }
            }
            __syncthreads();
            const float inv_s = sm_g[0][0];
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int blk = warp + bi * 8;
                if (blk < nblks) {
                    const int col = blk * 128 + 4 * lane;
                    st_global_cs_u32(xg8 + (size_t)row * D + col, pack_k16_perm_e4m3(bg[bi], inv_s, lane));
                }
            }
        } else {
            float amax = 0.0f;
            for (int blk = warp; blk < nblks; blk += 8) {
                const int col = blk * 128 + 4 * lane;
                const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col);
                const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh_g + col));
                const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
                const half* hs = reinterpret_cast<const half*>(&s2);
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(hs[j]);
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * HAD_SCALE));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (lane == 0) sm_g[0][warp] = amax;
            __syncthreads();
            if (warp == 0) {
                float m = (lane < 8) ? sm_g[0][lane] : 0.0f;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
                if (lane == 0) {
                    const float sc = fmaxf(m, 1e-12f) / 448.0f;
                    sm_g[0][0] = 1.0f / sc;
                    xgs[row] = sc;
                }
            }
            __syncthreads();
            const float inv_s = sm_g[0][0];
            for (int blk = warp; blk < nblks; blk += 8) {
                const int col = blk * 128 + 4 * lane;
                const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col);
                const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh_g + col));
                const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
                const half* hs = reinterpret_cast<const half*>(&s2);
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(hs[j]);
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                st_global_cs_u32(xg8 + (size_t)row * D + col, pack_k16_perm_e4m3(v, inv_s, lane));
            }
        }
        return;
    }

    // Plan-grouped non-shared-input routed MoE: grid = (4, max_items, 1), up to 32 contiguous item rows per CTA.
    const int chunk = blockIdx.x;  // 0..3
    const int item = blockIdx.y;
    const int n_items = __ldg(counts);
    if (item >= n_items) return;
    const int e = __ldg(items + 3 * item);
    const int first = __ldg(items + 3 * item + 1);
    const int cnt = __ldg(items + 3 * item + 2);
    const int r_start = chunk * 32;
    if (r_start >= cnt || e < 0 || e >= experts || e == skip_id) return;
    const int r_end = min(r_start + 32, cnt);

    extern __shared__ __align__(16) half s_suh[];
    const bool use_smem_suh = (D <= 4096);
    half* s_sg = s_suh;
    half* s_su = s_suh + D;
    const half* g_sg = suh_g + (size_t)e * D;
    const half* g_su = suh_u + (size_t)e * D;

    if (use_smem_suh) {
        const uint4* sg_src = reinterpret_cast<const uint4*>(g_sg);
        const uint4* su_src = reinterpret_cast<const uint4*>(g_su);
        uint4* sg_dst = reinterpret_cast<uint4*>(s_sg);
        uint4* su_dst = reinterpret_cast<uint4*>(s_su);
        const int vec8 = D >> 3;
        for (int i = tid; i < vec8; i += 256) {
            sg_dst[i] = __ldg(sg_src + i);
            su_dst[i] = __ldg(su_src + i);
        }
        __syncthreads();
    }

    if (nblks <= 16) {
        // Fast low-register path for D <= 2048: suh_g/suh_u pinned in SMEM, bg[2][4] & bu[2][4] in registers!
        float bg[2][4], bu[2][4];
        for (int r = r_start; r < r_end; ++r) {
            const int slot_pos = first + r;
            const int m = __ldg(members + slot_pos);
            const int row = m / slots;
            const int pp = r & 1;
            float amax_g = 0.0f, amax_u = 0.0f;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int blk = warp + bi * 8;
                if (blk < nblks) {
                    const int col = blk * 128 + 4 * lane;
                    const uint2 xr2 = __ldg(reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col));
                    const uint2 sg2 = *reinterpret_cast<const uint2*>(s_sg + col);
                    const uint2 su2 = *reinterpret_cast<const uint2*>(s_su + col);
                    const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
                    const half* hsg = reinterpret_cast<const half*>(&sg2);
                    const half* hsu = reinterpret_cast<const half*>(&su2);
                    float vg[4], vu[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xv = __bfloat162float(xr[j]);
                        vg[j] = xv * __half2float(hsg[j]);
                        vu[j] = xv * __half2float(hsu[j]);
                    }
                    fwht128(vg, lane);
                    fwht128(vu, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        vg[j] *= HAD_SCALE;
                        vu[j] *= HAD_SCALE;
                        bg[bi][j] = vg[j];
                        bu[bi][j] = vu[j];
                        amax_g = fmaxf(amax_g, fabsf(vg[j]));
                        amax_u = fmaxf(amax_u, fabsf(vu[j]));
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax_g = fmaxf(amax_g, __shfl_xor_sync(0xffffffffu, amax_g, off));
                amax_u = fmaxf(amax_u, __shfl_xor_sync(0xffffffffu, amax_u, off));
            }
            if (lane == 0) { sm_g[pp][warp] = amax_g; sm_u[pp][warp] = amax_u; }
            __syncthreads();
            if (warp == 0) {
                float mg = (lane < 8) ? sm_g[pp][lane] : 0.0f;
                float mu = (lane < 8) ? sm_u[pp][lane] : 0.0f;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
                    mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, off));
                }
                if (lane == 0) {
                    const float sc_g = fmaxf(mg, 1e-12f) / 448.0f;
                    const float sc_u = fmaxf(mu, 1e-12f) / 448.0f;
                    sm_g[pp][0] = 1.0f / sc_g;
                    sm_u[pp][0] = 1.0f / sc_u;
                    xgs[slot_pos] = sc_g;
                    xus[slot_pos] = sc_u;
                }
            }
            __syncthreads();
            const float inv_g = sm_g[pp][0], inv_u = sm_u[pp][0];
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int blk = warp + bi * 8;
                if (blk < nblks) {
                    const int col = blk * 128 + 4 * lane;
                    st_global_cs_u32(xg8 + (size_t)slot_pos * D + col, pack_k16_perm_e4m3(bg[bi], inv_g, lane));
                    st_global_cs_u32(xu8 + (size_t)slot_pos * D + col, pack_k16_perm_e4m3(bu[bi], inv_u, lane));
                }
            }
        }
        return;
    }

    // General D > 2048 fallback (two-pass using SMEM suh for D <= 4096 or global __ldg for D > 4096, 0 spills).
    for (int r = r_start; r < r_end; ++r) {
        const int slot_pos = first + r;
        const int m = __ldg(members + slot_pos);
        const int row = m / slots;
        const int pp = r & 1;
        float amax_g = 0.0f, amax_u = 0.0f;
        for (int blk = warp; blk < nblks; blk += 8) {
            const int col = blk * 128 + 4 * lane;
            const uint2 xr2 = __ldg(reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col));
            const uint2 sg2 = use_smem_suh ? *reinterpret_cast<const uint2*>(s_sg + col)
                                           : __ldg(reinterpret_cast<const uint2*>(g_sg + col));
            const uint2 su2 = use_smem_suh ? *reinterpret_cast<const uint2*>(s_su + col)
                                           : __ldg(reinterpret_cast<const uint2*>(g_su + col));
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
            const half* hsg = reinterpret_cast<const half*>(&sg2);
            const half* hsu = reinterpret_cast<const half*>(&su2);
            float vg[4], vu[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xv = __bfloat162float(xr[j]);
                vg[j] = xv * __half2float(hsg[j]);
                vu[j] = xv * __half2float(hsu[j]);
            }
            fwht128(vg, lane);
            fwht128(vu, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax_g = fmaxf(amax_g, fabsf(vg[j] * HAD_SCALE));
                amax_u = fmaxf(amax_u, fabsf(vu[j] * HAD_SCALE));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax_g = fmaxf(amax_g, __shfl_xor_sync(0xffffffffu, amax_g, off));
            amax_u = fmaxf(amax_u, __shfl_xor_sync(0xffffffffu, amax_u, off));
        }
        if (lane == 0) { sm_g[pp][warp] = amax_g; sm_u[pp][warp] = amax_u; }
        __syncthreads();
        if (warp == 0) {
            float mg = (lane < 8) ? sm_g[pp][lane] : 0.0f;
            float mu = (lane < 8) ? sm_u[pp][lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
                mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, off));
            }
            if (lane == 0) {
                const float sc_g = fmaxf(mg, 1e-12f) / 448.0f;
                const float sc_u = fmaxf(mu, 1e-12f) / 448.0f;
                sm_g[pp][0] = 1.0f / sc_g;
                sm_u[pp][0] = 1.0f / sc_u;
                xgs[slot_pos] = sc_g;
                xus[slot_pos] = sc_u;
            }
        }
        __syncthreads();
        const float inv_g = sm_g[pp][0], inv_u = sm_u[pp][0];
        for (int blk = warp; blk < nblks; blk += 8) {
            const int col = blk * 128 + 4 * lane;
            const uint2 xr2 = __ldg(reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col));
            const uint2 sg2 = use_smem_suh ? *reinterpret_cast<const uint2*>(s_sg + col)
                                           : __ldg(reinterpret_cast<const uint2*>(g_sg + col));
            const uint2 su2 = use_smem_suh ? *reinterpret_cast<const uint2*>(s_su + col)
                                           : __ldg(reinterpret_cast<const uint2*>(g_su + col));
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
            const half* hsg = reinterpret_cast<const half*>(&sg2);
            const half* hsu = reinterpret_cast<const half*>(&su2);
            float vg[4], vu[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xv = __bfloat162float(xr[j]);
                vg[j] = xv * __half2float(hsg[j]);
                vu[j] = xv * __half2float(hsu[j]);
            }
            fwht128(vg, lane);
            fwht128(vu, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) { vg[j] *= HAD_SCALE; vu[j] *= HAD_SCALE; }
            st_global_cs_u32(xg8 + (size_t)slot_pos * D + col, pack_k16_perm_e4m3(vg, inv_g, lane));
            st_global_cs_u32(xu8 + (size_t)slot_pos * D + col, pack_k16_perm_e4m3(vu, inv_u, lane));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Routed MoE Gate+Up Prefill: Persistent 2-CTA/SM tcgen05, TPM=128, 256 TMEM cols (128 D_gate + 128 D_up)
//    Pure ALU decode + 4-slot B/W ring overlapped cp_wait<1> pipeline + SwiGLU + fused down input rot -> xd8/xds
// ---------------------------------------------------------------------------------------------------------------

struct ThorMoeGuArgs {
    const uint8_t* xg8;
    const uint8_t* xu8;
    const float* xgs;
    const float* xus;
    const uint64_t* Tg;
    const uint64_t* Tu;
    const int* items;
    const int* counts;
    const int* members;
    const half* svh_g;
    const half* svh_u;
    const half* suh_d;
    uint8_t* xd8;
    float* xds;
    const int* expert_k2;
    int D, I, slots, experts, skip_id, shared_input, act_mode;
    float limit;
};
static_assert(sizeof(ThorMoeGuArgs) == 152, "ThorMoeGuArgs ABI size mismatch with Zig");

template <int K2>
__host__ __device__ constexpr int moe_gu_smem_bytes() {
    constexpr int A_BYTES = 2 * 128 * 64;             // 16,384 B (s_a_g + s_a_u)
    constexpr int B_BYTES = 4 * 128 * 64;             // 32,768 B (4-slot B ring, TPM=128)
    constexpr int W_BYTES = 4 * 32 * 4 * K2 * 4;      //  2,048 * K2 B (4-slot W ring)
    return A_BYTES + B_BYTES + W_BYTES;               // 59,392 B (K2=5) .. 65,536 B (K2=8) <= 113 KiB
}

template <int K2>
__device__ __forceinline__ void moe_gu_fp8_body(const ThorMoeGuArgs a) {
#if TF_THOR_EXL3_TC
    static_assert(moe_gu_smem_bytes<K2>() + 2048 <= MAX_CTA_SMEM, "MoE GU CTA SMEM must fit 2 CTAs/SM on Thor");
    static_assert(K2 <= 8, "MoE GU supports K2 <= 8 (1 cp.async W piece/thread)");
    constexpr int TPM = 128, BK = 64, TW = tile_words<K2>();
    constexpr int A_STAGE = 128 * 64;     // 8,192 B
    constexpr int B_STAGE = TPM * BK;     // 8,192 B
    constexpr int W_STAGE = 32 * TW * 4;  // 512 * K2 B
    constexpr int A_OFF = 0;
    constexpr int B_OFF = A_OFF + 2 * A_STAGE;
    constexpr int W_OFF = B_OFF + 4 * B_STAGE;
    constexpr int W_TOTAL = 32 * K2;      // <= 256 (1 piece/thread!)

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t mma_bar[2];
    __shared__ uint32_t tslot;
    __shared__ int x_row_sh[TPM];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    uint8_t* s_a_g = smem + A_OFF;
    uint8_t* s_a_u = smem + A_OFF + A_STAGE;
    uint8_t* s_b_base = smem + B_OFF;
    uint8_t* s_w_base = smem + W_OFF;
    const uint32_t bar_g = su32(&mma_bar[0]);
    const uint32_t bar_u = su32(&mma_bar[1]);

    if (tid == 0) {
        bar_init(bar_g, 1);
        bar_init(bar_u, 1);
        bar_init_fence();
    }
    if (warp == 0) tm_alloc(su32(&tslot), 256);  // 128 cols D_gate + 128 cols D_up -> 2 CTAs/SM in 512 cols
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = tslot;

    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);

    const int n_items = __ldg(a.counts);
    const int nblks = a.I >> 7;
    const int ntiles = a.I >> 4;
    const int total_units = n_items * nblks;
    const int S = a.D >> 6;  // D / 64 (D % 128 == 0 => S >= 2)
    const size_t w_k_stride = (size_t)ntiles * TW;
    const size_t w_stage_stride = (size_t)4 * w_k_stride;

    uint32_t b_dst[2];
    int b_r[2], b_c[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        b_r[u] = idx >> 2;  // 0..63 (u=0), 64..127 (u=1)
        b_c[u] = idx & 3;
        b_dst[u] = (uint32_t)(b_c[u] * (TPM * 16) + b_r[u] * 16);
    }
    const bool w_live = tid < W_TOTAL;
    const int w_kk = w_live ? (tid / (8 * K2)) : 0;
    const int w_rem = w_live ? (tid % (8 * K2)) : 0;
    const uint32_t w_dst_u32 = w_live ? (uint32_t)(w_kk * 8 * TW + w_rem * 4) : 0u;

    uint32_t par_g = 0u, par_u = 0u;

    for (int u = blockIdx.x; u < total_units; u += gridDim.x) {
        const int item = u / nblks;
        const int cb = u - item * nblks;
        const int e = __ldg(a.items + 3 * item);
        const int first = __ldg(a.items + 3 * item + 1);
        const int cnt = __ldg(a.items + 3 * item + 2);
        if (cnt <= 0 || e < 0 || e >= a.experts || e == a.skip_id) continue;
        if (a.expert_k2 && __ldg(a.expert_k2 + e) != K2) continue;

        if (tid < TPM) {
            if (tid < cnt) {
                x_row_sh[tid] = a.shared_input ? (__ldg(a.members + first + tid) / a.slots) : (first + tid);
            } else {
                x_row_sh[tid] = -1;
            }
        }
        __syncthreads();

        const int nm = (cnt + 15) & ~15;
        const uint32_t idesc = idesc_e4m3((uint32_t)nm);
        const uint32_t* Tg_b = reinterpret_cast<const uint32_t*>(__ldg(a.Tg + e)) + (size_t)(cb * 8) * TW;
        const uint32_t* Tu_b = reinterpret_cast<const uint32_t*>(__ldg(a.Tu + e)) + (size_t)(cb * 8) * TW;
        const uint32_t* wg_src = Tg_b + (size_t)w_kk * w_k_stride + w_rem * 4;
        const uint32_t* wu_src = Tu_b + (size_t)w_kk * w_k_stride + w_rem * 4;

        const uint8_t* bg_src[2];
        const uint8_t* bu_src[2];
        bool b_ok[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int xr_t = x_row_sh[b_r[p]];
            b_ok[p] = (b_r[p] < nm) && (xr_t >= 0);
            const size_t row_off = (size_t)(b_ok[p] ? xr_t : 0) * a.D + b_c[p] * 16;
            bg_src[p] = a.xg8 + row_off;
            bu_src[p] = a.xu8 + row_off;
        }

        auto load_gate = [&](int s, int slot) {
            uint8_t* bd = s_b_base + slot * B_STAGE;
            const int k0 = s * BK;
            if (b_r[0] < nm) {
                if (b_ok[0]) cp_async16_l2(bd + b_dst[0], bg_src[0] + k0);
                else cp_async16_z(bd + b_dst[0], bg_src[0], false);
            }
            if (nm > 64 && b_r[1] < nm) {
                if (b_ok[1]) cp_async16_l2(bd + b_dst[1], bg_src[1] + k0);
                else cp_async16_z(bd + b_dst[1], bg_src[1], false);
            }
            if (w_live) {
                cp_async16_l2(reinterpret_cast<uint32_t*>(s_w_base + slot * W_STAGE) + w_dst_u32,
                              wg_src + (size_t)s * w_stage_stride);
            }
            cp_commit();
        };
        auto load_up = [&](int s, int slot) {
            if (!a.shared_input) {
                uint8_t* bd = s_b_base + slot * B_STAGE;
                const int k0 = s * BK;
                if (b_r[0] < nm) {
                    if (b_ok[0]) cp_async16_l2(bd + b_dst[0], bu_src[0] + k0);
                    else cp_async16_z(bd + b_dst[0], bu_src[0], false);
                }
                if (nm > 64 && b_r[1] < nm) {
                    if (b_ok[1]) cp_async16_l2(bd + b_dst[1], bu_src[1] + k0);
                    else cp_async16_z(bd + b_dst[1], bu_src[1], false);
                }
            }
            if (w_live) {
                cp_async16_l2(reinterpret_cast<uint32_t*>(s_w_base + slot * W_STAGE) + w_dst_u32,
                              wu_src + (size_t)s * w_stage_stride);
            }
            cp_commit();
        };

        // Prologue: issue Gate[0] -> slot 0, Up[0] -> slot 1, wait Gate[0] (cp_wait<1>), decode Gate[0] -> s_a_g.
        load_gate(0, 0);
        load_up(0, 1);
        cp_wait<1>();
        __syncthreads();
        decode_stage_w_to_a<K2>(
            reinterpret_cast<const uint32_t*>(s_w_base),
            reinterpret_cast<uint32_t*>(s_a_g), warp, lane, lword, w1_idx, w2_idx, loff);
        proxy_fence();
        __syncthreads();

        // Interleaved Gate[s] (t=2s) + Up[s] (t=2s+1) 4-slot overlapped cp_wait<1> pipeline.
#pragma unroll 1
        for (int s = 0; s < S; ++s) {
            const int g_slot = (2 * s) & 3;
            const int u_slot = (2 * s + 1) & 3;
            const int ng_slot = (2 * s + 2) & 3;
            const int nu_slot = (2 * s + 3) & 3;
            const uint32_t bg_addr = su32(s_b_base + g_slot * B_STAGE);
            const uint32_t bu_addr = a.shared_input ? bg_addr : su32(s_b_base + u_slot * B_STAGE);
            const uint32_t acc_f = (s > 0) ? 1u : 0u;

            // --- Sub-step 2s: Gate[s] MMA -> tm+0 (commits bar_g) ---
            if (warp == 0) {
                tc_after();
                const uint32_t ag = su32(s_a_g);
                mma_e4m3(tm, kdesc_e4m3(ag, 128, 0), kdesc_e4m3(bg_addr, TPM, 0), idesc, acc_f);
                mma_e4m3(tm, kdesc_e4m3(ag, 128, 1), kdesc_e4m3(bg_addr, TPM, 1), idesc, 1u);
                commit_e(bar_g);
            }
            // Wait previous Up[s-1] MMA (frees s_a_u & B[ng_slot] for shared_input) while Gate[s] MMA runs!
            if (s > 0) {
                bar_wait(bar_u, par_u);
                par_u ^= 1u;
            }
            // Prefetch Gate[s+1] -> ng_slot, wait Up[s] -> u_slot, decode W_u[s] -> s_a_u!
            if (s + 1 < S) {
                load_gate(s + 1, ng_slot);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            decode_stage_w_to_a<K2>(
                reinterpret_cast<const uint32_t*>(s_w_base + u_slot * W_STAGE),
                reinterpret_cast<uint32_t*>(s_a_u), warp, lane, lword, w1_idx, w2_idx, loff);
            proxy_fence();
            __syncthreads();

            // --- Sub-step 2s+1: Up[s] MMA -> tm+128 (commits bar_u) ---
            if (warp == 0) {
                tc_after();
                const uint32_t au = su32(s_a_u);
                mma_e4m3(tm + 128u, kdesc_e4m3(au, 128, 0), kdesc_e4m3(bu_addr, TPM, 0), idesc, acc_f);
                mma_e4m3(tm + 128u, kdesc_e4m3(au, 128, 1), kdesc_e4m3(bu_addr, TPM, 1), idesc, 1u);
                commit_e(bar_u);
            }
            // Wait Gate[s] MMA (frees s_a_g & B[nu_slot]) while Up[s] MMA runs!
            bar_wait(bar_g, par_g);
            par_g ^= 1u;
            // If next K-step exists: prefetch Up[s+1] -> nu_slot, wait Gate[s+1] -> ng_slot, decode W_g[s+1] -> s_a_g!
            if (s + 1 < S) {
                load_up(s + 1, nu_slot);
                cp_wait<1>();
                __syncthreads();
                decode_stage_w_to_a<K2>(
                    reinterpret_cast<const uint32_t*>(s_w_base + ng_slot * W_STAGE),
                    reinterpret_cast<uint32_t*>(s_a_g), warp, lane, lword, w1_idx, w2_idx, loff);
                proxy_fence();
                __syncthreads();
            }
        }

        // Wait final Up[S-1] MMA before draining TMEM.
        bar_wait(bar_u, par_u);
        par_u ^= 1u;
        __syncthreads();
        tc_after();

        // Epilogue: parallel TMEM reads (warps 0..3 -> D_gate tm+0, warps 4..7 -> D_up tm+128), SwiGLU, * suh_d, fwht128 -> xd8/xds.
        float* Eg = reinterpret_cast<float*>(smem);
        float* Eu = Eg + 16 * EP_STRIDE;
        const int n = cb * 128 + 4 * lane;
        const uint2 sg2 = __ldg(reinterpret_cast<const uint2*>(a.svh_g + (size_t)e * a.I + n));
        const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(a.svh_u + (size_t)e * a.I + n));
        const uint2 sd2 = __ldg(reinterpret_cast<const uint2*>(a.suh_d + (size_t)e * a.I + n));
        const half* hsg = reinterpret_cast<const half*>(&sg2);
        const half* hsu = reinterpret_cast<const half*>(&su2);
        const half* hsd = reinterpret_cast<const half*>(&sd2);
        float fsg[4], fsu[4], fsd[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            fsg[j] = __half2float(hsg[j]) * HAD_SCALE;
            fsu[j] = __half2float(hsu[j]) * HAD_SCALE;
            fsd[j] = __half2float(hsd[j]);
        }

        for (int g16 = 0; g16 < cnt; g16 += 16) {
            if (g16 > 0) __syncthreads();
            uint32_t v[16];
            ld32x32x16(tm + (uint32_t)(sub * 128) + ((uint32_t)(32 * q) << 16) + (uint32_t)g16, v);
            float* dst_e = sub ? Eu : Eg;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                dst_e[(size_t)r * EP_STRIDE + 32 * q + lane] = __uint_as_float(v[r]);
            }
            __syncthreads();
            const int rem = min(16, cnt - g16);
            for (int r = warp; r < rem; r += 8) {
                const int slot_pos = first + g16 + r;
                const int xr = x_row_sh[g16 + r];
                const float sc_g = a.xgs[xr];
                const float sc_u = a.shared_input ? sc_g : a.xus[xr];
                const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)r * EP_STRIDE + 4 * lane);
                const float4 u4 = *reinterpret_cast<const float4*>(Eu + (size_t)r * EP_STRIDE + 4 * lane);
                float gv[4] = { g4.x, g4.y, g4.z, g4.w };
                float uv[4] = { u4.x, u4.y, u4.z, u4.w };
                fwht128(gv, lane);
                fwht128(uv, lane);
                float outv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float gg = gv[j] * fsg[j] * sc_g;
                    float uu = uv[j] * fsu[j] * sc_u;
                    float act;
                    if (a.act_mode == 0) {
                        gg = bf16r(gg);
                        uu = bf16r(uu);
                        if (a.limit > 0.0f) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
                        act = bf16r(bf16r(gg / (1.0f + expf(-gg))) * uu);
                    } else {
                        if (a.limit > 0.0f) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
                        act = (gg / (1.0f + expf(-gg))) * uu;
                    }
                    outv[j] = act * fsd[j];
                }
                fwht128(outv, lane);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    outv[j] *= HAD_SCALE;
                    amax = fmaxf(amax, fabsf(outv[j]));
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                const float sc = fmaxf(amax, 1e-12f) / 448.0f;
                const float inv_sc = 1.0f / sc;
                st_global_cs_u32(a.xd8 + (size_t)slot_pos * a.I + n, pack_k16_perm_e4m3(outv, inv_sc, lane));
                if (lane == 0) a.xds[(size_t)slot_pos * nblks + cb] = sc;
            }
        }
        tc_before();
        __syncthreads();
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 256);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_MOE_GU_ENTRY(K2)                                                                    \
    extern "C" __global__ void __launch_bounds__(256, 2)                                            \
    tf_thor_exl3_moe_gu_fp8_k##K2(const ThorMoeGuArgs a) {                                          \
        moe_gu_fp8_body<K2>(a);                                                                     \
    }

TF_THOR_MOE_GU_ENTRY(5)
TF_THOR_MOE_GU_ENTRY(7)
TF_THOR_MOE_GU_ENTRY(8)
#undef TF_THOR_MOE_GU_ENTRY

// ---------------------------------------------------------------------------------------------------------------
// 5. Routed MoE Down Prefill: Persistent 2-CTA/SM tcgen05, TPM=128, Double-Buffered TMEM (256 cols = 2 x 128),
//    3-stage overlapped cp_wait<1>, per-128K xds FMA (regs 0..63 + SMEM 64..127), FP32 or V_Y16 BF16 output!
// ---------------------------------------------------------------------------------------------------------------

struct ThorMoeDownArgs {
    const uint8_t* xd8;
    const float* xds;
    const uint64_t* Td;
    const int* items;
    const int* counts;
    const int* members;
    const half* svh_d;
    float* y_f32;
    const int* expert_k2;
    int I, D, experts, skip_id;
    int y16, _pad;
};
static_assert(sizeof(ThorMoeDownArgs) == 96, "ThorMoeDownArgs ABI size mismatch with Zig");

template <int K2>
__host__ __device__ constexpr int moe_down_smem_bytes() {
    constexpr int A_BYTES = 2 * 128 * 64;             // 16,384 B (2 stages decoded E4M3 W)
    constexpr int B_BYTES = 3 * 128 * 64;             // 24,576 B (3 stages E4M3 Xd, TPM=128)
    constexpr int W_BYTES = 3 * 32 * 4 * K2 * 4;      //  1,536 * K2 B (3 stages compressed W)
    constexpr int ACC_HI  = 64 * 128 * 4;             // 32,768 B (FP32 accumulators for rows 64..127)
    return A_BYTES + B_BYTES + W_BYTES + ACC_HI;      // 81,408 B (K2=5) .. 86,016 B (K2=8) <= 113 KiB
}

template <int K2>
__device__ __forceinline__ void moe_down_fp8_body(const ThorMoeDownArgs a) {
#if TF_THOR_EXL3_TC
    static_assert(moe_down_smem_bytes<K2>() + 2048 <= MAX_CTA_SMEM, "MoE Down CTA SMEM must fit 2 CTAs/SM on Thor");
    static_assert(K2 <= 8, "MoE Down supports K2 <= 8 (1 cp.async W piece/thread)");
    constexpr int TPM = 128, BK = 64, TW = tile_words<K2>();
    constexpr int A_STAGE = 128 * 64;     //  8,192 B
    constexpr int B_STAGE = TPM * BK;     //  8,192 B
    constexpr int W_STAGE = 32 * TW * 4;  //  512 * K2 B
    constexpr int A_OFF = 0;
    constexpr int B_OFF = A_OFF + 2 * A_STAGE;
    constexpr int W_OFF = B_OFF + 3 * B_STAGE;
    constexpr int ACC_HI_OFF = W_OFF + 3 * W_STAGE;
    constexpr int W_TOTAL = 32 * K2;      // <= 256 (1 piece/thread!)

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t mma_bar[2];
    __shared__ uint32_t tslot;
    __shared__ int rows_sh[TPM];
    __shared__ float sc_sh[TPM];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    uint8_t* s_a_base = smem + A_OFF;
    uint8_t* s_b_base = smem + B_OFF;
    uint8_t* s_w_base = smem + W_OFF;
    float* acc_hi = reinterpret_cast<float*>(smem + ACC_HI_OFF);
    const uint32_t bar0 = su32(&mma_bar[0]);
    const uint32_t bar1 = su32(&mma_bar[1]);

    if (tid == 0) {
        bar_init(bar0, 1);
        bar_init(bar1, 1);
        bar_init_fence();
    }
    if (warp == 0) tm_alloc(su32(&tslot), 256);  // 256 cols = 2 x 128 double-buffered TMEM -> 2 CTAs/SM
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = tslot;

    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);

    const int n_items = __ldg(a.counts);
    const int nblks_d = a.D >> 7;
    const int nblks_k = a.I >> 7;
    const int ntiles_d = a.D >> 4;
    const int total_units = n_items * nblks_d;
    const int S = a.I >> 6;  // I / 64 = 2 * nblks_k (even, S >= 2)
    const size_t w_k_stride = (size_t)ntiles_d * TW;
    const size_t w_stage_stride = (size_t)4 * w_k_stride;

    uint32_t b_dst[2];
    int b_r[2], b_c[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        b_r[u] = idx >> 2;  // 0..63 (u=0), 64..127 (u=1)
        b_c[u] = idx & 3;
        b_dst[u] = (uint32_t)(b_c[u] * (TPM * 16) + b_r[u] * 16);
    }
    const bool w_live = tid < W_TOTAL;
    const int w_kk = w_live ? (tid / (8 * K2)) : 0;
    const int w_rem = w_live ? (tid % (8 * K2)) : 0;
    const uint32_t w_dst_u32 = w_live ? (uint32_t)(w_kk * 8 * TW + w_rem * 4) : 0u;

    uint32_t par0 = 0u, par1 = 0u;

    for (int u = blockIdx.x; u < total_units; u += gridDim.x) {
        const int item = u / nblks_d;
        const int cb = u - item * nblks_d;
        const int e = __ldg(a.items + 3 * item);
        const int first = __ldg(a.items + 3 * item + 1);
        const int cnt = __ldg(a.items + 3 * item + 2);
        if (cnt <= 0 || e < 0 || e >= a.experts || e == a.skip_id) continue;
        if (a.expert_k2 && __ldg(a.expert_k2 + e) != K2) continue;

        if (tid < TPM) rows_sh[tid] = (tid < cnt) ? __ldg(a.members + first + tid) : -1;
        __syncthreads();

        const int nm = (cnt + 15) & ~15;
        const uint32_t idesc = idesc_e4m3((uint32_t)nm);
        const uint32_t* Td_b = reinterpret_cast<const uint32_t*>(__ldg(a.Td + e)) + (size_t)(cb * 8) * TW;
        const uint32_t* w_src = Td_b + (size_t)w_kk * w_k_stride + w_rem * 4;

        const uint8_t* b_src[2];
        bool b_ok[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            b_ok[p] = b_r[p] < cnt;
            b_src[p] = a.xd8 + (size_t)(b_ok[p] ? (first + b_r[p]) : 0) * a.I + b_c[p] * 16;
        }

        // Per-warp FP32 accumulator for rows 0..63 (sub=0: rows 0..31, sub=1: rows 32..63); rows 64..127 live in acc_hi.
        float acc[32];

        auto load_stage = [&](int s, int slot) {
            uint8_t* bd = s_b_base + slot * B_STAGE;
            const int k0 = s * BK;
            if (b_r[0] < nm) {
                if (b_ok[0]) cp_async16_l2(bd + b_dst[0], b_src[0] + k0);
                else cp_async16_z(bd + b_dst[0], b_src[0], false);
            }
            if (nm > 64 && b_r[1] < nm) {
                if (b_ok[1]) cp_async16_l2(bd + b_dst[1], b_src[1] + k0);
                else cp_async16_z(bd + b_dst[1], b_src[1], false);
            }
            if (w_live) {
                cp_async16_l2(reinterpret_cast<uint32_t*>(s_w_base + slot * W_STAGE) + w_dst_u32,
                              w_src + (size_t)s * w_stage_stride);
            }
            cp_commit();
        };

        auto drain_tmem_block = [&](uint32_t tm_src, bool first_blk) {
            tc_after();
            const int col = 32 * q + lane;
            const int r_lo = sub * 32;
            if (r_lo < cnt) {
                uint32_t v[16];
                ld32x32x16(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)r_lo, v);
                if (first_blk) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) acc[r] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_lo + r]);
                } else {
#pragma unroll
                    for (int r = 0; r < 16; ++r) acc[r] = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_lo + r], acc[r]);
                }
                if (r_lo + 16 < cnt) {
                    ld32x32x16(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)(r_lo + 16), v);
                    if (first_blk) {
#pragma unroll
                        for (int r = 0; r < 16; ++r) acc[16 + r] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_lo + 16 + r]);
                    } else {
#pragma unroll
                        for (int r = 0; r < 16; ++r) acc[16 + r] = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_lo + 16 + r], acc[16 + r]);
                    }
                }
            }
            const int r_hi = 64 + sub * 32;
            if (r_hi < cnt) {
                const int hi_base = sub * 32;
                uint32_t v[16];
                ld32x32x16(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)r_hi, v);
                if (first_blk) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        acc_hi[(size_t)(hi_base + r) * 128 + col] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_hi + r]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        float& dst = acc_hi[(size_t)(hi_base + r) * 128 + col];
                        dst = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_hi + r], dst);
                    }
                }
                if (r_hi + 16 < cnt) {
                    ld32x32x16(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)(r_hi + 16), v);
                    if (first_blk) {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            acc_hi[(size_t)(hi_base + 16 + r) * 128 + col] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_hi + 16 + r]);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            float& dst = acc_hi[(size_t)(hi_base + 16 + r) * 128 + col];
                            dst = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_hi + 16 + r], dst);
                        }
                    }
                }
            }
            tc_before();
        };

        // Prologue: issue stage 0 & stage 1 (S >= 2 always since I % 128 == 0), wait stage 0, decode W[0] -> A[0].
        load_stage(0, 0);
        load_stage(1, 1);
        cp_wait<1>();
        __syncthreads();
        decode_stage_w_to_a<K2>(
            reinterpret_cast<const uint32_t*>(s_w_base),
            reinterpret_cast<uint32_t*>(s_a_base), warp, lane, lword, w1_idx, w2_idx, loff);
        proxy_fence();
        __syncthreads();

        int cur_bw = 0, nxt_bw = 1, pref_bw = 2;

        // Loop over 128-K blocks b = 0..nblks_k-1 (each = even s=2b + odd s=2b+1) with double-buffered TMEM!
#pragma unroll 1
        for (int b = 0; b < nblks_k; ++b) {
            const int s_even = 2 * b;
            const int s_odd  = 2 * b + 1;
            const uint32_t tm_cur  = tm + (uint32_t)((b & 1) * 128);
            const uint32_t tm_prev = tm + (uint32_t)(((b - 1) & 1) * 128);

            // --- Even step s = 2b: starts fresh (acc=0) in tm_cur, commits bar0 ---
            if (warp == 0) {
                tc_after();
                const uint32_t a_addr = su32(s_a_base);
                const uint32_t b_addr = su32(s_b_base + cur_bw * B_STAGE);
                mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 0), kdesc_e4m3(b_addr, TPM, 0), idesc, 0u);
                mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 1), kdesc_e4m3(b_addr, TPM, 1), idesc, 1u);
                commit_e(bar0);
            }
            // Wait previous K-block's odd MMA (bar1 -> tm_prev ready, A[1] & B[pref_bw] free) while MMA s_even runs!
            if (b > 0) {
                bar_wait(bar1, par1);
                par1 ^= 1u;
                if (tid < TPM) sc_sh[tid] = (tid < cnt) ? a.xds[(size_t)(first + tid) * nblks_k + (b - 1)] : 0.0f;
            }
            if (s_even + 2 < S) {
                load_stage(s_even + 2, pref_bw);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            // Overlapped with MMA s_even on tm_cur: decode W[nxt_bw] -> A[1] AND drain tm_prev (K-block b-1)!
            decode_stage_w_to_a<K2>(
                reinterpret_cast<const uint32_t*>(s_w_base + nxt_bw * W_STAGE),
                reinterpret_cast<uint32_t*>(s_a_base + A_STAGE), warp, lane, lword, w1_idx, w2_idx, loff);
            proxy_fence();
            if (b > 0) {
                drain_tmem_block(tm_prev, b == 1);
            }
            __syncthreads();
            {
                const int t = cur_bw; cur_bw = nxt_bw; nxt_bw = pref_bw; pref_bw = t;
            }

            // --- Odd step s = 2b+1: accumulates (acc=1) into tm_cur, commits bar1 ---
            if (warp == 0) {
                tc_after();
                const uint32_t a_addr = su32(s_a_base + A_STAGE);
                const uint32_t b_addr = su32(s_b_base + cur_bw * B_STAGE);
                mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 0), kdesc_e4m3(b_addr, TPM, 0), idesc, 1u);
                mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 1), kdesc_e4m3(b_addr, TPM, 1), idesc, 1u);
                commit_e(bar1);
            }
            // Wait even MMA (bar0 -> A[0] & B[pref_bw] free) while MMA s_odd runs!
            bar_wait(bar0, par0);
            par0 ^= 1u;
            if (s_odd + 1 < S) {
                if (s_odd + 2 < S) {
                    load_stage(s_odd + 2, pref_bw);
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                __syncthreads();
                decode_stage_w_to_a<K2>(
                    reinterpret_cast<const uint32_t*>(s_w_base + nxt_bw * W_STAGE),
                    reinterpret_cast<uint32_t*>(s_a_base), warp, lane, lword, w1_idx, w2_idx, loff);
                proxy_fence();
                __syncthreads();
            }
            {
                const int t = cur_bw; cur_bw = nxt_bw; nxt_bw = pref_bw; pref_bw = t;
            }
        }

        // Drain final K-block (nblks_k - 1) from tm_last after waiting final odd MMA (bar1).
        bar_wait(bar1, par1);
        par1 ^= 1u;
        if (tid < TPM) sc_sh[tid] = (tid < cnt) ? a.xds[(size_t)(first + tid) * nblks_k + (nblks_k - 1)] : 0.0f;
        __syncthreads();
        drain_tmem_block(tm + (uint32_t)(((nblks_k - 1) & 1) * 128), nblks_k == 1);
        __syncthreads();

        // Epilogue: fwht128 * svh_d -> FP32 y_f32 [P, D] or V_Y16 BF16 upper half of each slot's FP32 row.
        float* E = reinterpret_cast<float*>(smem);  // 32 * 128 * 4 = 16,384 B (disjoint from acc_hi at >= 48 KiB!)
        const int n = cb * 128 + 4 * lane;
        const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(a.svh_d + (size_t)e * a.D + n));
        const half* hsv = reinterpret_cast<const half*>(&sv2);
        float fsv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) fsv[j] = __half2float(hsv[j]) * HAD_SCALE;

        auto finish_and_store = [&](int p, const float4& e4) {
            float outv[4] = { e4.x, e4.y, e4.z, e4.w };
            fwht128(outv, lane);
            if (a.y16) {
                __nv_bfloat162 b0 = __floats2bfloat162_rn(outv[0] * fsv[0], outv[1] * fsv[1]);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(outv[2] * fsv[2], outv[3] * fsv[3]);
                uint2 u2;
                u2.x = *reinterpret_cast<uint32_t*>(&b0);
                u2.y = *reinterpret_cast<uint32_t*>(&b1);
                __nv_bfloat16* y16_row = reinterpret_cast<__nv_bfloat16*>(a.y_f32) + (size_t)p * 2 * a.D + a.D + n;
                *reinterpret_cast<uint2*>(y16_row) = u2;
            } else {
                *reinterpret_cast<float4*>(a.y_f32 + (size_t)p * a.D + n) = make_float4(
                    outv[0] * fsv[0], outv[1] * fsv[1], outv[2] * fsv[2], outv[3] * fsv[3]);
            }
        };

        // Rows 0..63 from registers via E (32 rows/half).
        for (int hf = 0; hf < 2 && hf * 32 < cnt; ++hf) {
            if (hf > 0) __syncthreads();
            if (sub == hf) {
#pragma unroll
                for (int r = 0; r < 32; ++r) {
                    E[(size_t)r * 128 + 32 * q + lane] = acc[r];
                }
            }
            __syncthreads();
            const int rem = min(32, cnt - hf * 32);
            for (int r = warp; r < rem; r += 8) {
                const int p = rows_sh[hf * 32 + r];
                if (p < 0) continue;
                finish_and_store(p, *reinterpret_cast<const float4*>(E + (size_t)r * 128 + 4 * lane));
            }
        }
        // Rows 64..127 directly from SMEM acc_hi (already synchronized!).
        if (cnt > 64) {
            const int rem_hi = cnt - 64;
            for (int r = warp; r < rem_hi; r += 8) {
                const int p = rows_sh[64 + r];
                if (p < 0) continue;
                finish_and_store(p, *reinterpret_cast<const float4*>(acc_hi + (size_t)r * 128 + 4 * lane));
            }
        }
        __syncthreads();
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 256);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_MOE_DOWN_ENTRY(K2)                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 2)                                            \
    tf_thor_exl3_moe_down_fp8_k##K2(const ThorMoeDownArgs a) {                                      \
        moe_down_fp8_body<K2>(a);                                                                   \
    }

TF_THOR_MOE_DOWN_ENTRY(5)
TF_THOR_MOE_DOWN_ENTRY(7)
TF_THOR_MOE_DOWN_ENTRY(8)
#undef TF_THOR_MOE_DOWN_ENTRY

// ---------------------------------------------------------------------------------------------------------------
// 6. GPU Load-Time Lossless EXL3 mul1 -> [N, K] BF16 Dequant Kernel (for Head1b):
//    W_eff[n, k] = svh[n] * (H_K @ T @ H_N)[k, n] * suh[k] so x @ W_eff^T == (((x * suh) @ H_K) @ T) @ H_N * svh.
//    Grid: (K / 128, N / 128, 1), Block: (256, 1, 1), Dynamic SMEM: 128 * 129 * 4 = 66,048 B.
// ---------------------------------------------------------------------------------------------------------------

struct ThorDequantBf16Args {
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const half* suh;
    const half* svh;
    __nv_bfloat16* out;  // [N, K] row-major BF16
    int K, N, k2;
    int _pad;
};
static_assert(sizeof(ThorDequantBf16Args) == 64, "ThorDequantBf16Args ABI size mismatch with Zig");

template <int K2>
__device__ __forceinline__ void dequant_decode_block(
        const uint32_t* __restrict__ T_base, long long stride_k,
        float* __restrict__ s_mat, int warp, int lane) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const uint32_t* kt_ptr = T_base + (size_t)warp * (size_t)stride_k;
    const int k_base = warp * 16;
    const int k0 = k_base + value_row(lane, 0);
    const int k1 = k_base + value_row(lane, 1);
    const int k2 = k_base + value_row(lane, 2);
    const int k3 = k_base + value_row(lane, 3);
    const int c0 = value_col(lane, 0);
    const int c4 = value_col(lane, 4);

#pragma unroll 1
    for (int n_sub = 0; n_sub < 8; ++n_sub) {
        uint32_t w[LW];
        ldg_lane_words<K2>(kt_ptr + (size_t)n_sub * TW, lane, w);
        uint32_t b0[2], b1[2];
        decode_lane<K2, CB_MUL1>(w, lane, b0, b1);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&b0[0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&b0[1]));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&b1[0]));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&b1[1]));
        const int n0 = n_sub * 16 + c0;
        const int n4 = n_sub * 16 + c4;
        s_mat[k0 * DEQUANT_STRIDE + n0] = f0.x;
        s_mat[k1 * DEQUANT_STRIDE + n0] = f0.y;
        s_mat[k2 * DEQUANT_STRIDE + n0] = f1.x;
        s_mat[k3 * DEQUANT_STRIDE + n0] = f1.y;
        s_mat[k0 * DEQUANT_STRIDE + n4] = f2.x;
        s_mat[k1 * DEQUANT_STRIDE + n4] = f2.y;
        s_mat[k2 * DEQUANT_STRIDE + n4] = f3.x;
        s_mat[k3 * DEQUANT_STRIDE + n4] = f3.y;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_thor_exl3_dequant_bf16(const ThorDequantBf16Args a) {
    const int kb = blockIdx.x;
    const int nb = blockIdx.y;
    if (kb * 128 >= a.K || nb * 128 >= a.N) return;

    extern __shared__ __align__(16) float s_mat[];  // 128 * DEQUANT_STRIDE floats = 66,048 B
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t* T_base = a.T + (size_t)nb * (size_t)a.stride_nb + (size_t)(kb * 8) * (size_t)a.stride_k;

    // 1. Decode 8x8 = 64 16x16 EXL3 mul1 tiles into s_mat[k, n] in exact FP16->FP32.
    switch (a.k2) {
        case 5:  dequant_decode_block<5>(T_base, a.stride_k, s_mat, warp, lane); break;
        case 6:  dequant_decode_block<6>(T_base, a.stride_k, s_mat, warp, lane); break;
        case 7:  dequant_decode_block<7>(T_base, a.stride_k, s_mat, warp, lane); break;
        case 8:  dequant_decode_block<8>(T_base, a.stride_k, s_mat, warp, lane); break;
        case 9:  dequant_decode_block<9>(T_base, a.stride_k, s_mat, warp, lane); break;
        case 10: dequant_decode_block<10>(T_base, a.stride_k, s_mat, warp, lane); break;
        case 12: dequant_decode_block<12>(T_base, a.stride_k, s_mat, warp, lane); break;
        default: return;
    }
    __syncthreads();

    // 2. Apply H_N = fwht128 * HAD_SCALE along N for each k in 0..127 -> s_mat = T_b @ H_N.
    for (int k = warp; k < 128; k += 8) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s_mat[k * DEQUANT_STRIDE + 4 * lane + j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) s_mat[k * DEQUANT_STRIDE + 4 * lane + j] = v[j] * HAD_SCALE;
    }
    __syncthreads();

    // 3. Apply H_K = fwht128 * HAD_SCALE along K for each n in 0..127, scale by svh[n] * suh[k], store [N, K] BF16.
    const int k_global = kb * 128 + 4 * lane;
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(a.suh + k_global));
    const half* hsu = reinterpret_cast<const half*>(&su2);
    float fsu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) fsu[j] = __half2float(hsu[j]);

    for (int n = warp; n < 128; n += 8) {
        const float sv = __half2float(__ldg(a.svh + nb * 128 + n)) * HAD_SCALE;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s_mat[(4 * lane + j) * DEQUANT_STRIDE + n];
        fwht128(v, lane);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0] * sv * fsu[0], v[1] * sv * fsu[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2] * sv * fsu[2], v[3] * sv * fsu[3]);
        uint2 u2;
        u2.x = *reinterpret_cast<uint32_t*>(&b0);
        u2.y = *reinterpret_cast<uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(a.out + (size_t)(nb * 128 + n) * a.K + k_global) = u2;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 7. Iter-3 Expert-Persistent Spatial Dequant-Once Pure-tcgen05 Routed MoE Prefill Pipeline (TF_THOR_EXL3_MOE_EP)
//    - tf_thor_exl3_quant_x_e4m3:    BF16 x [M, D] -> spatial row-major E4M3 x8 [M, D] + FP32 xs [M] (0 fwht, 0 suh)
//    - tf_thor_exl3_expert_spans:    contiguous expert item spans [exp_first, exp_count] + dynamic work_ctr reset
//    - tf_thor_exl3_moe_gu_ep_k*:    dequant Gate+Up ONCE per (e, cb) into L2-hot E4M3 -> 3-stage pure tcgen05 (0 fwht)
//    - tf_thor_exl3_moe_down_ep_k*:  dequant Down ONCE w/ exact per-block-row ws_d -> L2-hot E4M3 -> 3-stage + 2xTMEM
// ---------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_exl3_quant_x_e4m3(
        const __nv_bfloat16* __restrict__ x,
        uint8_t* __restrict__ x8,
        float* __restrict__ xs,
        int M, int D, int x_stride) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nvec8 = D >> 3;  // D / 8 (D % 128 == 0 => nvec8 % 16 == 0)
    __shared__ float sm[8];

    const __nv_bfloat16* x_row = x + (size_t)row * x_stride;
    uint2* out_row = reinterpret_cast<uint2*>(x8 + (size_t)row * D);

    if (nvec8 <= 512) {
        // Single-pass low-register path for D <= 4096 (<= 2 uint4 loads/thread = 8 regs -> max occupancy, 0 spills).
        uint4 v4[2];
        float amax = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            if (idx < nvec8) {
                v4[u] = tf_common::ld_nc(reinterpret_cast<const uint4*>(x_row) + idx);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4[u]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(b2[j]);
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m, 1e-12f) / 448.0f;
                sm[0] = 1.0f / sc;
                xs[row] = sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            if (idx < nvec8) {
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4[u]);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                const float2 f2 = __bfloat1622float2(b2[2]);
                const float2 f3 = __bfloat1622float2(b2[3]);
                uint2 q2;
                q2.x = pack4_e4m3(f0.x, f0.y, f1.x, f1.y, inv_s);
                q2.y = pack4_e4m3(f2.x, f2.y, f3.x, f3.y, inv_s);
                out_row[idx] = q2;
            }
        }
        return;
    }

    // General D > 4096 two-pass fallback (0 spills).
    float amax = 0.0f;
    for (int idx = tid; idx < nvec8; idx += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_row + (size_t)idx * 8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            sm[0] = 1.0f / sc;
            xs[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[0];
    for (int idx = tid; idx < nvec8; idx += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_row + (size_t)idx * 8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        uint2 q2;
        q2.x = pack4_e4m3(f0.x, f0.y, f1.x, f1.y, inv_s);
        q2.y = pack4_e4m3(f2.x, f2.y, f3.x, f3.y, inv_s);
        out_row[idx] = q2;
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_thor_exl3_expert_spans(
        const int* __restrict__ items,
        const int* __restrict__ counts,
        int* __restrict__ exp_first,
        int* __restrict__ exp_count,
        int* __restrict__ work_ctr,
        int experts, int skip_id) {
    const int tid = threadIdx.x;
    const int n_items = __ldg(counts);
    if (tid == 0 && work_ctr != nullptr) {
        work_ctr[0] = 0;
        work_ctr[1] = 0;
    }
    for (int e = tid; e < experts; e += 256) {
        exp_first[e] = n_items;
        exp_count[e] = 0;
    }
    __syncthreads();
    for (int it = tid; it < n_items; it += 256) {
        const int e = __ldg(items + 3 * it);
        const int cnt = __ldg(items + 3 * it + 2);
        if (cnt > 0 && e >= 0 && e < experts && e != skip_id) {
            atomicMin(exp_first + e, it);
            atomicAdd(exp_count + e, 1);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Shared Phase-A tcgen05.kind::f16 Spatial Dequant Engine:
//   Computes U^T[n', k'] = (H_K @ T @ H_N)[k', n'] * suh[k'] * k_fac -> L2-hot tcgen05 K-major E4M3 stages!
//   - Zero fwht128 / MIO SHFL bottleneck: both H_N and H_K run on 258 TF tcgen05.kind::f16 (FP16 exact -> 0 quality loss!)
//   - Pass 1 (mma_f16_s): D1[n', k] = H_N @ T^T (from zero-conflict ALU FP16 decode of cp.async double-buffered T)
//   - In-TMEM FP32 -> FP16 repack: tm[0..127] -> tm[128..191] (ZERO SMEM transpose!)
//   - Pass 2 (mma_f16_t): D2[n', k'] = D1[tm+128] @ H_K -> tm[0..127] (exact final orientation!)
//   - Direct coalesced STG.E.128 (uint4 E4M3) straight from TMEM -> L2-hot cta_w (ZERO s_pack SMEM!)
//   Dynamic SMEM required: s_h (32 KiB) + s_t (32 KiB) + 2 * s_w (16 KiB) = 81,920 B (80.0 KiB, 2 CTAs/SM!).
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void ep_init_hadamard_f16(uint32_t* __restrict__ s_h_u32, int tid) {
    // Natural K-major FP16 H_128[r, c] = (-1)^popcount(r & c): [16 K8-chunks][128 rows][4 half2 u32] = 8,192 u32.
    for (int idx = tid; idx < 8192; idx += 256) {
        const int c_chunk = idx >> 9;
        const int rem = idx & 511;
        const int r = rem >> 2;
        const int c0 = (c_chunk << 3) | ((rem & 3) << 1);
        const int c1 = c0 | 1;
        const uint32_t h0 = (__popc(r & c0) & 1) ? 0xBC00u : 0x3C00u;
        const uint32_t h1 = (__popc(r & c1) & 1) ? 0xBC00u : 0x3C00u;
        s_h_u32[idx] = h0 | (h1 << 16);
    }
}

template <int K2>
__device__ __forceinline__ void ep_decode_sw_to_st_f16(
        const uint32_t* __restrict__ s_w_stage,
        uint32_t* __restrict__ s_t_u32,
        int warp, int lane, int lword, int w1_idx, int w2_idx, int loff) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const int g = lane >> 2;      // 0..7 (n inside n8 half)
    const int t = lane & 3;       // 0..3 (k/2 inside k8 half)
    const int g_odd = g & 1;
    const int n_pair = g >> 1;    // 0..3
    const int base0 = (2 * warp) * 512 + n_pair;
    const int base1 = (2 * warp + 1) * 512 + n_pair;

#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const uint32_t* tile = s_w_stage + (kk * 8 + warp) * TW;
        const uint32_t a0 = tile[lword];
        const uint32_t a1 = tile[w1_idx];
        const uint32_t a2 = (LW > 2) ? tile[w2_idx] : 0u;
        const uint32_t hi  = __funnelshift_l(a1, a0, loff);
        const uint32_t mid = (LW > 2) ? __funnelshift_l(a2, a1, loff) : (a1 << loff);
        const uint32_t lo  = (LW > 2) ? (a2 << loff) : 0u;
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
        }
        const uint32_t b00 = decode2<CB_MUL1>(s[0], s[1]);
        const uint32_t b01 = decode2<CB_MUL1>(s[2], s[3]);
        const uint32_t b10 = decode2<CB_MUL1>(s[4], s[5]);
        const uint32_t b11 = decode2<CB_MUL1>(s[6], s[7]);

        // Transpose 2x2 FP16 across lane ^ 4 (same k-pair t, adjacent n = 2m, 2m+1) -> 0-bank-conflict store to s_t!
        const uint32_t m00 = __shfl_xor_sync(0xffffffffu, b00, 4);
        const uint32_t m01 = __shfl_xor_sync(0xffffffffu, b01, 4);
        const uint32_t m10 = __shfl_xor_sync(0xffffffffu, b10, 4);
        const uint32_t m11 = __shfl_xor_sync(0xffffffffu, b11, 4);

        const uint32_t p00 = g_odd ? __byte_perm(m00, b00, 0x7632) : __byte_perm(b00, m00, 0x5410);
        const uint32_t p01 = g_odd ? __byte_perm(m01, b01, 0x7632) : __byte_perm(b01, m01, 0x5410);
        const uint32_t p10 = g_odd ? __byte_perm(m10, b10, 0x7632) : __byte_perm(b10, m10, 0x5410);
        const uint32_t p11 = g_odd ? __byte_perm(m11, b11, 0x7632) : __byte_perm(b11, m11, 0x5410);

        const int k_lo = kk * 16 + 2 * t + g_odd;
        const int k_hi = k_lo + 8;
        s_t_u32[base0 + k_lo * 4] = p00;
        s_t_u32[base0 + k_hi * 4] = p01;
        s_t_u32[base1 + k_lo * 4] = p10;
        s_t_u32[base1 + k_hi * 4] = p11;
    }
}

#if TF_THOR_EXL3_TC
template <int K2>
__device__ __forceinline__ void ep_dequant_matrix_tcgen05(
        const uint32_t* __restrict__ T_cb, size_t w_k_stride, int nblks_k,
        const half* __restrict__ g_suh, float k_fac,
        uint32_t* __restrict__ s_h_u32,
        uint32_t* __restrict__ s_t_u32,
        uint32_t* __restrict__ s_w_base_u32,
        float* __restrict__ s_suh,
        uint8_t* __restrict__ dst_cta_w,
        uint64_t w_l2_policy,
        uint32_t tm, uint32_t bar_c, uint32_t& par_c,
        bool init_h,
        int tid, int warp, int lane, int q, int sub,
        int lword, int w1_idx, int w2_idx, int loff) {
    constexpr int TW = tile_words<K2>();
    constexpr int W_TOTAL_128 = 64 * K2;    // 320 (K2=5), 448 (K2=7), 512 (K2=8) -> always <= 2 pieces/thread!
    constexpr int W_STAGE_U32 = 2048;       // 8,192 B per stage (fits K2 <= 8 cleanly)

    auto load_w_block = [&](int bk, int slot) {
        uint32_t* wd = s_w_base_u32 + slot * W_STAGE_U32;
        const uint32_t* T_bk = T_cb + (size_t)(bk * 8) * w_k_stride;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            if (idx < W_TOTAL_128) {
                const int kk = idx / (8 * K2);
                const int rem = idx - kk * (8 * K2);
                cp_async16_l2(wd + kk * 8 * TW + rem * 4, T_bk + (size_t)kk * w_k_stride + rem * 4);
            }
        }
        cp_commit();
    };

    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t sh_addr = su32(s_h_u32);
    const uint32_t st_addr = su32(s_t_u32);
    const int row_n = 32 * q + lane;

    // Prologue: prefetch bk=0 overlapped with H_128 init, then prefetch bk=1 while decoding bk=0 -> s_t!
    load_w_block(0, 0);
    if (init_h) {
        ep_init_hadamard_f16(s_h_u32, tid);
    }
    if (nblks_k > 1) {
        load_w_block(1, 1);
        cp_wait<1>();
    } else {
        cp_wait<0>();
    }
    __syncthreads();
    ep_decode_sw_to_st_f16<K2>(s_w_base_u32, s_t_u32, warp, lane, lword, w1_idx, w2_idx, loff);
    proxy_fence();
    __syncthreads();

#pragma unroll 1
    for (int bk = 0; bk < nblks_k; ++bk) {
        const int cur_w = bk & 1;
        const int nxt_w = cur_w ^ 1;

        // 1. Pass 1: D1[n', k] = H_N @ T[bk]^T in FP32 (tm[0..127]) on 258 TF tcgen05.kind::f16!
        if (warp == 0) {
            tc_after();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                mma_f16_s(tm, kdesc_f16(sh_addr, 128, k), kdesc_f16(st_addr, 128, k), idesc_f16(128), k > 0 ? 1u : 0u);
            }
            commit_e(bar_c);
        }
        if (tid < 128) s_suh[tid] = __half2float(__ldg(g_suh + bk * 128 + tid)) * k_fac;
        if (tid == 0) bar_wait(bar_c, par_c);
        par_c ^= 1u;
        __syncthreads();
        tc_after();

        // 2. In-TMEM FP32 -> FP16 repack: tm[0..127] -> tm[128..191] (ZERO SMEM, ZERO transpose, low regs -> 0 spills!).
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            uint32_t vf[16], vh[8];
            ld32x32x16(tm + lane_off + (uint32_t)(sub * 64 + h * 16), vf);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const __half2 hh = __floats2half2_rn(__uint_as_float(vf[2 * m]), __uint_as_float(vf[2 * m + 1]));
                vh[m] = *reinterpret_cast<const uint32_t*>(&hh);
            }
            st32x32x8(tm + lane_off + 128u + (uint32_t)(sub * 32 + h * 8), vh);
        }
        tm_st_wait();
        tc_before();
        __syncthreads();

        // 3. Pass 2: D2[n', k'] = D1_f16[tm+128] @ H_K -> tm[0..127] (does NOT touch s_t!).
        if (warp == 0) {
            tc_after();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                mma_f16_t(tm, tm + 128u + (uint32_t)(8 * k), kdesc_f16(sh_addr, 128, k), idesc_f16(128), k > 0 ? 1u : 0u);
            }
            commit_e(bar_c);
        }

        // 4. OVERLAPPED WITH PASS 2: wait T[bk+1], prefetch T[bk+2] into s_w[cur_w], decode T[bk+1] -> s_t!
        if (bk + 1 < nblks_k) {
            if (bk + 2 < nblks_k) {
                load_w_block(bk + 2, cur_w);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            ep_decode_sw_to_st_f16<K2>(s_w_base_u32 + nxt_w * W_STAGE_U32, s_t_u32, warp, lane, lword, w1_idx, w2_idx, loff);
            proxy_fence();
        }

        if (tid == 0) bar_wait(bar_c, par_c);
        par_c ^= 1u;
        __syncthreads();
        tc_after();

        // 5. Direct coalesced STG.E.128 (L2::evict_last) from TMEM -> L2-hot cta_w (ZERO s_pack SMEM, vectorized float4 s_suh!).
        uint8_t* dst_stage = dst_cta_w + (size_t)(2 * bk + sub) * 8192;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int k0 = sub * 64 + kk * 16;
            uint32_t v[16];
            ld32x32x16(tm + lane_off + (uint32_t)k0, v);
            const float4 su0 = *reinterpret_cast<const float4*>(s_suh + k0 + 0);
            const float4 su1 = *reinterpret_cast<const float4*>(s_suh + k0 + 4);
            const float4 su2 = *reinterpret_cast<const float4*>(s_suh + k0 + 8);
            const float4 su3 = *reinterpret_cast<const float4*>(s_suh + k0 + 12);
            uint4 q4;
            q4.x = pack4_e4m3_direct(__uint_as_float(v[0])  * su0.x, __uint_as_float(v[1])  * su0.y,
                                     __uint_as_float(v[2])  * su0.z, __uint_as_float(v[3])  * su0.w);
            q4.y = pack4_e4m3_direct(__uint_as_float(v[4])  * su1.x, __uint_as_float(v[5])  * su1.y,
                                     __uint_as_float(v[6])  * su1.z, __uint_as_float(v[7])  * su1.w);
            q4.z = pack4_e4m3_direct(__uint_as_float(v[8])  * su2.x, __uint_as_float(v[9])  * su2.y,
                                     __uint_as_float(v[10]) * su2.z, __uint_as_float(v[11]) * su2.w);
            q4.w = pack4_e4m3_direct(__uint_as_float(v[12]) * su3.x, __uint_as_float(v[13]) * su3.y,
                                     __uint_as_float(v[14]) * su3.z, __uint_as_float(v[15]) * su3.w);
            st_global_u4_hint(dst_stage + kk * 2048 + row_n * 16, q4, w_l2_policy);
        }
        tc_before();
        __syncthreads();
    }
}

// Zero-DRAM-bounce Phase-A tcgen05.kind::f16 Spatial Dequant directly into 64 KiB SMEM s_w_pinned (I == 512, 2 CTAs/SM!).
//   - SMEM layout (104 KiB total): s_w_pinned [0..64K), s_t [32K..64K) (live during bk=0..3), s_h [64K..96K), s_w_comp [96K..104K).
//   - bk=0,1 write E4M3 straight into s_w_pinned[0..32K); bk=2,3 stage into TMEM tm[192..255] (0 global traffic!),
//     then copy tm[192..255] -> s_w_pinned[32K..64K) once s_t is dead! Eliminates 512 MiB/layer cta_wd DRAM bounce!
template <int K2>
__device__ __forceinline__ void ep_dequant_down512_to_smem(
        const uint32_t* __restrict__ T_cb, size_t w_k_stride,
        const half* __restrict__ g_suh, float k_fac,
        uint8_t* __restrict__ s_w_pinned,
        uint32_t* __restrict__ s_t_u32,
        uint32_t* __restrict__ s_h_u32,
        uint32_t* __restrict__ s_w_comp_u32,
        float* __restrict__ s_suh,
        uint32_t tm, uint32_t bar_c, uint32_t& par_c,
        int tid, int warp, int lane, int q, int sub,
        int lword, int w1_idx, int w2_idx, int loff) {
    constexpr int TW = tile_words<K2>();
    constexpr int W_TOTAL_128 = 64 * K2;

    auto load_w_block = [&](int bk) {
        const uint32_t* T_bk = T_cb + (size_t)(bk * 8) * w_k_stride;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            if (idx < W_TOTAL_128) {
                const int kk = idx / (8 * K2);
                const int rem = idx - kk * (8 * K2);
                cp_async16_l2(s_w_comp_u32 + kk * 8 * TW + rem * 4, T_bk + (size_t)kk * w_k_stride + rem * 4);
            }
        }
        cp_commit();
    };

    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t sh_addr = su32(s_h_u32);
    const uint32_t st_addr = su32(s_t_u32);
    const int row_n = 32 * q + lane;

    // Prologue: load T[0] overlapped with H_128 init -> decode T[0] -> s_t (frees s_w_comp immediately!).
    load_w_block(0);
    ep_init_hadamard_f16(s_h_u32, tid);
    cp_wait<0>();
    __syncthreads();
    ep_decode_sw_to_st_f16<K2>(s_w_comp_u32, s_t_u32, warp, lane, lword, w1_idx, w2_idx, loff);
    proxy_fence();
    __syncthreads();

#pragma unroll 1
    for (int bk = 0; bk < 4; ++bk) {
        // 1. Pass 1: D1 = H_N @ T[bk]^T -> tm[0..127], overlapped with async prefetch of T[bk+1] into s_w_comp!
        if (warp == 0) {
            tc_after();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                mma_f16_s(tm, kdesc_f16(sh_addr, 128, k), kdesc_f16(st_addr, 128, k), idesc_f16(128), k > 0 ? 1u : 0u);
            }
            commit_e(bar_c);
        }
        if (bk + 1 < 4) load_w_block(bk + 1);
        if (tid < 128) s_suh[tid] = __half2float(__ldg(g_suh + bk * 128 + tid)) * k_fac;
        if (tid == 0) bar_wait(bar_c, par_c);
        par_c ^= 1u;
        __syncthreads();
        tc_after();

        // 2. In-TMEM FP32 -> FP16 repack: tm[0..127] -> tm[128..191] (leaves tm[192..255] untouched!).
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            uint32_t vf[16], vh[8];
            ld32x32x16(tm + lane_off + (uint32_t)(sub * 64 + h * 16), vf);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const __half2 hh = __floats2half2_rn(__uint_as_float(vf[2 * m]), __uint_as_float(vf[2 * m + 1]));
                vh[m] = *reinterpret_cast<const uint32_t*>(&hh);
            }
            st32x32x8(tm + lane_off + 128u + (uint32_t)(sub * 32 + h * 8), vh);
        }
        tm_st_wait();
        tc_before();
        __syncthreads();

        // 3. Pass 2: D2 = D1_f16[tm+128] @ H_K -> tm[0..127], overlapped with T[bk+1] decode -> s_t!
        if (warp == 0) {
            tc_after();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                mma_f16_t(tm, tm + 128u + (uint32_t)(8 * k), kdesc_f16(sh_addr, 128, k), idesc_f16(128), k > 0 ? 1u : 0u);
            }
            commit_e(bar_c);
        }
        if (bk + 1 < 4) {
            cp_wait<0>();
            __syncthreads();
            ep_decode_sw_to_st_f16<K2>(s_w_comp_u32, s_t_u32, warp, lane, lword, w1_idx, w2_idx, loff);
            proxy_fence();
        }
        if (tid == 0) bar_wait(bar_c, par_c);
        par_c ^= 1u;
        __syncthreads();
        tc_after();

        // 4. Pack D2 * s_suh -> E4M3: bk=0,1 directly into SMEM s_w_pinned[0..32K); bk=2,3 into TMEM tm[192..255]!
        if (bk < 2) {
            uint8_t* dst_stage = s_w_pinned + (size_t)(2 * bk + sub) * 8192;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = sub * 64 + kk * 16;
                uint32_t v[16];
                ld32x32x16(tm + lane_off + (uint32_t)k0, v);
                const float4 su0 = *reinterpret_cast<const float4*>(s_suh + k0 + 0);
                const float4 su1 = *reinterpret_cast<const float4*>(s_suh + k0 + 4);
                const float4 su2 = *reinterpret_cast<const float4*>(s_suh + k0 + 8);
                const float4 su3 = *reinterpret_cast<const float4*>(s_suh + k0 + 12);
                uint4 q4;
                q4.x = pack4_e4m3_direct(__uint_as_float(v[0])  * su0.x, __uint_as_float(v[1])  * su0.y,
                                         __uint_as_float(v[2])  * su0.z, __uint_as_float(v[3])  * su0.w);
                q4.y = pack4_e4m3_direct(__uint_as_float(v[4])  * su1.x, __uint_as_float(v[5])  * su1.y,
                                         __uint_as_float(v[6])  * su1.z, __uint_as_float(v[7])  * su1.w);
                q4.z = pack4_e4m3_direct(__uint_as_float(v[8])  * su2.x, __uint_as_float(v[9])  * su2.y,
                                         __uint_as_float(v[10]) * su2.z, __uint_as_float(v[11]) * su2.w);
                q4.w = pack4_e4m3_direct(__uint_as_float(v[12]) * su3.x, __uint_as_float(v[13]) * su3.y,
                                         __uint_as_float(v[14]) * su3.z, __uint_as_float(v[15]) * su3.w);
                *reinterpret_cast<uint4*>(dst_stage + kk * 2048 + row_n * 16) = q4;
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t q8[8];
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int k0 = sub * 64 + (h * 2 + kk) * 16;
                    uint32_t v[16];
                    ld32x32x16(tm + lane_off + (uint32_t)k0, v);
                    const float4 su0 = *reinterpret_cast<const float4*>(s_suh + k0 + 0);
                    const float4 su1 = *reinterpret_cast<const float4*>(s_suh + k0 + 4);
                    const float4 su2 = *reinterpret_cast<const float4*>(s_suh + k0 + 8);
                    const float4 su3 = *reinterpret_cast<const float4*>(s_suh + k0 + 12);
                    q8[kk * 4 + 0] = pack4_e4m3_direct(__uint_as_float(v[0])  * su0.x, __uint_as_float(v[1])  * su0.y,
                                                       __uint_as_float(v[2])  * su0.z, __uint_as_float(v[3])  * su0.w);
                    q8[kk * 4 + 1] = pack4_e4m3_direct(__uint_as_float(v[4])  * su1.x, __uint_as_float(v[5])  * su1.y,
                                                       __uint_as_float(v[6])  * su1.z, __uint_as_float(v[7])  * su1.w);
                    q8[kk * 4 + 2] = pack4_e4m3_direct(__uint_as_float(v[8])  * su2.x, __uint_as_float(v[9])  * su2.y,
                                                       __uint_as_float(v[10]) * su2.z, __uint_as_float(v[11]) * su2.w);
                    q8[kk * 4 + 3] = pack4_e4m3_direct(__uint_as_float(v[12]) * su3.x, __uint_as_float(v[13]) * su3.y,
                                                       __uint_as_float(v[14]) * su3.z, __uint_as_float(v[15]) * su3.w);
                }
                st32x32x8(tm + lane_off + 192u + (uint32_t)((bk - 2) * 32 + sub * 16 + h * 8), q8);
            }
            tm_st_wait();
        }
        tc_before();
        __syncthreads();
    }

    // 5. s_t [32K..64K) is now dead -> drain bk=2,3 from TMEM tm[192..255] straight into s_w_pinned[32K..64K)!
    tc_after();
#pragma unroll
    for (int bk2 = 2; bk2 < 4; ++bk2) {
        uint8_t* dst_stage = s_w_pinned + (size_t)(2 * bk2 + sub) * 8192;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q8[8];
            ld32x32x8(tm + lane_off + 192u + (uint32_t)((bk2 - 2) * 32 + sub * 16 + h * 8), q8);
            *reinterpret_cast<uint4*>(dst_stage + (h * 2 + 0) * 2048 + row_n * 16) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
            *reinterpret_cast<uint4*>(dst_stage + (h * 2 + 1) * 2048 + row_n * 16) = make_uint4(q8[4], q8[5], q8[6], q8[7]);
        }
    }
    tc_before();
    proxy_fence();
    __syncthreads();
}
#endif

struct ThorMoeGuEpArgs {
    const uint8_t* x8;
    const float* xs;
    const uint64_t* Tg;
    const uint64_t* Tu;
    const half* suh_g;
    const half* suh_u;
    const half* svh_g;
    const half* svh_u;
    const int* items;
    const int* members;
    const int* exp_first;
    const int* exp_count;
    uint8_t* xd8;
    float* xds;
    uint8_t* cta_w_buf;
    int* work_ctr;
    int D, I, slots, experts, skip_id, shared_input, act_mode;
    float limit;
};
static_assert(sizeof(ThorMoeGuEpArgs) == 160, "ThorMoeGuEpArgs ABI size mismatch with Zig");

__host__ __device__ constexpr int moe_gu_ep_smem_bytes() {
    // 0 static SMEM -> su32(smem) == 0 (1024B-aligned for SWIZZLE_64B!).
    // [0..32K): permanent H_128 s_h (initialized ONCE at CTA prologue!).
    // [32K..104K): Phase A s_t(32K)+2*s_w(16K) | Phase B 3-stage ring 3*(B+A_g+A_u)=72K | Epilogue Eg+Eu(33.8K).
    // [104K..106K): 2,048 B metadata (mbarriers, tslot, u_sh, x_row_sh[128], x_sc_sh[128], s_suh[128], red_sm[16]).
    // Total = 108,544 B (106.0 KiB, 0 static -> 2 CTAs/SM on Thor's 227 KiB SMEM!).
    return 32768 + 3 * 3 * 8192 + 2048;
}

template <int K2>
__device__ __forceinline__ void moe_gu_ep_body(const ThorMoeGuEpArgs a) {
#if TF_THOR_EXL3_TC
    static_assert(moe_gu_ep_smem_bytes() + 2048 <= MAX_CTA_SMEM, "MoE GU EP SMEM must fit 2 CTAs/SM on Thor");
    constexpr int TPM = 128, BK = 64, TW = tile_words<K2>();
    constexpr int STAGE_BYTES = 128 * 64;  // 8,192 B
    constexpr int S_H_OFF  = 0;
    constexpr int S_B_OFF  = 32768;                        // 1024B-aligned for SWIZZLE_64B!
    constexpr int S_AG_OFF = S_B_OFF  + 3 * STAGE_BYTES;   // 57,344 B
    constexpr int S_AU_OFF = S_AG_OFF + 3 * STAGE_BYTES;   // 81,920 B
    constexpr int META_OFF = S_AU_OFF + 3 * STAGE_BYTES;   // 106,496 B
    static_assert((S_B_OFF & 1023) == 0, "S_B_OFF must be 1024B aligned for SWIZZLE_64B");

    // Zero static __shared__ variables guarantees su32(smem) == 0 (exact 1024B alignment for SWIZZLE_64B!).
    extern __shared__ __align__(128) uint8_t smem[];
    // 11 mbarriers (88 B): [0]=bar_a, [1]=acc_bar, [2..4]=tma_bar(1), [5..7]=cp_bar(7), [8..10]=empty_bar(1)
    uint64_t* bars     = reinterpret_cast<uint64_t*>(smem + META_OFF);
    uint32_t* tslot_p  = reinterpret_cast<uint32_t*>(smem + META_OFF + 96);     // tslot
    int*      u_sh_p   = reinterpret_cast<int*>(smem + META_OFF + 100);         // u_sh
    int*      x_row_sh = reinterpret_cast<int*>(smem + META_OFF + 128);         // 512 B
    float*    x_sc_sh  = reinterpret_cast<float*>(smem + META_OFF + 640);       // 512 B
    float*    s_suh    = reinterpret_cast<float*>(smem + META_OFF + 1152);      // 512 B (16B aligned for float4!)
    float*    red_sm   = reinterpret_cast<float*>(smem + META_OFF + 1664);      // 64 B ([0..7]=g, [8..15]=u)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    const uint32_t bar_a   = su32(&bars[0]);
    const uint32_t acc_bar = su32(&bars[1]);
    uint32_t tb0 = su32(&bars[2]), tb1 = su32(&bars[3]), tb2 = su32(&bars[4]);
    uint32_t cb0 = su32(&bars[5]), cb1 = su32(&bars[6]), cb2 = su32(&bars[7]);
    uint32_t eb0 = su32(&bars[8]), eb1 = su32(&bars[9]), eb2 = su32(&bars[10]);
    uint32_t par_a = 0u, acc_par = 0u;
    uint32_t fp0 = 0u, fp1 = 0u, fp2 = 0u;
    uint32_t ep0 = 1u, ep1 = 1u, ep2 = 1u;  // phase 1 already completed at init (phase==0) -> 0 pre-arrive hazard!
    int ring_slot = 0;

    if (tid == 0) {
        bar_init(bar_a, 1);
        bar_init(acc_bar, 1);
        bar_init(tb0, 1); bar_init(tb1, 1); bar_init(tb2, 1);
        bar_init(cb0, 7); bar_init(cb1, 7); bar_init(cb2, 7);
        bar_init(eb0, 1); bar_init(eb1, 1); bar_init(eb2, 1);
        bar_init_fence();
    }
    if (warp == 0) tm_alloc(su32(tslot_p), 256);

    // Initialize H_128 ONCE at CTA prologue and keep permanently resident at smem[0..32K) (0 recompute across all experts!).
    uint32_t* s_h_u32 = reinterpret_cast<uint32_t*>(smem + S_H_OFF);
    uint32_t* s_t_u32 = reinterpret_cast<uint32_t*>(smem + 32768);
    uint32_t* s_w_u32 = reinterpret_cast<uint32_t*>(smem + 65536);
    ep_init_hadamard_f16(s_h_u32, tid);
    proxy_fence();
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *tslot_p;

    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    const uint64_t w_keep_policy = l2_policy_evict_last();
    const FastDivU31 fd_slots = make_fast_div_u31(a.slots);

    const int nblks = a.I >> 7;
    const int ntiles = a.I >> 4;
    const int nblks_k = a.D >> 7;
    const int S = a.D >> 6;  // D / 64 (even, >= 2)
    const int total_units = a.experts * nblks;
    const size_t w_k_stride = (size_t)ntiles * TW;
    const size_t cta_w_single = (size_t)128 * (size_t)a.D;
    uint8_t* cta_wg = a.cta_w_buf + (size_t)blockIdx.x * (2 * cta_w_single);
    uint8_t* cta_wu = cta_wg + cta_w_single;

    const uint32_t s_b_u32  = su32(smem + S_B_OFF);
    const uint32_t s_ag_u32 = su32(smem + S_AG_OFF);
    const uint32_t s_au_u32 = su32(smem + S_AU_OFF);

    // Producer (Warps 1..7) SWIZZLE_64B linear-dst address precomputation (0 SMEM bank conflicts, 100% coalesced L2!).
    const int p_warp = warp - 1;  // 0..6 for Warps 1..7
    const int r_in_w = lane >> 2; // 0..7
    const int u_c    = lane & 3;  // 0..3
    const int col4   = u_c ^ ((r_in_w >> 1) & 3);
    const uint32_t b_dst_base = (uint32_t)(p_warp * 512 + lane * 16);

    int static_u = blockIdx.x;
    while (true) {
        int u;
        if (a.work_ctr != nullptr) {
            __syncthreads();
            if (tid == 0) *u_sh_p = atomicAdd(a.work_ctr, 1);
            __syncthreads();
            u = *u_sh_p;
        } else {
            u = static_u;
            static_u += gridDim.x;
        }
        if (u >= total_units) break;

        const int e = u / nblks;
        const int cb = u - e * nblks;
        const int ecnt = __ldg(a.exp_count + e);
        if (ecnt <= 0 || e == a.skip_id) continue;
        const int efirst = __ldg(a.exp_first + e);

        // ---------------- Phase A: Overlapped tcgen05.kind::f16 Spatial Dequant -> L2::evict_last cta_wg/wu -------
        const half* g_sg = a.suh_g + (a.shared_input ? 0 : (size_t)e * a.D);
        const half* g_su = a.shared_input ? a.suh_g : (a.suh_u + (size_t)e * a.D);
        float amax_sg = 0.0f, amax_su = 0.0f;
        const int nvec8 = a.D >> 3;
        const uint4* sg_v4 = reinterpret_cast<const uint4*>(g_sg);
        const uint4* su_v4 = reinterpret_cast<const uint4*>(g_su);
        for (int i = tid; i < nvec8; i += 256) {
            const uint4 g4 = __ldg(sg_v4 + i);
            const half* hg = reinterpret_cast<const half*>(&g4);
#pragma unroll
            for (int j = 0; j < 8; ++j) amax_sg = fmaxf(amax_sg, fabsf(__half2float(hg[j])));
            if (!a.shared_input) {
                const uint4 u4 = __ldg(su_v4 + i);
                const half* hu = reinterpret_cast<const half*>(&u4);
#pragma unroll
                for (int j = 0; j < 8; ++j) amax_su = fmaxf(amax_su, fabsf(__half2float(hu[j])));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax_sg = fmaxf(amax_sg, __shfl_xor_sync(0xffffffffu, amax_sg, off));
            amax_su = fmaxf(amax_su, __shfl_xor_sync(0xffffffffu, amax_su, off));
        }
        if (lane == 0) {
            red_sm[warp]     = amax_sg;
            red_sm[8 + warp] = amax_su;
        }
        __syncthreads();
        if (warp == 0) {
            float mg = (lane < 8) ? red_sm[lane] : 0.0f;
            float mu = (lane < 8) ? red_sm[8 + lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
                mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, off));
            }
            if (lane == 0) {
                const float gmax = fmaxf(mg, 1e-12f);
                red_sm[0] = gmax;
                red_sm[8] = a.shared_input ? gmax : fmaxf(mu, 1e-12f);
            }
        }
        __syncthreads();
        const float suh_g_max = red_sm[0];
        const float suh_u_max = red_sm[8];
        const float k_fac_g = (HAD_SCALE_SQ * W_E4M3_SCALE) / suh_g_max;
        const float k_fac_u = (HAD_SCALE_SQ * W_E4M3_SCALE) / suh_u_max;

        const uint32_t* Tg_b = reinterpret_cast<const uint32_t*>(__ldg(a.Tg + e)) + (size_t)(cb * 8) * TW;
        const uint32_t* Tu_b = reinterpret_cast<const uint32_t*>(__ldg(a.Tu + e)) + (size_t)(cb * 8) * TW;
        ep_dequant_matrix_tcgen05<K2>(
            Tg_b, w_k_stride, nblks_k, g_sg, k_fac_g,
            s_h_u32, s_t_u32, s_w_u32, s_suh, cta_wg, w_keep_policy,
            tm, bar_a, par_a, /*init_h=*/false,
            tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
        ep_dequant_matrix_tcgen05<K2>(
            Tu_b, w_k_stride, nblks_k, g_su, k_fac_u,
            s_h_u32, s_t_u32, s_w_u32, s_suh, cta_wu, w_keep_policy,
            tm, bar_a, par_a, /*init_h=*/false,
            tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);

        // Preload epilogue output scales ONCE per (e, cb) across all items of expert e.
        const int n_col = cb * 128 + 4 * lane;
        const uint2 sg2 = __ldg(reinterpret_cast<const uint2*>(a.svh_g + (size_t)e * a.I + n_col));
        const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(a.svh_u + (size_t)e * a.I + n_col));
        const half* hsg = reinterpret_cast<const half*>(&sg2);
        const half* hsu = reinterpret_cast<const half*>(&su2);
        float fsg[4], fsu[4];
        const float out_fac_g = suh_g_max * W_E4M3_INV_SCALE;
        const float out_fac_u = suh_u_max * W_E4M3_INV_SCALE;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            fsg[j] = __half2float(hsg[j]) * out_fac_g;
            fsu[j] = __half2float(hsu[j]) * out_fac_u;
        }

        // Make Phase A global stores visible to async TMA bulk loads across the CTA!
        proxy_fence_global();
        __syncthreads();

        // ---------------- Phase B: Warp-Specialized 3-Stage mbarrier Ring (ZERO inner __syncthreads()!) -----------
        for (int it = efirst; it < efirst + ecnt; ++it) {
            const int first = __ldg(a.items + 3 * it + 1);
            const int cnt   = __ldg(a.items + 3 * it + 2);
            if (cnt <= 0) continue;

            if (tid < TPM) {
                const int xr = (tid < cnt) ? fast_div_u31(__ldg(a.members + first + tid), fd_slots) : -1;
                x_row_sh[tid] = xr;
                x_sc_sh[tid]  = (xr >= 0) ? __ldg(a.xs + xr) : 0.0f;
            }
            __syncthreads();

            const int nm = (cnt + 15) & ~15;
            const uint32_t idesc = idesc_e4m3((uint32_t)nm);

            if (warp == 0) {
                // Consumer Warp 0: pure tcgen05.mma loop — waits on separate tma_bar + cp_bar, commits empty_bar!
#pragma unroll 1
                for (int s = 0; s < S; ++s) {
                    bar_wait(tb0, fp0);
                    bar_wait(cb0, fp0);
                    fp0 ^= 1u;
                    tc_after();
                    const uint32_t off     = (uint32_t)(ring_slot * STAGE_BYTES);
                    const uint32_t ag_addr = s_ag_u32 + off;
                    const uint32_t au_addr = s_au_u32 + off;
                    const uint32_t b_addr  = s_b_u32  + off;
                    const uint32_t acc_f   = (s > 0) ? 1u : 0u;
                    mma_e4m3(tm,        kdesc_e4m3(ag_addr, 128, 0), kdesc_e4m3_sw64(b_addr, 0), idesc, acc_f);
                    mma_e4m3(tm,        kdesc_e4m3(ag_addr, 128, 1), kdesc_e4m3_sw64(b_addr, 1), idesc, 1u);
                    mma_e4m3(tm + 128u, kdesc_e4m3(au_addr, 128, 0), kdesc_e4m3_sw64(b_addr, 0), idesc, acc_f);
                    mma_e4m3(tm + 128u, kdesc_e4m3(au_addr, 128, 1), kdesc_e4m3_sw64(b_addr, 1), idesc, 1u);
                    commit_e(eb0);
                    if (s == S - 1) commit_e(acc_bar);
                    const uint32_t otb = tb0; tb0 = tb1; tb1 = tb2; tb2 = otb;
                    const uint32_t ocb = cb0; cb0 = cb1; cb1 = cb2; cb2 = ocb;
                    const uint32_t ofp = fp0; fp0 = fp1; fp1 = fp2; fp2 = ofp;
                    const uint32_t oeb = eb0; eb0 = eb1; eb1 = eb2; eb2 = oeb;
                    ring_slot = (ring_slot == 2) ? 0 : (ring_slot + 1);
                }
                bar_wait(acc_bar, acc_par);
                acc_par ^= 1u;
            } else {
                // Producer Warps 1..7 (7 warps): SWIZZLE_64B conflict-free cp.async + dedicated tma_bar/cp_bar ring!
                const uint8_t* b_src[3];
                bool b_ok[3], b_act[3];
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const int rg = p_warp + g * 7;
                    b_act[g] = (rg < 16) && ((rg * 8) < nm);
                    const int r = rg * 8 + r_in_w;
                    const int xr_t = (rg < 16 && r < nm) ? x_row_sh[r] : -1;
                    b_ok[g] = (xr_t >= 0);
                    b_src[g] = a.x8 + (size_t)(b_ok[g] ? xr_t : 0) * a.D + col4 * 16;
                }
                auto issue_stage = [&](int s_idx, int sl, uint32_t tb, uint32_t eb, uint32_t& ep) {
                    bar_wait(eb, ep);
                    ep ^= 1u;
                    const uint32_t off = (uint32_t)(sl * STAGE_BYTES);
                    if (tid == 32) {
                        const size_t woff = (size_t)s_idx * STAGE_BYTES;
                        bar_expect(tb, 2u * STAGE_BYTES);
                        tma_bulk_hint(s_ag_u32 + off, cta_wg + woff, STAGE_BYTES, tb, w_keep_policy);
                        tma_bulk_hint(s_au_u32 + off, cta_wu + woff, STAGE_BYTES, tb, w_keep_policy);
                    }
                    const uint32_t bd = s_b_u32 + off + b_dst_base;
                    const int k0 = s_idx * BK;
                    if (b_act[0]) cp_async16_l2_z(bd,        b_src[0] + k0, b_ok[0]);
                    if (b_act[1]) cp_async16_l2_z(bd + 3584, b_src[1] + k0, b_ok[1]);
                    if (b_act[2]) cp_async16_l2_z(bd + 7168, b_src[2] + k0, b_ok[2]);
                    cp_commit();
                };
                // Prologue: issue s=0 and s=1 into ring_slot and (ring_slot+1)%3 -> 2 full stages in flight!
                const int slot1 = (ring_slot == 2) ? 0 : (ring_slot + 1);
                issue_stage(0, ring_slot, tb0, eb0, ep0);
                if (S > 1) issue_stage(1, slot1, tb1, eb1, ep1);
#pragma unroll 1
                for (int s = 0; s < S; ++s) {
                    if (s + 1 < S) cp_wait<1>();
                    else cp_wait<0>();
                    proxy_fence();
                    __syncwarp();
                    if (lane == 0) bar_arrive(cb0);
                    if (s + 2 < S) {
                        const int slot2 = (ring_slot == 0) ? 2 : (ring_slot - 1);
                        issue_stage(s + 2, slot2, tb2, eb2, ep2);
                    }
                    const uint32_t otb = tb0; tb0 = tb1; tb1 = tb2; tb2 = otb;
                    const uint32_t ocb = cb0; cb0 = cb1; cb1 = cb2; cb2 = ocb;
                    const uint32_t oeb = eb0; eb0 = eb1; eb1 = eb2; eb2 = oeb;
                    const uint32_t oep = ep0; ep0 = ep1; ep1 = ep2; ep2 = oep;
                    ring_slot = (ring_slot == 2) ? 0 : (ring_slot + 1);
                }
            }
            __syncthreads();
            tc_after();

            // Epilogue (preserves s_h at [0..32K)!): TMEM -> Eg/Eu at [32K..66K) -> SwiGLU -> xd8 + xds.
            float* Eg = reinterpret_cast<float*>(smem + 32768);
            float* Eu = Eg + 32 * EP_STRIDE;

            for (int g32 = 0; g32 < cnt; g32 += 32) {
                if (g32 > 0) __syncthreads();
                float* dst_e = sub ? Eu : Eg;
                const uint32_t tm_base = tm + (uint32_t)(sub * 128) + ((uint32_t)(32 * q) << 16) + (uint32_t)g32;
                uint32_t v0[16];
                ld32x32x16(tm_base, v0);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    dst_e[(size_t)r * EP_STRIDE + 32 * q + lane] = __uint_as_float(v0[r]);
                }
                if (g32 + 16 < cnt) {
                    uint32_t v1[16];
                    ld32x32x16(tm_base + 16u, v1);
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        dst_e[(size_t)(16 + r) * EP_STRIDE + 32 * q + lane] = __uint_as_float(v1[r]);
                    }
                }
                __syncthreads();
                const int rem = min(32, cnt - g32);
                for (int r = warp; r < rem; r += 8) {
                    const int slot_pos = first + g32 + r;
                    const float rsc = x_sc_sh[g32 + r];
                    const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)r * EP_STRIDE + 4 * lane);
                    const float4 u4 = *reinterpret_cast<const float4*>(Eu + (size_t)r * EP_STRIDE + 4 * lane);
                    const float gv[4] = { g4.x, g4.y, g4.z, g4.w };
                    const float uv[4] = { u4.x, u4.y, u4.z, u4.w };
                    float actv[4];
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float gg = gv[j] * fsg[j] * rsc;
                        float uu = uv[j] * fsu[j] * rsc;
                        float act;
                        if (a.act_mode == 0) {
                            gg = bf16r(gg);
                            uu = bf16r(uu);
                            if (a.limit > 0.0f) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
                            act = bf16r(bf16r(gg / (1.0f + __expf(-gg))) * uu);
                        } else {
                            if (a.limit > 0.0f) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
                            act = (gg / (1.0f + __expf(-gg))) * uu;
                        }
                        actv[j] = act;
                        amax = fmaxf(amax, fabsf(act));
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    const float sc = fmaxf(amax, 1e-12f) / 448.0f;
                    const float inv_sc = 1.0f / sc;
                    st_global_cs_u32(a.xd8 + (size_t)slot_pos * a.I + n_col,
                                     pack4_e4m3(actv[0], actv[1], actv[2], actv[3], inv_sc));
                    if (lane == 0) a.xds[(size_t)slot_pos * nblks + cb] = sc;
                }
            }
            tc_before();
            proxy_fence();
            __syncthreads();
        }
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 256);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_MOE_GU_EP_ENTRY(K2)                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 2)                                            \
    tf_thor_exl3_moe_gu_ep_k##K2(const ThorMoeGuEpArgs a) {                                         \
        moe_gu_ep_body<K2>(a);                                                                      \
    }

TF_THOR_MOE_GU_EP_ENTRY(5)
TF_THOR_MOE_GU_EP_ENTRY(7)
TF_THOR_MOE_GU_EP_ENTRY(8)
#undef TF_THOR_MOE_GU_EP_ENTRY

struct ThorMoeDownEpArgs {
    const uint8_t* xd8;
    const float* xds;
    const uint64_t* Td;
    const half* suh_d;
    const half* svh_d;
    const int* items;
    const int* members;
    const int* exp_first;
    const int* exp_count;
    float* y_f32;
    uint8_t* cta_w_buf;
    int* work_ctr;
    int I, D, experts, skip_id;
    int y16, _pad;
};
static_assert(sizeof(ThorMoeDownEpArgs) == 120, "ThorMoeDownEpArgs ABI size mismatch with Zig");

__host__ __device__ constexpr int moe_down_ep_smem_bytes(int I) {
    // 0 static SMEM -> su32(smem) == 0 (1024B-aligned for SWIZZLE_128B / SWIZZLE_64B!).
    // I==512 Phase A: s_w_pinned[0..64K) (s_t at [32K..64K)) + s_h[64K..96K) + s_w_comp[96K..104K) = 104 KiB.
    // I==512 Phase B: s_w_pinned[0..64K) + s_b_all[64K..96K) (SWIZZLE_128B, 0 e_buf!) = 96 KiB.
    // General I!=512: 3*A(24K) + 3*B(24K, SWIZZLE_64B) + acc_hi(32K) = 80 KiB.
    // [104K..107K): 3,072 B metadata (8 mbarriers, tslot/u_sh, rows_sh[128], sc_sh[544]).
    // Total = 109,568 B (107.0 KiB, 0 static -> 2 CTAs/SM on Thor's 227 KiB SMEM!).
    (void)I;
    return 106496 + 3072;
}

template <int K2>
__device__ __forceinline__ void moe_down_ep_body(const ThorMoeDownEpArgs a) {
#if TF_THOR_EXL3_TC
    static_assert(moe_down_ep_smem_bytes(2048) + 2560 <= MAX_CTA_SMEM, "MoE Down EP SMEM must fit 2 CTAs/SM for I<=2048");
    constexpr int TPM = 128, BK = 64, TW = tile_words<K2>();
    constexpr int STAGE_BYTES = 128 * 64;  // 8,192 B
    constexpr int S_A_OFF    = 0;
    constexpr int S_B_OFF    = S_A_OFF + 3 * STAGE_BYTES;  // 24,576 B (1024B-aligned for SWIZZLE_64B!)
    constexpr int ACC_HI_OFF = S_B_OFF + 3 * STAGE_BYTES;  // 49,152 B
    constexpr int META_OFF   = 106496;
    static_assert((S_B_OFF & 1023) == 0, "S_B_OFF must be 1024B aligned for SWIZZLE_64B");

    // Zero static __shared__ variables guarantees su32(smem) == 0 (exact 1024B alignment for SWIZZLE_128B/64B!).
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bars        = reinterpret_cast<uint64_t*>(smem + META_OFF);          // [0..3]=bb0..3, [4]=bar_a, [5]=bar_c, [6]=bar_n, [7]=bar_p
    uint32_t* tslot_p     = reinterpret_cast<uint32_t*>(smem + META_OFF + 64);
    int*      u_sh_p      = reinterpret_cast<int*>(smem + META_OFF + 68);
    int*      static_u_p  = reinterpret_cast<int*>(smem + META_OFF + 72);
    int*      rows_sh     = reinterpret_cast<int*>(smem + META_OFF + 128);         // 512 B (2x64 or 128)
    float*    sc_sh       = reinterpret_cast<float*>(smem + META_OFF + 640);       // 2,176 B (16B aligned! [2][4][68] or Phase A s_suh+red_sm)
    float*    s_suh       = sc_sh;
    float*    red_sm      = sc_sh + 128;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    const uint32_t bars_u32 = su32(bars);
    const uint32_t bar_a = bars_u32 + 32u;
    uint32_t bar_c = bars_u32 + 40u, bar_n = bars_u32 + 48u, bar_p = bars_u32 + 56u;
    uint32_t pb_mask = 0u;  // 4 parity bits for bb0..bb3 in 1 scalar reg!
    uint32_t par_a = 0u, par_c = 0u, par_n = 0u, par_p = 0u;

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) bar_init(bars_u32 + (uint32_t)(i * 8), 1);
        bar_init_fence();
        *static_u_p = (int)blockIdx.x;
    }
    if (warp == 0) tm_alloc(su32(tslot_p), 256);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *tslot_p;

    const int nblks_d = a.D >> 7;
    const int total_units = a.experts * nblks_d;
    const uint64_t w_keep_policy = l2_policy_evict_last();
    uint8_t* cta_wd = a.cta_w_buf + (size_t)blockIdx.x * ((size_t)128 * (size_t)a.I);

    while (true) {
        int u;
        if (a.work_ctr != nullptr) {
            __syncthreads();
            if (tid == 0) *u_sh_p = atomicAdd(a.work_ctr, 1);
            __syncthreads();
            u = *u_sh_p;
        } else {
            __syncthreads();
            u = *static_u_p;
            __syncthreads();
            if (tid == 0) *static_u_p = u + (int)gridDim.x;
        }
        if (u >= total_units) break;

        const int e = u / nblks_d;
        const int cb = u - e * nblks_d;
        const int ecnt = __ldg(a.exp_count + e);
        if (ecnt <= 0 || e == a.skip_id) continue;
        const int efirst = __ldg(a.exp_first + e);

        // ---------------- Phase A: Compute suh_d_max ---------------------------------------------------------------
        const half* g_sd = a.suh_d + (size_t)e * a.I;
        float amax_sd = 0.0f;
        const int nvec8 = a.I >> 3;
        const uint4* sd_v4 = reinterpret_cast<const uint4*>(g_sd);
        for (int i = tid; i < nvec8; i += 256) {
            const uint4 d4 = __ldg(sd_v4 + i);
            const half* hd = reinterpret_cast<const half*>(&d4);
#pragma unroll
            for (int j = 0; j < 8; ++j) amax_sd = fmaxf(amax_sd, fabsf(__half2float(hd[j])));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax_sd = fmaxf(amax_sd, __shfl_xor_sync(0xffffffffu, amax_sd, off));
        if (lane == 0) red_sm[warp] = amax_sd;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? red_sm[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            if (lane == 0) red_sm[0] = fmaxf(m, 1e-12f);
        }
        __syncthreads();
        const float suh_d_max = red_sm[0];
        const float k_fac_d = (HAD_SCALE_SQ * W_E4M3_SCALE) / suh_d_max;

        // ---------------- Fast Path (I == 512): ZERO cta_wd DRAM Bounce + SWIZZLE_128B + Pipelined b=0..3! --------
        if (a.I == 512) {
            {
                int lword, loff;
                lane_start<K2>(lane, lword, loff);
                const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
                const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
                const size_t w_k_stride = (size_t)(a.D >> 4) * TW;
                const uint32_t* Td_b = reinterpret_cast<const uint32_t*>(__ldg(a.Td + e)) + (size_t)(cb * 8) * TW;
                ep_dequant_down512_to_smem<K2>(
                    Td_b, w_k_stride, g_sd, k_fac_d,
                    smem,
                    reinterpret_cast<uint32_t*>(smem + 32768),
                    reinterpret_cast<uint32_t*>(smem + 65536),
                    reinterpret_cast<uint32_t*>(smem + 98304),
                    s_suh, tm, bar_a, par_a,
                    tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
            }

            // s_w_pinned [0..64K) is ALREADY LIVE in SMEM (0 global write, 0 TMA read-back!).
            // s_b_all [64K..96K) is 1024B-aligned for SWIZZLE_128B (4 blocks x 64 rows x 128 B = 32 KiB).
            const uint32_t s_w_u32 = su32(smem);
            const uint32_t s_b_u32 = su32(smem + 65536);
            const int col_lane = cb * 128 + 32 * q + lane;
            const float fsv_lane = __half2float(__ldg(a.svh_d + (size_t)e * a.D + col_lane)) * (suh_d_max * W_E4M3_INV_SCALE);
            const uint32_t lane_off = (uint32_t)(32 * q) << 16;

            const int r_in_w = lane >> 3;  // 0..3 (4 rows per warp per pass)
            const int u8     = lane & 7;   // 0..7 (8x16B = 128B per row, 100% coalesced!)
            const int sc_r   = tid >> 2;
            const int sc_b   = tid & 3;

            auto load_meta = [&](int h_first, int h_cnt, int buf) {
                if (tid < 64) rows_sh[buf * 64 + tid] = (tid < h_cnt) ? __ldg(a.members + h_first + tid) : -1;
                // Transposed padded [buf][b][68]: 0 write bank conflicts + 16B-aligned float4 LDS.128 on drain!
                sc_sh[buf * 272 + sc_b * 68 + sc_r] = (sc_r < h_cnt) ? a.xds[(size_t)(h_first + sc_r) * 4 + sc_b] : 0.0f;
            };

            auto load_b_block = [&](int h_first, int h_cnt, int b) {
                const uint32_t dst_b = s_b_u32 + (uint32_t)(b * 8192);
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 32 + warp * 4 + r_in_w;
                    const int col8 = u8 ^ (r & 7);  // SWIZZLE_128B inverse -> strictly linear lane*16 SMEM dst!
                    const bool ok = (r < h_cnt);
                    const uint8_t* src = a.xd8 + (size_t)(h_first + (ok ? r : 0)) * 512 + b * 128 + col8 * 16;
                    cp_async16_l2_z(dst_b + (uint32_t)(r * 128 + u8 * 16), src, ok);
                }
            };

            // Locate first non-empty item of expert e.
            int it = efirst;
            int first = 0, cnt = 0;
            while (it < efirst + ecnt) {
                cnt = __ldg(a.items + 3 * it + 2);
                if (cnt > 0) { first = __ldg(a.items + 3 * it + 1); break; }
                ++it;
            }
            if (it >= efirst + ecnt) continue;

            int r_off = 0;
            int cur_buf = 0;
            int cur_h_cnt = min(64, cnt - r_off);
            load_meta(first + r_off, cur_h_cnt, cur_buf);
#pragma unroll
            for (int b = 0; b < 4; ++b) load_b_block(first + r_off, cur_h_cnt, b);
            cp_commit();
            cp_wait<0>();
            proxy_fence();
            __syncthreads();

            while (true) {
                // 1. Warp 0 enqueues ALL 16 MMAs across b=0..3, committing per-block mbarrier bb0..bb3!
                const int nm = (cur_h_cnt + 15) & ~15;
                const uint32_t idesc64 = idesc_e4m3((uint32_t)nm);
                if (warp == 0) {
                    tc_after();
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t tm_b   = tm + (uint32_t)(b * 64);
                        const uint32_t a0     = s_w_u32 + (uint32_t)((2 * b)     * 8192);
                        const uint32_t a1     = s_w_u32 + (uint32_t)((2 * b + 1) * 8192);
                        const uint32_t b_base = s_b_u32 + (uint32_t)(b * 8192);
                        mma_e4m3(tm_b, kdesc_e4m3(a0, 128, 0), kdesc_e4m3_sw128(b_base, 0), idesc64, 0u);
                        mma_e4m3(tm_b, kdesc_e4m3(a0, 128, 1), kdesc_e4m3_sw128(b_base, 1), idesc64, 1u);
                        mma_e4m3(tm_b, kdesc_e4m3(a1, 128, 0), kdesc_e4m3_sw128(b_base, 2), idesc64, 1u);
                        mma_e4m3(tm_b, kdesc_e4m3(a1, 128, 1), kdesc_e4m3_sw128(b_base, 3), idesc64, 1u);
                        commit_e(bars_u32 + (uint32_t)(b * 8));
                    }
                }

                // 2. Overlap next-half metadata & double-buffered rows/scales load while b=0 MMA executes!
                int nxt_it = it, nxt_first = first, nxt_cnt = cnt, nxt_r_off = r_off + 64;
                bool has_next = (nxt_r_off < cnt);
                if (!has_next) {
                    nxt_r_off = 0;
                    ++nxt_it;
                    while (nxt_it < efirst + ecnt) {
                        nxt_cnt = __ldg(a.items + 3 * nxt_it + 2);
                        if (nxt_cnt > 0) { nxt_first = __ldg(a.items + 3 * nxt_it + 1); has_next = true; break; }
                        ++nxt_it;
                    }
                }
                const int nxt_h_cnt = has_next ? min(64, nxt_cnt - nxt_r_off) : 0;
                if (has_next) {
                    load_meta(nxt_first + nxt_r_off, nxt_h_cnt, cur_buf ^ 1);
                }

                // 3. Pipelined per-b wait -> immediate next-half s_b_all[b] prefetch + TMEM drain (float4 sc_sh)!
                //    ZERO __syncthreads() across all 4 blocks; overlaps b=0,1,2 drain+prefetch with b=1,2,3 MMAs!
                const int r0_a = sub * 32;
                const int r0_b = sub * 32 + 16;
                const bool do_a = (r0_a < cur_h_cnt);
                const bool do_b = (r0_b < cur_h_cnt);
                const float* cur_sc_base = sc_sh + cur_buf * 272;
                float acc0[16], acc1[16];

                auto drain16_f4 = [&](uint32_t tm_src, const float* sc_ptr, float (&acc)[16], bool first_b) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t v[8];
                        ld32x32x8(tm_src + (uint32_t)(h * 8), v);
                        const float4 s0 = *reinterpret_cast<const float4*>(sc_ptr + h * 8 + 0);
                        const float4 s1 = *reinterpret_cast<const float4*>(sc_ptr + h * 8 + 4);
                        const int base = h * 8;
                        if (first_b) {
                            acc[base + 0] = __fmul_rn(__uint_as_float(v[0]), s0.x);
                            acc[base + 1] = __fmul_rn(__uint_as_float(v[1]), s0.y);
                            acc[base + 2] = __fmul_rn(__uint_as_float(v[2]), s0.z);
                            acc[base + 3] = __fmul_rn(__uint_as_float(v[3]), s0.w);
                            acc[base + 4] = __fmul_rn(__uint_as_float(v[4]), s1.x);
                            acc[base + 5] = __fmul_rn(__uint_as_float(v[5]), s1.y);
                            acc[base + 6] = __fmul_rn(__uint_as_float(v[6]), s1.z);
                            acc[base + 7] = __fmul_rn(__uint_as_float(v[7]), s1.w);
                        } else {
                            acc[base + 0] = __fmaf_rn(__uint_as_float(v[0]), s0.x, acc[base + 0]);
                            acc[base + 1] = __fmaf_rn(__uint_as_float(v[1]), s0.y, acc[base + 1]);
                            acc[base + 2] = __fmaf_rn(__uint_as_float(v[2]), s0.z, acc[base + 2]);
                            acc[base + 3] = __fmaf_rn(__uint_as_float(v[3]), s0.w, acc[base + 3]);
                            acc[base + 4] = __fmaf_rn(__uint_as_float(v[4]), s1.x, acc[base + 4]);
                            acc[base + 5] = __fmaf_rn(__uint_as_float(v[5]), s1.y, acc[base + 5]);
                            acc[base + 6] = __fmaf_rn(__uint_as_float(v[6]), s1.z, acc[base + 6]);
                            acc[base + 7] = __fmaf_rn(__uint_as_float(v[7]), s1.w, acc[base + 7]);
                        }
                    }
                };

#pragma unroll 1
                for (int b = 0; b < 4; ++b) {
                    bar_wait(bars_u32 + (uint32_t)(b * 8), (pb_mask >> b) & 1u);
                    pb_mask ^= (1u << b);
                    if (has_next) {
                        load_b_block(nxt_first + nxt_r_off, nxt_h_cnt, b);
                        if (b == 3) cp_commit();
                    }
                    tc_after();
                    const float* sc_b_ptr = cur_sc_base + b * 68;
                    if (do_a) drain16_f4(tm + (uint32_t)(b * 64) + lane_off + (uint32_t)r0_a, sc_b_ptr + r0_a, acc0, b == 0);
                    if (do_b) drain16_f4(tm + (uint32_t)(b * 64) + lane_off + (uint32_t)r0_b, sc_b_ptr + r0_b, acc1, b == 0);
                }

                // 4. Direct coalesced register-to-global store (ZERO e_buf SMEM, ZERO epilogue __syncthreads()!).
                const int* cur_rows = rows_sh + cur_buf * 64;
                if (a.y16) {
                    __nv_bfloat16* y16_base = reinterpret_cast<__nv_bfloat16*>(a.y_f32)
                                            + a.D + cb * 128 + 32 * q + (lane & 15) * 2;
                    const int src_lane = (lane & 15) * 2;
                    const bool hi_half = (lane >= 16);
                    auto emit16_y16 = [&](const float (&acc)[16], int r0) {
#pragma unroll
                        for (int r2 = 0; r2 < 8; ++r2) {
                            const int ra = 2 * r2;
                            const int rb = ra + 1;
                            const float ya = acc[ra] * fsv_lane;
                            const float yb = acc[rb] * fsv_lane;
                            const float ya_hi = __shfl_down_sync(0xffffffffu, ya, 1);
                            const float yb_hi = __shfl_down_sync(0xffffffffu, yb, 1);
                            const __nv_bfloat162 ba2 = __floats2bfloat162_rn(ya, ya_hi);
                            const __nv_bfloat162 bb2 = __floats2bfloat162_rn(yb, yb_hi);
                            const uint32_t ua = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&ba2), src_lane);
                            const uint32_t ub = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&bb2), src_lane);
                            const int my_row = r0 + (hi_half ? rb : ra);
                            if (my_row < cur_h_cnt) {
                                const int my_p = cur_rows[my_row];
                                if (my_p >= 0) {
                                    st_global_cs_u32(y16_base + (size_t)my_p * (2 * a.D), hi_half ? ub : ua);
                                }
                            }
                        }
                    };
                    if (do_a) emit16_y16(acc0, r0_a);
                    if (do_b) emit16_y16(acc1, r0_b);
                } else {
                    auto emit16_f32 = [&](const float (&acc)[16], int r0) {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            if (r0 + r < cur_h_cnt) {
                                const int p = cur_rows[r0 + r];
                                if (p >= 0) st_global_cs_f32(a.y_f32 + (size_t)p * a.D + col_lane, acc[r] * fsv_lane);
                            }
                        }
                    };
                    if (do_a) emit16_f32(acc0, r0_a);
                    if (do_b) emit16_f32(acc1, r0_b);
                }
                tc_before();

                if (!has_next) {
                    __syncthreads();
                    break;
                }
                cp_wait<0>();
                proxy_fence();
                __syncthreads();
                it = nxt_it; first = nxt_first; cnt = nxt_cnt; r_off = nxt_r_off;
                cur_h_cnt = nxt_h_cnt;
                cur_buf ^= 1;
            }
            continue;
        }

        // ---------------- Phase A + B General Path (I != 512): L2::evict_last cta_wd + SWIZZLE_64B s_b ------------
        {
            int lword, loff;
            lane_start<K2>(lane, lword, loff);
            const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
            const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
            const size_t w_k_stride = (size_t)(a.D >> 4) * TW;
            const uint32_t* Td_b = reinterpret_cast<const uint32_t*>(__ldg(a.Td + e)) + (size_t)(cb * 8) * TW;
            ep_dequant_matrix_tcgen05<K2>(
                Td_b, w_k_stride, a.I >> 7, g_sd, k_fac_d,
                reinterpret_cast<uint32_t*>(smem),
                reinterpret_cast<uint32_t*>(smem + 32768),
                reinterpret_cast<uint32_t*>(smem + 65536),
                s_suh, cta_wd, w_keep_policy,
                tm, bar_a, par_a, /*init_h=*/true,
                tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
        }
        proxy_fence_global();
        __syncthreads();

        // Compute output column + scale factor inside epilogue (0 live regs across acc!).
        auto load_fsv = [&](float (&fsv)[4]) {
            const int n_col = cb * 128 + 4 * lane;
            const float out_fac_d = suh_d_max * W_E4M3_INV_SCALE;
            const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(a.svh_d + (size_t)e * a.D + n_col));
            const half* hsv = reinterpret_cast<const half*>(&sv2);
#pragma unroll
            for (int j = 0; j < 4; ++j) fsv[j] = __half2float(hsv[j]) * out_fac_d;
        };

        auto store_out = [&](int p, const float4& e4, const float (&fsv)[4]) {
            const int n_col = cb * 128 + 4 * lane;
            const float y0 = e4.x * fsv[0], y1 = e4.y * fsv[1], y2 = e4.z * fsv[2], y3 = e4.w * fsv[3];
            if (a.y16) {
                __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
                uint2 u2;
                u2.x = *reinterpret_cast<uint32_t*>(&b0);
                u2.y = *reinterpret_cast<uint32_t*>(&b1);
                __nv_bfloat16* y16_row = reinterpret_cast<__nv_bfloat16*>(a.y_f32) + (size_t)p * 2 * a.D + a.D + n_col;
                st_global_cs_u2(y16_row, u2);
            } else {
                st_global_cs_f4(a.y_f32 + (size_t)p * a.D + n_col, make_float4(y0, y1, y2, y3));
            }
        };

        const int nblks_k = a.I >> 7;
        const int S = a.I >> 6;
        uint8_t* s_a_base = smem + S_A_OFF;
        uint8_t* s_b_base = smem + S_B_OFF;
        float* acc_hi = reinterpret_cast<float*>(smem + ACC_HI_OFF);
        float fsv[4];
        load_fsv(fsv);
        // SWIZZLE_64B conflict-free linear dst for general path too!
        const int g_r_in_w = lane >> 2;
        const int g_u_c    = lane & 3;
        const int g_col4   = g_u_c ^ ((g_r_in_w >> 1) & 3);
        const uint32_t g_bd0 = (uint32_t)(warp * 512 + lane * 16);
        const uint32_t g_bd1 = g_bd0 + 4096u;
        const int b_r0 = warp * 8 + g_r_in_w;
        const int b_r1 = b_r0 + 64;

        for (int it = efirst; it < efirst + ecnt; ++it) {
            const int first = __ldg(a.items + 3 * it + 1);
            const int cnt   = __ldg(a.items + 3 * it + 2);
            if (cnt <= 0) continue;

            if (tid < TPM) rows_sh[tid] = (tid < cnt) ? __ldg(a.members + first + tid) : -1;
            __syncthreads();

            const int nm = (cnt + 15) & ~15;
            const uint32_t idesc = idesc_e4m3((uint32_t)nm);
            const bool b_ok0 = (b_r0 < cnt);
            const bool b_ok1 = (b_r1 < cnt);
            const uint8_t* b_src0 = a.xd8 + (size_t)(b_ok0 ? (first + b_r0) : 0) * a.I + g_col4 * 16;
            const uint8_t* b_src1 = a.xd8 + (size_t)(b_ok1 ? (first + b_r1) : 0) * a.I + g_col4 * 16;

            float acc[32];

            auto load_stage = [&](int s, int slot) {
                uint8_t* ad = s_a_base + slot * STAGE_BYTES;
                const uint32_t bd = su32(s_b_base + slot * STAGE_BYTES);
                const int k0 = s * BK;
                if (b_r0 < nm) cp_async16_l2_z(bd + g_bd0, b_src0 + k0, b_ok0);
                if (nm > 64 && b_r1 < nm) cp_async16_l2_z(bd + g_bd1, b_src1 + k0, b_ok1);
                const size_t woff = (size_t)s * STAGE_BYTES;
                cp_async16_l2(ad + tid * 16,         cta_wd + woff + tid * 16);
                cp_async16_l2(ad + (tid + 256) * 16, cta_wd + woff + (tid + 256) * 16);
                cp_commit();
            };

            auto drain_tmem_block = [&](uint32_t tm_src, bool first_blk) {
                tc_after();
                const int col = 32 * q + lane;
                const int r_lo = sub * 32;
                if (r_lo < cnt) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t v[8];
                        ld32x32x8(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)(r_lo + h * 8), v);
                        if (first_blk) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) acc[h * 8 + r] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_lo + h * 8 + r]);
                        } else {
#pragma unroll
                            for (int r = 0; r < 8; ++r) acc[h * 8 + r] = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_lo + h * 8 + r], acc[h * 8 + r]);
                        }
                    }
                    if (r_lo + 16 < cnt) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t v[8];
                            ld32x32x8(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)(r_lo + 16 + h * 8), v);
                            if (first_blk) {
#pragma unroll
                                for (int r = 0; r < 8; ++r) acc[16 + h * 8 + r] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_lo + 16 + h * 8 + r]);
                            } else {
#pragma unroll
                                for (int r = 0; r < 8; ++r) acc[16 + h * 8 + r] = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_lo + 16 + h * 8 + r], acc[16 + h * 8 + r]);
                            }
                        }
                    }
                }
                const int r_hi = 64 + sub * 32;
                if (r_hi < cnt) {
                    const int hi_base = sub * 32;
                    uint32_t v[16];
                    ld32x32x16(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)r_hi, v);
                    if (first_blk) {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            acc_hi[(size_t)(hi_base + r) * 128 + col] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_hi + r]);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            float& dst = acc_hi[(size_t)(hi_base + r) * 128 + col];
                            dst = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_hi + r], dst);
                        }
                    }
                    if (r_hi + 16 < cnt) {
                        ld32x32x16(tm_src + ((uint32_t)(32 * q) << 16) + (uint32_t)(r_hi + 16), v);
                        if (first_blk) {
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                acc_hi[(size_t)(hi_base + 16 + r) * 128 + col] = __fmul_rn(__uint_as_float(v[r]), sc_sh[r_hi + 16 + r]);
                            }
                        } else {
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                float& dst = acc_hi[(size_t)(hi_base + 16 + r) * 128 + col];
                                dst = __fmaf_rn(__uint_as_float(v[r]), sc_sh[r_hi + 16 + r], dst);
                            }
                        }
                    }
                }
                tc_before();
            };

            load_stage(0, 0);
            load_stage(1, 1);
            cp_wait<1>();
            __syncthreads();

            int cur = 0, nxt = 1, pref = 2;

#pragma unroll 1
            for (int b = 0; b < nblks_k; ++b) {
                const int s_even = 2 * b;
                const int s_odd  = 2 * b + 1;
                const uint32_t tm_cur  = tm + (uint32_t)((b & 1) * 128);
                const uint32_t tm_prev = tm + (uint32_t)(((b - 1) & 1) * 128);

                if (warp == 0) {
                    tc_after();
                    const uint32_t a_addr = su32(s_a_base + cur * STAGE_BYTES);
                    const uint32_t b_addr = su32(s_b_base + cur * STAGE_BYTES);
                    mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 0), kdesc_e4m3_sw64(b_addr, 0), idesc, 0u);
                    mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 1), kdesc_e4m3_sw64(b_addr, 1), idesc, 1u);
                    commit_e(bar_c);
                }
                if (b > 0) {
                    if (tid == 0) bar_wait(bar_p, par_p);
                    par_p ^= 1u;
                    if (tid < TPM) sc_sh[tid] = (tid < cnt) ? a.xds[(size_t)(first + tid) * nblks_k + (b - 1)] : 0.0f;
                    __syncthreads();
                }
                if (s_even + 2 < S) {
                    load_stage(s_even + 2, pref);
                }
                if (b > 0) {
                    drain_tmem_block(tm_prev, b == 1);
                }
                if (s_even + 2 < S) {
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                __syncthreads();
                {
                    const int old_cur = cur; cur = nxt; nxt = pref; pref = old_cur;
                    const uint32_t ob = bar_c; bar_c = bar_n; bar_n = bar_p; bar_p = ob;
                    const uint32_t op = par_c; par_c = par_n; par_n = par_p; par_p = op;
                }

                if (warp == 0) {
                    tc_after();
                    const uint32_t a_addr = su32(s_a_base + cur * STAGE_BYTES);
                    const uint32_t b_addr = su32(s_b_base + cur * STAGE_BYTES);
                    mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 0), kdesc_e4m3_sw64(b_addr, 0), idesc, 1u);
                    mma_e4m3(tm_cur, kdesc_e4m3(a_addr, 128, 1), kdesc_e4m3_sw64(b_addr, 1), idesc, 1u);
                    commit_e(bar_c);
                }
                if (tid == 0) bar_wait(bar_p, par_p);
                par_p ^= 1u;
                __syncthreads();
                if (s_odd + 1 < S) {
                    if (s_odd + 2 < S) {
                        load_stage(s_odd + 2, pref);
                        cp_wait<1>();
                    } else {
                        cp_wait<0>();
                    }
                    __syncthreads();
                }
                {
                    const int old_cur = cur; cur = nxt; nxt = pref; pref = old_cur;
                    const uint32_t ob = bar_c; bar_c = bar_n; bar_n = bar_p; bar_p = ob;
                    const uint32_t op = par_c; par_c = par_n; par_n = par_p; par_p = op;
                }
            }

            if (tid == 0) bar_wait(bar_p, par_p);
            par_p ^= 1u;
            if (tid < TPM) sc_sh[tid] = (tid < cnt) ? a.xds[(size_t)(first + tid) * nblks_k + (nblks_k - 1)] : 0.0f;
            __syncthreads();
            drain_tmem_block(tm + (uint32_t)(((nblks_k - 1) & 1) * 128), nblks_k == 1);
            __syncthreads();

            float* E = reinterpret_cast<float*>(smem);

            for (int hf = 0; hf < 2 && hf * 32 < cnt; ++hf) {
                if (hf > 0) __syncthreads();
                if (sub == hf) {
#pragma unroll
                    for (int r = 0; r < 32; ++r) {
                        E[(size_t)r * 128 + 32 * q + lane] = acc[r];
                    }
                }
                __syncthreads();
                const int rem = min(32, cnt - hf * 32);
                for (int r = warp; r < rem; r += 8) {
                    const int p = rows_sh[hf * 32 + r];
                    if (p < 0) continue;
                    store_out(p, *reinterpret_cast<const float4*>(E + (size_t)r * 128 + 4 * lane), fsv);
                }
            }
            if (cnt > 64) {
                const int rem_hi = cnt - 64;
                for (int r = warp; r < rem_hi; r += 8) {
                    const int p = rows_sh[64 + r];
                    if (p < 0) continue;
                    store_out(p, *reinterpret_cast<const float4*>(acc_hi + (size_t)r * 128 + 4 * lane), fsv);
                }
            }
            __syncthreads();
        }
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 256);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_MOE_DOWN_EP_ENTRY(K2)                                                               \
    extern "C" __global__ void __launch_bounds__(256, 2)                                            \
    tf_thor_exl3_moe_down_ep_k##K2(const ThorMoeDownEpArgs a) {                                     \
        moe_down_ep_body<K2>(a);                                                                    \
    }

TF_THOR_MOE_DOWN_EP_ENTRY(5)
TF_THOR_MOE_DOWN_EP_ENTRY(7)
TF_THOR_MOE_DOWN_EP_ENTRY(8)
#undef TF_THOR_MOE_DOWN_EP_ENTRY

// ---------------------------------------------------------------------------------------------------------------
// 8. Iter-4 OCP MXFP8 (gs=32 UE8M0) Expert-Persistent Pure-tcgen05 Routed MoE Prefill (TF_THOR_EXL3_MOE_EP=2):
//    - Eliminates 2048-dim per-row outlier crushing & fixed W_E4M3_SCALE=32.0 clipping (+0.002456 dNLL fix!).
//    - H_128 (32 KiB) initialized ONCE at CTA prologue and kept permanently resident in SMEM (0 recompute!).
//    - Real Blackwell L2 cache policy (createpolicy.fractional.L2::evict_last on cta_w stores & TMA bulk loads).
//    - Precomputed FastDivU31 magic-multiplier replacing inner-loop `m / a.slots` integer division.
//    - Gate+Up: 1 CTA/SM (20 CTAs, 512 TMEM cols), TPU=2 (D<=2048 -> 20.6 MiB cta_w 100% L2-hot), N=112 rows/chunk,
//               4x weight reuse per x8 load, fused SwiGLU -> OCP MXFP8 gs=32 (xd8 + xds_sf).
//    - Down:    1 CTA/SM (20 CTAs, 512 TMEM cols), I==512 TPU=2 SMEM-pinned W_d (0 cta_wd DRAM bounce!),
//               SFA pinned in TMEM, full N=128 double-tile MXFP8, cross-chunk xd8 prefetch overlapped w/ epilogue.
// ---------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_exl3_quant_x_mxfp8(
        const __nv_bfloat16* __restrict__ x,
        uint8_t* __restrict__ x8,
        uint8_t* __restrict__ x_sf,
        int M, int D, int x_stride) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = lane & 3;
    const int n_grp = D >> 5;  // D / 32 (multiple of 4 since D % 128 == 0)

    const __nv_bfloat16* x_row = x + (size_t)row * x_stride;
    uint2* out_q = reinterpret_cast<uint2*>(x8 + (size_t)row * D);
    uint8_t* out_sf = x_sf + (size_t)row * n_grp;

    for (int base_g = warp * 8; base_g < n_grp; base_g += 64) {
        const int g = base_g + (lane >> 2);
        const bool ok = g < n_grp;
        float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
        float2 f2 = make_float2(0.0f, 0.0f), f3 = make_float2(0.0f, 0.0f);
        float amax = 0.0f;
        const int idx = (g << 2) | t;
        if (ok) {
            const uint4 v = tf_common::ld_nc(reinterpret_cast<const uint4*>(x_row) + idx);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            f0 = __bfloat1622float2(b2[0]);
            f1 = __bfloat1622float2(b2[1]);
            f2 = __bfloat1622float2(b2[2]);
            f3 = __bfloat1622float2(b2[3]);
            amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv_s;
        const uint8_t e = mxfp8_scale_inv(amax, inv_s);
        if (ok) {
            uint2 q2;
            q2.x = pack4_e4m3(f0.x, f0.y, f1.x, f1.y, inv_s);
            q2.y = pack4_e4m3(f2.x, f2.y, f3.x, f3.y, inv_s);
            out_q[idx] = q2;
        }
        const uint32_t e0 = (uint32_t)e;
        const uint32_t e1 = __shfl_down_sync(0xffffffffu, e0, 4);
        const uint32_t e2 = __shfl_down_sync(0xffffffffu, e0, 8);
        const uint32_t e3 = __shfl_down_sync(0xffffffffu, e0, 12);
        if ((lane & 15) == 0 && ok) {
            *reinterpret_cast<uint32_t*>(out_sf + g) = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }
}

#if TF_THOR_EXL3_TC

// Phase-A tcgen05.kind::f16 Spatial Dequant -> OCP MXFP8 gs=32 UE8M0 (0 warp shuffles, H_128 pre-resident in s_h_u32!).
//   - TO_SMEM=true:  writes E4M3 stages straight into SMEM dst_e4m3 + copies SfAtoms straight into TMEM tm_sfa_base!
//   - TO_SMEM=false: writes E4M3 stages & SfAtoms to L2-pinned cta_w via st.global.L2::cache_hint (L2::evict_last)!
template <int K2, bool TO_SMEM>
__device__ __forceinline__ void ep_dequant_mx8_tcgen05(
        const uint32_t* __restrict__ T_cb, size_t w_k_stride, int nblks_k,
        const half* __restrict__ g_suh,
        const uint32_t* __restrict__ s_h_u32,
        uint32_t* __restrict__ s_t_u32,
        uint32_t* __restrict__ s_w_base_u32,
        float* __restrict__ s_suh,
        uint8_t* __restrict__ s_sf_tmp,
        uint8_t* __restrict__ dst_e4m3, size_t dst_stage_stride,
        uint8_t* __restrict__ dst_sf, size_t dst_sf_stride,
        uint32_t tm_sfa_base,
        uint64_t w_l2_policy,
        uint32_t tm, uint32_t bar_c, uint32_t& par_c,
        int tid, int warp, int lane, int q, int sub,
        int lword, int w1_idx, int w2_idx, int loff) {
    constexpr int TW = tile_words<K2>();
    constexpr int W_TOTAL_128 = 64 * K2;    // 320 (K2=5), 448 (K2=7), 512 (K2=8) -> <= 2 pieces/thread
    constexpr int W_STAGE_U32 = 2048;       // 8,192 B per stage

    auto load_w_block = [&](int bk, int slot) {
        uint32_t* wd = s_w_base_u32 + slot * W_STAGE_U32;
        const uint32_t* T_bk = T_cb + (size_t)(bk * 8) * w_k_stride;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            if (idx < W_TOTAL_128) {
                const int kk = idx / (8 * K2);
                const int rem = idx - kk * (8 * K2);
                cp_async16_l2(wd + kk * 8 * TW + rem * 4, T_bk + (size_t)kk * w_k_stride + rem * 4);
            }
        }
        cp_commit();
    };

    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t sh_addr = su32(s_h_u32);
    const uint32_t st_addr = su32(s_t_u32);
    const int row_n = 32 * q + lane;
    const int sf_row_base = (row_n & 31) * 16 + (row_n >> 5) * 4;

    // Prologue: prefetch bk=0 and bk=1 (H_128 is ALREADY resident in s_h_u32!), decode bk=0 -> s_t.
    load_w_block(0, 0);
    if (nblks_k > 1) {
        load_w_block(1, 1);
        cp_wait<1>();
    } else {
        cp_wait<0>();
    }
    __syncthreads();
    ep_decode_sw_to_st_f16<K2>(s_w_base_u32, s_t_u32, warp, lane, lword, w1_idx, w2_idx, loff);
    proxy_fence();
    __syncthreads();

#pragma unroll 1
    for (int bk = 0; bk < nblks_k; ++bk) {
        const int cur_w = bk & 1;
        const int nxt_w = cur_w ^ 1;

        // 1. Pass 1: D1[n', k] = H_N @ T[bk]^T in FP32 (tm[0..127]) on 258 TF tcgen05.kind::f16.
        if (warp == 0) {
            tc_after();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                mma_f16_s(tm, kdesc_f16(sh_addr, 128, k), kdesc_f16(st_addr, 128, k), idesc_f16(128), k > 0 ? 1u : 0u);
            }
            commit_e(bar_c);
        }
        if (tid < 128) s_suh[tid] = __half2float(__ldg(g_suh + bk * 128 + tid)) * HAD_SCALE_SQ;
        if (tid == 0) bar_wait(bar_c, par_c);
        par_c ^= 1u;
        __syncthreads();
        tc_after();

        // 2. In-TMEM FP32 -> FP16 repack: tm[0..127] -> tm[128..191].
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            uint32_t vf[16], vh[8];
            ld32x32x16(tm + lane_off + (uint32_t)(sub * 64 + h * 16), vf);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const __half2 hh = __floats2half2_rn(__uint_as_float(vf[2 * m]), __uint_as_float(vf[2 * m + 1]));
                vh[m] = *reinterpret_cast<const uint32_t*>(&hh);
            }
            st32x32x8(tm + lane_off + 128u + (uint32_t)(sub * 32 + h * 8), vh);
        }
        tm_st_wait();
        tc_before();
        __syncthreads();

        // 3. Pass 2: D2[n', k'] = D1_f16[tm+128] @ H_K -> tm[0..127].
        if (warp == 0) {
            tc_after();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                mma_f16_t(tm, tm + 128u + (uint32_t)(8 * k), kdesc_f16(sh_addr, 128, k), idesc_f16(128), k > 0 ? 1u : 0u);
            }
            commit_e(bar_c);
        }

        // 4. Overlapped with Pass 2: prefetch T[bk+2] into s_w[cur_w], wait T[bk+1], decode T[bk+1] -> s_t.
        if (bk + 1 < nblks_k) {
            if (bk + 2 < nblks_k) {
                load_w_block(bk + 2, cur_w);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            ep_decode_sw_to_st_f16<K2>(s_w_base_u32 + nxt_w * W_STAGE_U32, s_t_u32, warp, lane, lword, w1_idx, w2_idx, loff);
            proxy_fence();
        }

        if (tid == 0) bar_wait(bar_c, par_c);
        par_c ^= 1u;
        __syncthreads();
        tc_after();

        // 5. Direct per-32 OCP MXFP8 quantization straight from TMEM (0 warp shuffles, 0 clipping!).
        uint8_t* dst_stage = dst_e4m3 + (size_t)(2 * bk + sub) * dst_stage_stride;
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const int k_grp = sub * 64 + h * 32;
            float f[32];
            float amax = 0.0f;
            {
                uint32_t v[16];
                ld32x32x16(tm + lane_off + (uint32_t)k_grp, v);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float val = __uint_as_float(v[i]) * s_suh[k_grp + i];
                    f[i] = val;
                    amax = fmaxf(amax, fabsf(val));
                }
                ld32x32x16(tm + lane_off + (uint32_t)(k_grp + 16), v);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float val = __uint_as_float(v[i]) * s_suh[k_grp + 16 + i];
                    f[16 + i] = val;
                    amax = fmaxf(amax, fabsf(val));
                }
            }
            float inv_s;
            const uint8_t e = mxfp8_scale_inv(amax, inv_s);
#pragma unroll
            for (int c16 = 0; c16 < 2; ++c16) {
                const int b0 = c16 * 16;
                uint4 q4;
                q4.x = pack4_e4m3(f[b0 +  0], f[b0 +  1], f[b0 +  2], f[b0 +  3], inv_s);
                q4.y = pack4_e4m3(f[b0 +  4], f[b0 +  5], f[b0 +  6], f[b0 +  7], inv_s);
                q4.z = pack4_e4m3(f[b0 +  8], f[b0 +  9], f[b0 + 10], f[b0 + 11], inv_s);
                q4.w = pack4_e4m3(f[b0 + 12], f[b0 + 13], f[b0 + 14], f[b0 + 15], inv_s);
                const int kk = 2 * h + c16;
                if constexpr (TO_SMEM) {
                    *reinterpret_cast<uint4*>(dst_stage + kk * 2048 + row_n * 16) = q4;
                } else {
                    st_global_u4_hint(dst_stage + kk * 2048 + row_n * 16, q4, w_l2_policy);
                }
            }
            s_sf_tmp[sf_row_base + 2 * sub + h] = e;
        }
        tc_before();
        __syncthreads();

        if constexpr (TO_SMEM) {
            proxy_fence();
            if (warp == 0) {
                tc_after();
                cp_sf_e(tm_sfa_base + (uint32_t)(bk * 4), sdesc_sf(su32(s_sf_tmp)));
                if (bk + 1 == nblks_k) commit_e(bar_c);
            }
            if (bk + 1 == nblks_k) {
                if (tid == 0) bar_wait(bar_c, par_c);
                par_c ^= 1u;
                __syncthreads();
            }
        } else {
            if (tid < 32) {
                const uint4 v = *reinterpret_cast<const uint4*>(s_sf_tmp + tid * 16);
                st_global_u4_hint(dst_sf + (size_t)bk * dst_sf_stride + tid * 16, v, w_l2_policy);
            }
            __syncthreads();
        }
    }
}
#endif

struct ThorMoeGuMx8Args {
    const uint8_t* x8;
    const uint8_t* x_sf;
    const uint64_t* Tg;
    const uint64_t* Tu;
    const half* suh_g;
    const half* suh_u;
    const half* svh_g;
    const half* svh_u;
    const int* items;
    const int* members;
    const int* exp_first;
    const int* exp_count;
    uint8_t* xd8;
    uint8_t* xds_sf;
    uint8_t* cta_w_buf;
    int* work_ctr;
    int D, I, slots, experts, skip_id, shared_input, act_mode;
    float limit;
};
static_assert(sizeof(ThorMoeGuMx8Args) == 160, "ThorMoeGuMx8Args ABI size mismatch with Zig");

__host__ __device__ constexpr int moe_gu_mx8_smem_bytes() {
    // Permanent s_h (32,768) + 4-stage ring [B(7,168) + SFB(512) + 4*A(32,768) + 4*SFA(2,048)] = 202,752 B (198.0 KiB, 1 CTA/SM).
    return 32768 + 4 * (7168 + 512 + 32768 + 2048);
}

template <int K2>
__device__ __forceinline__ void moe_gu_mx8_body(const ThorMoeGuMx8Args a) {
#if TF_THOR_EXL3_TC
    static_assert(moe_gu_mx8_smem_bytes() + 4096 <= MAX_1SM_SMEM, "MoE GU MX8 SMEM must fit 1 CTA/SM on Thor (227 KiB)");
    constexpr int N_CHUNK = 112, BK = 64, TW = tile_words<K2>();
    constexpr int B_STAGE   = N_CHUNK * BK;  //  7,168 B (128B aligned)
    constexpr int SFB_STAGE = 512;           //    512 B
    constexpr int A_STAGE   = 4 * 8192;      // 32,768 B (G0 | U0 | G1 | U1)
    constexpr int SFA_STAGE = 4 * 512;       //  2,048 B (SF_G0..SF_U1)
    constexpr int S_H_OFF   = 0;
    constexpr int S_B_OFF   = 32768;
    constexpr int S_SFB_OFF = S_B_OFF   + 4 * B_STAGE;    //  61,440
    constexpr int S_A_OFF   = S_SFB_OFF + 4 * SFB_STAGE;  //  63,488
    constexpr int S_SFA_OFF = S_A_OFF   + 4 * A_STAGE;    // 194,560 -> 202,752

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t mma_bar[2];
    __shared__ __align__(8) uint64_t tma_bar[4];
    __shared__ __align__(128) uint8_t s_sf_tmp[512];
    __shared__ uint32_t tslot;
    __shared__ int x_row_sh[N_CHUNK];
    __shared__ float s_suh[128];
    __shared__ int u_sh;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    uint32_t bar_c = su32(&mma_bar[0]);
    uint32_t bar_p = su32(&mma_bar[1]);
    uint32_t par_c = 0u, par_p = 0u;
    uint32_t tb0 = su32(&tma_bar[0]);
    uint32_t tb1 = su32(&tma_bar[1]);
    uint32_t tb2 = su32(&tma_bar[2]);
    uint32_t tb3 = su32(&tma_bar[3]);
    uint32_t tp0 = 0u, tp1 = 0u, tp2 = 0u, tp3 = 0u;

    uint32_t* s_h_u32 = reinterpret_cast<uint32_t*>(smem + S_H_OFF);
    uint32_t* s_t_u32 = reinterpret_cast<uint32_t*>(smem + 32768);
    uint32_t* s_w_u32 = reinterpret_cast<uint32_t*>(smem + 65536);

    if (tid == 0) {
        bar_init(bar_c, 1);
        bar_init(bar_p, 1);
        bar_init(tb0, 1);
        bar_init(tb1, 1);
        bar_init(tb2, 1);
        bar_init(tb3, 1);
        bar_init_fence();
    }
    if (warp == 0) tm_alloc(su32(&tslot), 512);
    // Lift H_128 init ONCE to CTA prologue (stays permanently resident at smem[0..32KiB])!
    ep_init_hadamard_f16(s_h_u32, tid);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = tslot;

    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    const uint64_t w_keep_policy = l2_policy_evict_last();
    const FastDivU31 fd_slots = make_fast_div_u31(a.slots);

    const int nblks = a.I >> 7;
    const int ntiles = a.I >> 4;
    const int nblks_k = a.D >> 7;
    const int S = a.D >> 6;
    const int sf_k_stride = a.D >> 5;
    const int max_tpu = (a.D <= 2048 && nblks >= 2) ? 2 : 1;
    const int n_groups = (nblks + max_tpu - 1) / max_tpu;
    const int total_units = a.experts * n_groups;
    const size_t w_k_stride = (size_t)ntiles * TW;

    const size_t cta_w_e4m3_bytes = (size_t)(2 * max_tpu) * 128ull * (size_t)a.D;
    const size_t cta_w_sf_bytes   = (size_t)(2 * max_tpu) * 128ull * (size_t)sf_k_stride;
    const size_t cta_slot_bytes   = ((cta_w_e4m3_bytes + cta_w_sf_bytes + 255ull) & ~255ull);
    uint8_t* cta_w_e4m3 = a.cta_w_buf + (size_t)blockIdx.x * cta_slot_bytes;
    uint8_t* cta_w_sf   = cta_w_e4m3 + cta_w_e4m3_bytes;

    uint8_t* s_b_base   = smem + S_B_OFF;
    uint8_t* s_sfb_base = smem + S_SFB_OFF;
    uint8_t* s_a_base   = smem + S_A_OFF;
    uint8_t* s_sfa_base = smem + S_SFA_OFF;

    uint32_t b_dst[2];
    int b_r[2], b_c[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        b_r[u] = idx >> 2;
        b_c[u] = idx & 3;
        b_dst[u] = (uint32_t)(b_c[u] * (N_CHUNK * 16) + b_r[u] * 16);
    }
    const int sfb_tid_off = (tid & 31) * 16 + (tid >> 5) * 4;

    int static_u = blockIdx.x;
    while (true) {
        int u;
        if (a.work_ctr != nullptr) {
            __syncthreads();
            if (tid == 0) u_sh = atomicAdd(a.work_ctr, 1);
            __syncthreads();
            u = u_sh;
        } else {
            u = static_u;
            static_u += gridDim.x;
        }
        if (u >= total_units) break;

        const int e = u / n_groups;
        const int grp = u - e * n_groups;
        const int cb0 = grp * max_tpu;
        const int nt = min(max_tpu, nblks - cb0);
        const int n_mat = 2 * nt;

        const int ecnt = __ldg(a.exp_count + e);
        if (ecnt <= 0 || e == a.skip_id) continue;
        const int efirst = __ldg(a.exp_first + e);
        const int m_start = __ldg(a.items + 3 * efirst + 1);
        const int last_it = efirst + ecnt - 1;
        const int total_rows = (__ldg(a.items + 3 * last_it + 1) + __ldg(a.items + 3 * last_it + 2)) - m_start;
        if (total_rows <= 0) continue;

        // ---------------- Phase A: Spatial MXFP8 gs=32 Dequant -> L2::evict_last cta_w_e4m3 / cta_w_sf ----------
        const half* g_sg = a.suh_g + (a.shared_input ? 0 : (size_t)e * a.D);
        const half* g_su = a.shared_input ? a.suh_g : (a.suh_u + (size_t)e * a.D);
        const uint32_t* Tg_e = reinterpret_cast<const uint32_t*>(__ldg(a.Tg + e));
        const uint32_t* Tu_e = reinterpret_cast<const uint32_t*>(__ldg(a.Tu + e));
        const size_t w_stage_stride = (size_t)n_mat * 8192ull;
        const size_t sf_blk_stride  = (size_t)n_mat * 512ull;

        for (int t = 0; t < nt; ++t) {
            const int cb = cb0 + t;
            const uint32_t* Tg_b = Tg_e + (size_t)(cb * 8) * TW;
            const uint32_t* Tu_b = Tu_e + (size_t)(cb * 8) * TW;
            ep_dequant_mx8_tcgen05<K2, false>(
                Tg_b, w_k_stride, nblks_k, g_sg,
                s_h_u32, s_t_u32, s_w_u32, s_suh, s_sf_tmp,
                cta_w_e4m3 + (size_t)(2 * t) * 8192ull, w_stage_stride,
                cta_w_sf   + (size_t)(2 * t) * 512ull,  sf_blk_stride,
                0u, w_keep_policy, tm, bar_c, par_c,
                tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
            ep_dequant_mx8_tcgen05<K2, false>(
                Tu_b, w_k_stride, nblks_k, g_su,
                s_h_u32, s_t_u32, s_w_u32, s_suh, s_sf_tmp,
                cta_w_e4m3 + (size_t)(2 * t + 1) * 8192ull, w_stage_stride,
                cta_w_sf   + (size_t)(2 * t + 1) * 512ull,  sf_blk_stride,
                0u, w_keep_policy, tm, bar_c, par_c,
                tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
        }

        // Preload exact FP16->FP32 svh output scales ONCE per expert group (zero W_E4M3_INV_SCALE distortion!).
        float fsg[2][4], fsu[2][4];
        for (int t = 0; t < nt; ++t) {
            const int n_col = (cb0 + t) * 128 + 4 * lane;
            const uint2 sg2 = __ldg(reinterpret_cast<const uint2*>(a.svh_g + (size_t)e * a.I + n_col));
            const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(a.svh_u + (size_t)e * a.I + n_col));
            const half* hsg = reinterpret_cast<const half*>(&sg2);
            const half* hsu = reinterpret_cast<const half*>(&su2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                fsg[t][j] = __half2float(hsg[j]);
                fsu[t][j] = __half2float(hsu[j]);
            }
        }

        // Ensure generic st.global writes to cta_w_e4m3 / cta_w_sf are visible to TMA async proxy!
        proxy_fence_global();
        __syncthreads();

        const uint32_t w_stage_bytes = (uint32_t)w_stage_stride;
        const uint32_t sf_blk_bytes  = (uint32_t)sf_blk_stride;

        // ---------------- Phase B: 4-Stage 1D-TMA (L2::evict_last) Pure tcgen05.mxf8f6f4.block_scale ------------
        for (int chunk_off = 0; chunk_off < total_rows; chunk_off += N_CHUNK) {
            const int first = m_start + chunk_off;
            const int cnt = min(N_CHUNK, total_rows - chunk_off);
            const int nm = (cnt + 15) & ~15;

            if (tid < N_CHUNK) {
                x_row_sh[tid] = (tid < cnt) ? fast_div_u31(__ldg(a.members + first + tid), fd_slots) : -1;
            }
            __syncthreads();

            const uint8_t* b_src[2];
            bool b_ok[2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const bool in_n = b_r[p] < nm;
                const int xr_t = in_n ? x_row_sh[b_r[p]] : -1;
                b_ok[p] = in_n && (xr_t >= 0);
                b_src[p] = a.x8 + (size_t)(b_ok[p] ? xr_t : 0) * a.D + b_c[p] * 16;
            }
            const int xr_sf = (tid < N_CHUNK) ? x_row_sh[tid] : -1;

            auto load_stage = [&](int s, int slot, uint32_t tbar) {
                uint8_t* bd = s_b_base + slot * B_STAGE;
                const int k0 = s * BK;
                if (b_r[0] < nm) {
                    if (b_ok[0]) tf_common::cp16(bd + b_dst[0], b_src[0] + k0);
                    else cp_async16_z(bd + b_dst[0], b_src[0], false);
                }
                if (nm > 64 && b_r[1] < nm) {
                    if (b_ok[1]) tf_common::cp16(bd + b_dst[1], b_src[1] + k0);
                    else cp_async16_z(bd + b_dst[1], b_src[1], false);
                }
                cp_commit();
                if (tid < 128) {
                    const uint16_t sf2 = (xr_sf >= 0)
                        ? __ldg(reinterpret_cast<const uint16_t*>(a.x_sf + (size_t)xr_sf * sf_k_stride + 2 * s))
                        : 0x7F7Fu;
                    const uint32_t sf4 = (s & 1) ? (0x00007F7Fu | ((uint32_t)sf2 << 16))
                                                 : ((uint32_t)sf2 | 0x7F7F0000u);
                    *reinterpret_cast<uint32_t*>(s_sfb_base + slot * SFB_STAGE + sfb_tid_off) = sf4;
                }
                if (tid == 0) {
                    const uint32_t dst_a = su32(s_a_base + slot * A_STAGE);
                    if ((s & 1) == 0) {
                        bar_expect(tbar, w_stage_bytes + sf_blk_bytes);
                        tma_bulk_hint(dst_a, cta_w_e4m3 + (size_t)s * w_stage_stride, w_stage_bytes, tbar, w_keep_policy);
                        tma_bulk_hint(su32(s_sfa_base + slot * SFA_STAGE),
                                      cta_w_sf + (size_t)(s >> 1) * sf_blk_stride, sf_blk_bytes, tbar, w_keep_policy);
                    } else {
                        bar_expect(tbar, w_stage_bytes);
                        tma_bulk_hint(dst_a, cta_w_e4m3 + (size_t)s * w_stage_stride, w_stage_bytes, tbar, w_keep_policy);
                    }
                }
            };

            auto fire_mma_stage = [&](int s, int cur_slot) {
                tc_after();
                const uint32_t tm_sfa_base = tm + 448u + (uint32_t)(((s >> 1) & 1) * 16);
                const uint32_t tm_sfb      = tm + 480u + (uint32_t)(cur_slot * 4);
                if ((s & 1) == 0) {
                    const uint32_t sfa_sm = su32(s_sfa_base + cur_slot * SFA_STAGE);
                    cp_sf_e(tm_sfa_base + 0u, sdesc_sf(sfa_sm + 0u));
                    cp_sf_e(tm_sfa_base + 4u, sdesc_sf(sfa_sm + 512u));
                    if (nt == 2) {
                        cp_sf_e(tm_sfa_base + 8u,  sdesc_sf(sfa_sm + 1024u));
                        cp_sf_e(tm_sfa_base + 12u, sdesc_sf(sfa_sm + 1536u));
                    }
                }
                cp_sf_e(tm_sfb, sdesc_sf(su32(s_sfb_base + cur_slot * SFB_STAGE)));

                const uint32_t a_sm  = su32(s_a_base + cur_slot * A_STAGE);
                const uint32_t b_sm  = su32(s_b_base + cur_slot * B_STAGE);
                const uint64_t bd0   = kdesc_e4m3(b_sm, N_CHUNK, 0);
                const uint64_t bd1   = kdesc_e4m3(b_sm, N_CHUNK, 1);
                const uint32_t id0   = idesc_mxf8((uint32_t)nm, (s & 1) ? 2u : 0u);
                const uint32_t id1   = idesc_mxf8((uint32_t)nm, (s & 1) ? 3u : 1u);
                const uint32_t acc_f = (s > 0) ? 1u : 0u;

                mma_mxf8(tm + 0u,   kdesc_e4m3(a_sm + 0u,    128, 0), bd0, id0, tm_sfa_base + 0u, tm_sfb, acc_f);
                mma_mxf8(tm + 0u,   kdesc_e4m3(a_sm + 0u,    128, 1), bd1, id1, tm_sfa_base + 0u, tm_sfb, 1u);
                mma_mxf8(tm + 112u, kdesc_e4m3(a_sm + 8192u, 128, 0), bd0, id0, tm_sfa_base + 4u, tm_sfb, acc_f);
                mma_mxf8(tm + 112u, kdesc_e4m3(a_sm + 8192u, 128, 1), bd1, id1, tm_sfa_base + 4u, tm_sfb, 1u);
                if (nt == 2) {
                    mma_mxf8(tm + 224u, kdesc_e4m3(a_sm + 16384u, 128, 0), bd0, id0, tm_sfa_base + 8u,  tm_sfb, acc_f);
                    mma_mxf8(tm + 224u, kdesc_e4m3(a_sm + 16384u, 128, 1), bd1, id1, tm_sfa_base + 8u,  tm_sfb, 1u);
                    mma_mxf8(tm + 336u, kdesc_e4m3(a_sm + 24576u, 128, 0), bd0, id0, tm_sfa_base + 12u, tm_sfb, acc_f);
                    mma_mxf8(tm + 336u, kdesc_e4m3(a_sm + 24576u, 128, 1), bd1, id1, tm_sfa_base + 12u, tm_sfb, 1u);
                }
                commit_e(bar_c);
            };

            if (S >= 4) {
                load_stage(0, 0, tb0);
                load_stage(1, 1, tb1);
                load_stage(2, 2, tb2);
                cp_wait<2>();
                if (tid == 0) bar_wait(tb0, tp0);
                tp0 ^= 1u;
                proxy_fence();
                __syncthreads();

                int cur = 0, nxt = 1, nxt2 = 2, pref = 3;
#pragma unroll 1
                for (int s = 0; s < S; ++s) {
                    if (warp == 0) fire_mma_stage(s, cur);
                    if (s >= 1) {
                        bar_wait(bar_p, par_p);
                        par_p ^= 1u;
                    }
                    if (s + 1 < S) {
                        if (s + 3 < S) {
                            load_stage(s + 3, pref, tb3);
                            cp_wait<2>();
                        } else if (s + 2 < S) {
                            cp_wait<1>();
                        } else {
                            cp_wait<0>();
                        }
                        if (tid == 0) bar_wait(tb1, tp1);
                        tp1 ^= 1u;
                        proxy_fence();
                        __syncthreads();
                    }
                    const int oc = cur; cur = nxt; nxt = nxt2; nxt2 = pref; pref = oc;
                    const uint32_t otb = tb0; tb0 = tb1; tb1 = tb2; tb2 = tb3; tb3 = otb;
                    const uint32_t otp = tp0; tp0 = tp1; tp1 = tp2; tp2 = tp3; tp3 = otp;
                    const uint32_t ob = bar_c; bar_c = bar_p; bar_p = ob;
                    const uint32_t op = par_c; par_c = par_p; par_p = op;
                }
                if (tid == 0) bar_wait(bar_p, par_p);
                par_p ^= 1u;
                __syncthreads();
            } else {
                load_stage(0, 0, tb0);
                load_stage(1, 1, tb1);
                cp_wait<1>();
                if (tid == 0) bar_wait(tb0, tp0);
                tp0 ^= 1u;
                proxy_fence();
                __syncthreads();
                for (int s = 0; s < 2; ++s) {
                    if (warp == 0) fire_mma_stage(s, s);
                    if (s == 0) {
                        cp_wait<0>();
                        if (tid == 0) bar_wait(tb1, tp1);
                        tp1 ^= 1u;
                    }
                    if (tid == 0) bar_wait(bar_c, par_c);
                    par_c ^= 1u;
                    proxy_fence();
                    __syncthreads();
                }
            }
            tc_after();

            // ---------------- Epilogue: SwiGLU -> OCP MXFP8 gs=32 (xd8 + xds_sf) (s_h[0..32KiB] UNTOUCHED!) -----
            float* Eg = reinterpret_cast<float*>(smem + 32768);
            float* Eu = Eg + 32 * EP_STRIDE;
            const int sf_i_stride = a.I >> 5;

            for (int t = 0; t < nt; ++t) {
                if (t > 0) __syncthreads();
                const int cb = cb0 + t;
                const int n_col = cb * 128 + 4 * lane;
                const uint32_t tm_tile = tm + (uint32_t)(t * 224);

                for (int g32 = 0; g32 < cnt; g32 += 32) {
                    if (g32 > 0) __syncthreads();
                    float* dst_e = sub ? Eu : Eg;
                    const uint32_t tm_base = tm_tile + (uint32_t)(sub * 112) + ((uint32_t)(32 * q) << 16) + (uint32_t)g32;
                    uint32_t v0[16];
                    ld32x32x16(tm_base, v0);
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        dst_e[(size_t)r * EP_STRIDE + 32 * q + lane] = __uint_as_float(v0[r]);
                    }
                    if (g32 + 16 < cnt) {
                        uint32_t v1[16];
                        ld32x32x16(tm_base + 16u, v1);
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            dst_e[(size_t)(16 + r) * EP_STRIDE + 32 * q + lane] = __uint_as_float(v1[r]);
                        }
                    }
                    __syncthreads();
                    const int rem = min(32, cnt - g32);
                    for (int r = warp; r < rem; r += 8) {
                        const int slot_pos = first + g32 + r;
                        const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)r * EP_STRIDE + 4 * lane);
                        const float4 u4 = *reinterpret_cast<const float4*>(Eu + (size_t)r * EP_STRIDE + 4 * lane);
                        const float gv[4] = { g4.x, g4.y, g4.z, g4.w };
                        const float uv[4] = { u4.x, u4.y, u4.z, u4.w };
                        float actv[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float gg = gv[j] * fsg[t][j];
                            float uu = uv[j] * fsu[t][j];
                            float act;
                            if (a.act_mode == 0) {
                                gg = bf16r(gg);
                                uu = bf16r(uu);
                                if (a.limit > 0.0f) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
                                act = bf16r(bf16r(gg / (1.0f + __expf(-gg))) * uu);
                            } else {
                                if (a.limit > 0.0f) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
                                act = (gg / (1.0f + __expf(-gg))) * uu;
                            }
                            actv[j] = act;
                            amax = fmaxf(amax, fabsf(act));
                        }
                        // Per-32 MXFP8 reduction across 8 consecutive lanes (8 * 4 = 32 channels)!
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        float inv_sc;
                        const uint8_t e_u8 = mxfp8_scale_inv(amax, inv_sc);
                        st_global_cs_u32(a.xd8 + (size_t)slot_pos * a.I + n_col,
                                         pack4_e4m3(actv[0], actv[1], actv[2], actv[3], inv_sc));
                        // Pack 4 subgroup UE8M0 scales (lanes 0, 8, 16, 24) into one aligned 32-bit store!
                        const uint32_t e0 = (uint32_t)e_u8;
                        const uint32_t e1 = __shfl_sync(0xffffffffu, e0, 8);
                        const uint32_t e2 = __shfl_sync(0xffffffffu, e0, 16);
                        const uint32_t e3 = __shfl_sync(0xffffffffu, e0, 24);
                        if (lane == 0) {
                            st_global_cs_u32(a.xds_sf + (size_t)slot_pos * sf_i_stride + cb * 4,
                                             e0 | (e1 << 8) | (e2 << 16) | (e3 << 24));
                        }
                    }
                }
            }
            tc_before();
            proxy_fence();
            __syncthreads();
        }
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 512);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_MOE_GU_MX8_ENTRY(K2)                                                                \
    extern "C" __global__ void __launch_bounds__(256, 1)                                            \
    tf_thor_exl3_moe_gu_mx8_k##K2(const ThorMoeGuMx8Args a) {                                       \
        moe_gu_mx8_body<K2>(a);                                                                     \
    }

TF_THOR_MOE_GU_MX8_ENTRY(5)
TF_THOR_MOE_GU_MX8_ENTRY(7)
TF_THOR_MOE_GU_MX8_ENTRY(8)
#undef TF_THOR_MOE_GU_MX8_ENTRY

struct ThorMoeDownMx8Args {
    const uint8_t* xd8;
    const uint8_t* xds_sf;
    const uint64_t* Td;
    const half* suh_d;
    const half* svh_d;
    const int* items;
    const int* members;
    const int* exp_first;
    const int* exp_count;
    float* y_f32;
    uint8_t* cta_w_buf;
    int* work_ctr;
    int I, D, experts, skip_id;
    int y16, _pad;
};
static_assert(sizeof(ThorMoeDownMx8Args) == 120, "ThorMoeDownMx8Args ABI size mismatch with Zig");

__host__ __device__ constexpr int moe_down_mx8_smem_bytes() {
    // Permanent s_h (32,768) + 2*W_d pinned (131,072 for I==512) + scratch/B_ring/e_buf (49,152) = 212,992 B (208 KiB, 1 CTA/SM).
    return 32768 + 2 * 65536 + 49152;
}

template <int K2>
__device__ __forceinline__ void moe_down_mx8_body(const ThorMoeDownMx8Args a) {
#if TF_THOR_EXL3_TC
    static_assert(moe_down_mx8_smem_bytes() + 4096 <= MAX_1SM_SMEM, "MoE Down MX8 SMEM must fit 1 CTA/SM on Thor (227 KiB)");
    constexpr int TPM = 128, BK = 64, TW = tile_words<K2>();
    constexpr int STAGE_BYTES = 128 * 64;  // 8,192 B
    constexpr int SF_BYTES    = 512;

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t mma_bar[2];
    __shared__ __align__(8) uint64_t tma_bar[4];
    __shared__ __align__(128) uint8_t s_sf_tmp[512];
    __shared__ uint32_t tslot;
    __shared__ int rows_sh[2][TPM];
    __shared__ float s_suh[128];
    __shared__ int u_sh;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = warp & 3, sub = warp >> 2;
    uint32_t bar_c = su32(&mma_bar[0]);
    uint32_t bar_p = su32(&mma_bar[1]);
    uint32_t par_c = 0u, par_p = 0u;
    uint32_t tb0 = su32(&tma_bar[0]);
    uint32_t tb1 = su32(&tma_bar[1]);
    uint32_t tb2 = su32(&tma_bar[2]);
    uint32_t tb3 = su32(&tma_bar[3]);
    uint32_t tp0 = 0u, tp1 = 0u, tp2 = 0u, tp3 = 0u;

    uint32_t* s_h_u32 = reinterpret_cast<uint32_t*>(smem);

    if (tid == 0) {
        bar_init(bar_c, 1);
        bar_init(bar_p, 1);
        bar_init(tb0, 1);
        bar_init(tb1, 1);
        bar_init(tb2, 1);
        bar_init(tb3, 1);
        bar_init_fence();
    }
    if (warp == 0) tm_alloc(su32(&tslot), 512);
    // Lift H_128 init ONCE to CTA prologue (permanently resident in smem[0..32KiB])!
    ep_init_hadamard_f16(s_h_u32, tid);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = tslot;

    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    const uint64_t w_keep_policy = l2_policy_evict_last();

    const int nblks_d = a.D >> 7;
    const size_t w_k_stride = (size_t)(a.D >> 4) * TW;
    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const int sfb_tid_off = (tid & 31) * 16 + (tid >> 5) * 4;

    uint32_t b_dst[2];
    int b_r[2], b_c[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        b_r[u] = idx >> 2;
        b_c[u] = idx & 3;
        b_dst[u] = (uint32_t)(b_c[u] * (TPM * 16) + b_r[u] * 16);
    }

    // ---------------- Fast Path (I == 512): TPU=2 SMEM-Pinned W_d (0 cta_wd DRAM bounce!) + Full N=128 MXFP8 ----
    if (a.I == 512) {
        const int max_tpu = (nblks_d >= 2) ? 2 : 1;
        const int n_groups = (nblks_d + max_tpu - 1) / max_tpu;
        const int total_units = a.experts * n_groups;

        uint8_t* s_w0       = smem + 32768;   // 65,536 B (W_d[cb0], 0 DRAM bounce!)
        uint8_t* s_w1       = smem + 98304;   // 65,536 B (W_d[cb1], 0 DRAM bounce!)
        uint32_t* s_t_u32   = reinterpret_cast<uint32_t*>(smem + 163840);  // 32,768 B (Phase A)
        uint32_t* s_w_u32   = reinterpret_cast<uint32_t*>(smem + 196608);  // 16,384 B (Phase A)
        uint8_t* s_b_ring   = smem + 163840;  // 32,768 B (Phase B: 4 x 8,192 B)
        uint8_t* s_sfb_ring = smem + 196608;  //  2,048 B (Phase B: 4 x 512 B)
        uint8_t* e_buf      = smem + 198656;  //  8,192 B (disjoint from s_h, s_w0, s_w1, s_b_ring, s_sfb_ring!)

        int static_u = blockIdx.x;
        while (true) {
            int u;
            if (a.work_ctr != nullptr) {
                __syncthreads();
                if (tid == 0) u_sh = atomicAdd(a.work_ctr, 1);
                __syncthreads();
                u = u_sh;
            } else {
                u = static_u;
                static_u += gridDim.x;
            }
            if (u >= total_units) break;

            const int e = u / n_groups;
            const int grp = u - e * n_groups;
            const int cb0 = grp * max_tpu;
            const int nt = min(max_tpu, nblks_d - cb0);

            const int ecnt = __ldg(a.exp_count + e);
            if (ecnt <= 0 || e == a.skip_id) continue;
            const int efirst = __ldg(a.exp_first + e);
            const int m_start = __ldg(a.items + 3 * efirst + 1);
            const int last_it = efirst + ecnt - 1;
            const int total_rows = (__ldg(a.items + 3 * last_it + 1) + __ldg(a.items + 3 * last_it + 2)) - m_start;
            if (total_rows <= 0) continue;

            // Phase A: Dequant W_d[cb0..cb0+nt-1] DIRECTLY into SMEM s_w0/s_w1 + TMEM SFA[tm+256..287]!
            const half* g_sd = a.suh_d + (size_t)e * 512ull;
            const uint32_t* Td_e = reinterpret_cast<const uint32_t*>(__ldg(a.Td + e));
            ep_dequant_mx8_tcgen05<K2, true>(
                Td_e + (size_t)(cb0 * 8) * TW, w_k_stride, 4, g_sd,
                s_h_u32, s_t_u32, s_w_u32, s_suh, s_sf_tmp,
                s_w0, 8192ull, nullptr, 0ull, tm + 256u, 0ull,
                tm, bar_c, par_c,
                tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
            if (nt == 2) {
                ep_dequant_mx8_tcgen05<K2, true>(
                    Td_e + (size_t)((cb0 + 1) * 8) * TW, w_k_stride, 4, g_sd,
                    s_h_u32, s_t_u32, s_w_u32, s_suh, s_sf_tmp,
                    s_w1, 8192ull, nullptr, 0ull, tm + 272u, 0ull,
                    tm, bar_c, par_c,
                    tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
            }
            // Make generic SMEM writes to s_w0/s_w1 visible to tcgen05 async proxy ONCE per expert group!
            proxy_fence();
            __syncthreads();

            const float fsv0 = __half2float(__ldg(a.svh_d + (size_t)e * a.D + cb0 * 128 + 32 * q + lane));
            const float fsv1 = (nt == 2)
                ? __half2float(__ldg(a.svh_d + (size_t)e * a.D + (cb0 + 1) * 128 + 32 * q + lane))
                : 0.0f;

            auto load_b_stage = [&](int first_row, int cnt_c, int nm_c, int s, int slot) {
                uint8_t* bd = s_b_ring + slot * STAGE_BYTES;
                const int k0 = s * BK;
                if (b_r[0] < nm_c) {
                    if (b_r[0] < cnt_c) tf_common::cp16(bd + b_dst[0], a.xd8 + (size_t)(first_row + b_r[0]) * 512ull + b_c[0] * 16 + k0);
                    else cp_async16_z(bd + b_dst[0], a.xd8, false);
                }
                if (nm_c > 64 && b_r[1] < nm_c) {
                    if (b_r[1] < cnt_c) tf_common::cp16(bd + b_dst[1], a.xd8 + (size_t)(first_row + b_r[1]) * 512ull + b_c[1] * 16 + k0);
                    else cp_async16_z(bd + b_dst[1], a.xd8, false);
                }
                cp_commit();
                if (tid < 128) {
                    const uint16_t sf2 = (tid < cnt_c)
                        ? __ldg(reinterpret_cast<const uint16_t*>(a.xds_sf + (size_t)(first_row + tid) * 16ull + 2 * s))
                        : 0x7F7Fu;
                    const uint32_t sf4 = (s & 1) ? (0x00007F7Fu | ((uint32_t)sf2 << 16))
                                                 : ((uint32_t)sf2 | 0x7F7F0000u);
                    *reinterpret_cast<uint32_t*>(s_sfb_ring + slot * SF_BYTES + sfb_tid_off) = sf4;
                }
            };

            // Prologue: prefetch first 3 stages of chunk 0 into s_b_ring[0..2].
            int chunk_off = 0;
            int cur_buf = 0;
            int cnt = min(TPM, total_rows);
            int nm = (cnt + 15) & ~15;
            if (tid < TPM) rows_sh[0][tid] = (tid < cnt) ? __ldg(a.members + m_start + tid) : -1;
            load_b_stage(m_start, cnt, nm, 0, 0);
            load_b_stage(m_start, cnt, nm, 1, 1);
            load_b_stage(m_start, cnt, nm, 2, 2);
            cp_wait<2>();
            proxy_fence();
            __syncthreads();

            while (true) {
                const int first = m_start + chunk_off;
                int cur = 0, nxt = 1, nxt2 = 2, pref = 3;

                // All 8 K-stages (I == 512) -> single full-rate N=128 TMEM accumulator per tile!
#pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    if (warp == 0) {
                        tc_after();
                        const int bk = s >> 1;
                        const uint32_t tm_sfb = tm + 288u + (uint32_t)(cur * 4);
                        cp_sf_e(tm_sfb, sdesc_sf(su32(s_sfb_ring + cur * SF_BYTES)));
                        const uint32_t b_sm = su32(s_b_ring + cur * STAGE_BYTES);
                        const uint64_t bd0 = kdesc_e4m3(b_sm, TPM, 0);
                        const uint64_t bd1 = kdesc_e4m3(b_sm, TPM, 1);
                        const uint32_t id0 = idesc_mxf8((uint32_t)nm, (s & 1) ? 2u : 0u);
                        const uint32_t id1 = idesc_mxf8((uint32_t)nm, (s & 1) ? 3u : 1u);
                        const uint32_t acc_f = (s > 0) ? 1u : 0u;
                        const uint32_t w0_sm = su32(s_w0 + s * STAGE_BYTES);
                        mma_mxf8(tm + 0u, kdesc_e4m3(w0_sm, 128, 0), bd0, id0, tm + 256u + (uint32_t)(bk * 4), tm_sfb, acc_f);
                        mma_mxf8(tm + 0u, kdesc_e4m3(w0_sm, 128, 1), bd1, id1, tm + 256u + (uint32_t)(bk * 4), tm_sfb, 1u);
                        if (nt == 2) {
                            const uint32_t w1_sm = su32(s_w1 + s * STAGE_BYTES);
                            mma_mxf8(tm + 128u, kdesc_e4m3(w1_sm, 128, 0), bd0, id0, tm + 272u + (uint32_t)(bk * 4), tm_sfb, acc_f);
                            mma_mxf8(tm + 128u, kdesc_e4m3(w1_sm, 128, 1), bd1, id1, tm + 272u + (uint32_t)(bk * 4), tm_sfb, 1u);
                        }
                        commit_e(bar_c);
                    }
                    if (s >= 1) {
                        bar_wait(bar_p, par_p);
                        par_p ^= 1u;
                    }
                    if (s + 1 < 8) {
                        if (s + 3 < 8) {
                            load_b_stage(first, cnt, nm, s + 3, pref);
                            cp_wait<2>();
                        } else if (s + 2 < 8) {
                            cp_wait<1>();
                        } else {
                            cp_wait<0>();
                        }
                        proxy_fence();
                        __syncthreads();
                    }
                    const int oc = cur; cur = nxt; nxt = nxt2; nxt2 = pref; pref = oc;
                    const uint32_t ob = bar_c; bar_c = bar_p; bar_p = ob;
                    const uint32_t op = par_c; par_c = par_p; par_p = op;
                }
                if (tid == 0) bar_wait(bar_p, par_p);
                par_p ^= 1u;
                __syncthreads();

                // Prefetch NEXT chunk's first 3 stages of xd8 + xds_sf OVERLAPPED with current chunk's epilogue!
                const int nxt_off = chunk_off + TPM;
                const bool has_next = nxt_off < total_rows;
                const int nxt_cnt = has_next ? min(TPM, total_rows - nxt_off) : 0;
                const int nxt_nm  = has_next ? ((nxt_cnt + 15) & ~15) : 0;
                if (has_next) {
                    const int nxt_first = m_start + nxt_off;
                    if (tid < TPM) rows_sh[cur_buf ^ 1][tid] = (tid < nxt_cnt) ? __ldg(a.members + nxt_first + tid) : -1;
                    load_b_stage(nxt_first, nxt_cnt, nxt_nm, 0, 0);
                    load_b_stage(nxt_first, nxt_cnt, nxt_nm, 1, 1);
                    load_b_stage(nxt_first, nxt_cnt, nxt_nm, 2, 2);
                }

                // Single-pass epilogue through disjoint 8 KiB e_buf -> coalesced 256B (y16) / 512B (fp32) STG.CS!
                tc_after();
                const int* cur_rows = rows_sh[cur_buf];
                for (int t = 0; t < nt; ++t) {
                    const uint32_t tm_t = tm + (uint32_t)(t * 128);
                    const float fsv_lane = (t == 0) ? fsv0 : fsv1;
                    const int n_col_w = (cb0 + t) * 128 + 4 * lane;
                    if (a.y16) {
                        uint32_t* e_u32 = reinterpret_cast<uint32_t*>(e_buf);
                        const uint2* e_u2 = reinterpret_cast<const uint2*>(e_buf);
                        const int e_off = 16 * q + (lane >> 1);
#pragma unroll 1
                        for (int g32 = 0; g32 < cnt; g32 += 32) {
                            if (t > 0 || g32 > 0) __syncthreads();
                            const int r0 = g32 + sub * 16;
                            if (r0 < cnt) {
                                uint32_t v[16];
                                ld32x32x16(tm_t + lane_off + (uint32_t)r0, v);
#pragma unroll
                                for (int r = 0; r < 16; ++r) {
                                    const float y = __uint_as_float(v[r]) * fsv_lane;
                                    const float y_hi = __shfl_down_sync(0xffffffffu, y, 1);
                                    if ((lane & 1) == 0) {
                                        __nv_bfloat162 b2 = __floats2bfloat162_rn(y, y_hi);
                                        e_u32[(sub * 16 + r) * 64 + e_off] = *reinterpret_cast<const uint32_t*>(&b2);
                                    }
                                }
                            }
                            __syncthreads();
                            const int rem = min(32, cnt - g32);
                            for (int r = warp; r < rem; r += 8) {
                                const int p = cur_rows[g32 + r];
                                if (p >= 0) {
                                    const uint2 u2 = e_u2[r * 32 + lane];
                                    __nv_bfloat16* y16_row = reinterpret_cast<__nv_bfloat16*>(a.y_f32) + (size_t)p * 2 * a.D + a.D + n_col_w;
                                    st_global_cs_u2(y16_row, u2);
                                }
                            }
                        }
                    } else {
                        float* e_f32 = reinterpret_cast<float*>(e_buf);
                        const int col_local = 32 * q + lane;
#pragma unroll 1
                        for (int g16 = 0; g16 < cnt; g16 += 16) {
                            if (t > 0 || g16 > 0) __syncthreads();
                            if (sub == 0) {
                                uint32_t v[16];
                                ld32x32x16(tm_t + lane_off + (uint32_t)g16, v);
#pragma unroll
                                for (int r = 0; r < 16; ++r) {
                                    e_f32[r * 128 + col_local] = __uint_as_float(v[r]) * fsv_lane;
                                }
                            }
                            __syncthreads();
                            const int rem = min(16, cnt - g16);
                            for (int r = warp; r < rem; r += 8) {
                                const int p = cur_rows[g16 + r];
                                if (p >= 0) {
                                    const float4 f4 = *reinterpret_cast<const float4*>(e_f32 + r * 128 + 4 * lane);
                                    st_global_cs_f4(a.y_f32 + (size_t)p * a.D + n_col_w, f4);
                                }
                            }
                        }
                    }
                }
                tc_before();
                if (!has_next) {
                    __syncthreads();
                    break;
                }
                cp_wait<2>();
                proxy_fence();
                __syncthreads();
                chunk_off = nxt_off;
                cnt = nxt_cnt;
                nm = nxt_nm;
                cur_buf ^= 1;
            }
        }
    } else {
        // ---------------- General Path (I != 512): L2::evict_last cta_wd + 4-stage TMA + Full N=128 MXFP8 -------
        const int nblks_k = a.I >> 7;
        const int S = a.I >> 6;
        const int sf_k_stride = a.I >> 5;
        const int total_units = a.experts * nblks_d;
        const size_t cta_wd_e4m3_bytes = 128ull * (size_t)a.I;
        const size_t cta_wd_sf_bytes   = 128ull * (size_t)sf_k_stride;
        const size_t cta_slot_bytes    = ((cta_wd_e4m3_bytes + cta_wd_sf_bytes + 255ull) & ~255ull);
        uint8_t* cta_wd_e4m3 = a.cta_w_buf + (size_t)blockIdx.x * cta_slot_bytes;
        uint8_t* cta_wd_sf   = cta_wd_e4m3 + cta_wd_e4m3_bytes;

        uint32_t* s_t_u32   = reinterpret_cast<uint32_t*>(smem + 32768);
        uint32_t* s_w_u32   = reinterpret_cast<uint32_t*>(smem + 65536);
        uint8_t* s_a_base   = smem + 32768;   // 4 * 8,192 = 32,768 B
        uint8_t* s_sfa_base = smem + 65536;   // 4 *   512 =  2,048 B
        uint8_t* s_b_base   = smem + 67584;   // 4 * 8,192 = 32,768 B
        uint8_t* s_sfb_base = smem + 100352;  // 4 *   512 =  2,048 B
        uint8_t* e_buf      = smem + 102400;  // 8,192 B

        int static_u = blockIdx.x;
        while (true) {
            int u;
            if (a.work_ctr != nullptr) {
                __syncthreads();
                if (tid == 0) u_sh = atomicAdd(a.work_ctr, 1);
                __syncthreads();
                u = u_sh;
            } else {
                u = static_u;
                static_u += gridDim.x;
            }
            if (u >= total_units) break;

            const int e = u / nblks_d;
            const int cb = u - e * nblks_d;
            const int ecnt = __ldg(a.exp_count + e);
            if (ecnt <= 0 || e == a.skip_id) continue;
            const int efirst = __ldg(a.exp_first + e);
            const int m_start = __ldg(a.items + 3 * efirst + 1);
            const int last_it = efirst + ecnt - 1;
            const int total_rows = (__ldg(a.items + 3 * last_it + 1) + __ldg(a.items + 3 * last_it + 2)) - m_start;
            if (total_rows <= 0) continue;

            const half* g_sd = a.suh_d + (size_t)e * a.I;
            const uint32_t* Td_b = reinterpret_cast<const uint32_t*>(__ldg(a.Td + e)) + (size_t)(cb * 8) * TW;
            ep_dequant_mx8_tcgen05<K2, false>(
                Td_b, w_k_stride, nblks_k, g_sd,
                s_h_u32, s_t_u32, s_w_u32, s_suh, s_sf_tmp,
                cta_wd_e4m3, 8192ull, cta_wd_sf, 512ull,
                0u, w_keep_policy, tm, bar_c, par_c,
                tid, warp, lane, q, sub, lword, w1_idx, w2_idx, loff);
            proxy_fence_global();
            __syncthreads();

            const float fsv_lane = __half2float(__ldg(a.svh_d + (size_t)e * a.D + cb * 128 + 32 * q + lane));
            const int n_col_w = cb * 128 + 4 * lane;

            for (int chunk_off = 0; chunk_off < total_rows; chunk_off += TPM) {
                const int first = m_start + chunk_off;
                const int cnt = min(TPM, total_rows - chunk_off);
                const int nm = (cnt + 15) & ~15;
                if (tid < TPM) rows_sh[0][tid] = (tid < cnt) ? __ldg(a.members + first + tid) : -1;
                __syncthreads();

                auto load_stage = [&](int s, int slot, uint32_t tbar) {
                    uint8_t* bd = s_b_base + slot * STAGE_BYTES;
                    const int k0 = s * BK;
                    if (b_r[0] < nm) {
                        if (b_r[0] < cnt) tf_common::cp16(bd + b_dst[0], a.xd8 + (size_t)(first + b_r[0]) * a.I + b_c[0] * 16 + k0);
                        else cp_async16_z(bd + b_dst[0], a.xd8, false);
                    }
                    if (nm > 64 && b_r[1] < nm) {
                        if (b_r[1] < cnt) tf_common::cp16(bd + b_dst[1], a.xd8 + (size_t)(first + b_r[1]) * a.I + b_c[1] * 16 + k0);
                        else cp_async16_z(bd + b_dst[1], a.xd8, false);
                    }
                    cp_commit();
                    if (tid < 128) {
                        const uint16_t sf2 = (tid < cnt)
                            ? __ldg(reinterpret_cast<const uint16_t*>(a.xds_sf + (size_t)(first + tid) * sf_k_stride + 2 * s))
                            : 0x7F7Fu;
                        const uint32_t sf4 = (s & 1) ? (0x00007F7Fu | ((uint32_t)sf2 << 16))
                                                     : ((uint32_t)sf2 | 0x7F7F0000u);
                        *reinterpret_cast<uint32_t*>(s_sfb_base + slot * SF_BYTES + sfb_tid_off) = sf4;
                    }
                    if (tid == 0) {
                        const uint32_t dst_a = su32(s_a_base + slot * STAGE_BYTES);
                        if ((s & 1) == 0) {
                            bar_expect(tbar, (uint32_t)(STAGE_BYTES + SF_BYTES));
                            tma_bulk_hint(dst_a, cta_wd_e4m3 + (size_t)s * STAGE_BYTES, STAGE_BYTES, tbar, w_keep_policy);
                            tma_bulk_hint(su32(s_sfa_base + slot * SF_BYTES), cta_wd_sf + (size_t)(s >> 1) * SF_BYTES, SF_BYTES, tbar, w_keep_policy);
                        } else {
                            bar_expect(tbar, (uint32_t)STAGE_BYTES);
                            tma_bulk_hint(dst_a, cta_wd_e4m3 + (size_t)s * STAGE_BYTES, STAGE_BYTES, tbar, w_keep_policy);
                        }
                    }
                };

                auto fire_mma = [&](int s, int cur_slot) {
                    tc_after();
                    const uint32_t tm_sfa = tm + 256u + (uint32_t)(((s >> 1) & 1) * 4);
                    const uint32_t tm_sfb = tm + 288u + (uint32_t)(cur_slot * 4);
                    if ((s & 1) == 0) cp_sf_e(tm_sfa, sdesc_sf(su32(s_sfa_base + cur_slot * SF_BYTES)));
                    cp_sf_e(tm_sfb, sdesc_sf(su32(s_sfb_base + cur_slot * SF_BYTES)));
                    const uint32_t a_sm = su32(s_a_base + cur_slot * STAGE_BYTES);
                    const uint32_t b_sm = su32(s_b_base + cur_slot * STAGE_BYTES);
                    const uint32_t id0 = idesc_mxf8((uint32_t)nm, (s & 1) ? 2u : 0u);
                    const uint32_t id1 = idesc_mxf8((uint32_t)nm, (s & 1) ? 3u : 1u);
                    mma_mxf8(tm, kdesc_e4m3(a_sm, 128, 0), kdesc_e4m3(b_sm, TPM, 0), id0, tm_sfa, tm_sfb, s > 0 ? 1u : 0u);
                    mma_mxf8(tm, kdesc_e4m3(a_sm, 128, 1), kdesc_e4m3(b_sm, TPM, 1), id1, tm_sfa, tm_sfb, 1u);
                    commit_e(bar_c);
                };

                if (S >= 4) {
                    load_stage(0, 0, tb0);
                    load_stage(1, 1, tb1);
                    load_stage(2, 2, tb2);
                    cp_wait<2>();
                    if (tid == 0) bar_wait(tb0, tp0);
                    tp0 ^= 1u;
                    proxy_fence();
                    __syncthreads();
                    int cur = 0, nxt = 1, nxt2 = 2, pref = 3;
#pragma unroll 1
                    for (int s = 0; s < S; ++s) {
                        if (warp == 0) fire_mma(s, cur);
                        if (s >= 1) {
                            bar_wait(bar_p, par_p);
                            par_p ^= 1u;
                        }
                        if (s + 1 < S) {
                            if (s + 3 < S) {
                                load_stage(s + 3, pref, tb3);
                                cp_wait<2>();
                            } else if (s + 2 < S) {
                                cp_wait<1>();
                            } else {
                                cp_wait<0>();
                            }
                            if (tid == 0) bar_wait(tb1, tp1);
                            tp1 ^= 1u;
                            proxy_fence();
                            __syncthreads();
                        }
                        const int oc = cur; cur = nxt; nxt = nxt2; nxt2 = pref; pref = oc;
                        const uint32_t otb = tb0; tb0 = tb1; tb1 = tb2; tb2 = tb3; tb3 = otb;
                        const uint32_t otp = tp0; tp0 = tp1; tp1 = tp2; tp2 = tp3; tp3 = otp;
                        const uint32_t ob = bar_c; bar_c = bar_p; bar_p = ob;
                        const uint32_t op = par_c; par_c = par_p; par_p = op;
                    }
                    if (tid == 0) bar_wait(bar_p, par_p);
                    par_p ^= 1u;
                    __syncthreads();
                } else {
                    load_stage(0, 0, tb0);
                    load_stage(1, 1, tb1);
                    cp_wait<1>();
                    if (tid == 0) bar_wait(tb0, tp0);
                    tp0 ^= 1u;
                    proxy_fence();
                    __syncthreads();
                    for (int s = 0; s < 2; ++s) {
                        if (warp == 0) fire_mma(s, s);
                        if (s == 0) {
                            cp_wait<0>();
                            if (tid == 0) bar_wait(tb1, tp1);
                            tp1 ^= 1u;
                        }
                        if (tid == 0) bar_wait(bar_c, par_c);
                        par_c ^= 1u;
                        proxy_fence();
                        __syncthreads();
                    }
                }

                tc_after();
                if (a.y16) {
                    uint32_t* e_u32 = reinterpret_cast<uint32_t*>(e_buf);
                    const uint2* e_u2 = reinterpret_cast<const uint2*>(e_buf);
                    const int e_off = 16 * q + (lane >> 1);
#pragma unroll 1
                    for (int g32 = 0; g32 < cnt; g32 += 32) {
                        if (g32 > 0) __syncthreads();
                        const int r0 = g32 + sub * 16;
                        if (r0 < cnt) {
                            uint32_t v[16];
                            ld32x32x16(tm + lane_off + (uint32_t)r0, v);
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                const float y = __uint_as_float(v[r]) * fsv_lane;
                                const float y_hi = __shfl_down_sync(0xffffffffu, y, 1);
                                if ((lane & 1) == 0) {
                                    __nv_bfloat162 b2 = __floats2bfloat162_rn(y, y_hi);
                                    e_u32[(sub * 16 + r) * 64 + e_off] = *reinterpret_cast<const uint32_t*>(&b2);
                                }
                            }
                        }
                        __syncthreads();
                        const int rem = min(32, cnt - g32);
                        for (int r = warp; r < rem; r += 8) {
                            const int p = rows_sh[0][g32 + r];
                            if (p >= 0) {
                                const uint2 u2 = e_u2[r * 32 + lane];
                                __nv_bfloat16* y16_row = reinterpret_cast<__nv_bfloat16*>(a.y_f32) + (size_t)p * 2 * a.D + a.D + n_col_w;
                                st_global_cs_u2(y16_row, u2);
                            }
                        }
                    }
                } else {
                    float* e_f32 = reinterpret_cast<float*>(e_buf);
                    const int col_local = 32 * q + lane;
#pragma unroll 1
                    for (int g16 = 0; g16 < cnt; g16 += 16) {
                        if (g16 > 0) __syncthreads();
                        if (sub == 0) {
                            uint32_t v[16];
                            ld32x32x16(tm + lane_off + (uint32_t)g16, v);
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                e_f32[r * 128 + col_local] = __uint_as_float(v[r]) * fsv_lane;
                            }
                        }
                        __syncthreads();
                        const int rem = min(16, cnt - g16);
                        for (int r = warp; r < rem; r += 8) {
                            const int p = rows_sh[0][g16 + r];
                            if (p >= 0) {
                                const float4 f4 = *reinterpret_cast<const float4*>(e_f32 + r * 128 + 4 * lane);
                                st_global_cs_f4(a.y_f32 + (size_t)p * a.D + n_col_w, f4);
                            }
                        }
                    }
                }
                tc_before();
                __syncthreads();
            }
        }
    }

    if (warp == 0) {
        __syncwarp();
        tc_after();
        tm_dealloc(tm, 512);
    }
#else
    (void)a;
    __trap();
#endif
}

#define TF_THOR_MOE_DOWN_MX8_ENTRY(K2)                                                              \
    extern "C" __global__ void __launch_bounds__(256, 1)                                            \
    tf_thor_exl3_moe_down_mx8_k##K2(const ThorMoeDownMx8Args a) {                                   \
        moe_down_mx8_body<K2>(a);                                                                   \
    }

TF_THOR_MOE_DOWN_MX8_ENTRY(5)
TF_THOR_MOE_DOWN_MX8_ENTRY(7)
TF_THOR_MOE_DOWN_MX8_ENTRY(8)
#undef TF_THOR_MOE_DOWN_MX8_ENTRY

}  // namespace tf_thor_exl3
