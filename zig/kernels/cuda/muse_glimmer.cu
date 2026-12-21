// Muse Glimmer 1.5 (30B NVFP4) CUDA kernels for TensorFold's cuda_dense engine:
// - W4A16_NVFP4 embedding lookup (optional scaleless RMSNorm for target vs raw for DFlash-2)
// - Vectorized RMSNorm, fused post-norm residual add + next RMSNorm (+ optional NVFP4 quant4)
// - Weightless FP32 QK-RMSNorm (with qk_scale_factor on Q) + optional NEOX RoPE + KV pack
// - Vectorized in-place sigmoid attention output gate & SwiGLU & logit softcap
// - Paged Sliding Window Attention (decode chunk/merge + Tensor Core FlashAttention-2 prefill)
// - Native sm_121a NVFP4xNVFP4 Tensor Core FFN (fused SwiGLU+quant4 and Down GEMM reading qmmf weights)

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

#include "mma4.cuh"
#include "nvfp4q.cuh"
#include "common/qmm_frag.cuh"
#include "prefill_attention.cuh"
#include "paged_attn.cuh"
#include "attn_fold.cuh"

namespace {

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum32(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_sum32(total);
    if (threadIdx.x == 0) sm[0] = total;
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ float e2m1_lut(uint32_t nib) {
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ void unpack_bf16_8(const uint4& v, float (&f)[8]) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 p = __bfloat1622float2(h[k]);
        f[2 * k] = p.x;
        f[2 * k + 1] = p.y;
    }
}

__device__ __forceinline__ void unpack_f16_8(const uint4& v, float (&f)[8]) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 p = __half22float2(h[k]);
        f[2 * k] = p.x;
        f[2 * k + 1] = p.y;
    }
}

__device__ __forceinline__ uint32_t pack_f16_2(float a, float b) {
    const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(ca, cb);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 pack_bf16_8(const float (&f)[8]) {
    uint4 out;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
    }
    return out;
}

__device__ __forceinline__ uint4 pack_f16_8(const float (&f)[8]) {
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = fminf(fmaxf(f[2 * k], -65504.0f), 65504.0f);
        const float b = fminf(fmaxf(f[2 * k + 1], -65504.0f), 65504.0f);
        h[k] = __floats2half2_rn(a, b);
    }
    return out;
}

__device__ __forceinline__ float mg_fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mg_fast_rowsum4(const float (&c)[4]) {
    float s = (c[0] + c[1]) + (c[2] + c[3]);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    return s;
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void mg_cvt_e2m1x2_pair(uint16_t b01, uint32_t& out0, uint32_t& out1) {
    asm("{\n.reg .b8 r0, r1;\n"
        "mov.b16 {r0, r1}, %2;\n"
        "cvt.rn.f16x2.e2m1x2 %0, r0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, r1;\n}\n"
        : "=r"(out0), "=r"(out1) : "h"(b01));
}

__device__ __forceinline__ void mg_cvt_e2m1x4_qmmf(uint32_t ww, int kt_odd, uint32_t& out0, uint32_t& out1) {
    uint32_t f0, f1;
    if (!kt_odd) {
        asm("{\n.reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %2;\n"
            "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
            "cvt.rn.f16x2.e2m1x2 %1, b2;\n}\n"
            : "=r"(f0), "=r"(f1) : "r"(ww));
    } else {
        asm("{\n.reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %2;\n"
            "cvt.rn.f16x2.e2m1x2 %0, b1;\n"
            "cvt.rn.f16x2.e2m1x2 %1, b3;\n}\n"
            : "=r"(f0), "=r"(f1) : "r"(ww));
    }
    out0 = __byte_perm(f0, f1, 0x5410u);
    out1 = __byte_perm(f0, f1, 0x7632u);
}

__device__ __forceinline__ uint32_t mg_cvt_e4m3x2_f16x2(uint16_t packed_u16) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(packed_u16));
    return out;
}

__device__ __forceinline__ uint32_t mg_mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint16_t mg_cvt_f32x2_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t mg_pack_e4m3x4(float a, float b, float c, float d) {
    const uint16_t lo = mg_cvt_f32x2_e4m3x2(a, b);
    const uint16_t hi = mg_cvt_f32x2_e4m3x2(c, d);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t mg_pack_e2m1x8(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

__device__ __forceinline__ uint8_t mg_pack_e2m1x2(float a, float b) {
    uint16_t out;
    asm("{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\nmov.b16 %0, {r, r};\n}\n"
        : "=h"(out) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out & 0xFFu);
}

__device__ __forceinline__ void mg_mma_fp4_nv(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb
) {
    constexpr uint16_t z = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}

// Dequantize 8 consecutive FP8 E4M3 elements using their per-32-element __half scale into float[8].
// Uses hardware cvt.rn.f16x2.e4m3x2 + FP32 scale multiply (zero FP16 subnormal loss or overflow).
__device__ __forceinline__ void mg_dequant_fp8_8_to_f32(
    const uint8_t* __restrict__ data8,
    __half hs,
    float (&out)[8]
) {
    const uint2 raw = *reinterpret_cast<const uint2*>(data8);
    const float sf = __half2float(hs);
    const uint32_t h0 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu));
    const uint32_t h1 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.x >> 16));
    const uint32_t h2 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu));
    const uint32_t h3 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.y >> 16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x * sf; out[1] = f0.y * sf;
    out[2] = f1.x * sf; out[3] = f1.y * sf;
    out[4] = f2.x * sf; out[5] = f2.y * sf;
    out[6] = f3.x * sf; out[7] = f3.y * sf;
}

__device__ __forceinline__ uint4 mg_dequant_fp8_8_to_bf16_u4(
    const uint8_t* __restrict__ data8,
    __half hs
) {
    float f[8];
    mg_dequant_fp8_8_to_f32(data8, hs, f);
    uint4 out;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out);
    oh[0] = __floats2bfloat162_rn(f[0], f[1]);
    oh[1] = __floats2bfloat162_rn(f[2], f[3]);
    oh[2] = __floats2bfloat162_rn(f[4], f[5]);
    oh[3] = __floats2bfloat162_rn(f[6], f[7]);
    return out;
}
#else
__device__ __forceinline__ uint16_t mg_cvt_f32x2_e4m3x2(float, float) { __trap(); return 0; }
__device__ __forceinline__ uint32_t mg_pack_e4m3x4(float, float, float, float) { __trap(); return 0; }
__device__ __forceinline__ void mg_dequant_fp8_8_to_f32(const uint8_t*, __half, float (&out)[8]) {
    __trap();
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
}
__device__ __forceinline__ uint4 mg_dequant_fp8_8_to_bf16_u4(const uint8_t*, __half) {
    __trap();
    return make_uint4(0u, 0u, 0u, 0u);
}
#endif

// Convert one qmmf-packed FP4 uint32 word across 4 consecutive lanes (t = lane & 3)
// into native sm_121a mma_fp4 B operand (inputs 32*v + 8*t .. 32*v + 8*t + 7).
__device__ __forceinline__ uint32_t qmmf_to_mma4_b(uint32_t u, int t) {
    uint32_t p = __byte_perm(u, 0u, 0x3120u);
    uint32_t diff = ((p >> 4) ^ p) & 0x00F000F0u;
    p ^= diff | (diff << 4);
    uint32_t q = __shfl_xor_sync(0xffffffffu, p, 1);
    uint32_t s = (t & 1) ? __byte_perm(q, p, 0x7351u) : __byte_perm(p, q, 0x6240u);
    uint32_t r = __shfl_xor_sync(0xffffffffu, s, 2);
    return (t & 2) ? __byte_perm(r, s, 0x7632u) : __byte_perm(s, r, 0x5410u);
}

// Exact inverse of qmmf_to_mma4_b (self-inverse stages in reverse order):
// restores qmmf-packed FP4 uint32 word from native sm_121a mma_fp4 B layout.
__device__ __forceinline__ uint32_t mma4_to_qmmf_b(uint32_t v, int t) {
    uint32_t r = __shfl_xor_sync(0xffffffffu, v, 2);
    uint32_t s = (t & 2) ? __byte_perm(r, v, 0x7632u) : __byte_perm(v, r, 0x5410u);
    uint32_t q = __shfl_xor_sync(0xffffffffu, s, 1);
    uint32_t p = (t & 1) ? __byte_perm(q, s, 0x7351u) : __byte_perm(s, q, 0x6240u);
    uint32_t diff = ((p >> 4) ^ p) & 0x00F000F0u;
    p ^= diff | (diff << 4);
    return __byte_perm(p, 0u, 0x3120u);
}

__device__ __forceinline__ void cp8z(void* dst, const void* src, bool pred) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    const int n = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(a), "l"(src), "r"(n));
}

__device__ __forceinline__ void mg_mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(b))), "r"(n) : "memory");
}

__device__ __forceinline__ void mg_mbar_arrive(uint64_t* b) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(b))) : "memory");
}

__device__ __forceinline__ void mg_mbar_copies(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(b))) : "memory");
}

__device__ __forceinline__ void mg_mbar_wait(uint64_t* b, uint32_t phase) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(b));
    asm volatile("{\n.reg .pred p;\nL_MG_W%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra L_MG_W%=;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void mg_mbar_wait_sleep(uint64_t* b, uint32_t phase) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(b));
    asm volatile("{\n.reg .pred p;\nL_MG_WS%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n@!p bra L_MG_WS%=;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}

__device__ __forceinline__ bool mg_elect_one() {
    uint32_t r;
    asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
    return r != 0;
}

__device__ __forceinline__ void mg_mbar_arrive_tx(uint64_t* m, uint32_t tx_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mg_tma_load_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(s), "l"(gmem_src), "r"(bytes), "r"(m) : "memory");
}

__device__ __forceinline__ void mg_tma_load_1d_evict(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    constexpr uint64_t kEvictFirst = 0x12F0000000000000ULL;
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(s), "l"(gmem_src), "r"(bytes), "r"(m), "l"(kEvictFirst) : "memory");
}

__device__ __forceinline__ void mg_tma_load_2d(void* smem_dst, const CUtensorMap* tmap, int x, int y, uint64_t* mbar) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(s), "l"(tmap), "r"(x), "r"(y), "r"(m) : "memory");
}

__device__ __forceinline__ void mg_ld_evict_32(const void* p, uint4& a, uint4& b) {
    asm volatile("ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(p));
}

__device__ __forceinline__ void mg_st_evict_32(void* p, const uint4& a, const uint4& b) {
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
                 :: "l"(p), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
                    "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w));
}
#endif

}  // namespace

// Unpack W4A16_NVFP4 embedding rows for ids[0..rows) -> out [rows, hidden] bf16.
// If apply_norm != 0, applies scaleless RMSNorm in FP32 with eps (target LLM).
// If apply_norm == 0, outputs raw dequantized BF16 embeddings (DFlash-2).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_embed_nvfp4(
    const int* __restrict__ ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    int apply_norm,
    float eps,
    uint32_t* __restrict__ clear_nonfinite
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (clear_nonfinite != nullptr && r == 0 && tid < 64) clear_nonfinite[tid] = 0u;
    const int64_t tok = static_cast<int64_t>(ids[r]);
    const uint8_t* row_c = codes + tok * (hidden / 2);
    const uint8_t* row_s = scales + tok * (hidden / 16);
    __nv_bfloat16* dst = out + static_cast<int64_t>(r) * hidden;

    float sq = 0.0f;
    for (int j = tid; j < hidden / 2; j += 256) {
        const uint8_t packed = row_c[j];
        const float sc = fp8_e4m3_to_f32(row_s[j >> 3]) * global_scale;
        const float v0 = e2m1_lut(packed & 0x0Fu) * sc;
        const float v1 = e2m1_lut(packed >> 4) * sc;
        const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
        const __nv_bfloat16 b1 = __float2bfloat16_rn(v1);
        dst[2 * j] = b0;
        dst[2 * j + 1] = b1;
        if (apply_norm) {
            const float f0 = __bfloat162float(b0);
            const float f1 = __bfloat162float(b1);
            sq += f0 * f0 + f1 * f1;
        }
    }
    if (!apply_norm) return;

    const float mean_sq = block_sum256(sq) / static_cast<float>(hidden);
    const float inv = rsqrtf(mean_sq + eps);
    const int vec_n = hidden / 8;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(dst4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) f[k] *= inv;
        dst4[i] = pack_bf16_8(f);
    }
}

// BF16 embedding table lookup for ids[0..rows) -> out [rows, hidden] bf16 (e.g. mixed-precision DERISKED-NVFP4).
// If apply_norm != 0, applies scaleless RMSNorm in FP32 with eps (target LLM).
// If apply_norm == 0, outputs raw BF16 embeddings (DFlash-2).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_embed_bf16(
    const int* __restrict__ ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    int apply_norm,
    float eps,
    uint32_t* __restrict__ clear_nonfinite
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (clear_nonfinite != nullptr && r == 0 && tid < 64) clear_nonfinite[tid] = 0u;
    const int64_t tok = static_cast<int64_t>(ids[r]);
    const int vec_n = hidden / 8;
    const uint4* src4 = reinterpret_cast<const uint4*>(table + tok * hidden);
    uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * hidden);

    float sq = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        const uint4 v = src4[i];
        dst4[i] = v;
        if (apply_norm) {
            float f[8];
            unpack_bf16_8(v, f);
#pragma unroll
            for (int k = 0; k < 8; ++k) sq += f[k] * f[k];
        }
    }
    if (!apply_norm) return;

    const float mean_sq = block_sum256(sq) / static_cast<float>(hidden);
    const float inv = rsqrtf(mean_sq + eps);
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(dst4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) f[k] *= inv;
        dst4[i] = pack_bf16_8(f);
    }
}

// Vectorized standard or pre-centered RMSNorm: out[r, c] = bf16(x[r, c] * rsqrt(mean(x^2) + eps) * w[c]).
// hidden must be a multiple of 8 (6656 = 832 * 8).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    float eps,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * hidden);
    uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * hidden);
    const float4* w4 = reinterpret_cast<const float4*>(w);

    float sq = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(src4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq += f[k] * f[k];
    }
    const float inv = rsqrtf(block_sum256(sq) / static_cast<float>(hidden) + eps);
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(src4[i], f);
        const float4 wa = w4[2 * i];
        const float4 wb = w4[2 * i + 1];
        f[0] *= inv * wa.x; f[1] *= inv * wa.y; f[2] *= inv * wa.z; f[3] *= inv * wa.w;
        f[4] *= inv * wb.x; f[5] *= inv * wb.y; f[6] *= inv * wb.z; f[7] *= inv * wb.w;
        dst4[i] = out_f16 ? pack_f16_8(f) : pack_bf16_8(f);
    }
}

// Vectorized fused post-sublayer CenteredRMSNorm + residual add:
// h[r, c] = bf16(h[r, c] + bf16(sub[r, c] * rsqrt(mean(sub^2) + eps) * w[c])).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_postnorm_add(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w,
    int hidden,
    float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    const float4* w4 = reinterpret_cast<const float4*>(w);

    float sq = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(sd4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq += f[k] * f[k];
    }
    const float inv = rsqrtf(block_sum256(sq) / static_cast<float>(hidden) + eps);
    for (int i = tid; i < vec_n; i += 256) {
        float sf[8], hf[8];
        unpack_bf16_8(sd4[i], sf);
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = w4[2 * i];
        const float4 wb = w4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float normed = __bfloat162float(__float2bfloat16_rn(sf[k] * inv * ww[k]));
            hf[k] = hf[k] + normed;
        }
        hd4[i] = pack_bf16_8(hf);
    }
}

// Fused post-sublayer CenteredRMSNorm + residual add into h, AND next pre-sublayer RMSNorm into out!
// Register-resident 1-read implementation: caches up to 4 uint4s (32 bf16s) per thread across all 3 passes,
// eliminating 2 full DRAM/L2 passes (hidden <= 8192; 6656 = 832 uint4s = 3.25/thread).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_postnorm_add_rmsnorm(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    float eps_post,
    float eps_next,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    uint4* out4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);

    if (vec_n <= 1024) {
        uint4 s_reg[4];
        uint4 h_reg[4];
        float sq_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < vec_n) {
                s_reg[k] = sd4[i];
                float f[8];
                unpack_bf16_8(s_reg[k], f);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_sub += f[e] * f[e];
            }
        }
        const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

        float sq_h = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < vec_n) {
                float sf[8], hf[8];
                unpack_bf16_8(s_reg[k], sf);
                unpack_bf16_8(hd4[i], hf);
                const float4 wa = wp4[2 * i];
                const float4 wb = wp4[2 * i + 1];
                const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float normed = __bfloat162float(__float2bfloat16_rn(sf[e] * inv_post * ww[e]));
                    hf[e] = hf[e] + normed;
                }
                const uint4 hpack = pack_bf16_8(hf);
                hd4[i] = hpack;
                h_reg[k] = hpack;
                float hq[8];
                unpack_bf16_8(hpack, hq);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_h += hq[e] * hq[e];
            }
        }
        const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < vec_n) {
                float hf[8];
                unpack_bf16_8(h_reg[k], hf);
                const float4 wa = wn4[2 * i];
                const float4 wb = wn4[2 * i + 1];
                hf[0] *= inv_next * wa.x; hf[1] *= inv_next * wa.y; hf[2] *= inv_next * wa.z; hf[3] *= inv_next * wa.w;
                hf[4] *= inv_next * wb.x; hf[5] *= inv_next * wb.y; hf[6] *= inv_next * wb.z; hf[7] *= inv_next * wb.w;
                out4[i] = out_f16 ? pack_f16_8(hf) : pack_bf16_8(hf);
            }
        }
        return;
    }

    float sq_sub = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(sd4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_sub += f[k] * f[k];
    }
    const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

    float sq_h = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float sf[8], hf[8];
        unpack_bf16_8(sd4[i], sf);
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = wp4[2 * i];
        const float4 wb = wp4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float normed = __bfloat162float(__float2bfloat16_rn(sf[k] * inv_post * ww[k]));
            hf[k] = hf[k] + normed;
        }
        const uint4 hpack = pack_bf16_8(hf);
        hd4[i] = hpack;
        float hq[8];
        unpack_bf16_8(hpack, hq);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_h += hq[k] * hq[k];
    }
    const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

    for (int i = tid; i < vec_n; i += 256) {
        float hf[8];
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = wn4[2 * i];
        const float4 wb = wn4[2 * i + 1];
        hf[0] *= inv_next * wa.x; hf[1] *= inv_next * wa.y; hf[2] *= inv_next * wa.z; hf[3] *= inv_next * wa.w;
        hf[4] *= inv_next * wb.x; hf[5] *= inv_next * wb.y; hf[6] *= inv_next * wb.z; hf[7] *= inv_next * wb.w;
        out4[i] = out_f16 ? pack_f16_8(hf) : pack_bf16_8(hf);
    }
}

// Fused post-attention CenteredRMSNorm + residual add into h, AND pre-FFN RMSNorm + NVFP4 quant4 directly into (a_codes, a_scales)!
// Register-resident 1-read implementation (hidden <= 8192 -> nblks <= 512 -> 2 blocks of 16 elements per thread).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_postnorm_add_rmsnorm_quant4(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    int hidden,
    float eps_post,
    float eps_next,
    float inv_act
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    const int nblks = hidden / 16;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (hidden / 2));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * (hidden / 16);

    if (nblks <= 512) {
        uint4 s0[2], s1[2], h0[2], h1[2];
        float sq_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int blk = tid + k * 256;
            if (blk < nblks) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                mg_ld_evict_32(&sd4[2 * blk], s0[k], s1[k]);
#else
                s0[k] = sd4[2 * blk];
                s1[k] = sd4[2 * blk + 1];
#endif
                float f0[8], f1[8];
                unpack_bf16_8(s0[k], f0);
                unpack_bf16_8(s1[k], f1);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_sub += f0[e] * f0[e] + f1[e] * f1[e];
            }
        }
        const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

        float sq_h = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int blk = tid + k * 256;
            if (blk < nblks) {
                const int i0 = 2 * blk, i1 = 2 * blk + 1;
                uint4 hu0, hu1;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                mg_ld_evict_32(&hd4[i0], hu0, hu1);
#else
                hu0 = hd4[i0];
                hu1 = hd4[i1];
#endif
                float sf0[8], hf0[8], sf1[8], hf1[8];
                unpack_bf16_8(s0[k], sf0); unpack_bf16_8(hu0, hf0);
                unpack_bf16_8(s1[k], sf1); unpack_bf16_8(hu1, hf1);
                const float4 wa0 = wp4[2 * i0], wb0 = wp4[2 * i0 + 1];
                const float4 wa1 = wp4[2 * i1], wb1 = wp4[2 * i1 + 1];
                const float ww0[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w};
                const float ww1[8] = {wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    hf0[e] += __bfloat162float(__float2bfloat16_rn(sf0[e] * inv_post * ww0[e]));
                    hf1[e] += __bfloat162float(__float2bfloat16_rn(sf1[e] * inv_post * ww1[e]));
                }
                h0[k] = pack_bf16_8(hf0);
                h1[k] = pack_bf16_8(hf1);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                mg_st_evict_32(&hd4[i0], h0[k], h1[k]);
#else
                hd4[i0] = h0[k];
                hd4[i1] = h1[k];
#endif
                float hq0[8], hq1[8];
                unpack_bf16_8(h0[k], hq0); unpack_bf16_8(h1[k], hq1);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_h += hq0[e] * hq0[e] + hq1[e] * hq1[e];
            }
        }
        const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int blk = tid + k * 256;
            if (blk < nblks) {
                float f0[8], f1[8];
                unpack_bf16_8(h0[k], f0);
                unpack_bf16_8(h1[k], f1);
                const float4 w0 = wn4[4 * blk + 0], w1 = wn4[4 * blk + 1];
                const float4 w2 = wn4[4 * blk + 2], w3 = wn4[4 * blk + 3];
                const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
                float x[16];
                float amax = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    x[e] = __bfloat162float(__float2bfloat16_rn(f0[e] * inv_next * ww0[e]));
                    amax = fmaxf(amax, fabsf(x[e]));
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    x[8 + e] = __bfloat162float(__float2bfloat16_rn(f1[e] * inv_next * ww1[e]));
                    amax = fmaxf(amax, fabsf(x[8 + e]));
                }
                const nvfp4q::Scale sc = nvfp4q::block_scale(amax, inv_act);
                uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e) c0 |= nvfp4q::e2m1(x[e] * sc.mul) << (4 * e);
#pragma unroll
                for (int e = 0; e < 8; ++e) c1 |= nvfp4q::e2m1(x[8 + e] * sc.mul) << (4 * e);
                dst_c[blk] = make_uint2(c0, c1);
                dst_s[blk] = static_cast<uint8_t>(sc.sf8);
            }
        }
        return;
    }

    float sq_sub = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(sd4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_sub += f[k] * f[k];
    }
    const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

    float sq_h = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float sf[8], hf[8];
        unpack_bf16_8(sd4[i], sf);
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = wp4[2 * i];
        const float4 wb = wp4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float normed = __bfloat162float(__float2bfloat16_rn(sf[k] * inv_post * ww[k]));
            hf[k] = hf[k] + normed;
        }
        const uint4 hpack = pack_bf16_8(hf);
        hd4[i] = hpack;
        float hq[8];
        unpack_bf16_8(hpack, hq);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_h += hq[k] * hq[k];
    }
    const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

    for (int blk = tid; blk < nblks; blk += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(hd4[2 * blk], f0);
        unpack_bf16_8(hd4[2 * blk + 1], f1);
        const float4 w0 = wn4[4 * blk + 0], w1 = wn4[4 * blk + 1];
        const float4 w2 = wn4[4 * blk + 2], w3 = wn4[4 * blk + 3];
        const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
        float x[16];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[k] = __bfloat162float(__float2bfloat16_rn(f0[k] * inv_next * ww0[k]));
            amax = fmaxf(amax, fabsf(x[k]));
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[8 + k] = __bfloat162float(__float2bfloat16_rn(f1[k] * inv_next * ww1[k]));
            amax = fmaxf(amax, fabsf(x[8 + k]));
        }
        const nvfp4q::Scale sc = nvfp4q::block_scale(amax, inv_act);
        uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) c0 |= nvfp4q::e2m1(x[k] * sc.mul) << (4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) c1 |= nvfp4q::e2m1(x[8 + k] * sc.mul) << (4 * k);
        dst_c[blk] = make_uint2(c0, c1);
        dst_s[blk] = static_cast<uint8_t>(sc.sf8);
    }
}

// Weightless FP32 QK-RMSNorm (with qk_scale_factor on Q) + optional NEOX half-split RoPE + pack [K, V] into kv_out.
// head_dim MUST be 128. One warp (32 lanes) per head; 4 warps (128 threads) per block.
// Grid: (rows, (H + 2*HK + 3) / 4, 1), Block: (128, 1, 1).
extern "C" __global__ void tf_mg_qk_norm_rope_pack(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ pos,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_out,
    int H,
    int HK,
    int use_rope,
    float qk_scale,
    float eps
) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hidx = blockIdx.y * 4 + warp;
    const int total = H + 2 * HK;
    if (hidx >= total) return;

    constexpr int D = 128;
    constexpr int HALF = 64;
    const int kvw = HK * D;

    if (hidx >= H + HK) {
        const int vh = hidx - (H + HK);
        const __nv_bfloat16* src = v_in + (static_cast<int64_t>(r) * HK + vh) * D;
        __nv_bfloat16* dst = kv_out + static_cast<int64_t>(r) * (2 * kvw) + kvw + vh * D;
#pragma unroll
        for (int p = 0; p < 4; ++p) dst[p * 32 + lane] = src[p * 32 + lane];
        return;
    }

    const bool is_q = (hidx < H);
    const int head = is_q ? hidx : (hidx - H);
    const __nv_bfloat16* src = is_q
        ? (q_in + (static_cast<int64_t>(r) * H + head) * D)
        : (k_in + (static_cast<int64_t>(r) * HK + head) * D);
    __nv_bfloat16* dst = is_q
        ? (q_out + (static_cast<int64_t>(r) * H + head) * D)
        : (kv_out + static_cast<int64_t>(r) * (2 * kvw) + head * D);

    float a0 = __bfloat162float(src[lane]);
    float a1 = __bfloat162float(src[lane + 32]);
    float b0 = __bfloat162float(src[lane + HALF]);
    float b1 = __bfloat162float(src[lane + 32 + HALF]);

    const float sq = warp_sum32(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
    const float inv = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps) * (is_q ? qk_scale : 1.0f);

    a0 = __bfloat162float(__float2bfloat16_rn(a0 * inv));
    a1 = __bfloat162float(__float2bfloat16_rn(a1 * inv));
    b0 = __bfloat162float(__float2bfloat16_rn(b0 * inv));
    b1 = __bfloat162float(__float2bfloat16_rn(b1 * inv));

    if (use_rope) {
        const float p = static_cast<float>(pos[r]);
        float s0, c0, s1, c1;
        __sincosf(p * inv_freq[lane], &s0, &c0);
        __sincosf(p * inv_freq[lane + 32], &s1, &c1);
        const float ra0 = a0 * c0 - b0 * s0;
        const float rb0 = b0 * c0 + a0 * s0;
        const float ra1 = a1 * c1 - b1 * s1;
        const float rb1 = b1 * c1 + a1 * s1;
        a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
    }

    dst[lane] = __float2bfloat16_rn(a0);
    dst[lane + 32] = __float2bfloat16_rn(a1);
    dst[lane + HALF] = __float2bfloat16_rn(b0);
    dst[lane + 32 + HALF] = __float2bfloat16_rn(b1);
}

// Fused vectorized QK-RMSNorm + NEOX RoPE + direct paged KV write for prefill (in-place Q, zero x.kv traffic, zero kvWrite!).
// Computes cos/sin ONCE per row in SMEM (34x fewer __sincosf calls than per-head!).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_qk_norm_rope_paged_prefill(
    __nv_bfloat16* __restrict__ q_io,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    int p0,
    int H,
    int HK,
    int use_rope,
    float qk_scale,
    float eps,
    int kv_fp8
) {
    constexpr int D = 128;
    constexpr int HALF = 64;
    __shared__ float sm_cos[HALF];
    __shared__ float sm_sin[HALF];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_stride = kv_fp8 ? (HK * 68) : (HK * D);

    if (use_rope) {
        if (tid < HALF) {
            const float p = static_cast<float>(p0 + r);
            __sincosf(p * inv_freq[tid], &sm_sin[tid], &sm_cos[tid]);
        }
        __syncthreads();
    }

    const int64_t kv_at = key_at(PT, PS, static_cast<int64_t>(p0 + r), kv_stride);
    const int total = H + 2 * HK;

    for (int hidx = warp; hidx < total; hidx += 8) {
        if (hidx >= H + HK) {
            const int vh = hidx - (H + HK);
            if (lane < 16) {
                const uint4 val = reinterpret_cast<const uint4*>(v_in + (static_cast<int64_t>(r) * HK + vh) * D)[lane];
                if (kv_fp8) {
                    const __nv_bfloat162* vh2 = reinterpret_cast<const __nv_bfloat162*>(&val);
                    float f[8];
                    float am = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 p = __bfloat1622float2(vh2[e]);
                        f[2 * e] = p.x; f[2 * e + 1] = p.y;
                        am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 2));
                    const __half hs = __float2half_rn(fmaxf(am * (1.0f / 448.0f), 1.0e-7f));
                    const float qs = __half2float(hs);
                    const float inv_s = (am > 0.0f && qs > 0.0f) ? __frcp_rn(qs) : 0.0f;
                    uint8_t* vrow = reinterpret_cast<uint8_t*>(vc + kv_at);
                    reinterpret_cast<uint2*>(vrow + vh * D)[lane] = make_uint2(
                        mg_pack_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                        mg_pack_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s)
                    );
                    if ((lane & 3) == 0) {
                        reinterpret_cast<__half*>(vrow + HK * D)[vh * 4 + (lane >> 2)] = hs;
                    }
                } else {
                    reinterpret_cast<uint4*>(vc + kv_at + vh * D)[lane] = val;
                }
            }
            continue;
        }
        const bool is_q = (hidx < H);
        const int head = is_q ? hidx : (hidx - H);
        const __nv_bfloat16* src = is_q
            ? (q_io + (static_cast<int64_t>(r) * H + head) * D)
            : (k_in + (static_cast<int64_t>(r) * HK + head) * D);

        const __nv_bfloat162 h_a = reinterpret_cast<const __nv_bfloat162*>(src)[lane];
        const __nv_bfloat162 h_b = reinterpret_cast<const __nv_bfloat162*>(src + HALF)[lane];
        float2 fa = __bfloat1622float2(h_a);
        float2 fb = __bfloat1622float2(h_b);

        const float sq = warp_sum32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
        const float inv = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps) * (is_q ? qk_scale : 1.0f);

        float a0 = __bfloat162float(__float2bfloat16_rn(fa.x * inv));
        float a1 = __bfloat162float(__float2bfloat16_rn(fa.y * inv));
        float b0 = __bfloat162float(__float2bfloat16_rn(fb.x * inv));
        float b1 = __bfloat162float(__float2bfloat16_rn(fb.y * inv));

        if (use_rope) {
            const float c0 = sm_cos[2 * lane], s0 = sm_sin[2 * lane];
            const float c1 = sm_cos[2 * lane + 1], s1 = sm_sin[2 * lane + 1];
            const float ra0 = a0 * c0 - b0 * s0;
            const float rb0 = b0 * c0 + a0 * s0;
            const float ra1 = a1 * c1 - b1 * s1;
            const float rb1 = b1 * c1 + a1 * s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        }

        if (is_q) {
            __nv_bfloat16* dst = q_io + (static_cast<int64_t>(r) * H + head) * D;
            reinterpret_cast<__nv_bfloat162*>(dst)[lane] = __floats2bfloat162_rn(a0, a1);
            reinterpret_cast<__nv_bfloat162*>(dst + HALF)[lane] = __floats2bfloat162_rn(b0, b1);
        } else if (kv_fp8) {
            float ama = fmaxf(fabsf(a0), fabsf(a1));
            float amb = fmaxf(fabsf(b0), fabsf(b1));
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, off));
                amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, off));
            }
            const __half hsa = __float2half_rn(fmaxf(ama * (1.0f / 448.0f), 1.0e-7f));
            const __half hsb = __float2half_rn(fmaxf(amb * (1.0f / 448.0f), 1.0e-7f));
            const float qsa = __half2float(hsa), qsb = __half2float(hsb);
            const float inva = (ama > 0.0f && qsa > 0.0f) ? __frcp_rn(qsa) : 0.0f;
            const float invb = (amb > 0.0f && qsb > 0.0f) ? __frcp_rn(qsb) : 0.0f;
            uint8_t* krow = reinterpret_cast<uint8_t*>(kc + kv_at);
            reinterpret_cast<uint16_t*>(krow + head * D)[lane] = mg_cvt_f32x2_e4m3x2(a0 * inva, a1 * inva);
            reinterpret_cast<uint16_t*>(krow + head * D + HALF)[lane] = mg_cvt_f32x2_e4m3x2(b0 * invb, b1 * invb);
            if ((lane & 15) == 0) {
                const int g0 = lane >> 4;
                __half* ksc = reinterpret_cast<__half*>(krow + HK * D) + head * 4;
                ksc[g0] = hsa;
                ksc[2 + g0] = hsb;
            }
        } else {
            __nv_bfloat16* dst = kc + kv_at + head * D;
            reinterpret_cast<__nv_bfloat162*>(dst)[lane] = __floats2bfloat162_rn(a0, a1);
            reinterpret_cast<__nv_bfloat162*>(dst + HALF)[lane] = __floats2bfloat162_rn(b0, b1);
        }
    }
}

// Fused QK-RMSNorm + NEOX RoPE + pack x.kv + direct paged KV write for decode/verify (eliminates 52 kvWrite launches/round!).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_qk_norm_rope_paged_decode(
    AttnSegs sg,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ pos,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_out,
    int H,
    int HK,
    int use_rope,
    float qk_scale,
    float eps,
    int kv_fp8
) {
    constexpr int D = 128;
    constexpr int HALF = 64;
    __shared__ float sm_cos[HALF];
    __shared__ float sm_sin[HALF];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvw = HK * D;
    const int kv_stride = kv_fp8 ? (HK * 68) : kvw;

    if (use_rope) {
        if (tid < HALF) {
            const float p = static_cast<float>(pos[r]);
            __sincosf(p * inv_freq[tid], &sm_sin[tid], &sm_cos[tid]);
        }
        __syncthreads();
    }

    const int seg = seg_of(sg, r);
    const int64_t kv_pos = static_cast<int64_t>(sg.META[seg][0]) + static_cast<int64_t>(r - sg.ROW0[seg]);
    const int64_t kv_at = key_at(sg.PT[seg], sg.PS, kv_pos, kv_stride);
    __nv_bfloat16* kc = sg.KC[seg];
    __nv_bfloat16* vc = sg.VC[seg];
    const int total = H + 2 * HK;

    for (int hidx = warp; hidx < total; hidx += 8) {
        if (hidx >= H + HK) {
            const int vh = hidx - (H + HK);
            if (lane < 16) {
                const uint4 val = reinterpret_cast<const uint4*>(v_in + (static_cast<int64_t>(r) * HK + vh) * D)[lane];
                reinterpret_cast<uint4*>(kv_out + static_cast<int64_t>(r) * (2 * kvw) + kvw + vh * D)[lane] = val;
                if (kv_fp8) {
                    const __nv_bfloat162* vh2 = reinterpret_cast<const __nv_bfloat162*>(&val);
                    float f[8];
                    float am = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 p = __bfloat1622float2(vh2[e]);
                        f[2 * e] = p.x; f[2 * e + 1] = p.y;
                        am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 2));
                    const __half hs = __float2half_rn(fmaxf(am * (1.0f / 448.0f), 1.0e-7f));
                    const float qs = __half2float(hs);
                    const float inv_s = (am > 0.0f && qs > 0.0f) ? __frcp_rn(qs) : 0.0f;
                    uint8_t* vrow = reinterpret_cast<uint8_t*>(vc + kv_at);
                    reinterpret_cast<uint2*>(vrow + vh * D)[lane] = make_uint2(
                        mg_pack_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                        mg_pack_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s)
                    );
                    if ((lane & 3) == 0) {
                        reinterpret_cast<__half*>(vrow + HK * D)[vh * 4 + (lane >> 2)] = hs;
                    }
                } else {
                    reinterpret_cast<uint4*>(vc + kv_at + vh * D)[lane] = val;
                }
            }
            continue;
        }
        const bool is_q = (hidx < H);
        const int head = is_q ? hidx : (hidx - H);
        const __nv_bfloat16* src = is_q
            ? (q_in + (static_cast<int64_t>(r) * H + head) * D)
            : (k_in + (static_cast<int64_t>(r) * HK + head) * D);

        const __nv_bfloat162 h_a = reinterpret_cast<const __nv_bfloat162*>(src)[lane];
        const __nv_bfloat162 h_b = reinterpret_cast<const __nv_bfloat162*>(src + HALF)[lane];
        float2 fa = __bfloat1622float2(h_a);
        float2 fb = __bfloat1622float2(h_b);

        const float sq = warp_sum32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
        const float inv = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps) * (is_q ? qk_scale : 1.0f);

        float a0 = __bfloat162float(__float2bfloat16_rn(fa.x * inv));
        float a1 = __bfloat162float(__float2bfloat16_rn(fa.y * inv));
        float b0 = __bfloat162float(__float2bfloat16_rn(fb.x * inv));
        float b1 = __bfloat162float(__float2bfloat16_rn(fb.y * inv));

        if (use_rope) {
            const float c0 = sm_cos[2 * lane], s0 = sm_sin[2 * lane];
            const float c1 = sm_cos[2 * lane + 1], s1 = sm_sin[2 * lane + 1];
            const float ra0 = a0 * c0 - b0 * s0;
            const float rb0 = b0 * c0 + a0 * s0;
            const float ra1 = a1 * c1 - b1 * s1;
            const float rb1 = b1 * c1 + a1 * s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        }

        const __nv_bfloat162 oa = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 ob = __floats2bfloat162_rn(b0, b1);
        if (is_q) {
            __nv_bfloat16* dst = q_out + (static_cast<int64_t>(r) * H + head) * D;
            reinterpret_cast<__nv_bfloat162*>(dst)[lane] = oa;
            reinterpret_cast<__nv_bfloat162*>(dst + HALF)[lane] = ob;
        } else {
            __nv_bfloat16* dst_kv = kv_out + static_cast<int64_t>(r) * (2 * kvw) + head * D;
            reinterpret_cast<__nv_bfloat162*>(dst_kv)[lane] = oa;
            reinterpret_cast<__nv_bfloat162*>(dst_kv + HALF)[lane] = ob;
            if (kv_fp8) {
                float ama = fmaxf(fabsf(a0), fabsf(a1));
                float amb = fmaxf(fabsf(b0), fabsf(b1));
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, off));
                    amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, off));
                }
                const __half hsa = __float2half_rn(fmaxf(ama * (1.0f / 448.0f), 1.0e-7f));
                const __half hsb = __float2half_rn(fmaxf(amb * (1.0f / 448.0f), 1.0e-7f));
                const float qsa = __half2float(hsa), qsb = __half2float(hsb);
                const float inva = (ama > 0.0f && qsa > 0.0f) ? __frcp_rn(qsa) : 0.0f;
                const float invb = (amb > 0.0f && qsb > 0.0f) ? __frcp_rn(qsb) : 0.0f;
                uint8_t* krow = reinterpret_cast<uint8_t*>(kc + kv_at);
                reinterpret_cast<uint16_t*>(krow + head * D)[lane] = mg_cvt_f32x2_e4m3x2(a0 * inva, a1 * inva);
                reinterpret_cast<uint16_t*>(krow + head * D + HALF)[lane] = mg_cvt_f32x2_e4m3x2(b0 * invb, b1 * invb);
                if ((lane & 15) == 0) {
                    const int g0 = lane >> 4;
                    __half* ksc = reinterpret_cast<__half*>(krow + HK * D) + head * 4;
                    ksc[g0] = hsa;
                    ksc[2 + g0] = hsb;
                }
            } else {
                __nv_bfloat16* dst_kc = kc + kv_at + head * D;
                reinterpret_cast<__nv_bfloat162*>(dst_kc)[lane] = oa;
                reinterpret_cast<__nv_bfloat162*>(dst_kc + HALF)[lane] = ob;
            }
        }
    }
}

// Vectorized in-place sigmoid attention output gate (n must be multiple of 8, e.g. rows * 4096).
extern "C" __global__ void tf_mg_attn_gate(
    __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    int64_t n,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int64_t vn = n >> 3;
    uint4* a4 = reinterpret_cast<uint4*>(attn_out);
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vn;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float af[8], gf[8];
        unpack_bf16_8(a4[i], af);
        unpack_bf16_8(g4[i], gf);
#pragma unroll
        for (int k = 0; k < 8; ++k) af[k] *= (1.0f / (1.0f + __expf(-gf[k])));
        a4[i] = out_f16 ? pack_f16_8(af) : pack_bf16_8(af);
    }
}

// Vectorized separate-buffer SwiGLU: out[i] = (out_f16 ? f16 : bf16)(silu(gate[i]) * up[i]) (n multiple of 8).
extern "C" __global__ void tf_mg_silu_mul2(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int64_t vn = n >> 3;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    const uint4* u4 = reinterpret_cast<const uint4*>(up);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vn;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float gf[8], uf[8];
        unpack_bf16_8(g4[i], gf);
        unpack_bf16_8(u4[i], uf);
#pragma unroll
        for (int k = 0; k < 8; ++k) gf[k] = (gf[k] / (1.0f + __expf(-gf[k]))) * uf[k];
        o4[i] = out_f16 ? pack_f16_8(gf) : pack_bf16_8(gf);
    }
}

// Vectorized MuseGlimmer logit pre-scale + tanh softcap: FP32 -> BF16 (n multiple of 4, vocab=202048).
extern "C" __global__ void tf_mg_softcap_f32_to_bf16(
    const float* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t n,
    float out_mult,
    float softcap
) {
    const float inv_cap = out_mult / softcap;
    const int64_t vn = n >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_f32);
    uint2* out2 = reinterpret_cast<uint2*>(out_bf16);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vn;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 x = in4[i];
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(softcap * tanhf(x.x * inv_cap), softcap * tanhf(x.y * inv_cap));
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(softcap * tanhf(x.z * inv_cap), softcap * tanhf(x.w * inv_cap));
        out2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

// Same softcap in-place on BF16 logits.
extern "C" __global__ void tf_mg_softcap_bf16_inplace(
    __nv_bfloat16* __restrict__ logits,
    int64_t n,
    float out_mult,
    float softcap
) {
    const float inv_cap = out_mult / softcap;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float x = __bfloat162float(logits[i]);
        logits[i] = __float2bfloat16_rn(softcap * tanhf(x * inv_cap));
    }
}

// Paged Sliding Window Attention (GQA=16, head_dim=128) over cuda_dense's AttnSegs.
// Grid: (rows, kv_heads, z_chunks), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) tf_mg_swa_chunk(
    AttnSegs sg,
    const __nv_bfloat16* __restrict__ q_buf,
    __nv_bfloat16* __restrict__ out_buf,
    float* __restrict__ po,
    float* __restrict__ pm,
    float* __restrict__ pl,
    int H,
    int HK,
    int window,
    int z_chunks,
    float scale,
    int kv_fp8
) {
    constexpr int D = 128;
    constexpr int TK = 32;
    __shared__ __nv_bfloat16 sm_k[TK * D];
    __shared__ __nv_bfloat16 sm_v[TK * D];

    const int rq = blockIdx.x;
    const int kvh = blockIdx.y;
    const int cid = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = H / HK;
    const int qh = kvh * group + warp;

    const int seg = seg_of(sg, rq);
    const int q_pos = sg.META[seg][0] + (rq - sg.ROW0[seg]);
    const int k_start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    const int k_end = q_pos + 1;
    const int total_k = k_end - k_start;

    const int per_c = (total_k + z_chunks - 1) / z_chunks;
    const int c_lo = k_start + cid * per_c;
    const int c_hi = (c_lo + per_c < k_end) ? (c_lo + per_c) : k_end;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (warp < group) {
        const __nv_bfloat16* qp = q_buf + (static_cast<int64_t>(rq) * H + qh) * D;
        q0 = __bfloat162float(qp[lane]);
        q1 = __bfloat162float(qp[lane + 32]);
        q2 = __bfloat162float(qp[lane + 64]);
        q3 = __bfloat162float(qp[lane + 96]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;

    const int kv_stride = kv_fp8 ? (HK * 68) : (HK * D);
    const __nv_bfloat16* KC = sg.KC[seg];
    const __nv_bfloat16* VC = sg.VC[seg];
    const int* PT = sg.PT[seg];
    const int64_t PS = sg.PS;

    const int load_row = threadIdx.x >> 4;
    const int load_col8 = (threadIdx.x & 15) * 8;

    for (int t0 = c_lo; t0 < c_hi; t0 += TK) {
        const int tk = (t0 + TK <= c_hi) ? TK : (c_hi - t0);
        if (load_row < tk) {
            const int64_t k_pos = static_cast<int64_t>(t0 + load_row);
            const int64_t row_off = key_at(PT, PS, k_pos, kv_stride);
            if (kv_fp8) {
                const uint8_t* krow = reinterpret_cast<const uint8_t*>(KC + row_off);
                const uint8_t* vrow = reinterpret_cast<const uint8_t*>(VC + row_off);
                const int sc_idx = kvh * 4 + (load_col8 >> 5);
                *reinterpret_cast<uint4*>(&sm_k[load_row * D + load_col8]) =
                    mg_dequant_fp8_8_to_bf16_u4(krow + kvh * D + load_col8, reinterpret_cast<const __half*>(krow + HK * D)[sc_idx]);
                *reinterpret_cast<uint4*>(&sm_v[load_row * D + load_col8]) =
                    mg_dequant_fp8_8_to_bf16_u4(vrow + kvh * D + load_col8, reinterpret_cast<const __half*>(vrow + HK * D)[sc_idx]);
            } else {
                const int64_t base = row_off + kvh * D + load_col8;
                *reinterpret_cast<uint4*>(&sm_k[load_row * D + load_col8]) =
                    *reinterpret_cast<const uint4*>(KC + base);
                *reinterpret_cast<uint4*>(&sm_v[load_row * D + load_col8]) =
                    *reinterpret_cast<const uint4*>(VC + base);
            }
        }
        __syncthreads();

        if (warp < group) {
            for (int t = 0; t < tk; ++t) {
                const __nv_bfloat16* kp = sm_k + t * D;
                float dot = q0 * __bfloat162float(kp[lane])
                          + q1 * __bfloat162float(kp[lane + 32])
                          + q2 * __bfloat162float(kp[lane + 64])
                          + q3 * __bfloat162float(kp[lane + 96]);
                dot = warp_sum32(dot) * scale;

                const float m_new = fmaxf(m, dot);
                const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
                const float beta = expf(dot - m_new);
                l = l * alpha + beta;

                const __nv_bfloat16* vp = sm_v + t * D;
                o0 = o0 * alpha + beta * __bfloat162float(vp[lane]);
                o1 = o1 * alpha + beta * __bfloat162float(vp[lane + 32]);
                o2 = o2 * alpha + beta * __bfloat162float(vp[lane + 64]);
                o3 = o3 * alpha + beta * __bfloat162float(vp[lane + 96]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (warp >= group) return;

    if (z_chunks == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16* op = out_buf + (static_cast<int64_t>(rq) * H + qh) * D;
        op[lane]      = __float2bfloat16_rn(o0 * inv_l);
        op[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
        op[lane + 64] = __float2bfloat16_rn(o2 * inv_l);
        op[lane + 96] = __float2bfloat16_rn(o3 * inv_l);
    } else {
        const int64_t pidx = (static_cast<int64_t>(rq) * H + qh) * z_chunks + cid;
        float* op = po + pidx * D;
        op[lane]      = o0;
        op[lane + 32] = o1;
        op[lane + 64] = o2;
        op[lane + 96] = o3;
        if (lane == 0) {
            pm[pidx] = m;
            pl[pidx] = l;
        }
    }
}

// Merge z_chunks partials written by tf_mg_swa_chunk / tf_mg_tree_attn_tc -> out_buf [rows, H, 128] (bf16 or f16),
// with optional fused sigmoid attention output gate (eliminates 52 tf_mg_attn_gate launches/round!).
// Grid: (rows, H, 1), Block: (32, 1, 1).
extern "C" __global__ void tf_mg_swa_merge(
    const float* __restrict__ po,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    __nv_bfloat16* __restrict__ out_buf,
    const __nv_bfloat16* __restrict__ gate_buf,
    int H,
    int z_chunks,
    int out_f16
) {
    qmm_frag::grid_launch();
    constexpr int D = 128;
    const int rq = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t base = (static_cast<int64_t>(rq) * H + qh) * z_chunks;

    float m = -CUDART_INF_F;
    for (int c = 0; c < z_chunks; ++c) m = fmaxf(m, pm[base + c]);

    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int c = 0; c < z_chunks; ++c) {
        const float lc = pl[base + c];
        if (lc <= 0.0f) continue;
        const float w = expf(pm[base + c] - m);
        l += lc * w;
        const float* op = po + (base + c) * D;
        o0 += op[lane] * w;
        o1 += op[lane + 32] * w;
        o2 += op[lane + 64] * w;
        o3 += op[lane + 96] * w;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
    const int64_t off = (static_cast<int64_t>(rq) * H + qh) * D;
    if (gate_buf != nullptr) {
        const __nv_bfloat16* gp = gate_buf + off;
        o0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane])));
        o1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane + 32])));
        o2 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane + 64])));
        o3 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane + 96])));
    }
    if (out_f16) {
        __half* dst = reinterpret_cast<__half*>(out_buf + off);
        dst[lane]      = __float2half_rn(fminf(fmaxf(o0, -65504.0f), 65504.0f));
        dst[lane + 32] = __float2half_rn(fminf(fmaxf(o1, -65504.0f), 65504.0f));
        dst[lane + 64] = __float2half_rn(fminf(fmaxf(o2, -65504.0f), 65504.0f));
        dst[lane + 96] = __float2half_rn(fminf(fmaxf(o3, -65504.0f), 65504.0f));
    } else {
        __nv_bfloat16* dst = out_buf + off;
        dst[lane]      = __float2bfloat16_rn(o0);
        dst[lane + 32] = __float2bfloat16_rn(o1);
        dst[lane + 64] = __float2bfloat16_rn(o2);
        dst[lane + 96] = __float2bfloat16_rn(o3);
    }
}

// Unpack paged FP8 E4M3 KV rows [k_base .. k_base + n_keys) into contiguous BF16 k_out/v_out [n_keys, HK, 128]
// ONCE per layer chunk so all Q-blocks run the zero-spill 2-stage cp.async BF16 FlashAttention-2 kernel!
// Grid: ((n_keys + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_unpack_kv_bf16(
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int k_base,
    int n_keys,
    int HK
) {
    constexpr int D = 128;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rel = blockIdx.x * 8 + warp;
    if (rel >= n_keys) return;

    const int64_t pos = static_cast<int64_t>(k_base + rel);
    const int kv_stride = HK * 68;
    const int64_t row_off = key_at(PT, PS, pos, kv_stride);
    const uint8_t* krow = reinterpret_cast<const uint8_t*>(kc + row_off);
    const uint8_t* vrow = reinterpret_cast<const uint8_t*>(vc + row_off);
    const __half* ksc = reinterpret_cast<const __half*>(krow + HK * D);
    const __half* vsc = reinterpret_cast<const __half*>(vrow + HK * D);

    __nv_bfloat16* kdst = k_out + static_cast<int64_t>(rel) * HK * D;
    __nv_bfloat16* vdst = v_out + static_cast<int64_t>(rel) * HK * D;
    const int n_chunks = HK * 16;
    for (int idx = lane; idx < n_chunks; idx += 32) {
        const int hk = idx >> 4;
        const int c = idx & 15;
        const int sc_idx = hk * 4 + (c >> 2);
        reinterpret_cast<uint4*>(kdst + hk * D)[c] = mg_dequant_fp8_8_to_bf16_u4(krow + hk * D + c * 8, ksc[sc_idx]);
        reinterpret_cast<uint4*>(vdst + hk * D)[c] = mg_dequant_fp8_8_to_bf16_u4(vrow + hk * D + c * 8, vsc[sc_idx]);
    }
}

// 2-Stage Double-Buffered BN=32 W4 FlashAttention-2 TC prefill (Global window=0 & SWA window>0) + fused sigmoid gate!
// 32 KiB SMEM (2-stage K 16 KiB + 2-stage V 16 KiB -> 96 KiB for 3 CTAs/SM <= 99 KiB!), overlaps next K+V with P*V!
// KV_FP8=false: pure 2-stage cp.async BF16 (0 spills, 3 CTAs/SM, ~82+ TF); accepts contiguous unpacked KV when PT==nullptr with kv_base!
// KV_FP8=true:  direct paged FP8 E4M3 KV fallback for >300K global context (0 spills at 2 CTAs/SM).
template <bool KV_FP8>
__device__ __forceinline__ void mg_swa_prefill_tc_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0,
    int W,
    int H,
    int HK,
    int window,
    float scale,
    int out_f16,
    int kv_base
) {
    using namespace tf_prefill_attention;
    constexpr int D = 128, BN32 = 32, WARPS = 4, HPC = 4;
    constexpr int C = D / 8, K16 = D / 16, NB = 2 * K16, CS = 16, THREADS = 32 * WARPS;
    constexpr int K_TILE = BN32 * CS; // 8 KiB per half-tile; 4 * 8 KiB = 32 KiB total (3 CTAs/SM)!
    extern __shared__ __align__(128) uint4 swa_smem[];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int G = H / HK;
    const int groups = G / HPC;
    const int hk = blockIdx.y / groups, hg = blockIdx.y % groups;
    const int bx = (window == 0) ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int row0 = bx * 16;
    const int last = min(row0 + 16, W) - 1;
    const int head = hk * G + hg * HPC + warp;
    const int limit = p0 + W;
    const int kv_stride = KV_FP8 ? (HK * 68) : (HK * D);

    const int q_pos_min = p0 + row0;
    const int q_pos_max = p0 + last;
    const int k_min = (window > 0 && q_pos_min + 1 > window) ? (q_pos_min + 1 - window) : 0;
    const int t_start = k_min / BN32;
    const int t_end = q_pos_max / BN32 + 1;
    const int ntiles = t_end - t_start;
    const float scale_log2 = scale * 1.4426950408889634f;

    uint32_t qa[K16][4];
    {
        const int r0 = row0 + g, r1 = r0 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (static_cast<int64_t>(min(r0, W - 1)) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (static_cast<int64_t>(min(r1, W - 1)) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W ? q1[8 * k + qd + 4] : 0u;
        }
    }

    auto stage_kv = [&](int st, int rt) {
        const int key0 = (t_start + rt) * BN32;
        const int safe_k0 = (key0 < limit) ? key0 : kv_base;
        const int64_t page_row0 = PT ? (static_cast<int64_t>(PT[safe_k0 / 512]) * PS + static_cast<int64_t>(safe_k0 % 512) * kv_stride)
                                     : static_cast<int64_t>(safe_k0 - kv_base) * kv_stride;
        uint4* kd = swa_smem + st * K_TILE;
        uint4* vd = swa_smem + (2 + st) * K_TILE;
        if constexpr (KV_FP8) {
            for (int i = threadIdx.x; i < BN32 * C; i += THREADS) {
                const int r = i / C, c = i % C;
                const bool in = (key0 + r) < limit;
                const int swi = sw<8 * CS>(r, c);
                if (in) {
                    const int64_t row_off = page_row0 + static_cast<int64_t>(r) * kv_stride;
                    const uint8_t* krow = reinterpret_cast<const uint8_t*>(kc + row_off);
                    const uint8_t* vrow = reinterpret_cast<const uint8_t*>(vc + row_off);
                    const int sc_idx = hk * 4 + (c >> 2);
                    kd[swi] = mg_dequant_fp8_8_to_bf16_u4(krow + hk * D + c * 8, reinterpret_cast<const __half*>(krow + HK * D)[sc_idx]);
                    vd[swi] = mg_dequant_fp8_8_to_bf16_u4(vrow + hk * D + c * 8, reinterpret_cast<const __half*>(vrow + HK * D)[sc_idx]);
                } else {
                    kd[swi] = make_uint4(0u, 0u, 0u, 0u);
                    vd[swi] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int64_t page_base = page_row0 + hk * D;
            for (int i = threadIdx.x; i < BN32 * C; i += THREADS) {
                const int r = i / C, c = i % C;
                const bool in = (key0 + r) < limit;
                const int64_t at = page_base + static_cast<int64_t>(in ? r : 0) * kv_stride + c * 8;
                const int swi = sw<8 * CS>(r, c);
                cp16z(kd + swi, kc + at, in);
                cp16z(vd + swi, vc + at, in);
            }
            commit();
        }
    };

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[4][4];
    uint32_t pa[2][4];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + row0 + g, pos1 = pos0 + 8;
    const int lo0 = (window > 0) ? (pos0 + 1 - window) : 0;
    const int lo1 = (window > 0) ? (pos1 + 1 - window) : 0;
    const int full_lo_key = (window > 0) ? (q_pos_max + 1 - window) : 0;

    if (0 < ntiles) stage_kv(0, 0);
    for (int rt = 0; rt < ntiles; ++rt) {
        const int cur = rt & 1;
        if (rt + 1 < ntiles) {
            stage_kv(cur ^ 1, rt + 1);
            if constexpr (!KV_FP8) cp_wait<1>();
        } else {
            if constexpr (!KV_FP8) cp_wait<0>();
        }
        __syncthreads();
        const uint4* ks = swa_smem + cur * K_TILE;
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<8 * CS>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
        const int key0 = (t_start + rt) * BN32;
        const bool is_full = (key0 + BN32 - 1 <= q_pos_min) && (key0 >= full_lo_key);
        if (is_full) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            tm0 *= scale_log2;
            tm1 *= scale_log2;
            const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
            const float a0 = (m0 == -INFINITY) ? 0.0f : mg_fast_exp2(m0 - n0);
            const float a1 = (m1 == -INFINITY) ? 0.0f : mg_fast_exp2(m1 - n1);
            const float neg_n0 = -n0, neg_n1 = -n1;
            float c0[4], c1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                sc[n][0] = mg_fast_exp2(fmaf(sc[n][0], scale_log2, neg_n0));
                sc[n][1] = mg_fast_exp2(fmaf(sc[n][1], scale_log2, neg_n0));
                sc[n][2] = mg_fast_exp2(fmaf(sc[n][2], scale_log2, neg_n1));
                sc[n][3] = mg_fast_exp2(fmaf(sc[n][3], scale_log2, neg_n1));
                c0[n] = sc[n][0] + sc[n][1];
                c1[n] = sc[n][2] + sc[n][3];
            }
            l0 = __fmaf_rn(l0, a0, mg_fast_rowsum4(c0));
            l1 = __fmaf_rn(l1, a1, mg_fast_rowsum4(c1));
            const bool chg = (n0 > m0) || (n1 > m1);
            m0 = n0; m1 = n1;
            if (__any_sync(0xffffffffu, chg)) {
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    o[i][0] *= a0; o[i][1] *= a0;
                    o[i][2] *= a1; o[i][3] *= a1;
                }
            }
        } else {
            const int kb = key0 + 2 * qd;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c <= pos0 && c >= lo0) ? (sc[n][0] * scale_log2) : -INFINITY;
                sc[n][1] = (c + 1 <= pos0 && c + 1 >= lo0) ? (sc[n][1] * scale_log2) : -INFINITY;
                sc[n][2] = (c <= pos1 && c >= lo1) ? (sc[n][2] * scale_log2) : -INFINITY;
                sc[n][3] = (c + 1 <= pos1 && c + 1 >= lo1) ? (sc[n][3] * scale_log2) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
            const float n0 = act0 ? fmaxf(m0, tm0) : m0;
            const float n1 = act1 ? fmaxf(m1, tm1) : m1;
            const float a0 = (act0 && m0 != -INFINITY) ? mg_fast_exp2(m0 - n0) : (act0 ? 0.0f : 1.0f);
            const float a1 = (act1 && m1 != -INFINITY) ? mg_fast_exp2(m1 - n1) : (act1 ? 0.0f : 1.0f);
            float c0[4], c1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (act0 && c <= pos0 && c >= lo0) ? mg_fast_exp2(sc[n][0] - n0) : 0.0f;
                sc[n][1] = (act0 && c + 1 <= pos0 && c + 1 >= lo0) ? mg_fast_exp2(sc[n][1] - n0) : 0.0f;
                sc[n][2] = (act1 && c <= pos1 && c >= lo1) ? mg_fast_exp2(sc[n][2] - n1) : 0.0f;
                sc[n][3] = (act1 && c + 1 <= pos1 && c + 1 >= lo1) ? mg_fast_exp2(sc[n][3] - n1) : 0.0f;
                c0[n] = sc[n][0] + sc[n][1];
                c1[n] = sc[n][2] + sc[n][3];
            }
            l0 = __fmaf_rn(l0, a0, mg_fast_rowsum4(c0));
            l1 = __fmaf_rn(l1, a1, mg_fast_rowsum4(c1));
            m0 = n0; m1 = n1;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                o[i][0] *= a0; o[i][1] *= a0;
                o[i][2] *= a1; o[i][3] *= a1;
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            pa[h][0] = pack(sc[2 * h][0], sc[2 * h][1]);
            pa[h][1] = pack(sc[2 * h][2], sc[2 * h][3]);
            pa[h][2] = pack(sc[2 * h + 1][0], sc[2 * h + 1][1]);
            pa[h][3] = pack(sc[2 * h + 1][2], sc[2 * h + 1][3]);
        }
        const uint4* vs = swa_smem + (2 + cur) * K_TILE;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<8 * CS>(16 * h + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[h], b[0], b[1]);
                mma(o[i + 1], pa[h], b[2], b[3]);
            }
        }
        __syncthreads();
    }
    const int r0 = row0 + g, r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W) {
            const int64_t off0 = (static_cast<int64_t>(r0) * H + head) * D + d;
            float v0 = tdiv(o[i][0], l0), v1 = tdiv(o[i][1], l0);
            if (gate != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + off0));
                v0 *= 1.0f / (1.0f + __expf(-gf.x));
                v1 *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if (out_f16) {
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f), fminf(fmaxf(v1, -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(out + off0) = h2;
            } else {
                *reinterpret_cast<uint32_t*>(out + off0) = pack(v0, v1);
            }
        }
        if (r1 < W) {
            const int64_t off1 = (static_cast<int64_t>(r1) * H + head) * D + d;
            float v2 = tdiv(o[i][2], l1), v3 = tdiv(o[i][3], l1);
            if (gate != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + off1));
                v2 *= 1.0f / (1.0f + __expf(-gf.x));
                v3 *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if (out_f16) {
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f), fminf(fmaxf(v3, -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(out + off1) = h2;
            } else {
                *reinterpret_cast<uint32_t*>(out + off1) = pack(v2, v3);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_swa_prefill_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0,
    int W,
    int H,
    int HK,
    int window,
    float scale,
    int out_f16,
    int kv_base
) {
    mg_swa_prefill_tc_impl<false>(q, kc, vc, PT, PS, out, gate, p0, W, H, HK, window, scale, out_f16, kv_base);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_swa_prefill_tc_fp8kv(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0,
    int W,
    int H,
    int HK,
    int window,
    float scale,
    int out_f16
) {
    mg_swa_prefill_tc_impl<true>(q, kc, vc, PT, PS, out, gate, p0, W, H, HK, window, scale, out_f16, 0);
}

// =================================================================================================
// Lossless BF16 FlashAttention-2 with Pre-Swizzled 16 KiB Blocks + Single Bulk TMA + Zero-Barrier
// Non-Blocking Mbarrier Pipeline (W12 5-stage 1-CTA/SM for Global, W4 2-stage 3-CTA/SM for SWA/tail)
// =================================================================================================
namespace {
struct __align__(128) MgBf16Block32 {
    uint4 k[512]; // 8192 B: 32 rows x 16 uint4, pre-swizzled via tf_prefill_attention::sw<128>(r, c)
    uint4 v[512]; // 8192 B: 32 rows x 16 uint4, pre-swizzled via tf_prefill_attention::sw<128>(r, c)
}; // 16384 B (16 KiB)
} // namespace

// Pack paged KV (FP8 E4M3 or BF16) [blk_start*32 .. limit) into contiguous pre-swizzled MgBf16Block32 [HK, nblocks].
// Grid: (HK, nblocks, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_pack_kv_bf16_sw(
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    void* __restrict__ dst_raw,
    int blk_start,
    int nblocks,
    int limit,
    int HK,
    int kv_fp8
) {
    using namespace tf_prefill_attention;
    constexpr int D = 128;
    const int hk = blockIdx.x;
    const int rel_blk = blockIdx.y;
    const int key0 = (blk_start + rel_blk) * 32;
    const int tid = threadIdx.x;
    const int kv_stride = kv_fp8 ? (HK * 68) : (HK * D);
    const int safe_k0 = (key0 < limit) ? key0 : 0;
    const int64_t pbase_row = PT ? (static_cast<int64_t>(PT[safe_k0 / 512]) * PS + static_cast<int64_t>(safe_k0 % 512) * kv_stride)
                                 : static_cast<int64_t>(safe_k0) * kv_stride;
    MgBf16Block32* out_blk = reinterpret_cast<MgBf16Block32*>(dst_raw) + (static_cast<int64_t>(hk) * nblocks + rel_blk);

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 256;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int swi = sw<128>(r, c);
        if (key0 + r < limit) {
            const int64_t row_off = pbase_row + static_cast<int64_t>(r) * kv_stride;
            if (kv_fp8) {
                const uint8_t* krow = reinterpret_cast<const uint8_t*>(kc + row_off);
                const uint8_t* vrow = reinterpret_cast<const uint8_t*>(vc + row_off);
                const int sc_idx = hk * 4 + (c >> 2);
                out_blk->k[swi] = mg_dequant_fp8_8_to_bf16_u4(krow + hk * D + c * 8, reinterpret_cast<const __half*>(krow + HK * D)[sc_idx]);
                out_blk->v[swi] = mg_dequant_fp8_8_to_bf16_u4(vrow + hk * D + c * 8, reinterpret_cast<const __half*>(vrow + HK * D)[sc_idx]);
            } else {
                const int64_t at = row_off + hk * D + c * 8;
                out_blk->k[swi] = *reinterpret_cast<const uint4*>(kc + at);
                out_blk->v[swi] = *reinterpret_cast<const uint4*>(vc + at);
            }
        } else {
            out_blk->k[swi] = make_uint4(0u, 0u, 0u, 0u);
            out_blk->v[swi] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
template <int WARPS, int STAGES, bool HAS_WINDOW>
__device__ __forceinline__ void mg_attn_bf16_tma_impl(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0,
    int W,
    int H,
    int HK,
    int window,
    int buf_blk0,
    int stride_blocks,
    float scale,
    int out_f16,
    int q_start_block,
    int q_units
) {
    using namespace tf_prefill_attention;
    constexpr int D = 128, BN32 = 32, HPC = 4, Q_PER_CTA = WARPS / HPC;
    constexpr int C = D / 8, K16 = D / 16, NB = 2 * K16, CS = 16;
    extern __shared__ __align__(128) unsigned char bf16_tma_smem[];
    MgBf16Block32* st = reinterpret_cast<MgBf16Block32*>(bf16_tma_smem);
    uint64_t* full_mb = reinterpret_cast<uint64_t*>(bf16_tma_smem + STAGES * sizeof(MgBf16Block32));
    uint64_t* empty_mb = full_mb + STAGES;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int G = H / HK, groups = G / HPC;
    const int per_hk = q_units * groups;
    const int hk = blockIdx.x / per_hk;
    const int rem = blockIdx.x - hk * per_hk;
    const int hg = rem % groups; // GQA-swizzled: 4 consecutive CTAs share the exact same KV head & range in L2!
    const int unit_idx = rem / groups;
    const int unit = HAS_WINDOW ? unit_idx : (q_units - 1 - unit_idx);
    const int bx_min = q_start_block + unit * Q_PER_CTA;
    const int bx = bx_min + (warp >> 2);
    const int row0 = bx * 16;
    const int head = hk * G + hg * HPC + (warp & 3);

    const int cta_q_min = p0 + bx_min * 16;
    const int cta_q_max = p0 + min((bx_min + Q_PER_CTA) * 16, W) - 1;
    const int k_min = (HAS_WINDOW && cta_q_min + 1 > window) ? (cta_q_min + 1 - window) : 0;
    const int t_start = k_min / BN32;
    const int t_end = cta_q_max / BN32 + 1;
    const int ntiles = t_end - t_start;
    const int full_lo_key = HAS_WINDOW ? (cta_q_max + 1 - window) : 0;
    const int t_full_start = (HAS_WINDOW && full_lo_key > 0) ? max(t_start, (full_lo_key + BN32 - 1) / BN32) : t_start;
    const int t_full_end = min(t_end, (cta_q_min + 1) / BN32);
    const int n_left = max(0, min(t_end, t_full_start) - t_start);
    const int n_full = max(0, t_full_end - t_full_start);
    const float scale_log2 = scale * 1.4426950408889634f;

    if (warp == 0 && mg_elect_one()) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mg_mbar_init(&full_mb[s], 1);
            mg_mbar_init(&empty_mb[s], WARPS);
        }
    }

    uint32_t qa[K16][4];
    {
        const int r0 = row0 + g, r1 = r0 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (static_cast<int64_t>(min(r0, W - 1)) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (static_cast<int64_t>(min(r1, W - 1)) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W ? q1[8 * k + qd + 4] : 0u;
        }
    }
    __syncthreads();

    const MgBf16Block32* blk_base = reinterpret_cast<const MgBf16Block32*>(kv_blocks_raw)
        + static_cast<int64_t>(hk) * stride_blocks + (t_start - buf_blk0);
    uint32_t ph = 0u; // bits [0..7] = full_ph, bits [8..15] = empty_ph

    auto issue_tma = [&](int s, int rt) {
        if (warp == 0 && mg_elect_one()) {
            mg_mbar_arrive_tx(&full_mb[s], sizeof(MgBf16Block32));
            mg_tma_load_1d(&st[s], blk_base + rt, sizeof(MgBf16Block32), &full_mb[s]);
        }
    };
    auto wait_full = [&](int s) {
        mg_mbar_wait_sleep(&full_mb[s], (ph >> s) & 1u);
        ph ^= (1u << s);
    };
    auto release_stage = [&](int s, int next_rt) {
        if (mg_elect_one()) mg_mbar_arrive(&empty_mb[s]);
        if (next_rt < ntiles && warp == 0) {
            if (mg_elect_one()) {
                mg_mbar_wait_sleep(&empty_mb[s], (ph >> (8 + s)) & 1u);
                ph ^= (1u << (8 + s));
                mg_mbar_arrive_tx(&full_mb[s], sizeof(MgBf16Block32));
                mg_tma_load_1d(&st[s], blk_base + next_rt, sizeof(MgBf16Block32), &full_mb[s]);
            }
            __syncwarp();
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        if (s < ntiles) issue_tma(s, s);
    }

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[4][4];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + row0 + g, pos1 = pos0 + 8;

    auto do_qkt = [&](const uint4* ks) {
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<8 * CS>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
    };

    auto do_pv = [&](const uint4* vs) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pa[4];
            pa[0] = pack(sc[2 * h][0], sc[2 * h][1]);
            pa[1] = pack(sc[2 * h][2], sc[2 * h][3]);
            pa[2] = pack(sc[2 * h + 1][0], sc[2 * h + 1][1]);
            pa[3] = pack(sc[2 * h + 1][2], sc[2 * h + 1][3]);
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<8 * CS>(16 * h + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa, b[0], b[1]);
                mma(o[i + 1], pa, b[2], b[3]);
            }
        }
    };

    auto do_masked = [&](int rt) {
        const int s = rt & (STAGES - 1);
        wait_full(s);
        do_qkt(st[s].k);
        const int key0 = (t_start + rt) * BN32;
        const int kb = key0 + 2 * qd;
        const int lo0 = HAS_WINDOW ? (pos0 + 1 - window) : 0;
        const int lo1 = HAS_WINDOW ? (pos1 + 1 - window) : 0;
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = kb + 8 * n;
            const bool v00 = (c <= pos0) && (!HAS_WINDOW || c >= lo0);
            const bool v01 = (c + 1 <= pos0) && (!HAS_WINDOW || c + 1 >= lo0);
            const bool v10 = (c <= pos1) && (!HAS_WINDOW || c >= lo1);
            const bool v11 = (c + 1 <= pos1) && (!HAS_WINDOW || c + 1 >= lo1);
            sc[n][0] = v00 ? (sc[n][0] * scale_log2) : -INFINITY;
            sc[n][1] = v01 ? (sc[n][1] * scale_log2) : -INFINITY;
            sc[n][2] = v10 ? (sc[n][2] * scale_log2) : -INFINITY;
            sc[n][3] = v11 ? (sc[n][3] * scale_log2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
        const float n0 = act0 ? fmaxf(m0, tm0) : m0;
        const float n1 = act1 ? fmaxf(m1, tm1) : m1;
        const float a0 = (act0 && m0 != -INFINITY) ? mg_fast_exp2(m0 - n0) : (act0 ? 0.0f : 1.0f);
        const float a1 = (act1 && m1 != -INFINITY) ? mg_fast_exp2(m1 - n1) : (act1 ? 0.0f : 1.0f);
        float c0[4], c1[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = kb + 8 * n;
            const bool v00 = act0 && (c <= pos0) && (!HAS_WINDOW || c >= lo0);
            const bool v01 = act0 && (c + 1 <= pos0) && (!HAS_WINDOW || c + 1 >= lo0);
            const bool v10 = act1 && (c <= pos1) && (!HAS_WINDOW || c >= lo1);
            const bool v11 = act1 && (c + 1 <= pos1) && (!HAS_WINDOW || c + 1 >= lo1);
            sc[n][0] = v00 ? mg_fast_exp2(sc[n][0] - n0) : 0.0f;
            sc[n][1] = v01 ? mg_fast_exp2(sc[n][1] - n0) : 0.0f;
            sc[n][2] = v10 ? mg_fast_exp2(sc[n][2] - n1) : 0.0f;
            sc[n][3] = v11 ? mg_fast_exp2(sc[n][3] - n1) : 0.0f;
            c0[n] = sc[n][0] + sc[n][1];
            c1[n] = sc[n][2] + sc[n][3];
        }
        l0 = __fmaf_rn(l0, a0, mg_fast_rowsum4(c0));
        l1 = __fmaf_rn(l1, a1, mg_fast_rowsum4(c1));
        m0 = n0; m1 = n1;
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            o[i][0] *= a0; o[i][1] *= a0;
            o[i][2] *= a1; o[i][3] *= a1;
        }
        do_pv(st[s].v);
        release_stage(s, rt + STAGES);
    };

    // 1. Left SWA partial tiles (if any)
    if constexpr (HAS_WINDOW) {
        for (int rt = 0; rt < n_left; ++rt) do_masked(rt);
    }

    // 2. Specialized steady-state interior tiles (zero bounds/window checks, skips both exp2 & o*=a when max unchanged!)
    const int full_end = n_left + n_full;
    for (int rt = n_left; rt < full_end; ++rt) {
        const int s = rt & (STAGES - 1);
        wait_full(s);
        do_qkt(st[s].k);
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        tm0 *= scale_log2;
        tm1 *= scale_log2;
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const bool chg = (n0 > m0) || (n1 > m1);
        const float neg_n0 = -n0, neg_n1 = -n1;
        float c0[4], c1[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            sc[n][0] = mg_fast_exp2(fmaf(sc[n][0], scale_log2, neg_n0));
            sc[n][1] = mg_fast_exp2(fmaf(sc[n][1], scale_log2, neg_n0));
            sc[n][2] = mg_fast_exp2(fmaf(sc[n][2], scale_log2, neg_n1));
            sc[n][3] = mg_fast_exp2(fmaf(sc[n][3], scale_log2, neg_n1));
            c0[n] = sc[n][0] + sc[n][1];
            c1[n] = sc[n][2] + sc[n][3];
        }
        if (__any_sync(0xffffffffu, chg)) {
            const float a0 = (m0 == -INFINITY) ? 0.0f : mg_fast_exp2(m0 - n0);
            const float a1 = (m1 == -INFINITY) ? 0.0f : mg_fast_exp2(m1 - n1);
            l0 = __fmaf_rn(l0, a0, mg_fast_rowsum4(c0));
            l1 = __fmaf_rn(l1, a1, mg_fast_rowsum4(c1));
            m0 = n0; m1 = n1;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                o[i][0] *= a0; o[i][1] *= a0;
                o[i][2] *= a1; o[i][3] *= a1;
            }
        } else {
            l0 += mg_fast_rowsum4(c0);
            l1 += mg_fast_rowsum4(c1);
        }
        do_pv(st[s].v);
        release_stage(s, rt + STAGES);
    }

    // 3. Right causal tail tiles
    for (int rt = full_end; rt < ntiles; ++rt) do_masked(rt);

    const int r0 = row0 + g, r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W) {
            const int64_t off0 = (static_cast<int64_t>(r0) * H + head) * D + d;
            float v0 = tdiv(o[i][0], l0), v1 = tdiv(o[i][1], l0);
            if (gate != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + off0));
                v0 *= 1.0f / (1.0f + __expf(-gf.x));
                v1 *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if (out_f16) {
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f), fminf(fmaxf(v1, -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(out + off0) = h2;
            } else {
                *reinterpret_cast<uint32_t*>(out + off0) = pack(v0, v1);
            }
        }
        if (r1 < W) {
            const int64_t off1 = (static_cast<int64_t>(r1) * H + head) * D + d;
            float v2 = tdiv(o[i][2], l1), v3 = tdiv(o[i][3], l1);
            if (gate != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + off1));
                v2 *= 1.0f / (1.0f + __expf(-gf.x));
                v3 *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if (out_f16) {
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f), fminf(fmaxf(v3, -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(out + off1) = h2;
            } else {
                *reinterpret_cast<uint32_t*>(out + off1) = pack(v2, v3);
            }
        }
    }
}
#endif

// W8 (8 warps = 2 Q-blocks x 4 Q-heads = 128 Q-tokens/CTA, 4-stage 64 KiB TMA, 1 CTA/SM -> 255 regs, 0 spills, 0 inner __syncthreads!)
extern "C" __global__ void __launch_bounds__(256, 1) tf_mg_attn_bf16_tma_w8_global(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_pairs
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<8, 4, false>(q, kv_blocks_raw, out, gate, p0, W, H, HK, 0, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_pairs);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_pairs;
    __trap();
#endif
}

// W8 (8 warps = 2 Q-blocks x 4 Q-heads, 4-stage 64 KiB TMA, 1 CTA/SM -> 0 spills, 0 inner __syncthreads!) for SWA
extern "C" __global__ void __launch_bounds__(256, 1) tf_mg_attn_bf16_tma_w8_swa(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int window, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_pairs
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<8, 4, true>(q, kv_blocks_raw, out, gate, p0, W, H, HK, window, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_pairs);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK; (void)window;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_pairs;
    __trap();
#endif
}

// W4 (4 warps = 1 Q-block x 4 Q-heads, 2-stage 32 KiB TMA, 2 CTAs/SM -> 255 regs/thread, 0 spills!) for odd-block tail
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_attn_bf16_tma_w4_global(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_blocks
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<4, 2, false>(q, kv_blocks_raw, out, gate, p0, W, H, HK, 0, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_blocks);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_blocks;
    __trap();
#endif
}

// W4 (4 warps, 2-stage 32 KiB TMA, 2 CTAs/SM -> 255 regs/thread, 0 spills!) for SWA odd-block tail
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_attn_bf16_tma_w4_swa(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int window, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_blocks
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<4, 2, true>(q, kv_blocks_raw, out, gate, p0, W, H, HK, window, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_blocks);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK; (void)window;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_blocks;
    __trap();
#endif
}

// One-time load-time in-place conversion from qmmf FP4 layout to native sm_121a mma_fp4 B layout (0 extra RAM!).
// Grid: ((n_warps + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_qmmf_to_mma4_inplace(uint2* __restrict__ data, int64_t n_warps) {
    const int64_t w = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (w >= n_warps) return;
    const int lane = threadIdx.x & 31;
    const int t = lane & 3;
    const uint2 u = data[w * 32 + lane];
    data[w * 32 + lane] = make_uint2(qmmf_to_mma4_b(u.x, t), qmmf_to_mma4_b(u.y, t));
}

// Native sm_121a NVFP4xNVFP4 fused SwiGLU + NVFP4 Quant4 epilogue (K=128 per stage, STAGES=2, async cp8z scale loads!).
// Computes y = silu(bf16(A @ W_gate^T * alpha_g)) * bf16(A @ W_up^T * alpha_u), quantized to NVFP4 with inv_down_act.
// K must be a multiple of 128 (hidden=6656 = 52*128).
// Grid: (total_tiles, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_swiglu_quant4(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint32_t* __restrict__ wg_words,
    const uint8_t* __restrict__ wg_scales,
    float alpha_g,
    const uint32_t* __restrict__ wu_words,
    const uint8_t* __restrict__ wu_scales,
    float alpha_u,
    float inv_down_act,
    uint8_t* __restrict__ y_codes,
    uint8_t* __restrict__ y_scales,
    int M,
    int N,
    int K,
    int group
) {
    constexpr int BM = 128, BN = 64, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[2][BM][2];
        uint32_t sa[BM][2];
        uint2 bg[2][256];
        uint2 bu[2][256];
        uint32_t sbg[2][64];
        uint32_t sbu[2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64;
    const int KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    const int arow = tid >> 1, ahalf = tid & 1;
    const int bwhich = tid >> 7, bidx = tid & 127;
    const int sw = tid >> 4, sq = tid & 15;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y;
        const int nt = n0 / 64;
        const bool ain = m0 + arow < M;
        const uint8_t* a_ptr = a_codes + static_cast<size_t>(ain ? m0 + arow : 0) * (K / 2) + ahalf * 16;
        const bool sin_m = m0 + tid < M;
        const uint8_t* sa_ptr = a_scales + static_cast<size_t>(sin_m ? m0 + tid : 0) * (K / 16);
        const size_t bbase0 = static_cast<size_t>(nt) * KG;

        auto load = [&](int s, int kg2) {
            Stage& dst = st[s];
            if (tid < BM) cp8z(&dst.sa[tid][0], sa_ptr + kg2 * 8, sin_m);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kg = kg2 * 2 + u;
                qmm_frag::cp16z(&dst.a[u][arow][mma4::chunk<mma4::A4>(arow, ahalf)], a_ptr + kg * 32, ain);
                const size_t bbase = bbase0 + kg;
                if (bwhich == 0) {
                    qmm_frag::cp16(reinterpret_cast<uint4*>(dst.bg[u]) + bidx,
                                   reinterpret_cast<const uint4*>(wg_words) + bbase * 128 + bidx);
                } else {
                    qmm_frag::cp16(reinterpret_cast<uint4*>(dst.bu[u]) + bidx,
                                   reinterpret_cast<const uint4*>(wu_words) + bbase * 128 + bidx);
                }
                if (tid < 32) {
                    if (sw == 0) {
                        qmm_frag::cp16(reinterpret_cast<uint4*>(dst.sbg[u]) + sq,
                                       reinterpret_cast<const uint4*>(wg_scales) + bbase * 16 + sq);
                    } else {
                        qmm_frag::cp16(reinterpret_cast<uint4*>(dst.sbu[u]) + sq,
                                       reinterpret_cast<const uint4*>(wu_scales) + bbase * 16 + sq);
                    }
                }
            }
        };

        float ag[4][2][4], au[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) ag[i][j][c] = au[i][j][c] = 0.0f;

        if (0 < KG2) load(0, 0);
        qmm_frag::commit();

        for (int kg2 = 0; kg2 < KG2; ++kg2) {
            qmm_frag::wait<0>();
            __syncthreads();
            if (kg2 + 1 < KG2) load((kg2 + 1) & 1, kg2 + 1);
            qmm_frag::commit();
            const Stage& p = st[kg2 & 1];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t bg0[2], bg1[2], sbg[2];
                uint32_t bu0[2], bu1[2], sbu[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int nj = wn * 2 + j;
                    const uint2 rg = p.bg[u][nj * 32 + lane];
                    bg0[j] = rg.x;
                    bg1[j] = rg.y;
                    sbg[j] = p.sbg[u][nj * 8 + g];
                    const uint2 ru = p.bu[u][nj * 32 + lane];
                    bu0[j] = ru.x;
                    bu1[j] = ru.y;
                    sbu[j] = p.sbu[u][nj * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[u][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    sa[i] = p.sa[r0 + g + (t & 1) * 8][u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        mma4::mma_fp4(ag[i][j], a[i], bg0[j], bg1[j], sa[i], sbg[j]);
                        mma4::mma_fp4(au[i][j], a[i], bu0[j], bu1[j], sa[i], sbu[j]);
                    }
                }
            }
        }
        qmm_frag::wait<0>();
        __syncthreads();

        const int blk_col = (n0 + wn * 16) / 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                const bool valid = (row < M);
                float f[4];
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gv = __bfloat162float(__float2bfloat16_rn(ag[i][j][2 * h + e] * alpha_g));
                        const float uv = __bfloat162float(__float2bfloat16_rn(au[i][j][2 * h + e] * alpha_u));
                        const float act = __bfloat162float(__float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv));
                        f[2 * j + e] = act;
                        amax = fmaxf(amax, fabsf(act));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const nvfp4q::Scale sc = nvfp4q::block_scale(amax, inv_down_act);
                uint32_t lo = (nvfp4q::e2m1(f[0] * sc.mul) | (nvfp4q::e2m1(f[1] * sc.mul) << 4)) << (8 * t);
                uint32_t hi = (nvfp4q::e2m1(f[2] * sc.mul) | (nvfp4q::e2m1(f[3] * sc.mul) << 4)) << (8 * t);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
                if (t == 0 && valid) {
                    *reinterpret_cast<uint2*>(y_codes + static_cast<size_t>(row) * (N / 2) + blk_col * 8) = make_uint2(lo, hi);
                    y_scales[static_cast<size_t>(row) * (N / 16) + blk_col] = static_cast<uint8_t>(sc.sf8);
                }
            }
        }
    }
}

// Native sm_121a NVFP4xNVFP4 GEMM -> BF16 (K=128 per stage, STAGES=2 2-CTA/SM static smem, native mma4 B-layout!).
// Grid: (total_tiles, 1, 1), Block: (256, 1, 1), Static shared: 2 * 18432 = 36864 B (2 CTAs/SM -> +23% on GB10!).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_gemm_bf16(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint32_t* __restrict__ b_words,
    const uint8_t* __restrict__ b_scales,
    float alpha,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int group
) {
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[2][BM][2];
        uint32_t sa[BM][2];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64;
    const int KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    const int arow = tid >> 1, ahalf = tid & 1;
    const int btile = tid >> 7, bidx = tid & 127;
    const int st_t = tid >> 4, st_q = tid & 15;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y;
        const int nt0 = n0 / 64;
        const bool ain = m0 + arow < M;
        const uint8_t* a_ptr = a_codes + static_cast<size_t>(ain ? m0 + arow : 0) * (K / 2) + ahalf * 16;
        const bool sin_m = m0 + tid < M;
        const uint8_t* sa_ptr = a_scales + static_cast<size_t>(sin_m ? m0 + tid : 0) * (K / 16);
        const bool bin = (n0 + btile * 64) < N;
        const size_t bbase0 = static_cast<size_t>(nt0 + (bin ? btile : 0)) * KG;
        const bool sbin = (n0 + st_t * 64) < N;
        const size_t sbbase0 = static_cast<size_t>(nt0 + (sbin ? st_t : 0)) * KG;

        auto load = [&](int s, int kg2) {
            Stage& dst = st[s];
            if (tid < BM) cp8z(&dst.sa[tid][0], sa_ptr + kg2 * 8, sin_m);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kg = kg2 * 2 + u;
                qmm_frag::cp16z(&dst.a[u][arow][mma4::chunk<mma4::A4>(arow, ahalf)], a_ptr + kg * 32, ain);
                qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.b[u][btile]) + bidx,
                                reinterpret_cast<const uint4*>(b_words) + (bbase0 + kg) * 128 + bidx, bin);
                if (tid < 32) {
                    qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.sb[u][st_t]) + st_q,
                                    reinterpret_cast<const uint4*>(b_scales) + (sbbase0 + kg) * 16 + st_q, sbin);
                }
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < KG2) load(s, s);
            qmm_frag::commit();
        }
        for (int kg2 = 0; kg2 < KG2; ++kg2) {
            qmm_frag::wait<STAGES - 2>();
            __syncthreads();
            const int nxt = kg2 + STAGES - 1;
            if (nxt < KG2) load(nxt % STAGES, nxt);
            qmm_frag::commit();
            const Stage& p = st[kg2 % STAGES];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[u][wn >> 1][nt * 32 + lane];
                    b0[j] = raw.x;
                    b1[j] = raw.y;
                    sb[j] = p.sb[u][wn >> 1][nt * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[u][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    sa[i] = p.sa[r0 + g + (t & 1) * 8][u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma4::mma_fp4(acc[i][j], a[i], b0[j], b1[j], sa[i], sb[j]);
                }
            }
        }
        qmm_frag::wait<0>();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = m0 + wm * 64 + i * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wn * 32 + j * 8 + t * 2;
                if (col >= N) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = r0 + g + h * 8;
                    if (row >= M) continue;
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * alpha, acc[i][j][2 * h + 1] * alpha);
                }
            }
        }
    }
}

struct W4A16PrefillPart {
    const unsigned char* w;
    const uint8_t* bs;
    __nv_bfloat16* out;
    float scale;
    int N;
    int npad;
    int first_ct;
    int col_tiles;
};

struct W4A16PrefillParts {
    W4A16PrefillPart p[4];
    int count;
    int total_ct;
};

// Fused Q|K|V|Gate & O_proj W4A16 BF16xFP4 prefill kernel (persistent 128x64 mbarrier tile: halves FP4->BF16 dequant ALU!).
// Eliminates 3 launches/layer, removes k/v (N=256) wave-tail waste, keeps x.x in L2, 2 CTAs/SM with 0 spills!
// Grid: (min(sms * 2, total_tiles), 1, 1), Block: (128, 1, 1), Dynamic shared: 2 * (128*64*2 + 64*32 + 64*4) + 32 = 37408 B.
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_qkvg_prefill(
    const __nv_bfloat16* __restrict__ x,
    W4A16PrefillParts parts,
    int M,
    int K,
    int ldx,
    int group
) {
    using namespace qmm_frag;
    constexpr int BM = 128, BN = 64, WN = 4, STAGES = 2, GS = 64;
    constexpr int THREADS = 128, MT = 8, NT = 2, ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW, SW = BN * GS / 2, SS = BN * 4;
    constexpr int STAGE = (SX + SW + SS + 127) / 128 * 128;
    constexpr int TILE_BYTES = 64 * GS / 2, PER = 64 * 4;
    constexpr int XN = (BM * CHUNKS) / THREADS; // 8
    constexpr int WNC = (SW / 16) / THREADS;    // 1
    constexpr int SN = 1;                       // SC = 16 <= 128

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wn = warp;
    const int KG = K / GS;
    const int total_N = parts.total_ct * BN;
    const int tiles = ((M + BM - 1) / BM) * parts.total_ct;
    if (blockIdx.x >= tiles) return;

    const __nv_bfloat16* xs[XN];
    uint32_t xd[XN];
    bool xin[XN];
    const unsigned char* wsrc[WNC];
    bool win[WNC];
    const uint8_t* ssrc[SN];
    bool sin[SN];

    auto locate = [&](int global_ct) -> int {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < parts.count && global_ct < parts.p[p].first_ct + parts.p[p].col_tiles) return p;
        }
        return 0;
    };

    auto plan = [&](int tile) {
        const int2 at = tile_of(tile, M, total_N, BM, BN, group);
        const int gct = at.y / BN;
        const int pi = locate(gct);
        const W4A16PrefillPart& pt = parts.p[pi];
        const int ln0 = (gct - pt.first_ct) * BN;
#pragma unroll
        for (int i = 0; i < XN; ++i) {
            const int c = tid + i * THREADS, r = c / CHUNKS, ch = c % CHUNKS;
            xs[i] = x + static_cast<size_t>(min(at.x + r, M - 1)) * ldx + ch * 8;
            xd[i] = r * ROW + swz<CHUNKS>(r, ch) * 16;
            xin[i] = at.x + r < M;
        }
#pragma unroll
        for (int i = 0; i < WNC; ++i) {
            const int c = tid + i * THREADS, t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            wsrc[i] = pt.w + static_cast<size_t>(ln0 / 64 + t) * KG * TILE_BYTES + off * 16;
            win[i] = ln0 + t * 64 < pt.npad;
        }
        {
            const int c = tid, t = c / (PER / 16), off = c % (PER / 16);
            ssrc[0] = pt.bs + static_cast<size_t>(ln0 / 64 + t) * KG * PER + off * 16;
            sin[0] = c < (SS / 16) && ln0 + t * 64 < pt.npad;
        }
    };

    uint64_t* full = reinterpret_cast<uint64_t*>(buf + STAGES * STAGE);
    uint64_t* empty = full + STAGES;
    auto stage = [&](int s) { return buf + s * STAGE; };
    uint32_t issued = 0;
    int lt = blockIdx.x, lg = 0;
    auto load = [&]() {
        const int s = issued % STAGES;
        if (issued >= STAGES) mg_mbar_wait(&empty[s], (issued / STAGES - 1) & 1);
        unsigned char* p = stage(s);
#pragma unroll
        for (int i = 0; i < XN; ++i) cp16z(p + xd[i], xs[i] + lg * GS, xin[i]);
#pragma unroll
        for (int i = 0; i < WNC; ++i)
            if (win[i]) cp16(p + SX + (tid + i * THREADS) * 16, wsrc[i] + static_cast<size_t>(lg) * TILE_BYTES);
        if (sin[0]) cp16(p + SX + SW + tid * 16, ssrc[0] + static_cast<size_t>(lg) * PER);
        mg_mbar_copies(&full[s]);
        ++issued;
        if (++lg == KG) {
            lg = 0;
            lt += gridDim.x;
            if (lt < tiles) plan(lt);
        }
    };

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mg_mbar_init(&full[s], THREADS);
            mg_mbar_init(&empty[s], THREADS / 32);
        }
    }
    __syncthreads();
    plan(lt);
    if (lt < tiles) load();
    uint32_t used = 0;

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int2 at = tile_of(tile, M, total_N, BM, BN, group);
        const int m0 = at.x;
        const int gct = at.y / BN;
        const int pi = locate(gct);
        const W4A16PrefillPart& pt = parts.p[pi];
        const int n0 = (gct - pt.first_ct) * BN;

        float acc[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        for (int g = 0; g < KG; ++g, ++used) {
            mg_mbar_wait(&full[used % STAGES], (used / STAGES) & 1);
            if (lt < tiles) load();
            const unsigned char* p = stage(used % STAGES);
            const unsigned char* pw = p + SX;
            const uint8_t* ps = p + SX + SW;
            uint2 wq[NT];
            uint32_t sv[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int jj = wn * NT + j;
                const int col = (jj & 7) * 8 + (lane >> 2);
                wq[j] = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
                const uint32_t b4 = *reinterpret_cast<const uint32_t*>(ps + (jj >> 3) * 256 + col * 4);
                const uint32_t s01 = tf_common::fp8pair_unit(b4, 0x7B807B80u);
                const uint32_t s23 = tf_common::fp8pair_unit(b4 >> 16, 0x7B807B80u);
                sv[j][0] = __byte_perm(s01, 0u, 0x1010u);
                sv[j][1] = __byte_perm(s01, 0u, 0x3232u);
                sv[j][2] = __byte_perm(s23, 0u, 0x1010u);
                sv[j][3] = __byte_perm(s23, 0u, 0x3232u);
            }
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t b[NT][2];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t w = (kt < 2 ? wq[j].x : wq[j].y);
                    const uint32_t v = (kt & 1) ? (w >> 8) : w;
                    const uint32_t sel = (v & 0x77u) | ((v >> 8) & 0x7700u);
                    const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
                    const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
                    const uint32_t b0 = __byte_perm(lo, hi, 0x6240u) | ((v << 12) & 0x80008000u);
                    const uint32_t b1 = __byte_perm(lo, hi, 0x7351u) | ((v << 8) & 0x80008000u);
                    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][0]) : "r"(b0), "r"(sv[j][kt]));
                    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][1]) : "r"(b1), "r"(sv[j][kt]));
                }
                uint32_t a0[4][4], a1[4][4];
                const int ch = kt * 2 + (lane >> 4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    ldmatrix4(a0[i], p + r * ROW + swz<CHUNKS>(r, ch) * 16);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = (i + 4) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    ldmatrix4(a1[i], p + r * ROW + swz<CHUNKS>(r, ch) * 16);
                    mma(acc[i][0], a0[i], b[0][0], b[0][1]);
                    mma(acc[i][1], a0[i], b[1][0], b[1][1]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma(acc[i + 4][0], a1[i], b[0][0], b[0][1]);
                    mma(acc[i + 4][1], a1[i], b[1][0], b[1][1]);
                }
            }
            __syncwarp();
            if (lane == 0) mg_mbar_arrive(&empty[used % STAGES]);
        }

#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
                if (col >= pt.N) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + i * 16 + (lane >> 2) + h * 8;
                    if (row >= M) continue;
                    const float v0 = acc[i][j][2 * h] * pt.scale;
                    const float v1 = acc[i][j][2 * h + 1] * pt.scale;
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row) * pt.N + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
    }
}

// Hardware FP4->FP16 fused Q|K|V|Gate & O_proj prefill kernel (128x128 1x4 S2 2cta, cvt.rn.f16x2.e2m1x2 + mma_f16!).
// Inputs x are pre-converted to FP16 in rmsnorm/postnorm_add_rmsnorm/attn_gate (0 extra traffic, 93.8 TFLOPS, 0 spills!).
// Grid: (min(sms * 2, total_tiles), 1, 1), Block: (128, 1, 1), Dynamic shared: 2 * 20992 + 32 = 42016 B.
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_qkvg_prefill_f16(
    const uint16_t* __restrict__ x,
    W4A16PrefillParts parts,
    int M,
    int K,
    int ldx,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    using namespace qmm_frag;
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2, GS = 64;
    constexpr int THREADS = 128, MT = 8, NT = 4, ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW, SW = BN * GS / 2, SS = BN * 4;
    constexpr int STAGE = (SX + SW + SS + 127) / 128 * 128; // 20992 B
    constexpr int TILE_BYTES = 64 * GS / 2, PER = 64 * 4;
    constexpr int XN = (BM * CHUNKS) / THREADS; // 8
    constexpr int WNC = (SW / 16) / THREADS;    // 2

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int KG = K / GS;
    const int total_N = parts.total_ct * BN;
    const int tiles = ((M + BM - 1) / BM) * parts.total_ct;
    if (blockIdx.x >= tiles) return;

    const uint16_t* xs[XN];
    uint32_t xd[XN];
    bool xin[XN];
    const unsigned char* wsrc[WNC];
    bool win[WNC];
    const uint8_t* ssrc;
    bool sin0;

    auto locate = [&](int global_ct) -> int {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < parts.count && global_ct < parts.p[p].first_ct + parts.p[p].col_tiles) return p;
        }
        return 0;
    };

    auto plan = [&](int tile) {
        const int2 at = tile_of(tile, M, total_N, BM, BN, group);
        const int gct = at.y / BN;
        const int pi = locate(gct);
        const W4A16PrefillPart& pt = parts.p[pi];
        const int ln0 = (gct - pt.first_ct) * BN;
#pragma unroll
        for (int i = 0; i < XN; ++i) {
            const int c = tid + i * THREADS, r = c / CHUNKS, ch = c % CHUNKS;
            xs[i] = x + static_cast<size_t>(min(at.x + r, M - 1)) * ldx + ch * 8;
            xd[i] = r * ROW + swz<CHUNKS>(r, ch) * 16;
            xin[i] = at.x + r < M;
        }
#pragma unroll
        for (int i = 0; i < WNC; ++i) {
            const int c = tid + i * THREADS, t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            wsrc[i] = pt.w + static_cast<size_t>(ln0 / 64 + t) * KG * TILE_BYTES + off * 16;
            win[i] = ln0 + t * 64 < pt.npad;
        }
        {
            const int t = tid / (PER / 16), off = tid % (PER / 16);
            ssrc = pt.bs + static_cast<size_t>(ln0 / 64 + t) * KG * PER + off * 16;
            sin0 = tid < (SS / 16) && ln0 + t * 64 < pt.npad;
        }
    };

    uint64_t* full = reinterpret_cast<uint64_t*>(buf + STAGES * STAGE);
    uint64_t* empty = full + STAGES;
    auto stage = [&](int s) { return buf + s * STAGE; };
    uint32_t issued = 0;
    int lt = blockIdx.x, lg = 0;
    auto load = [&]() {
        const int s = issued % STAGES;
        if (issued >= STAGES) mg_mbar_wait(&empty[s], (issued / STAGES - 1) & 1);
        unsigned char* p = stage(s);
#pragma unroll
        for (int i = 0; i < XN; ++i) cp16z(p + xd[i], xs[i] + lg * GS, xin[i]);
#pragma unroll
        for (int i = 0; i < WNC; ++i)
            if (win[i]) cp16(p + SX + (tid + i * THREADS) * 16, wsrc[i] + static_cast<size_t>(lg) * TILE_BYTES);
        if (sin0) cp16(p + SX + SW + tid * 16, ssrc + static_cast<size_t>(lg) * PER);
        mg_mbar_copies(&full[s]);
        ++issued;
        if (++lg == KG) {
            lg = 0;
            lt += gridDim.x;
            if (lt < tiles) plan(lt);
        }
    };

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mg_mbar_init(&full[s], THREADS);
            mg_mbar_init(&empty[s], THREADS / 32);
        }
    }
    __syncthreads();
    plan(lt);
    if (lt < tiles) load();
    uint32_t used = 0;

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int2 at = tile_of(tile, M, total_N, BM, BN, group);
        const int m0 = at.x;
        const int gct = at.y / BN;
        const int pi = locate(gct);
        const W4A16PrefillPart& pt = parts.p[pi];
        const int n0 = (gct - pt.first_ct) * BN;

        float acc[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        for (int g = 0; g < KG; ++g, ++used) {
            mg_mbar_wait(&full[used % STAGES], (used / STAGES) & 1);
            if (lt < tiles) load();
            const unsigned char* p = stage(used % STAGES);
            const unsigned char* pw = p + SX;
            const uint8_t* ps = p + SX + SW;
            uint2 wq[NT];
            uint32_t sv[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int jj = wn * NT + j;
                const int col = (jj & 7) * 8 + (lane >> 2);
                wq[j] = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
                const uint32_t b4 = *reinterpret_cast<const uint32_t*>(ps + (jj >> 3) * 256 + col * 4);
                const uint32_t s01 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(b4));
                const uint32_t s23 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(b4 >> 16));
                sv[j][0] = __byte_perm(s01, 0u, 0x1010u);
                sv[j][1] = __byte_perm(s01, 0u, 0x3232u);
                sv[j][2] = __byte_perm(s23, 0u, 0x1010u);
                sv[j][3] = __byte_perm(s23, 0u, 0x3232u);
            }
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t b[NT][2];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t ww = (kt < 2 ? wq[j].x : wq[j].y);
                    uint32_t f0, f1;
                    mg_cvt_e2m1x4_qmmf(ww, kt & 1, f0, f1);
                    b[j][0] = mg_mul_f16x2(f0, sv[j][kt]);
                    b[j][1] = mg_mul_f16x2(f1, sv[j][kt]);
                }
                const int ch = kt * 2 + (lane >> 4);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    uint32_t a[4];
                    const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    ldmatrix4(a, p + r * ROW + swz<CHUNKS>(r, ch) * 16);
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma_f16(acc[i][j], a, b[j][0], b[j][1]);
                }
            }
            __syncwarp();
            if (lane == 0) mg_mbar_arrive(&empty[used % STAGES]);
        }

#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
                if (col >= pt.N) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + i * 16 + (lane >> 2) + h * 8;
                    if (row >= M) continue;
                    const float v0 = acc[i][j][2 * h] * pt.scale;
                    const float v1 = acc[i][j][2 * h + 1] * pt.scale;
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row) * pt.N + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
    }
#else
    (void)x; (void)parts; (void)M; (void)K; (void)ldx; (void)group;
    __trap();
#endif
}

namespace {

// Fast W4A16 BF16xFP4 decode kernel body (sk=1, BF16 pre-scaled weights via mul.rn.bf16x2, PDL WFIRST!).
// OUT_MODE: 0 = BF16 (multi-part), 1 = FP32 (single-part, DFlash-2 lm_head), 2 = BF16 + fused softcap (target lm_head).
// MMA4_B: when true, unswizzles native mma_fp4 B weights in registers (0 DRAM overhead, lets prefill skip swizzle!).
template <int BM, int BN, int STAGES, int OUT_MODE, bool MMA4_B = false>
__device__ __forceinline__ void w4a16_decode_body(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    void* __restrict__ out,
    float scale,
    float out_mult,
    float softcap,
    int M,
    int N,
    int npad,
    int K,
    int ldx,
    int m0,
    int n0,
    uint32_t* __restrict__ nonfinite_out = nullptr
) {
    using namespace qmm_frag;
    constexpr int GS = 64, WN = 4, THREADS = 128;
    constexpr int MT = BM / 16, NT = BN / 32;
    constexpr int ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW, SW = BN * GS / 2, SS = BN * 4;
    constexpr int STAGE = (SX + SW + SS + 127) / 128 * 128;
    constexpr int TILE_BYTES = 64 * GS / 2;
    constexpr int SCALE_TILE = 64 * 4;

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int KG = K / GS;

    auto stage = [&](int s) { return buf + s * STAGE; };
    auto load = [&](int s, int g, int what) {
        unsigned char* p = stage(s);
        if (what & 1) {
            for (int c = tid; c < BM * CHUNKS; c += THREADS) {
                const int r = c / CHUNKS, ch = c % CHUNKS;
                cp16z(p + r * ROW + swz<CHUNKS>(r, ch) * 16,
                      x + static_cast<size_t>(min(m0 + r, M - 1)) * ldx + g * GS + ch * 8,
                      m0 + r < M);
            }
        }
        if (!(what & 2)) return;
        unsigned char* pw = p + SX;
        for (int c = tid; c < SW / 16; c += THREADS) {
            const int t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            const bool in = (n0 + t * 64) < npad;
            cp16z(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + (in ? t : 0)) * KG + g) * TILE_BYTES + off * 16, in);
        }
        unsigned char* ps = pw + SW;
        for (int c = tid; c < SS / 16; c += THREADS) {
            const int t = c / (SCALE_TILE / 16), off = c % (SCALE_TILE / 16);
            const bool in = (n0 + t * 64) < npad;
            cp16z(ps + c * 16, bs + (static_cast<size_t>(n0 / 64 + (in ? t : 0)) * KG + g) * SCALE_TILE + off * 16, in);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // PDL WFIRST: stream initial weight+scale stages while preceding kernel finishes, then wait before reading x!
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) load(s, s, 2);
    }
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) load(s, s, 1);
        commit();
    }

    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) load(next % STAGES, next, 3);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const unsigned char* pw = p + SX;
        const uint8_t* ps = p + SX + SW;
        uint2 wq[NT];
        uint32_t sv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int jj = wn * NT + j;
            const int col = (jj & 7) * 8 + (lane >> 2);
            uint2 u = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
            if constexpr (MMA4_B) {
                const int lt = lane & 3;
                u.x = mma4_to_qmmf_b(u.x, lt);
                u.y = mma4_to_qmmf_b(u.y, lt);
            }
            wq[j] = u;
            const uint32_t b4 = *reinterpret_cast<const uint32_t*>(ps + (jj >> 3) * 256 + col * 4);
            const uint32_t s01 = tf_common::fp8pair_unit(b4, 0x7B807B80u);
            const uint32_t s23 = tf_common::fp8pair_unit(b4 >> 16, 0x7B807B80u);
            sv[j][0] = __byte_perm(s01, 0u, 0x1010u);
            sv[j][1] = __byte_perm(s01, 0u, 0x3232u);
            sv[j][2] = __byte_perm(s23, 0u, 0x1010u);
            sv[j][3] = __byte_perm(s23, 0u, 0x3232u);
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t b[NT][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                const uint32_t v = (kt & 1) ? (word >> 8) : word;
                const uint32_t sel = (v & 0x77u) | ((v >> 8) & 0x7700u);
                const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
                const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
                const uint32_t b0 = __byte_perm(lo, hi, 0x6240u) | ((v << 12) & 0x80008000u);
                const uint32_t b1 = __byte_perm(lo, hi, 0x7351u) | ((v << 8) & 0x80008000u);
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][0]) : "r"(b0), "r"(sv[j][kt]));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][1]) : "r"(b1), "r"(sv[j][kt]));
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a, p + r * ROW + swz<CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma(acc[i][j], a, b[j][0], b[j][1]);
            }
        }
    }
    wait<0>();

    const float inv_cap = (OUT_MODE == 2 && softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                float v0 = acc[i][j][2 * h] * scale;
                float v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (OUT_MODE == 1) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    if constexpr (OUT_MODE == 2) {
                        if (nonfinite_out != nullptr && (!isfinite(v0) || (col + 1 < N && !isfinite(v1)))) {
                            atomicOr(&nonfinite_out[row], 1u);
                        }
                        if (softcap > 0.0f) {
                            v0 = softcap * tanhf(v0 * inv_cap);
                            v1 = softcap * tanhf(v1 * inv_cap);
                        } else {
                            v0 *= out_mult;
                            v1 *= out_mult;
                        }
                    }
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
    }
}

template <int BM, int BN, int STAGES, bool MMA4_B = false>
__device__ __forceinline__ void w4a16_decode_many_impl(
    const __nv_bfloat16* __restrict__ x,
    W4A16PrefillParts parts,
    int M,
    int K,
    int ldx,
    int group
) {
    qmm_frag::grid_launch();
    const int total_N = parts.total_ct * BN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, total_N, BM, BN, group);
    const int gct = at.y / BN;
    int pi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < parts.count && gct < parts.p[p].first_ct + parts.p[p].col_tiles) { pi = p; break; }
    }
    const W4A16PrefillPart& pt = parts.p[pi];
    const int n0 = (gct - pt.first_ct) * BN;
    w4a16_decode_body<BM, BN, STAGES, 0, MMA4_B>(
        x, pt.w, pt.bs, pt.out, pt.scale, 1.0f, 0.0f, M, pt.N, pt.npad, K, ldx, at.x, n0);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many16(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<16, 64, 4, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<32, 128, 4, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_decode_many64(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<64, 128, 3, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many16_mma4(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<16, 64, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32_mma4(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<32, 128, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_decode_many64_mma4(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<64, 128, 3, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32_bn64(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<32, 64, 4, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32_bn64_mma4(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<32, 64, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many64_bn64(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<64, 64, 3, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many64_bn64_mma4(
    const __nv_bfloat16* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_impl<64, 64, 3, true>(x, parts, M, K, ldx, group); }

namespace {

// Hardware FP4->FP16 W4A16 decode kernel body (scalar weight args -> 0 bytes local stack frame, 0 spills!).
template <int BM, int BN, int STAGES, bool MMA4_B, bool SOFTCAP = false, int WN = 4>
__device__ __forceinline__ void w4a16_decode_f16_body(
    const uint16_t* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    __nv_bfloat16* __restrict__ out,
    float scale,
    int M,
    int N,
    int npad,
    int K,
    int ldx,
    int m0,
    int n0,
    float out_mult = 1.0f,
    float softcap = 0.0f,
    uint32_t* __restrict__ nonfinite_out = nullptr
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    using namespace qmm_frag;
    constexpr int GS = 64, THREADS = WN * 32;
    constexpr int MT = BM / 16, NT = (BN / WN) / 8;
    constexpr int ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW, SW = BN * GS / 2, SS = BN * 4;
    constexpr int STAGE = (SX + SW + SS + 127) / 128 * 128;
    constexpr int TILE_BYTES = 64 * GS / 2, SCALE_TILE = 64 * 4;

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int KG = K / GS;

    auto stage = [&](int s) { return buf + s * STAGE; };
    auto load = [&](int s, int g_it, int what) {
        unsigned char* p = stage(s);
        if (what & 1) {
            for (int c = tid; c < BM * CHUNKS; c += THREADS) {
                const int r = c / CHUNKS, ch = c % CHUNKS;
                cp16z(p + r * ROW + swz<CHUNKS>(r, ch) * 16,
                      x + static_cast<size_t>(min(m0 + r, M - 1)) * ldx + g_it * GS + ch * 8,
                      m0 + r < M);
            }
        }
        if (!(what & 2)) return;
        unsigned char* pw = p + SX;
        const int half_w = (BN == 32 && (n0 & 32)) ? 1024 : 0;
        const int half_s = (BN == 32 && (n0 & 32)) ? 128 : 0;
        for (int c = tid; c < SW / 16; c += THREADS) {
            const int ti = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            const bool in = (n0 + ti * 64) < npad;
            cp16z(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + (in ? ti : 0)) * KG + g_it) * TILE_BYTES + half_w + off * 16, in);
        }
        unsigned char* ps = pw + SW;
        for (int c = tid; c < SS / 16; c += THREADS) {
            const int ti = c / (SCALE_TILE / 16), off = c % (SCALE_TILE / 16);
            const bool in = (n0 + ti * 64) < npad;
            cp16z(ps + c * 16, bs + (static_cast<size_t>(n0 / 64 + (in ? ti : 0)) * KG + g_it) * SCALE_TILE + half_s + off * 16, in);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG) load(s, s, 2); }
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG) load(s, s, 1); commit(); }

    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) load(next % STAGES, next, 3);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const unsigned char* pw = p + SX;
        const uint8_t* ps = p + SX + SW;
        uint2 wq[NT];
        uint32_t sv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int jj = wn * NT + j;
            const int col = (jj & 7) * 8 + g;
            wq[j] = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
            const uint32_t b4 = *reinterpret_cast<const uint32_t*>(ps + (jj >> 3) * 256 + col * 4);
            const uint32_t s01 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(b4));
            const uint32_t s23 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(b4 >> 16));
            sv[j][0] = __byte_perm(s01, 0u, 0x1010u);
            sv[j][1] = __byte_perm(s01, 0u, 0x3232u);
            sv[j][2] = __byte_perm(s23, 0u, 0x1010u);
            sv[j][3] = __byte_perm(s23, 0u, 0x3232u);
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t b[NT][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint32_t f0, f1;
                if constexpr (MMA4_B) {
                    const uint32_t word = (kt < 2) ? wq[j].x : wq[j].y;
                    const uint32_t w0 = __shfl_sync(0xffffffffu, word, g * 4 + (kt & 1) * 2);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, word, g * 4 + (kt & 1) * 2 + 1);
                    const uint32_t b01 = __byte_perm(w0, w1, static_cast<uint32_t>(t) | (static_cast<uint32_t>(4 + t) << 4));
                    mg_cvt_e2m1x2_pair(static_cast<uint16_t>(b01), f0, f1);
                } else {
                    const uint32_t ww = (kt < 2) ? wq[j].x : wq[j].y;
                    mg_cvt_e2m1x4_qmmf(ww, kt & 1, f0, f1);
                }
                b[j][0] = mg_mul_f16x2(f0, sv[j][kt]);
                b[j][1] = mg_mul_f16x2(f1, sv[j][kt]);
            }
            const int ch = kt * 2 + (lane >> 4);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(a, p + r * ROW + swz<CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma_f16(acc[i][j], a, b[j][0], b[j][1]);
            }
        }
    }
    wait<0>();

    const float inv_cap = (SOFTCAP && softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + wn * (BN / WN) + j * 8 + t * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + i * 16 + g + h * 8;
                if (row >= M) continue;
                float v0 = acc[i][j][2 * h] * scale;
                float v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (SOFTCAP) {
                    if (nonfinite_out != nullptr && (!isfinite(v0) || (col + 1 < N && !isfinite(v1)))) {
                        atomicOr(&nonfinite_out[row], 1u);
                    }
                    if (softcap > 0.0f) {
                        v0 = softcap * tanhf(v0 * inv_cap);
                        v1 = softcap * tanhf(v1 * inv_cap);
                    } else {
                        v0 *= out_mult;
                        v1 *= out_mult;
                    }
                }
                __nv_bfloat16* dst = out + static_cast<size_t>(row) * N + col;
                if (col + 1 < N && (N & 1) == 0)
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                else {
                    dst[0] = __float2bfloat16_rn(v0);
                    if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
#else
    (void)x; (void)w; (void)bs; (void)out; (void)scale; (void)M; (void)N; (void)npad; (void)K; (void)ldx; (void)m0; (void)n0;
    (void)out_mult; (void)softcap; (void)nonfinite_out;
    __trap();
#endif
}

template <int BM, int BN, int STAGES, bool MMA4_B>
__device__ __forceinline__ void w4a16_decode_many_f16_impl(
    const uint16_t* __restrict__ x,
    W4A16PrefillParts parts,
    int M,
    int K,
    int ldx,
    int group
) {
    qmm_frag::grid_launch();
    const int total_N = parts.total_ct * BN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, total_N, BM, BN, group);
    const int gct = at.y / BN;
    int pi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < parts.count && gct < parts.p[p].first_ct + parts.p[p].col_tiles) { pi = p; break; }
    }
    const W4A16PrefillPart pt = parts.p[pi];
    const int n0 = (gct - pt.first_ct) * BN;
    w4a16_decode_f16_body<BM, BN, STAGES, MMA4_B>(
        x, pt.w, pt.bs, pt.out, pt.scale, M, pt.N, pt.npad, K, ldx, at.x, n0);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many16_f16(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<16, 64, 4, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many16_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<16, 64, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32_f16(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<32, 64, 4, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<32, 64, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_decode_many64_f16(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 3, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many64_bn32_f16(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 32, 3, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_decode_many64_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 3, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_decode_many64_s4_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 4, true>(x, parts, M, K, ldx, group); }

// BM=32 BN=128 W=8 S=4 mma4 decode (231 GB/s at M=32 mlp_gate|up & mlp_down!).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_w4a16_decode_many32_bn128_w8_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) {
    (void)group;
    qmm_frag::grid_launch();
    const int m_tiles = (M + 31) / 32;
    const int gct = static_cast<int>(blockIdx.x) / m_tiles;
    const int m0 = (static_cast<int>(blockIdx.x) % m_tiles) * 32;
    int pi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < parts.count && gct < parts.p[p].first_ct + parts.p[p].col_tiles) { pi = p; break; }
    }
    const W4A16PrefillPart pt = parts.p[pi];
    const int n0 = (gct - pt.first_ct) * 128;
    w4a16_decode_f16_body<32, 128, 4, true, false, 8>(
        x, pt.w, pt.bs, pt.out, pt.scale, M, pt.N, pt.npad, K, ldx, m0, n0);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_f32_16(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float* __restrict__ out, int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 16, 64, group);
    w4a16_decode_body<16, 64, 4, 1>(x, w, bs, out, scale, 1.0f, 0.0f, M, N, npad, K, ldx, at.x, at.y);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_f32_32(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float* __restrict__ out, int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 32, 128, group);
    w4a16_decode_body<32, 128, 4, 1>(x, w, bs, out, scale, 1.0f, 0.0f, M, N, npad, K, ldx, at.x, at.y);
}

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_decode_f32_64(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float* __restrict__ out, int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 64, 128, group);
    w4a16_decode_body<64, 128, 3, 1>(x, w, bs, out, scale, 1.0f, 0.0f, M, N, npad, K, ldx, at.x, at.y);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_head_softcap16(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 16, 64, group);
    w4a16_decode_body<16, 64, 4, 2>(x, w, bs, out, scale, out_mult, softcap, M, N, npad, K, ldx, at.x, at.y, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_head_softcap32(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 32, 128, group);
    w4a16_decode_body<32, 128, 4, 2>(x, w, bs, out, scale, out_mult, softcap, M, N, npad, K, ldx, at.x, at.y, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_head_softcap64(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 64, 128, group);
    w4a16_decode_body<64, 128, 3, 2>(x, w, bs, out, scale, out_mult, softcap, M, N, npad, K, ldx, at.x, at.y, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_head_softcap16_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 16, 64, group);
    w4a16_decode_f16_body<16, 64, 4, false, true>(x, w, bs, out, scale, M, N, npad, K, ldx, at.x, at.y, out_mult, softcap, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_head_softcap32_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 32, 64, group);
    w4a16_decode_f16_body<32, 64, 4, false, true>(x, w, bs, out, scale, M, N, npad, K, ldx, at.x, at.y, out_mult, softcap, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_head_softcap64_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 64, 64, group);
    w4a16_decode_f16_body<64, 64, 3, false, true>(x, w, bs, out, scale, M, N, npad, K, ldx, at.x, at.y, out_mult, softcap, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_w4a16_head_softcap32_bn128_w8_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    (void)group;
    qmm_frag::grid_launch();
    const int m_tiles = (M + 31) / 32;
    const int n0 = (static_cast<int>(blockIdx.x) / m_tiles) * 128;
    const int m0 = (static_cast<int>(blockIdx.x) % m_tiles) * 32;
    w4a16_decode_f16_body<32, 128, 4, false, true, 8>(x, w, bs, out, scale, M, N, npad, K, ldx, m0, n0, out_mult, softcap, nonfinite_out);
}

// GPU NEOX RoPE for DFlash-2 (head_dim=128) using precomputed inv_freq[64] on device.
// Eliminates per-round CPU alloc/trig/H2D uploads.
// Grid: (rows, heads, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) tf_mg_df2_rope(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ pos,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int heads
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    if (r >= rows || h >= heads) return;
    constexpr int D = 128;
    constexpr int HALF = 64;
    const size_t at = (static_cast<size_t>(r) * heads + h) * D;
    const float lo = __bfloat162float(x[at + i]);
    const float hi = __bfloat162float(x[at + HALF + i]);
    float s, c;
    __sincosf(static_cast<float>(pos[r]) * inv_freq[i], &s, &c);
    y[at + i] = __float2bfloat16_rn(lo * c - hi * s);
    y[at + HALF + i] = __float2bfloat16_rn(hi * c + lo * s);
}

// Vectorized DFlash-2 two-lag dynamic conv (8 elements/thread via uint4, exact BF16 intermediate rounding).
// Supports FP16 input (in_f16) and FP16 output (out_f16) to eliminate bf16->f16 conversion launches on C=2/C=4.
// Grid: ((width/8 + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_df2_conv(
    const uint16_t* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ res,
    uint16_t* __restrict__ y,
    int rows,
    int width,
    int group,
    int block,
    int branch,
    int has_res,
    int in_f16,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int vidx = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const int vw = width >> 3;
    if (vidx >= vw || r >= rows) return;

    const int ch = vidx << 3;
    const int groups = width / group;
    const int g = ch / group;

    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* b4 = reinterpret_cast<const uint4*>(base);
    uint4* y4 = reinterpret_cast<uint4*>(y);

    float x0[8], x1[8], b0[8], b1[8];
    const uint4 rx0 = x4[static_cast<size_t>(r) * vw + vidx];
    if (in_f16) unpack_f16_8(rx0, x0); else unpack_bf16_8(rx0, x0);
    unpack_bf16_8(b4[static_cast<size_t>(branch * 2) * vw + vidx], b0);
    const float d0 = __bfloat162float(dyn[static_cast<size_t>(r) * (4 * groups) + (branch * 2) * groups + g]);

    const bool has_lag1 = (r % block) != 0;
    if (has_lag1) {
        const uint4 rx1 = x4[static_cast<size_t>(r - 1) * vw + vidx];
        if (in_f16) unpack_f16_8(rx1, x1); else unpack_bf16_8(rx1, x1);
        unpack_bf16_8(b4[static_cast<size_t>(branch * 2 + 1) * vw + vidx], b1);
    }
    const float d1 = has_lag1 ? __bfloat162float(dyn[static_cast<size_t>(r) * (4 * groups) + (branch * 2 + 1) * groups + g]) : 0.0f;

    float out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float tot = __bfloat162float(__float2bfloat16_rn(b0[k] * x0[k]));
        tot = __bfloat162float(__float2bfloat16_rn(tot + __bfloat162float(__float2bfloat16_rn(d0 * x0[k]))));
        if (has_lag1) {
            tot = __bfloat162float(__float2bfloat16_rn(tot + __bfloat162float(__float2bfloat16_rn(b1[k] * x1[k]))));
            tot = __bfloat162float(__float2bfloat16_rn(tot + __bfloat162float(__float2bfloat16_rn(d1 * x1[k]))));
        }
        out[k] = tot;
    }

    if (has_res) {
        float rf[8];
        unpack_bf16_8(reinterpret_cast<const uint4*>(res)[static_cast<size_t>(r) * vw + vidx], rf);
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] += rf[k];
    }
    y4[static_cast<size_t>(r) * vw + vidx] = out_f16 ? pack_f16_8(out) : pack_bf16_8(out);
}

// Direct ring-buffer Tensor Core block attention for DFlash-2 (1..4 batched streams in one launch).
// Reads row-major Q [rows, H, 128], row-major KB/VB [rows, HK, 128], and ring KV [cap, HK, 128] directly
// without any head-major gather copy!
// Grid: (streams, HK, 1), Block: (32 * (H / HK), 1, 1), Dynamic shared: 2 * 32 * 16 * 16 bytes.
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_ring_attn(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const long long* __restrict__ table,
    const int* __restrict__ lens,
    const int* __restrict__ begins,
    __nv_bfloat16* __restrict__ out,
    float scale,
    int window,
    int cap,
    int h,
    int hk,
    int L,
    int causal,
    int out_f16
) {
    using namespace attn_fold;
    extern __shared__ uint4 smem[];
    uint4* ks = smem;
    uint4* vs = ks + KT * C;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g8 = lane / 4, qd = lane % 4;
    const int j = blockIdx.x, g = blockIdx.y, G = h / hk;
    const int head = g * G + warp;
    const int s = lens[j];
    const int b0 = begins[j];
    const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(table[2 * j]);
    const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(table[2 * j + 1]);
    const int64_t kvw = static_cast<int64_t>(hk) * D;
    const int64_t qw = static_cast<int64_t>(h) * D;

    uint32_t qa[K16][4];
    {
        const int r0 = g8, r1 = g8 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(j * L + min(r0, L - 1)) * qw + static_cast<int64_t>(head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(j * L + min(r1, L - 1)) * qw + static_cast<int64_t>(head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < L ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < L ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < L ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < L ? q1[8 * k + qd + 4] : 0u;
        }
    }

    Fold f;
    const int lo = max(0, s - window);
    const auto vis = [&](int r, int key) { return r < L && key < s && s + r - key <= window; };
    const int e0 = lo / KT * KT;

    for (int k0 = e0; k0 < s; k0 += KT) {
        for (int i = threadIdx.x; i < KT * C; i += blockDim.x) {
            const int key = k0 + i / C;
            const bool in = key < s;
            int rrow = b0 + (in ? key : 0);
            if (rrow >= cap) rrow -= cap;
            const int64_t at = static_cast<int64_t>(rrow) * kvw + static_cast<int64_t>(g) * D + (i % C) * 8;
            cp16z(ks + sw(i / C, i % C), kc + at, in);
            cp16z(vs + sw(i / C, i % C), vc + at, in);
        }
        commit();
        cp_wait<0>();
        __syncthreads();
        f.tile(qa, ks, vs, scale, lane, k0, vis);
        __syncthreads();
    }

    for (int i = threadIdx.x; i < KT * C; i += blockDim.x) {
        const int c = i / C;
        const bool in = c < L;
        const int64_t at = static_cast<int64_t>(j * L + (in ? c : 0)) * kvw + static_cast<int64_t>(g) * D + (i % C) * 8;
        cp16z(ks + sw(c, i % C), kb + at, in);
        cp16z(vs + sw(c, i % C), vb + at, in);
    }
    commit();
    cp_wait<0>();
    __syncthreads();
    const auto own = [&](int r, int c) { return r < L && c < L && (!causal || c <= r); };
    f.tile(qa, ks, vs, scale, lane, 0, own);

    if (g8 < L)
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const float o0 = __fdiv_rn(f.o[i][0], f.l0);
            const float o1 = __fdiv_rn(f.o[i][1], f.l0);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(j * L + g8) * qw + static_cast<int64_t>(head) * D + 8 * i + 2 * qd) =
                out_f16 ? pack_f16_2(o0, o1) : pack(o0, o1);
        }
    if (g8 + 8 < L)
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const float o2 = __fdiv_rn(f.o[i][2], f.l1);
            const float o3 = __fdiv_rn(f.o[i][3], f.l1);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(j * L + g8 + 8) * qw + static_cast<int64_t>(head) * D + 8 * i + 2 * qd) =
                out_f16 ? pack_f16_2(o2, o3) : pack(o2, o3);
        }
}

// Fused DFlash-2 top-k + MuseGlimmer softcap directly from FP32 lm_head outputs!
// Since softcap * tanh(x * out_mult / softcap) is strictly monotonic, top-k is found on raw FP32 logits
// (vectorized float4 scan) and tanh softcap + bf16 rounding is applied only to the k winners.
// If block_stride > 0 (batched multi-stream), blockIdx.x indexes output row r_out in [0, streams * (block_stride - 1))
// and skips each stream's anchor row (in_row = (r_out / (block_stride - 1)) * block_stride + 1 + (r_out % (block_stride - 1))).
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_softcap_topk16(
    const float* __restrict__ logits_f32,
    int out_rows,
    int vocab,
    int k_want,
    int block_stride,
    float out_mult,
    float softcap,
    float* __restrict__ vals,
    uint32_t* __restrict__ ids
) {
    constexpr int TOPK = 16;
    __shared__ float hv[256];
    __shared__ uint32_t hi[256];
    __shared__ int ht[256];
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int r_in = (block_stride > 1)
        ? ((r_out / (block_stride - 1)) * block_stride + 1 + (r_out % (block_stride - 1)))
        : r_out;
    const float* x = logits_f32 + static_cast<size_t>(r_in) * vocab;

    if (t == 0) nonfinite = 0;
    __syncthreads();

    float v[TOPK];
    uint32_t id[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        v[k] = -CUDART_INF_F;
        id[k] = 0x7fffffffu;
    }

    auto insert = [&](float score, uint32_t tok) {
        if (!isfinite(score)) {
            nonfinite = 1;
            return;
        }
        if (score < v[TOPK - 1] || (score == v[TOPK - 1] && tok >= id[TOPK - 1])) return;
        int k = TOPK - 1;
        while (k > 0 && (score > v[k - 1] || (score == v[k - 1] && tok < id[k - 1]))) {
            v[k] = v[k - 1];
            id[k] = id[k - 1];
            --k;
        }
        v[k] = score;
        id[k] = tok;
    };

    const int v4 = vocab >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = t; i < v4; i += 256) {
        const float4 q = x4[i];
        const uint32_t base = static_cast<uint32_t>(i << 2);
        insert(q.x, base + 0);
        insert(q.y, base + 1);
        insert(q.z, base + 2);
        insert(q.w, base + 3);
    }
    for (int tok = (v4 << 2) + t; tok < vocab; tok += 256) {
        insert(x[tok], static_cast<uint32_t>(tok));
    }

    __syncthreads();
    if (nonfinite) {
        if (t < k_want) {
            vals[static_cast<size_t>(r_out) * k_want + t] = -CUDART_INF_F;
            ids[static_cast<size_t>(r_out) * k_want + t] = 0xffffffffu;
        }
        return;
    }

    const float inv_cap = (softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
    int ptr = 0;
    for (int pick = 0; pick < k_want; ++pick) {
        hv[t] = (ptr < TOPK) ? v[ptr] : -CUDART_INF_F;
        hi[t] = (ptr < TOPK) ? id[ptr] : 0x7fffffffu;
        ht[t] = t;
        __syncthreads();
#pragma unroll
        for (int o = 128; o > 0; o >>= 1) {
            if (t < o && (hv[t + o] > hv[t] || (hv[t + o] == hv[t] && hi[t + o] < hi[t]))) {
                hv[t] = hv[t + o];
                hi[t] = hi[t + o];
                ht[t] = ht[t + o];
            }
            __syncthreads();
        }
        if (t == 0) {
            const float sc = (softcap > 0.0f) ? (softcap * tanhf(hv[0] * inv_cap)) : (hv[0] * out_mult);
            vals[static_cast<size_t>(r_out) * k_want + pick] = sc;
            ids[static_cast<size_t>(r_out) * k_want + pick] = hi[0];
        }
        const int won = ht[0];
        __syncthreads();
        if (t == won) ++ptr;
    }
}

// Paged Tree Verification Attention (GQA=16, head_dim=128) for BOTH SWA (window > 0) and Global (window == 0).
// Handles single-stream or batched multi-stream trees/chains over AttnSegs.
// Prefix keys [k_start, base_pos) are split across z_chunks; chunk cid==0 also attends to tree-internal
// ancestor keys j in [0, 16) where ((anc_mask[rq] >> j) & 1) != 0, read directly from kv_buf!
// Grid: (rows, kv_heads, z_chunks), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) tf_mg_tree_attn_chunk(
    AttnSegs sg,
    const __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ kv_buf,
    const int* __restrict__ pos_buf,
    const uint32_t* __restrict__ anc_mask,
    __nv_bfloat16* __restrict__ out_buf,
    float* __restrict__ po,
    float* __restrict__ pm,
    float* __restrict__ pl,
    int H,
    int HK,
    int window,
    int z_chunks,
    float scale
) {
    constexpr int D = 128;
    constexpr int TK = 32;
    __shared__ __nv_bfloat16 sm_k[TK * D];
    __shared__ __nv_bfloat16 sm_v[TK * D];

    const int rq = blockIdx.x;
    const int kvh = blockIdx.y;
    const int cid = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = H / HK;
    const int qh = kvh * group + warp;

    const int seg = seg_of(sg, rq);
    const int base_pos = sg.META[seg][0];
    const int q_pos = pos_buf[rq];
    const int k_start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    const int k_end = base_pos;
    const int total_k = (k_end > k_start) ? (k_end - k_start) : 0;

    const int per_c = (total_k + z_chunks - 1) / z_chunks;
    const int c_lo = k_start + cid * per_c;
    const int c_hi = (c_lo + per_c < k_end) ? (c_lo + per_c) : k_end;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (warp < group) {
        const __nv_bfloat16* qp = q_buf + (static_cast<int64_t>(rq) * H + qh) * D;
        q0 = __bfloat162float(qp[lane]);
        q1 = __bfloat162float(qp[lane + 32]);
        q2 = __bfloat162float(qp[lane + 64]);
        q3 = __bfloat162float(qp[lane + 96]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;

    const int kvw = HK * D;
    const __nv_bfloat16* KC = sg.KC[seg];
    const __nv_bfloat16* VC = sg.VC[seg];
    const int* PT = sg.PT[seg];
    const int64_t PS = sg.PS;

    const int load_row = threadIdx.x >> 4;
    const int load_col8 = (threadIdx.x & 15) * 8;

    // 1. Prefix KV [c_lo, c_hi) in paged arena (strictly before base_pos -> ancestors of all tree nodes).
    for (int t0 = c_lo; t0 < c_hi; t0 += TK) {
        const int tk = (t0 + TK <= c_hi) ? TK : (c_hi - t0);
        if (load_row < tk) {
            const int64_t k_pos = static_cast<int64_t>(t0 + load_row);
            const int64_t base = key_at(PT, PS, k_pos, kvw) + kvh * D + load_col8;
            *reinterpret_cast<uint4*>(&sm_k[load_row * D + load_col8]) =
                *reinterpret_cast<const uint4*>(KC + base);
            *reinterpret_cast<uint4*>(&sm_v[load_row * D + load_col8]) =
                *reinterpret_cast<const uint4*>(VC + base);
        }
        __syncthreads();

        if (warp < group) {
            for (int t = 0; t < tk; ++t) {
                const __nv_bfloat16* kp = sm_k + t * D;
                float dot = q0 * __bfloat162float(kp[lane])
                          + q1 * __bfloat162float(kp[lane + 32])
                          + q2 * __bfloat162float(kp[lane + 64])
                          + q3 * __bfloat162float(kp[lane + 96]);
                dot = warp_sum32(dot) * scale;

                const float m_new = fmaxf(m, dot);
                const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
                const float beta = expf(dot - m_new);
                l = l * alpha + beta;

                const __nv_bfloat16* vp = sm_v + t * D;
                o0 = o0 * alpha + beta * __bfloat162float(vp[lane]);
                o1 = o1 * alpha + beta * __bfloat162float(vp[lane + 32]);
                o2 = o2 * alpha + beta * __bfloat162float(vp[lane + 64]);
                o3 = o3 * alpha + beta * __bfloat162float(vp[lane + 96]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    // 2. Tree-internal ancestor keys (chunk cid == 0 only, <= 16 active ancestor rows from kv_buf).
    if (cid == 0) {
        const uint32_t mask = anc_mask[rq];
        int anc_idx[16];
        int cnt = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((mask >> j) & 1u) anc_idx[cnt++] = sg.ROW0[seg] + j;
        }
        if (load_row < cnt) {
            const int64_t r_kv = static_cast<int64_t>(anc_idx[load_row]);
            const __nv_bfloat16* kv_row = kv_buf + r_kv * (2 * kvw);
            *reinterpret_cast<uint4*>(&sm_k[load_row * D + load_col8]) =
                *reinterpret_cast<const uint4*>(kv_row + kvh * D + load_col8);
            *reinterpret_cast<uint4*>(&sm_v[load_row * D + load_col8]) =
                *reinterpret_cast<const uint4*>(kv_row + kvw + kvh * D + load_col8);
        }
        __syncthreads();

        if (warp < group) {
            for (int t = 0; t < cnt; ++t) {
                const __nv_bfloat16* kp = sm_k + t * D;
                float dot = q0 * __bfloat162float(kp[lane])
                          + q1 * __bfloat162float(kp[lane + 32])
                          + q2 * __bfloat162float(kp[lane + 64])
                          + q3 * __bfloat162float(kp[lane + 96]);
                dot = warp_sum32(dot) * scale;

                const float m_new = fmaxf(m, dot);
                const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
                const float beta = expf(dot - m_new);
                l = l * alpha + beta;

                const __nv_bfloat16* vp = sm_v + t * D;
                o0 = o0 * alpha + beta * __bfloat162float(vp[lane]);
                o1 = o1 * alpha + beta * __bfloat162float(vp[lane + 32]);
                o2 = o2 * alpha + beta * __bfloat162float(vp[lane + 64]);
                o3 = o3 * alpha + beta * __bfloat162float(vp[lane + 96]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (warp >= group) return;

    if (z_chunks == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16* op = out_buf + (static_cast<int64_t>(rq) * H + qh) * D;
        op[lane]      = __float2bfloat16_rn(o0 * inv_l);
        op[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
        op[lane + 64] = __float2bfloat16_rn(o2 * inv_l);
        op[lane + 96] = __float2bfloat16_rn(o3 * inv_l);
    } else {
        const int64_t pidx = (static_cast<int64_t>(rq) * H + qh) * z_chunks + cid;
        float* op = po + pidx * D;
        op[lane]      = o0;
        op[lane + 32] = o1;
        op[lane + 64] = o2;
        op[lane + 96] = o3;
        if (lane == 0) {
            pm[pidx] = m;
            pl[pidx] = l;
        }
    }
}

struct CompactPath {
    int rows[16];
};

// In-place paged KV compaction for accepted non-prefix tree paths across all layers in one launch.
// path.rows[0..path_len) is strictly increasing with path.rows[0] == 0, so copying j = 1..path_len-1
// in ascending order (src = base_pos + path.rows[j] -> dst = base_pos + j) has zero RAW hazard!
// Grid: (layers, 1, 1), Block: (64, 1, 1) (32 threads for K, 32 threads for V; kvw=256 bf16 = 32 uint4).
extern "C" __global__ void __launch_bounds__(64) tf_mg_compact_kv(
    __nv_bfloat16* __restrict__ arena,
    const int* __restrict__ PT,
    int64_t PS,
    int kvw,
    int base_pos,
    int path_len,
    CompactPath path
) {
    const int layer = blockIdx.x;
    const int tid = threadIdx.x;
    const int is_v = tid >> 5;
    const int col8 = (tid & 31) * 8;
    if (col8 >= kvw) return;

    __nv_bfloat16* cache = arena + static_cast<int64_t>(2 * layer + is_v) * PAGE * kvw;
    for (int j = 1; j < path_len; ++j) {
        const int src_row = path.rows[j];
        if (src_row != j) {
            const int64_t src_off = key_at(PT, PS, static_cast<int64_t>(base_pos + src_row), kvw) + col8;
            const int64_t dst_off = key_at(PT, PS, static_cast<int64_t>(base_pos + j), kvw) + col8;
            const uint4 v = *reinterpret_cast<const uint4*>(cache + src_off);
            *reinterpret_cast<uint4*>(cache + dst_off) = v;
        }
        __syncthreads();
    }
}

struct TreeTileMap {
    uint8_t seg[32];
    uint8_t q0[32];
    uint8_t len[32];
    uint8_t seg_len[32];
};

// Tensor Core Shared-KV Multi-Query Paged Attention (GQA=16, head_dim=128) for BOTH Tree Verify (SWA/Global, up to 64 rows/chain!)
// and Multi-Row SWA/Global Decode (rows >= 2). Processes up to 16 queries per CTA using mma.sync.aligned.m16n8k16
// (attn_fold.cuh), loading each paged KV tile ONCE for all 16 queries (~15-24x faster than scalar!).
// Grid: (n_tiles, HK * 2, z_chunks), Block: (256, 1, 1), Dynamic shared: 2 * 32 * 16 * 16 bytes (16 KiB).
extern "C" __global__ void __launch_bounds__(256) tf_mg_tree_attn_tc(
    AttnSegs sg,
    TreeTileMap tm,
    const __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ kv_buf,
    const int* __restrict__ pos_buf,
    const uint64_t* __restrict__ anc_mask,
    __nv_bfloat16* __restrict__ out_buf,
    const __nv_bfloat16* __restrict__ gate_buf,
    float* __restrict__ po,
    float* __restrict__ pm,
    float* __restrict__ pl,
    int H,
    int HK,
    int window,
    int z_chunks,
    float scale,
    int out_f16,
    int kv_fp8
) {
    using namespace attn_fold;
    qmm_frag::grid_launch();
    extern __shared__ uint4 smem[];
    uint4* ks = smem;
    uint4* vs = ks + KT * C;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g8 = lane >> 2;
    const int qd = lane & 3;

    const int tile = blockIdx.x;
    const int seg = static_cast<int>(tm.seg[tile]);
    const int q0 = static_cast<int>(tm.q0[tile]);
    const int L = static_cast<int>(tm.len[tile]);
    const int seg_len = static_cast<int>(tm.seg_len[tile]);
    const int seg_row0 = sg.ROW0[seg];

    const int kvh = blockIdx.y >> 1;
    const int hhalf = blockIdx.y & 1;
    const int group = H / HK;
    const int head = kvh * group + hhalf * 8 + warp;
    const int cid = blockIdx.z;

    const int base_pos = sg.META[seg][0];
    const int tile_k_start = (window > 0 && base_pos + 1 > window) ? (base_pos + 1 - window) : 0;
    const int k_end = base_pos;
    const int total_k = (k_end > tile_k_start) ? (k_end - tile_k_start) : 0;
    const int raw_per_c = (total_k > 0) ? ((((total_k + z_chunks - 1) / z_chunks) + KT - 1) / KT * KT) : 0;
    const int per_c = (raw_per_c > 0 && raw_per_c < 256) ? 256 : raw_per_c;
    const int c_lo = tile_k_start + cid * per_c;
    const int c_hi = (c_lo < k_end) ? min(c_lo + per_c, k_end) : c_lo;

    const int r0 = g8, r1 = g8 + 8;
    // Fast early exit for empty z-chunks on short contexts (skips qa loads & 512B po writes!).
    if (cid > 0 && c_lo >= c_hi) {
        if (qd == 0) {
            if (r0 < L) {
                const int64_t pidx = (static_cast<int64_t>(q0 + r0) * H + head) * z_chunks + cid;
                pm[pidx] = -CUDART_INF_F;
                pl[pidx] = 0.0f;
            }
            if (r1 < L) {
                const int64_t pidx = (static_cast<int64_t>(q0 + r1) * H + head) * z_chunks + cid;
                pm[pidx] = -CUDART_INF_F;
                pl[pidx] = 0.0f;
            }
        }
        return;
    }
    const int lo0 = (window > 0 && r0 < L) ? (pos_buf[q0 + r0] + 1 - window) : 0;
    const int lo1 = (window > 0 && r1 < L) ? (pos_buf[q0 + r1] + 1 - window) : 0;
    const uint64_t anc0 = (anc_mask != nullptr && r0 < L) ? anc_mask[q0 + r0] : 0ULL;
    const uint64_t anc1 = (anc_mask != nullptr && r1 < L) ? anc_mask[q0 + r1] : 0ULL;
    const int local_q0 = q0 - seg_row0;

    const int64_t kvw = static_cast<int64_t>(HK) * D;
    const int64_t qw = static_cast<int64_t>(H) * D;
    const __nv_bfloat16* KC = sg.KC[seg];
    const __nv_bfloat16* VC = sg.VC[seg];
    const int* PT = sg.PT[seg];
    const int64_t PS = sg.PS;

    uint32_t qa[K16][4];
    {
        const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(q_buf + static_cast<int64_t>(q0 + min(r0, L - 1)) * qw + static_cast<int64_t>(head) * D);
        const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(q_buf + static_cast<int64_t>(q0 + min(r1, L - 1)) * qw + static_cast<int64_t>(head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < L ? qp0[8 * k + qd] : 0u;
            qa[k][1] = r1 < L ? qp1[8 * k + qd] : 0u;
            qa[k][2] = r0 < L ? qp0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < L ? qp1[8 * k + qd + 4] : 0u;
        }
    }

    Fold f;

    // 1. Prefix KV [c_lo, c_hi) from paged arena (strictly before base_pos -> valid ancestors of all tree nodes).
    const int kv_stride = kv_fp8 ? (HK * 68) : static_cast<int>(kvw);
    const auto vis_prefix = [&](int r, int key) {
        return r < L && key < c_hi && (window == 0 || key >= (r < 8 ? lo0 : lo1));
    };
    for (int k0 = c_lo; k0 < c_hi; k0 += KT) {
        if (kv_fp8) {
            for (int i = threadIdx.x; i < KT * C; i += 256) {
                const int r = i / C, c = i % C;
                const int key = k0 + r;
                if (key < c_hi) {
                    const int64_t row_off = key_at(PT, PS, static_cast<int64_t>(key), kv_stride);
                    const uint8_t* krow = reinterpret_cast<const uint8_t*>(KC + row_off);
                    const uint8_t* vrow = reinterpret_cast<const uint8_t*>(VC + row_off);
                    const int sc_idx = kvh * 4 + (c >> 2);
                    ks[sw(r, c)] = mg_dequant_fp8_8_to_bf16_u4(krow + static_cast<int64_t>(kvh) * D + c * 8, reinterpret_cast<const __half*>(krow + HK * D)[sc_idx]);
                    vs[sw(r, c)] = mg_dequant_fp8_8_to_bf16_u4(vrow + static_cast<int64_t>(kvh) * D + c * 8, reinterpret_cast<const __half*>(vrow + HK * D)[sc_idx]);
                } else {
                    ks[sw(r, c)] = make_uint4(0u, 0u, 0u, 0u);
                    vs[sw(r, c)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int i = threadIdx.x; i < KT * C; i += 256) {
                const int key = k0 + i / C;
                const bool in = key < c_hi;
                const int64_t k_pos = static_cast<int64_t>(in ? key : 0);
                const int64_t at = key_at(PT, PS, k_pos, static_cast<int>(kvw)) + static_cast<int64_t>(kvh) * D + (i % C) * 8;
                cp16z(ks + sw(i / C, i % C), KC + at, in);
                cp16z(vs + sw(i / C, i % C), VC + at, in);
            }
            commit();
            cp_wait<0>();
        }
        __syncthreads();
        f.tile(qa, ks, vs, scale, lane, k0, vis_prefix);
        __syncthreads();
    }

    // 2. Segment-internal keys [0, seg_len <= 64) from kv_buf in KT=32 tiles (chunk cid == 0 only!).
    if (cid == 0) {
        for (int s0 = 0; s0 < seg_len; s0 += KT) {
            for (int i = threadIdx.x; i < KT * C; i += 256) {
                const int c = s0 + (i / C);
                const bool in = c < seg_len;
                const int64_t r_kv = static_cast<int64_t>(seg_row0 + (in ? c : 0));
                const __nv_bfloat16* kv_row = kv_buf + r_kv * (2 * kvw);
                cp16z(ks + sw(i / C, i % C), kv_row + static_cast<int64_t>(kvh) * D + (i % C) * 8, in);
                cp16z(vs + sw(i / C, i % C), kv_row + kvw + static_cast<int64_t>(kvh) * D + (i % C) * 8, in);
            }
            commit();
            cp_wait<0>();
            __syncthreads();
            if (anc_mask != nullptr) {
                const auto vis_tree = [&](int r, int c) {
                    return r < L && c < seg_len && ((((r < 8 ? anc0 : anc1) >> c) & 1ULL) != 0);
                };
                f.tile(qa, ks, vs, scale, lane, s0, vis_tree);
            } else {
                const auto vis_causal = [&](int r, int c) {
                    return r < L && c < seg_len && c <= (local_q0 + r);
                };
                f.tile(qa, ks, vs, scale, lane, s0, vis_causal);
            }
            if (s0 + KT < seg_len) __syncthreads();
        }
    }

    if (z_chunks == 1) {
        if (r0 < L) {
            const float inv0 = (f.l0 > 0.0f) ? (1.0f / f.l0) : 0.0f;
            const int64_t off0 = static_cast<int64_t>(q0 + r0) * qw + static_cast<int64_t>(head) * D;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                const int d = 8 * i + 2 * qd;
                float v0 = f.o[i][0] * inv0, v1 = f.o[i][1] * inv0;
                if (gate_buf != nullptr) {
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate_buf + off0 + d));
                    v0 *= 1.0f / (1.0f + __expf(-gf.x));
                    v1 *= 1.0f / (1.0f + __expf(-gf.y));
                }
                *reinterpret_cast<uint32_t*>(out_buf + off0 + d) = out_f16 ? pack_f16_2(v0, v1) : pack(v0, v1);
            }
        }
        if (r1 < L) {
            const float inv1 = (f.l1 > 0.0f) ? (1.0f / f.l1) : 0.0f;
            const int64_t off1 = static_cast<int64_t>(q0 + r1) * qw + static_cast<int64_t>(head) * D;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                const int d = 8 * i + 2 * qd;
                float v2 = f.o[i][2] * inv1, v3 = f.o[i][3] * inv1;
                if (gate_buf != nullptr) {
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate_buf + off1 + d));
                    v2 *= 1.0f / (1.0f + __expf(-gf.x));
                    v3 *= 1.0f / (1.0f + __expf(-gf.y));
                }
                *reinterpret_cast<uint32_t*>(out_buf + off1 + d) = out_f16 ? pack_f16_2(v2, v3) : pack(v2, v3);
            }
        }
    } else {
        if (r0 < L) {
            const int64_t pidx = (static_cast<int64_t>(q0 + r0) * H + head) * z_chunks + cid;
            float* op = po + pidx * D;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                op[8 * i + 2 * qd] = f.o[i][0];
                op[8 * i + 2 * qd + 1] = f.o[i][1];
            }
            if (qd == 0) {
                pm[pidx] = f.m0;
                pl[pidx] = f.l0;
            }
        }
        if (r1 < L) {
            const int64_t pidx = (static_cast<int64_t>(q0 + r1) * H + head) * z_chunks + cid;
            float* op = po + pidx * D;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                op[8 * i + 2 * qd] = f.o[i][2];
                op[8 * i + 2 * qd + 1] = f.o[i][3];
            }
            if (qd == 0) {
                pm[pidx] = f.m1;
                pl[pidx] = f.l1;
            }
        }
    }
}

// Fast 2-stage split-V exact top-k (k_want <= 64) for DFlash-2 FP32 lm_head logits!
// Stage 1: Single-pass dynamic-threshold shared-buffer exact top-k (zero local memory spills, ~5-9x faster!).
// Grid: (out_rows, n_splits, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_topk_split(
    const float* __restrict__ logits_f32,
    int out_rows,
    int vocab,
    int k_want,
    int block_stride,
    float* __restrict__ split_vals,
    uint32_t* __restrict__ split_ids
) {
    __shared__ float bv[512];
    __shared__ uint32_t bi[512];
    __shared__ int bn;
    __shared__ float sm_cut;
    __shared__ uint32_t sm_id_cut;
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int sp = blockIdx.y;
    const int n_splits = gridDim.y;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int r_in = (block_stride > 1)
        ? ((r_out / (block_stride - 1)) * block_stride + 1 + (r_out % (block_stride - 1)))
        : r_out;
    const float* x = logits_f32 + static_cast<size_t>(r_in) * vocab;

    const int v4_total = vocab >> 2;
    const int v4_per = (v4_total + n_splits - 1) / n_splits;
    const int v4_lo = sp * v4_per;
    const int v4_hi = min(v4_lo + v4_per, v4_total);

    if (t == 0) {
        bn = 0;
        sm_cut = -CUDART_INF_F;
        sm_id_cut = 0x7fffffffu;
        nonfinite = 0;
    }
    __syncthreads();

    auto compact = [&]() {
        int cur = bn;
        if (cur > 512) cur = 512;
        if (t >= cur) { bv[t] = -CUDART_INF_F; bi[t] = 0x7fffffffu; }
        if (t + 256 >= cur) { bv[t + 256] = -CUDART_INF_F; bi[t + 256] = 0x7fffffffu; }
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = (pass == 0) ? t : (t + 256);
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool desc = ((i & k) == 0);
                        const float va = bv[i], vb = bv[ixj];
                        const uint32_t ia = bi[i], ib = bi[ixj];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (desc ? !a_better : a_better) {
                            bv[i] = vb; bi[i] = ib;
                            bv[ixj] = va; bi[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (t == 0) {
            bn = min(cur, k_want);
            if (cur >= k_want) {
                sm_cut = bv[k_want - 1];
                sm_id_cut = bi[k_want - 1];
            }
        }
        __syncthreads();
    };

    const int seed_end = min(v4_lo + 64, v4_hi);
    {
        const int idx = v4_lo * 4 + t;
        const int end = seed_end * 4;
        if (idx < end) {
            const float val = x[idx];
            if (!isfinite(val)) nonfinite = 1;
            bv[t] = val;
            bi[t] = static_cast<uint32_t>(idx);
        } else {
            bv[t] = -CUDART_INF_F;
            bi[t] = 0x7fffffffu;
        }
        if (t == 0) bn = min(256, max(0, end - v4_lo * 4));
        __syncthreads();
        compact();
    }

    float reg_cut = sm_cut;
    uint32_t reg_id_cut = sm_id_cut;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto push = [&](float v, uint32_t id) {
        if (!isfinite(v)) { nonfinite = 1; return; }
        if (v > reg_cut || (v == reg_cut && id < reg_id_cut)) {
            const int pos = atomicAdd(&bn, 1);
            if (pos < 512) { bv[pos] = v; bi[pos] = id; }
        }
    };

    for (int base = seed_end; base < v4_hi; base += 256) {
        const int i = base + t;
        float4 q;
        const bool valid = (i < v4_hi);
        if (valid) q = x4[i];
        const uint32_t b0 = static_cast<uint32_t>(i << 2);
        bool any = false;
        if (valid) {
            if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w)) nonfinite = 1;
            any = (q.x >= reg_cut) || (q.y >= reg_cut) || (q.z >= reg_cut) || (q.w >= reg_cut);
        }
        if (__syncthreads_or(any)) {
            if (valid) push(q.x, b0 + 0);
            __syncthreads(); if (bn >= 256) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
            if (valid) push(q.y, b0 + 1);
            __syncthreads(); if (bn >= 256) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
            if (valid) push(q.z, b0 + 2);
            __syncthreads(); if (bn >= 256) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
            if (valid) push(q.w, b0 + 3);
            __syncthreads(); if (bn >= 256) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
        }
    }
    if (sp == n_splits - 1) {
        const int tok = (v4_total << 2) + t;
        if (tok < vocab) push(x[tok], static_cast<uint32_t>(tok));
        __syncthreads();
    }
    compact();

    const size_t dst_off = static_cast<size_t>(r_out * n_splits + sp) * k_want;
    if (nonfinite) {
        if (t < k_want) {
            split_vals[dst_off + t] = -CUDART_INF_F;
            split_ids[dst_off + t] = 0xffffffffu;
        }
    } else if (t < k_want) {
        split_vals[dst_off + t] = bv[t];
        split_ids[dst_off + t] = bi[t];
    }
}

// Stage 2: Merge 4 split top-k lists (<= 256 items) into final top-k with out_mult / optional softcap.
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_topk_merge(
    const float* __restrict__ split_vals,
    const uint32_t* __restrict__ split_ids,
    int out_rows,
    int k_want,
    int n_splits,
    float out_mult,
    float softcap,
    float* __restrict__ vals,
    uint32_t* __restrict__ ids
) {
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int total = n_splits * k_want;
    if (t == 0) nonfinite = 0;
    __syncthreads();

    if (t < total) {
        const size_t src = static_cast<size_t>(r_out) * total + t;
        const float v = split_vals[src];
        const uint32_t id = split_ids[src];
        if (id == 0xffffffffu || !isfinite(v)) nonfinite = 1;
        sv[t] = v;
        si[t] = id;
    } else {
        sv[t] = -CUDART_INF_F;
        si[t] = 0x7fffffffu;
    }
    __syncthreads();

    if (nonfinite) {
        if (t < k_want) {
            vals[static_cast<size_t>(r_out) * k_want + t] = -CUDART_INF_F;
            ids[static_cast<size_t>(r_out) * k_want + t] = 0xffffffffu;
        }
        return;
    }

    // Parallel bitonic sort over 256 items (descending score, tie-break ascending token id).
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = t ^ j;
            if (ixj > t) {
                const bool want_desc = ((t & k) == 0);
                const float va = sv[t], vb = sv[ixj];
                const uint32_t ia = si[t], ib = si[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (want_desc ? !a_better : a_better) {
                    sv[t] = vb; si[t] = ib;
                    sv[ixj] = va; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (t < k_want) {
        const float inv_cap = (softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
        const float sc = (softcap > 0.0f) ? (softcap * tanhf(sv[t] * inv_cap)) : (sv[t] * out_mult);
        vals[static_cast<size_t>(r_out) * k_want + t] = sc;
        ids[static_cast<size_t>(r_out) * k_want + t] = si[t];
    }
}

namespace {

__device__ __forceinline__ uint64_t df2_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float df2_race_uniform(uint64_t seed, uint32_t pos, uint32_t id) {
    const uint64_t h = df2_mix64(seed + 0x9E3779B97F4A7C15ULL);
    const uint64_t kb = df2_mix64(h ^ (static_cast<uint64_t>(pos) * 0xD1B54A32D192ED03ULL));
    const uint64_t x = df2_mix64(kb ^ static_cast<uint64_t>(id));
    const float u = (static_cast<float>(static_cast<uint32_t>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    const float below_one = __uint_as_float(0x3F7FFFFFu);
    return (u < below_one) ? u : below_one;
}

}  // namespace

struct SelectStreamParam {
    uint64_t first_pos;
    uint64_t seed;
    uint32_t anchor;
    uint32_t nodes;
    uint32_t children;
    uint32_t top_k;
    uint32_t is_sampled;
    uint32_t use_tree;
    float temperature;
    float top_p;
    float min_p;
    float tau;
    float edge_w;
    float noise_w;
    float top_p_slack;
    float edge_w0;
    float tau_slope;
    float soft_p;
    float depth_decay;
    float noise_slope;
    float chance_scale;
};

struct SelectTreeOut {
    uint32_t count;
    uint32_t tokens[64];
    int32_t parents[64];
    float chances[64];
};

// Parallel pre-gather of succ_cb AND pred_cb rows for all (stream, depth, cand) + stream anchor into L2-hot buffers!
// Eliminates 63x serial random DRAM gathers from 103 MiB succ_cb and 103 MiB pred_cb inside tf_mg_df2_select_tree (100% bit-exact!).
// Grid: (depth * 4, n_streams, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_gather_succ(
    const uint32_t* __restrict__ cands_all,
    const __nv_bfloat16* __restrict__ succ_cb,
    const __nv_bfloat16* __restrict__ pred_cb,
    const SelectStreamParam* __restrict__ params,
    __nv_bfloat16* __restrict__ succ_gathered,
    __nv_bfloat16* __restrict__ pred_gathered,
    __nv_bfloat16* __restrict__ pred_anchors,
    int depth,
    int topk,
    int vocab
) {
    constexpr int RANK = 256;
    const int d = blockIdx.x >> 2;
    const int sub = blockIdx.x & 3;
    const int s = blockIdx.y;
    if (d >= depth) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (d == 0 && sub == 0 && warp == 0) {
        const uint32_t anc = params[s].anchor;
        if (anc < static_cast<uint32_t>(vocab)) {
            const uint4* src = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(anc) * RANK);
            uint4* dst = reinterpret_cast<uint4*>(pred_anchors + static_cast<size_t>(s) * RANK);
            dst[lane] = src[lane];
        }
    }
    const int c_lo = sub * 16;
    const int c_hi = min(c_lo + 16, topk);
    const size_t base_row = static_cast<size_t>(s * depth + d) * topk;
    for (int c = c_lo + warp; c < c_hi; c += 8) {
        const uint32_t tok = cands_all[base_row + c];
        if (tok >= static_cast<uint32_t>(vocab)) continue;
        const uint4* ssrc = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(tok) * RANK);
        uint4* sdst = reinterpret_cast<uint4*>(succ_gathered + (base_row + c) * RANK);
        sdst[lane] = ssrc[lane];
        if (d + 1 < depth) {
            const uint4* psrc = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(tok) * RANK);
            uint4* pdst = reinterpret_cast<uint4*>(pred_gathered + (base_row + c) * RANK);
            pdst[lane] = psrc[lane];
        }
    }
}

// GPU-resident DFlash-2 coupled Gumbel-max tree selector!
// Reads L2-hot pre-gathered succ_cb & pred_cb rows + fast 1-barrier warp top-K extraction (100% bit-exact!).
// Grid: (n_streams, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_select_tree(
    const float* __restrict__ unary_all,
    const uint32_t* __restrict__ cands_all,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ pred_gathered,
    const __nv_bfloat16* __restrict__ pred_anchors,
    const __nv_bfloat16* __restrict__ succ_gathered,
    const SelectStreamParam* __restrict__ params,
    SelectTreeOut* __restrict__ outs,
    int depth,
    int topk,
    int vocab,
    int proj_stride,
    int proj_offset
) {
    constexpr int RANK = 256;
    constexpr int MAX_F = 512;

    __shared__ float sm_pw[RANK];
    __shared__ float sm_raw_z[64];
    __shared__ float sm_gumbel[15 * 64]; // Precomputed [depth x topk] Gumbel noises (computed once across 256 threads!)
    __shared__ uint32_t sm_cands[64];
    __shared__ float sm_sort_v[64];
    __shared__ uint32_t sm_sort_i[64];
    __shared__ uint32_t sm_sort_k[64];
    __shared__ float sm_wred[8];
    __shared__ int sm_widx[8];
    __shared__ int sm_bad;

    __shared__ float f_score[MAX_F];
    __shared__ int16_t f_parent[MAX_F];
    __shared__ uint32_t f_token[MAX_F];
    __shared__ uint8_t f_depth[MAX_F];
    __shared__ uint8_t f_cidx[MAX_F];
    __shared__ int f_len;

    __shared__ int cur_parent_idx;
    __shared__ int cur_parent_cidx;
    __shared__ int cur_depth;
    __shared__ float cur_cum;
    __shared__ int cur_done;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const SelectStreamParam pm = params[s];
    SelectTreeOut* dst = outs + s;

    const float* unary_s = unary_all + static_cast<size_t>(s) * depth * topk;
    const uint32_t* cands_s = cands_all + static_cast<size_t>(s) * depth * topk;
    const __nv_bfloat16* proj_s = proj_all + (static_cast<size_t>(s) * proj_stride + proj_offset) * RANK;
    const __nv_bfloat16* pred_s = pred_gathered + static_cast<size_t>(s) * depth * topk * RANK;
    const __nv_bfloat16* pred_anc_s = pred_anchors + static_cast<size_t>(s) * RANK;
    const __nv_bfloat16* succ_s = succ_gathered + static_cast<size_t>(s) * depth * topk * RANK;

    if (tid == 0) {
        sm_bad = 0;
        f_len = 0;
        dst->count = 0;
        cur_done = (pm.nodes == 0 || depth == 0) ? 1 : 0;
        cur_parent_idx = -1;
        cur_parent_cidx = -1;
        cur_depth = 0;
        cur_cum = 0.0f;
    }
    __syncthreads();

    // Quick finite/bounds check + parallel precomputation of all [depth x topk] Gumbel noises!
    const int total_u = depth * topk;
    for (int i = tid; i < total_u; i += 256) {
        const uint32_t cid = cands_s[i];
        if (cid >= static_cast<uint32_t>(vocab) || !isfinite(unary_s[i])) {
            sm_bad = 1;
        } else if (pm.is_sampled != 0 && i < 15 * 64) {
            const int d0 = i / topk;
            const float u = df2_race_uniform(pm.seed, static_cast<uint32_t>(pm.first_pos + d0), cid);
            const float nw_d = fmaxf(0.0f, pm.noise_w + pm.noise_slope * static_cast<float>(d0));
            sm_gumbel[i] = nw_d * (-logf(-logf(u)));
        }
    }
    __syncthreads();
    if (sm_bad) {
        if (tid == 0) dst->count = 0xffffffffu;
        return;
    }
    if (cur_done) return;

    const float temp = (pm.is_sampled != 0) ? fmaxf(pm.temperature, 1e-6f) : 1.0f;
    const float inv_temp = 1.0f / temp;
    const float log_decay = (pm.depth_decay > 0.0f && pm.depth_decay != 1.0f) ? __logf(pm.depth_decay) : 0.0f;
    const bool do_filter = (pm.is_sampled != 0) && (pm.top_k > 0 || (pm.top_p > 0.0f && pm.top_p < 1.0f) || pm.min_p > 0.0f);

    // 2-warp register/shuffle 64-element bitonic sort (descending val, ascending key tie-break): only 2 __syncthreads()!
    auto sort64 = [&](float val, uint32_t idx, uint32_t key) {
        if (tid < 64) {
#pragma unroll
            for (int k = 2; k <= 32; k <<= 1) {
                const bool desc = ((tid & k) == 0);
#pragma unroll
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const float oval = __shfl_xor_sync(0xffffffffu, val, j);
                    const uint32_t oidx = __shfl_xor_sync(0xffffffffu, idx, j);
                    const uint32_t okey = __shfl_xor_sync(0xffffffffu, key, j);
                    const bool i_lo = ((tid & j) == 0);
                    const bool me_better = (val > oval) || (val == oval && key < okey);
                    if ((desc == i_lo) ? !me_better : me_better) {
                        val = oval; idx = oidx; key = okey;
                    }
                }
            }
            sm_sort_v[tid] = val;
            sm_sort_i[tid] = idx;
            sm_sort_k[tid] = key;
        }
        __syncthreads();
        if (tid < 64) {
            const int peer = tid ^ 32;
            const float oval = sm_sort_v[peer];
            const uint32_t oidx = sm_sort_i[peer];
            const uint32_t okey = sm_sort_k[peer];
            const bool i_lo = (tid < 32);
            const bool me_better = (val > oval) || (val == oval && key < okey);
            if (i_lo ? !me_better : me_better) {
                val = oval; idx = oidx; key = okey;
            }
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, val, j);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, j);
                const uint32_t ok = __shfl_xor_sync(0xffffffffu, key, j);
                const bool il = ((tid & j) == 0);
                const bool mb = (val > ov) || (val == ov && key < ok);
                if (il ? !mb : mb) {
                    val = ov; idx = oi; key = ok;
                }
            }
            sm_sort_v[tid] = val;
            sm_sort_i[tid] = idx;
        }
        __syncthreads();
    };

    auto expand_cur = [&]() {
        const int d = cur_depth;
        const int pcidx = cur_parent_cidx;
        const float* urow = unary_s + d * topk;
        const uint32_t* crow = cands_s + d * topk;
        const __nv_bfloat16* prow = proj_s + d * RANK;
        const __nv_bfloat16* psrc = (d == 0) ? pred_anc_s : (pred_s + (static_cast<size_t>(d - 1) * topk + pcidx) * RANK);
        const __nv_bfloat16* sbase = succ_s + static_cast<size_t>(d) * topk * RANK;

        // 1. Hoist parent_weights[0..255] from L2-hot pre-gathered pred_cb (zero DRAM miss!).
        sm_pw[tid] = __bfloat162float(psrc[tid]) * __bfloat162float(prow[tid]);
        if (tid < topk) sm_cands[tid] = crow[tid];
        __syncthreads();

        // 2. Parallel edge dot-products across all 8 warps reading L2-hot contiguous succ_s!
        const float ew = (d == 0) ? pm.edge_w0 : pm.edge_w;
        for (int c = warp; c < topk; c += 8) {
            const __nv_bfloat16* srow = sbase + static_cast<size_t>(c) * RANK;
            const uint4 raw = reinterpret_cast<const uint4*>(srow)[lane];
            float vf[8];
            unpack_bf16_8(raw, vf);
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) dot = fmaf(sm_pw[lane * 8 + e], vf[e], dot);
            dot = warp_sum32(dot);
            if (lane == 0) {
                sm_raw_z[c] = (urow[c] + ew * dot) * inv_temp;
            }
        }
        __syncthreads();

        // 3-5. Fused zero-serial-loop nucleus filter + precomputed Gumbel + depth-aware tau + log_softmax!
        const float tau_d = pm.tau + pm.tau_slope * static_cast<float>(d);
        const float inv_tau_d = 1.0f / fmaxf(tau_d, 0.1f);
        const float d_pen = (d > 0) ? log_decay : 0.0f;

        uint32_t orig_idx = static_cast<uint32_t>(tid);
        bool active = (tid < topk);
        float sc = -CUDART_INF_F;

        if (do_filter) {
            const float sv0 = (tid < topk) ? sm_raw_z[tid] : -CUDART_INF_F;
            const uint32_t sk0 = (tid < topk) ? sm_cands[tid] : 0xffffffffu;
            sort64(sv0, static_cast<uint32_t>(tid), sk0);
            const int keep0 = (pm.top_k > 0 && static_cast<int>(pm.top_k) < topk) ? static_cast<int>(pm.top_k) : topk;
            const float eff_top_p = (pm.top_p > 0.0f && pm.top_p < 1.0f) ? fminf(1.0f, pm.top_p + pm.top_p_slack) : pm.top_p;
            const bool do_top_p = (pm.top_p > 0.0f && pm.top_p < 1.0f && keep0 > 1);
            float p = 0.0f, cum_w = 0.0f;
            if (do_top_p) {
                if (tid < 64) {
                    p = (tid < keep0) ? __expf(sm_sort_v[tid] - sm_sort_v[0]) : 0.0f;
                    cum_w = p;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float up = __shfl_up_sync(0xffffffffu, cum_w, off);
                        if (lane >= off) cum_w += up;
                    }
                    if (lane == 31) sm_wred[warp] = cum_w;
                }
                __syncthreads();
            }
            if (tid < 64) {
                orig_idx = sm_sort_i[tid];
                active = (tid < keep0) && (orig_idx < static_cast<uint32_t>(topk));
                float pen = 0.0f;
                if (do_top_p && active && tid > 0) {
                    const float tot = sm_wred[0] + sm_wred[1];
                    if (tot > 0.0f && isfinite(tot)) {
                        const float cum_prev = ((warp == 1) ? (sm_wred[0] + cum_w) : cum_w) - p;
                        if (pm.soft_p > 0.0f) {
                            const float cp = cum_prev / tot;
                            if (cp > pm.top_p) pen = pm.soft_p * (cp - pm.top_p) / fmaxf(1.0f - pm.top_p, 1e-4f);
                        } else if (eff_top_p < 1.0f) {
                            if (cum_prev >= eff_top_p * tot) active = false;
                        }
                    }
                }
                if (pm.min_p > 0.0f && active && tid > 0) {
                    if (sm_sort_v[tid] < sm_sort_v[0] + __logf(pm.min_p)) active = false;
                }
                if (active) {
                    sc = sm_sort_v[tid] - pen;
                    const int gi = d * topk + static_cast<int>(orig_idx);
                    sc += (gi < 15 * 64) ? sm_gumbel[gi] : (pm.noise_w * (-logf(-logf(df2_race_uniform(pm.seed, static_cast<uint32_t>(pm.first_pos + d), sm_cands[orig_idx])))));
                    sc *= inv_tau_d;
                }
            }
        } else if (tid < 64 && active) {
            sc = sm_raw_z[tid];
            if (pm.is_sampled != 0) {
                const int gi = d * topk + tid;
                sc += (gi < 15 * 64) ? sm_gumbel[gi] : (pm.noise_w * (-logf(-logf(df2_race_uniform(pm.seed, static_cast<uint32_t>(pm.first_pos + d), sm_cands[tid])))));
            }
            sc *= inv_tau_d;
        }

        // Parallel log_softmax across threads 0..63 (only 2 barriers, 0 sm_scores roundtrip!) & sort top-`children`.
        if (tid < 64) {
            float v = active ? sc : -CUDART_INF_F;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) sm_wred[warp] = v;
        }
        __syncthreads();
        float s0 = -CUDART_INF_F;
        if (tid < 64) {
            const float mx = fmaxf(sm_wred[0], sm_wred[1]);
            s0 = active ? (sc - mx) : -CUDART_INF_F;
            const float ex = active ? __expf(s0) : 0.0f;
            float ws = warp_sum32(ex);
            if (lane == 0) sm_wred[warp + 2] = ws;
        }
        __syncthreads();
        float ls = -CUDART_INF_F;
        if (tid < 64 && active) {
            ls = s0 - __logf(sm_wred[2] + sm_wred[3]) + d_pen;
        }
        // Fast 1-barrier 2-warp top-K extraction (replaces 2nd full 64-elem bitonic sort, 100% bit-exact!).
        const int k_ch = min(static_cast<int>(pm.children), min(topk, 16));
        if (tid < 64) {
            float mv = (active && isfinite(ls)) ? ls : -CUDART_INF_F;
            uint32_t mi = active ? orig_idx : 0xffffffffu;
            for (int r = 0; r < k_ch; ++r) {
                float bv = mv;
                uint32_t bi = mi;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    sm_sort_v[warp * 16 + r] = bv;
                    sm_sort_i[warp * 16 + r] = bi;
                }
                if (mi == bi && bv > -CUDART_INF_F) {
                    mv = -CUDART_INF_F;
                    mi = 0xffffffffu;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int i0 = 0, i1 = 0;
            for (int pushed = 0; pushed < k_ch; ++pushed) {
                const float v0 = (i0 < k_ch) ? sm_sort_v[i0] : -CUDART_INF_F;
                const uint32_t id0 = (i0 < k_ch) ? sm_sort_i[i0] : 0xffffffffu;
                const float v1 = (i1 < k_ch) ? sm_sort_v[16 + i1] : -CUDART_INF_F;
                const uint32_t id1 = (i1 < k_ch) ? sm_sort_i[16 + i1] : 0xffffffffu;
                const bool take0 = (v0 > v1) || (v0 == v1 && id0 < id1);
                const float v_j = take0 ? v0 : v1;
                const uint32_t idx = take0 ? id0 : id1;
                if (take0) ++i0; else ++i1;
                if (!isfinite(v_j) || idx >= static_cast<uint32_t>(topk)) break;
                if (f_len < MAX_F) {
                    f_score[f_len] = cur_cum + v_j;
                    f_parent[f_len] = static_cast<int16_t>(cur_parent_idx);
                    f_token[f_len] = sm_cands[idx];
                    f_depth[f_len] = static_cast<uint8_t>(d);
                    f_cidx[f_len] = static_cast<uint8_t>(idx);
                    ++f_len;
                }
            }
        }
        __syncthreads();
    };

    auto f_better = [&](int a, int b) -> bool {
        if (b < 0) return a >= 0;
        if (a < 0) return false;
        const float sa = f_score[a], sb = f_score[b];
        if (sa != sb) return sa > sb;
        if (f_parent[a] != f_parent[b]) return f_parent[a] < f_parent[b];
        return f_token[a] < f_token[b];
    };

    // Single call site to expand_cur() eliminates duplicate inlining & register spills!
    const int max_nodes = min(static_cast<int>(pm.nodes), 63);
    for (int step = 0; step <= max_nodes; ++step) {
        if (cur_done == 0) expand_cur();
        if (step == max_nodes) break;
        const int fl = f_len;
        if (fl == 0) {
            if (tid == 0) cur_done = 1;
            __syncthreads();
            break;
        }
        // Parallel 256-thread frontier argmax (eliminates serial O(f_len) scan on tid==0!).
        int best_i = -1;
        for (int i = tid; i < fl; i += 256) {
            if (f_better(i, best_i)) best_i = i;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int other = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (f_better(other, best_i)) best_i = other;
        }
        if (lane == 0) sm_widx[warp] = best_i;
        __syncthreads();
        if (tid == 0) {
            int best = sm_widx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (f_better(sm_widx[w], best)) best = sm_widx[w];
            }
            const float sc = f_score[best];
            const int par = static_cast<int>(f_parent[best]);
            const uint32_t tok = f_token[best];
            const int dep = static_cast<int>(f_depth[best]);
            const int cidx = static_cast<int>(f_cidx[best]);
            --f_len;
            if (best != f_len) {
                f_score[best] = f_score[f_len];
                f_parent[best] = f_parent[f_len];
                f_token[best] = f_token[f_len];
                f_depth[best] = f_depth[f_len];
                f_cidx[best] = f_cidx[f_len];
            }
            if (pm.use_tree == 0 && par != step - 1) {
                cur_done = 1;
            } else {
                dst->tokens[step] = tok;
                dst->parents[step] = par;
                const float ch = expf(sc * pm.chance_scale);
                dst->chances[step] = (pm.use_tree != 0) ? fminf(fmaxf(ch, 0.0f), 0.999f) : ch;
                dst->count = static_cast<uint32_t>(step + 1);
                if (dep + 1 < depth && step + 1 < max_nodes) {
                    cur_parent_idx = step;
                    cur_parent_cidx = cidx;
                    cur_depth = dep + 1;
                    cur_cum = sc;
                    cur_done = 0;
                } else {
                    cur_done = 2; // pop next without expanding
                }
            }
        }
        __syncthreads();
        if (cur_done == 1) break;
    }
}

// =================================================================================================
// 2-Stage 1-Bit + Block-64 FP8 mma_fp4 Shortlist for DFlash-2 lm_head (3.49 ms -> ~1.18 ms/round!)
// Target verification ALWAYS runs full 202,048-vocab lm_head -> 100% bit-exact lossless parity!
// =================================================================================================
namespace {

__device__ __forceinline__ uint32_t df2_bits8_to_e2m1x8(uint32_t b8) {
    uint32_t neg = (~b8) & 0xFFu;
    uint32_t x = (neg & 0x0Fu) | ((neg & 0xF0u) << 12);
    x = (x & 0x00030003u) | ((x & 0x000C000Cu) << 6);
    x = (x & 0x01010101u) | ((x & 0x02020202u) << 3);
    return 0x22222222u | (x << 3);
}

__device__ __forceinline__ uint32_t df2_f2u(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float df2_u2f(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ uint8_t df2_f32_to_fp8(float v) {
    __nv_fp8_e4m3 x(v);
    return x.__x;
}

}  // namespace

// Startup Pass 1: Compute exact per-column mean of qmmf-packed lm_head [V, K].
// Grid: (K / 64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_build_head1bit_mean(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    int V,
    int K,
    float* __restrict__ col_mean
) {
    const int kg = blockIdx.x;
    const int KG = K / 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes);
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(w_scales);

    double sum0[8] = {0}, sum1[8] = {0};
    const int n_tiles64 = (V + 63) / 64;
    for (int nt64 = 0; nt64 < n_tiles64; ++nt64) {
        const int v = nt64 * 64 + warp * 8 + g;
        const bool valid = (v < V);
        const uint2 u = valid ? w_u2[(static_cast<size_t>(nt64) * KG + kg) * 256 + warp * 32 + lane] : make_uint2(0u, 0u);
        const uint32_t m0 = qmmf_to_mma4_b(u.x, t);
        const uint32_t m1 = qmmf_to_mma4_b(u.y, t);
        if (valid) {
            const uint32_t sb4 = s_u32[(static_cast<size_t>(nt64) * KG + kg) * 64 + warp * 8 + g];
            const float sc0 = fp8_e4m3_to_f32((sb4 >> ((t >> 1) * 8)) & 0xFFu) * gscale;
            const float sc1 = fp8_e4m3_to_f32((sb4 >> ((2 + (t >> 1)) * 8)) & 0xFFu) * gscale;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sum0[e] += static_cast<double>(e2m1_lut((m0 >> (e * 4)) & 15u) * sc0);
                sum1[e] += static_cast<double>(e2m1_lut((m1 >> (e * 4)) & 15u) * sc1);
            }
        }
    }

    __shared__ double sm[8][64];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        // Reduce across g = 0..7 (lanes t, t+4, t+8, ..., t+28)
        double a = sum0[e], b = sum1[e];
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 8);
        a += __shfl_xor_sync(0xffffffffu, a, 16);
        b += __shfl_xor_sync(0xffffffffu, b, 4);
        b += __shfl_xor_sync(0xffffffffu, b, 8);
        b += __shfl_xor_sync(0xffffffffu, b, 16);
        if (g == 0) {
            sm[warp][8 * t + e] = a;
            sm[warp][32 + 8 * t + e] = b;
        }
    }
    __syncthreads();
    if (tid < 64) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm[w][tid];
        col_mean[kg * 64 + tid] = static_cast<float>(tot / static_cast<double>(V));
    }
}

// Startup Pass 2: Pack 1-bit centered sign (native mma_fp4 B layout) + blk64 FP8 scales directly from qmmf lm_head!
// Grid: (npad / 64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_build_head1bit_pack(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    const float* __restrict__ col_mean,
    int V,
    int K,
    uint16_t* __restrict__ w1_mma4,
    uint8_t* __restrict__ sb64
) {
    const int nt64 = blockIdx.x;
    const int KG = K / 64;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int v = nt64 * 64 + warp * 8 + g;
    const bool valid = (v < V);
    const float inv_gs = 1.0f / fmaxf(gscale, 1e-12f);

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes);
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(w_scales);

    for (int kg = 0; kg < KG; ++kg) {
        const size_t base = static_cast<size_t>(nt64) * KG + kg;
        const uint2 u = valid ? w_u2[base * 256 + warp * 32 + lane] : make_uint2(0u, 0u);
        const uint32_t m0 = qmmf_to_mma4_b(u.x, t);
        const uint32_t m1 = qmmf_to_mma4_b(u.y, t);
        if (valid) {
            const uint32_t sb4 = s_u32[base * 64 + warp * 8 + g];
            const float sc0 = fp8_e4m3_to_f32((sb4 >> ((t >> 1) * 8)) & 0xFFu) * gscale;
            const float sc1 = fp8_e4m3_to_f32((sb4 >> ((2 + (t >> 1)) * 8)) & 0xFFu) * gscale;
            uint8_t lo8 = 0, hi8 = 0;
            float sum_abs = 0.0f;
            const int k0 = kg * 64 + 8 * t;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = e2m1_lut((m0 >> (e * 4)) & 15u) * sc0 - col_mean[k0 + e];
                sum_abs += fabsf(val);
                if (val >= 0.0f) lo8 |= (1u << e);
            }
            const int k1 = kg * 64 + 32 + 8 * t;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = e2m1_lut((m1 >> (e * 4)) & 15u) * sc1 - col_mean[k1 + e];
                sum_abs += fabsf(val);
                if (val >= 0.0f) hi8 |= (1u << e);
            }
            w1_mma4[base * 256 + warp * 32 + lane] = static_cast<uint16_t>(lo8) | (static_cast<uint16_t>(hi8) << 8);
            // Reduce mean_abs across t = 0..3 (all 64 elements of this kg block!)
            sum_abs += __shfl_xor_sync(0xffffffffu, sum_abs, 1);
            sum_abs += __shfl_xor_sync(0xffffffffu, sum_abs, 2);
            if (t == 0) {
                const float m64 = sum_abs * (1.0f / 64.0f);
                sb64[base * 64 + warp * 8 + g] = df2_f32_to_fp8(fminf(m64 * inv_gs, 448.0f));
            }
        } else {
            w1_mma4[base * 256 + warp * 32 + lane] = 0;
            if (t == 0) sb64[base * 64 + warp * 8 + g] = 0;
        }
    }
}

// Stage 1a: Quantize active (non-anchor) BF16 rows -> NVFP4 + reset d_rmax[m] & d_hist[m][0..255] in one launch!
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_quant_h_nvfp4(
    const __nv_bfloat16* __restrict__ H,
    int out_rows,
    int K,
    int block_stride,
    uint8_t* __restrict__ ac,
    uint8_t* __restrict__ as,
    float* __restrict__ row_act,
    uint32_t* __restrict__ d_rmax,
    uint32_t* __restrict__ d_hist
) {
    const int r_out = blockIdx.x;
    const int tid = threadIdx.x;
    if (r_out >= out_rows) return;
    const int r_in = (block_stride > 1)
        ? ((r_out / (block_stride - 1)) * block_stride + 1 + (r_out % (block_stride - 1)))
        : r_out;
    const __nv_bfloat16* row = H + static_cast<size_t>(r_in) * K;

    // Reset histogram & row max for this output row (zero extra memset launches!).
    d_hist[r_out * 256 + tid] = 0u;
    if (tid == 0) d_rmax[r_out] = 0u;

    __shared__ float sm[256];
    float amax = 0.0f;
    for (int k = tid; k < K; k += 256) amax = fmaxf(amax, fabsf(__bfloat162float(row[k])));
    sm[tid] = amax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]);
        __syncthreads();
    }
    const float act = fmaxf(sm[0] / 400.0f, 1e-6f);
    if (tid == 0) row_act[r_out] = act;
    const float inv_act = 1.0f / act;
    const int nblks = K / 16;
    for (int blk = tid; blk < nblks; blk += 256) {
        float bmax = 0.0f, vals[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            vals[e] = __bfloat162float(row[blk * 16 + e]);
            bmax = fmaxf(bmax, fabsf(vals[e]));
        }
        const nvfp4q::Scale sc = nvfp4q::block_scale(bmax, inv_act);
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(vals[2 * e] * sc.mul) | (nvfp4q::e2m1(vals[2 * e + 1] * sc.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(vals[8 + 2 * e] * sc.mul) | (nvfp4q::e2m1(vals[8 + 2 * e + 1] * sc.mul) << 4)) << (8 * e);
        }
        *reinterpret_cast<uint2*>(ac + static_cast<size_t>(r_out) * (K / 2) + blk * 8) = make_uint2(lo, hi);
        as[static_cast<size_t>(r_out) * (K / 16) + blk] = static_cast<uint8_t>(sc.sf8);
    }
}

namespace {

template <int BM>
__device__ __forceinline__ void df2_screen_1bit_impl(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4,
    const uint8_t* __restrict__ sb64,
    float gscale,
    __half* __restrict__ scores,
    uint32_t* __restrict__ d_rmax,
    int M,
    int V_real,
    int V_pad,
    int K
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int STAGES = (BM <= 32) ? 3 : 2, BN_TILES = 4, MT = BM / 16;
    struct Stage {
        uint4 a[2][BM][2];
        uint32_t sa[BM][2];
        uint16_t b[2][BN_TILES][256];
        uint32_t sb[2][BN_TILES][16];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ uint32_t sm_rmax[BM];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int nt64_0 = blockIdx.x * BN_TILES;
    const int KG = K / 64;
    const int KG2 = KG / 2;

    if (tid < BM) sm_rmax[tid] = 0u;

    auto load = [&](int s, int kg2) {
        Stage& dst = st[s];
        if (tid < BM) {
            const bool sin_m = tid < M;
            cp8z(&dst.sa[tid][0], a_scales + static_cast<size_t>(sin_m ? tid : 0) * (K / 16) + kg2 * 8, sin_m);
        }
#pragma unroll
        for (int idx = tid; idx < 2 * BM * 2; idx += 128) {
            const int u = idx / (BM * 2), rem = idx % (BM * 2), r = rem >> 1, half = rem & 1;
            const bool ain = r < M;
            const int kg = kg2 * 2 + u;
            qmm_frag::cp16z(&dst.a[u][r][mma4::chunk<mma4::A4>(r, half)],
                            a_codes + static_cast<size_t>(ain ? r : 0) * (K / 2) + kg * 32 + half * 16, ain);
        }
        constexpr int B_U4 = 2 * BN_TILES * 32;
#pragma unroll
        for (int idx = tid; idx < B_U4; idx += 128) {
            const int u = idx / (BN_TILES * 32), rem = idx % (BN_TILES * 32), bt = rem >> 5, off = rem & 31;
            const int kg = kg2 * 2 + u, nt64 = nt64_0 + bt;
            const bool bin = (nt64 * 64) < V_pad;
            qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.b[u][bt]) + off,
                            reinterpret_cast<const uint4*>(w1_mma4 + (static_cast<size_t>(bin ? nt64 : 0) * KG + kg) * 256) + off, bin);
        }
        if (tid < 2 * BN_TILES * 4) {
            const int u = tid / (BN_TILES * 4), rem = tid % (BN_TILES * 4), bt = rem >> 2, off = rem & 3;
            const int kg = kg2 * 2 + u, nt64 = nt64_0 + bt;
            const bool bin = (nt64 * 64) < V_pad;
            qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.sb[u][bt]) + off,
                            reinterpret_cast<const uint4*>(sb64) + (static_cast<size_t>(bin ? nt64 : 0) * KG + kg) * 4 + off, bin);
        }
    };

    float acc[MT][8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG2) load(s, s); qmm_frag::commit(); }

    for (int kg2 = 0; kg2 < KG2; ++kg2) {
        qmm_frag::wait<STAGES - 2>();
        __syncthreads();
        const int nxt = kg2 + STAGES - 1;
        if (nxt < KG2) load(nxt % STAGES, nxt);
        qmm_frag::commit();
        const Stage& p = st[kg2 % STAGES];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t a[MT][4], sa[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = i * 16, r = r0 + lrow;
                qmm_frag::ldmatrix4(a[i], &p.a[u][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                sa[i] = p.sa[r0 + g + (t & 1) * 8][u];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t raw = p.b[u][warp][j * 32 + lane];
                const uint32_t b0 = df2_bits8_to_e2m1x8(raw & 0xFFu);
                const uint32_t b1 = df2_bits8_to_e2m1x8(raw >> 8);
                const uint8_t s8 = reinterpret_cast<const uint8_t*>(p.sb[u][warp])[j * 8 + g];
                const uint32_t sb = static_cast<uint32_t>(s8) * 0x01010101u;
#pragma unroll
                for (int i = 0; i < MT; ++i) mma4::mma_fp4(acc[i][j], a[i], b0, b1, sa[i], sb);
            }
        }
    }
    qmm_frag::wait<0>();

    const int v_warp0 = (nt64_0 + warp) * 64;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int row0 = i * 16 + g, row1 = row0 + 8;
        const float ra0 = (row0 < M) ? row_act[row0] * gscale : 0.0f;
        const float ra1 = (row1 < M) ? row_act[row1] * gscale : 0.0f;
        float mx0 = -1e30f, mx1 = -1e30f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = v_warp0 + j * 8 + t * 2;
            if (col >= V_real) continue;
            if (row0 < M) {
                const float v0 = acc[i][j][0] * ra0;
                const float v1 = (col + 1 < V_real) ? (acc[i][j][1] * ra0) : -65504.0f;
                mx0 = fmaxf(mx0, v0);
                if (col + 1 < V_real) mx0 = fmaxf(mx0, v1);
                if (col + 1 < V_real && (V_real & 1) == 0) {
                    *reinterpret_cast<__half2*>(scores + static_cast<size_t>(row0) * V_real + col) =
                        __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f), fminf(fmaxf(v1, -65504.0f), 65504.0f));
                } else {
                    scores[static_cast<size_t>(row0) * V_real + col] = __float2half_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f));
                    if (col + 1 < V_real) scores[static_cast<size_t>(row0) * V_real + col + 1] = __float2half_rn(fminf(fmaxf(v1, -65504.0f), 65504.0f));
                }
            }
            if (row1 < M) {
                const float v2 = acc[i][j][2] * ra1;
                const float v3 = (col + 1 < V_real) ? (acc[i][j][3] * ra1) : -65504.0f;
                mx1 = fmaxf(mx1, v2);
                if (col + 1 < V_real) mx1 = fmaxf(mx1, v3);
                if (col + 1 < V_real && (V_real & 1) == 0) {
                    *reinterpret_cast<__half2*>(scores + static_cast<size_t>(row1) * V_real + col) =
                        __floats2half2_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f), fminf(fmaxf(v3, -65504.0f), 65504.0f));
                } else {
                    scores[static_cast<size_t>(row1) * V_real + col] = __float2half_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f));
                    if (col + 1 < V_real) scores[static_cast<size_t>(row1) * V_real + col + 1] = __float2half_rn(fminf(fmaxf(v3, -65504.0f), 65504.0f));
                }
            }
        }
        // Warp-reduce row max across t = 0..3 -> 1 atomicMax per row per CTA (only 15..30 atomics/CTA!)
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if (t == 0) {
            if (row0 < M) atomicMax(&sm_rmax[row0], df2_f2u(mx0));
            if (row1 < M) atomicMax(&sm_rmax[row1], df2_f2u(mx1));
        }
    }
    __syncthreads();
    if (tid < M) {
        const uint32_t u = sm_rmax[tid];
        if (u != 0u) atomicMax(&d_rmax[tid], u);
    }
#else
    (void)a_codes; (void)a_scales; (void)row_act; (void)w1_mma4; (void)sb64; (void)gscale;
    (void)scores; (void)d_rmax; (void)M; (void)V_real; (void)V_pad; (void)K;
    __trap();
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 4) tf_mg_df2_head_screen16(
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales, const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4, const uint8_t* __restrict__ sb64, float gscale,
    __half* __restrict__ scores, uint32_t* __restrict__ d_rmax, int M, int V_real, int V_pad, int K
) { df2_screen_1bit_impl<16>(a_codes, a_scales, row_act, w1_mma4, sb64, gscale, scores, d_rmax, M, V_real, V_pad, K); }

extern "C" __global__ void __launch_bounds__(128, 4) tf_mg_df2_head_screen32(
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales, const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4, const uint8_t* __restrict__ sb64, float gscale,
    __half* __restrict__ scores, uint32_t* __restrict__ d_rmax, int M, int V_real, int V_pad, int K
) { df2_screen_1bit_impl<32>(a_codes, a_scales, row_act, w1_mma4, sb64, gscale, scores, d_rmax, M, V_real, V_pad, K); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_screen64(
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales, const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4, const uint8_t* __restrict__ sb64, float gscale,
    __half* __restrict__ scores, uint32_t* __restrict__ d_rmax, int M, int V_real, int V_pad, int K
) { df2_screen_1bit_impl<64>(a_codes, a_scales, row_act, w1_mma4, sb64, gscale, scores, d_rmax, M, V_real, V_pad, K); }

// Stage 1.5a: Parallel 4-split histogram over [rmax - 32.0, rmax] (bin width 0.125), reading L2-hot FP16 scores!
// Grid: (out_rows, 4, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_shortlist_hist(
    const __half* __restrict__ scores,
    const uint32_t* __restrict__ d_rmax,
    uint32_t* __restrict__ d_hist,
    int out_rows,
    int V_real
) {
    __shared__ uint32_t sh[256];
    const int m = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= out_rows) return;
    sh[tid] = 0u;
    __syncthreads();

    const float rmax = df2_u2f(d_rmax[m]);
    const int v8_tot = V_real >> 3;
    const int v8_per = (v8_tot + gridDim.y - 1) / gridDim.y;
    const int lo = sp * v8_per;
    const int hi = min(lo + v8_per, v8_tot);
    const uint4* row8 = reinterpret_cast<const uint4*>(scores + static_cast<size_t>(m) * V_real);

    constexpr float BIN_INV = 8.0f; // 256 bins cover [rmax - 32.0, rmax]
    for (int i = lo + tid; i < hi; i += 256) {
        const uint4 q = row8[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&q);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            const int b0 = __float2int_rd((rmax - f.x) * BIN_INV);
            const int b1 = __float2int_rd((rmax - f.y) * BIN_INV);
            if (b0 >= 0 && b0 < 256) atomicAdd(&sh[b0], 1u);
            if (b1 >= 0 && b1 < 256) atomicAdd(&sh[b1], 1u);
        }
    }
    __syncthreads();
    if (sh[tid] != 0u) atomicAdd(&d_hist[m * 256 + tid], sh[tid]);
}

// Stage 1.5b: Parallel 4-split bitset marking using exact global histogram cutoff K1_want (FP16 scores)!
// Grid: (out_rows, 4, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_shortlist_mark(
    const __half* __restrict__ scores,
    const uint32_t* __restrict__ d_rmax,
    const uint32_t* __restrict__ d_hist,
    uint32_t* __restrict__ bitset,
    int out_rows,
    int V_real,
    int K1_want
) {
    __shared__ float sm_thr;
    const int m = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= out_rows) return;
    if (tid == 0) {
        const float rmax = df2_u2f(d_rmax[m]);
        const uint32_t* h = d_hist + m * 256;
        uint32_t cum = 0u;
        int cut = 255;
        for (int b = 0; b < 256; ++b) {
            cum += h[b];
            if (cum >= static_cast<uint32_t>(K1_want)) { cut = b; break; }
        }
        sm_thr = rmax - static_cast<float>(cut + 1) * 0.125f;
    }
    __syncthreads();
    const float thr = sm_thr;

    const int n_words = (V_real + 31) >> 5;
    const int w_per = (n_words + gridDim.y - 1) / gridDim.y;
    const int w_lo = sp * w_per;
    const int w_hi = min(w_lo + w_per, n_words);
    const __half* row = scores + static_cast<size_t>(m) * V_real;

    for (int w = w_lo + warp; w < w_hi; w += 8) {
        const int v = (w << 5) + lane;
        const bool keep = (v < V_real) && (__half2float(row[v]) >= thr);
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0 && mask != 0u) atomicOr(&bitset[w], mask);
    }
}

// Stage 1.5c: Compact bitset -> shortlist_ids[0..U) and auto-clear bitset for next round!
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_shortlist_compact(
    uint32_t* __restrict__ bitset,
    uint32_t* __restrict__ shortlist_ids,
    uint32_t* __restrict__ d_count,
    int n_words,
    int max_u
) {
    __shared__ uint32_t sm_tot;
    const int tid = threadIdx.x;
    if (tid == 0) sm_tot = 0u;
    __syncthreads();
    for (int w = tid; w < n_words; w += 256) {
        uint32_t bits = bitset[w];
        if (bits != 0u) {
            bitset[w] = 0u;
            const int cnt = __popc(bits);
            const uint32_t off = atomicAdd(&sm_tot, static_cast<uint32_t>(cnt));
            uint32_t pos = off;
            while (bits != 0u) {
                const int b = __ffs(bits) - 1;
                bits &= bits - 1;
                if (pos < static_cast<uint32_t>(max_u)) shortlist_ids[pos] = static_cast<uint32_t>((w << 5) + b);
                ++pos;
            }
        }
    }
    __syncthreads();
    if (tid == 0) *d_count = min(sm_tot, static_cast<uint32_t>(max_u));
}

namespace {

template <int BM, int STAGES>
__device__ __forceinline__ void df2_head_exact_shortlist_impl(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    float scale,
    const uint32_t* __restrict__ shortlist_ids,
    const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short,
    int out_rows,
    int K_in,
    int block_stride,
    int max_u
) {
    using namespace qmm_frag;
    const uint32_t U = *d_count;
    const int u0 = blockIdx.x * 64;
    if (static_cast<uint32_t>(u0) >= U) return;

    constexpr int GS = 64, THREADS = 128;
    constexpr int MT = BM / 16, NT = 2;
    constexpr int ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW;
    constexpr int STAGE = (SX + 127) / 128 * 128;
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int KG_in = K_in / GS;

    __shared__ __align__(128) unsigned char abuf[STAGES * STAGE];
    __shared__ uint32_t sm_v[64];
    if (tid < 64) {
        const uint32_t idx = static_cast<uint32_t>(u0 + tid);
        sm_v[tid] = (idx < U) ? shortlist_ids[idx] : 0u;
    }
    __syncthreads();

    const uint2* wptr[NT];
    const uint32_t* sptr[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int col = wn * 16 + j * 8 + g;
        const uint32_t v = sm_v[col];
        const size_t nt64 = v >> 6;
        const int loc = v & 63;
        const int jj = loc >> 3;
        const int gg = loc & 7;
        wptr[j] = reinterpret_cast<const uint2*>(w) + (nt64 * KG_in) * 256 + jj * 32 + gg * 4 + t;
        sptr[j] = reinterpret_cast<const uint32_t*>(bs) + (nt64 * KG_in) * 64 + loc;
    }

    auto stage = [&](int s) { return abuf + s * STAGE; };
    auto load_a = [&](int s, int kg) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * CHUNKS; c += THREADS) {
            const int r = c / CHUNKS, ch = c % CHUNKS;
            const bool valid = r < out_rows;
            const int r_in = valid
                ? ((block_stride > 1) ? ((r / (block_stride - 1)) * block_stride + 1 + (r % (block_stride - 1))) : r)
                : 0;
            cp16z(p + r * ROW + swz<CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(r_in) * K_in + kg * GS + ch * 8, valid);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG_in) load_a(s, s); commit(); }

    for (int kg = 0; kg < KG_in; ++kg) {
        wait<STAGES - 2>();
        __syncthreads();
        const int nxt = kg + STAGES - 1;
        if (nxt < KG_in) load_a(nxt % STAGES, nxt);
        commit();
        const unsigned char* p = stage(kg % STAGES);
        uint2 wq[NT];
        uint32_t sv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            wq[j] = __ldg(wptr[j] + static_cast<size_t>(kg) * 256);
            const uint32_t b4 = __ldg(sptr[j] + static_cast<size_t>(kg) * 64);
            const uint32_t s01 = tf_common::fp8pair_unit(b4, 0x7B807B80u);
            const uint32_t s23 = tf_common::fp8pair_unit(b4 >> 16, 0x7B807B80u);
            sv[j][0] = __byte_perm(s01, 0u, 0x1010u);
            sv[j][1] = __byte_perm(s01, 0u, 0x3232u);
            sv[j][2] = __byte_perm(s23, 0u, 0x1010u);
            sv[j][3] = __byte_perm(s23, 0u, 0x3232u);
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t b[NT][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                const uint32_t v = (kt & 1) ? (word >> 8) : word;
                const uint32_t sel = (v & 0x77u) | ((v >> 8) & 0x7700u);
                const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
                const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
                const uint32_t b0 = __byte_perm(lo, hi, 0x6240u) | ((v << 12) & 0x80008000u);
                const uint32_t b1 = __byte_perm(lo, hi, 0x7351u) | ((v << 8) & 0x80008000u);
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][0]) : "r"(b0), "r"(sv[j][kt]));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][1]) : "r"(b1), "r"(sv[j][kt]));
            }
            const int ch = kt * 2 + (lane >> 4);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(a, p + r * ROW + swz<CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma(acc[i][j], a, b[j][0], b[j][1]);
            }
        }
    }
    wait<0>();

#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = u0 + wn * 16 + j * 8 + t * 2;
            if (static_cast<uint32_t>(col) >= U) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = i * 16 + g + h * 8;
                if (row >= out_rows) continue;
                float* dst = out_short + static_cast<size_t>(row) * max_u + col;
                dst[0] = acc[i][j][2 * h] * scale;
                if (static_cast<uint32_t>(col + 1) < U) dst[1] = acc[i][j][2 * h + 1] * scale;
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_exact_shortlist16(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, const uint32_t* __restrict__ shortlist_ids, const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short, int out_rows, int K_in, int block_stride, int max_u
) { df2_head_exact_shortlist_impl<16, 4>(x, w, bs, scale, shortlist_ids, d_count, out_short, out_rows, K_in, block_stride, max_u); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_exact_shortlist32(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, const uint32_t* __restrict__ shortlist_ids, const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short, int out_rows, int K_in, int block_stride, int max_u
) { df2_head_exact_shortlist_impl<32, 4>(x, w, bs, scale, shortlist_ids, d_count, out_short, out_rows, K_in, block_stride, max_u); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_exact_shortlist64(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, const uint32_t* __restrict__ shortlist_ids, const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short, int out_rows, int K_in, int block_stride, int max_u
) { df2_head_exact_shortlist_impl<64, 3>(x, w, bs, scale, shortlist_ids, d_count, out_short, out_rows, K_in, block_stride, max_u); }

// Fast vectorized BF16 -> FP16 converter (8 elements/thread) for DFlash-2 M=17..64 hardware FP4->FP16 decode.
extern "C" __global__ void __launch_bounds__(256) tf_mg_bf16_to_f16(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t total_elems
) {
    const int64_t n8 = total_elems >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n8; i += static_cast<int64_t>(gridDim.x) * 256) {
        float f[8];
        unpack_bf16_8(s4[i], f);
        d4[i] = pack_f16_8(f);
    }
}

// Stage 3: Exact top-k64 over U shortlisted columns (L2-hot!) with out_mult/softcap -> writes vals & ids!
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_topk_shortlist(
    const float* __restrict__ out_short,
    const uint32_t* __restrict__ shortlist_ids,
    const uint32_t* __restrict__ d_count,
    int out_rows,
    int k_want,
    int max_u,
    float out_mult,
    float softcap,
    float* __restrict__ vals,
    uint32_t* __restrict__ ids
) {
    __shared__ float bv[512];
    __shared__ uint32_t bi[512];
    __shared__ int bn;
    __shared__ float sm_cut;
    __shared__ uint32_t sm_id_cut;
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int U = min(static_cast<int>(*d_count), max_u);
    const float* x = out_short + static_cast<size_t>(r_out) * max_u;

    if (t == 0) {
        bn = 0;
        sm_cut = -CUDART_INF_F;
        sm_id_cut = 0x7fffffffu;
        nonfinite = 0;
    }
    __syncthreads();

    auto compact = [&]() {
        int cur = min(bn, 512);
        if (t >= cur) { bv[t] = -CUDART_INF_F; bi[t] = 0x7fffffffu; }
        if (t + 256 >= cur) { bv[t + 256] = -CUDART_INF_F; bi[t + 256] = 0x7fffffffu; }
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = (pass == 0) ? t : (t + 256);
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool desc = ((i & k) == 0);
                        const float va = bv[i], vb = bv[ixj];
                        const uint32_t ia = bi[i], ib = bi[ixj];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (desc ? !a_better : a_better) {
                            bv[i] = vb; bi[i] = ib;
                            bv[ixj] = va; bi[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (t == 0) {
            bn = min(cur, k_want);
            if (cur >= k_want) {
                sm_cut = bv[k_want - 1];
                sm_id_cut = bi[k_want - 1];
            }
        }
        __syncthreads();
    };

    const int seed_end = min(256, U);
    if (t < seed_end) {
        const float val = x[t];
        if (!isfinite(val)) nonfinite = 1;
        bv[t] = val;
        bi[t] = shortlist_ids[t];
    } else {
        bv[t] = -CUDART_INF_F;
        bi[t] = 0x7fffffffu;
    }
    if (t == 0) bn = seed_end;
    __syncthreads();
    compact();

    float reg_cut = sm_cut;
    uint32_t reg_id_cut = sm_id_cut;
    for (int base = seed_end; base < U; base += 256) {
        const int i = base + t;
        const bool valid = (i < U);
        float v = -CUDART_INF_F;
        uint32_t id = 0x7fffffffu;
        bool take = false;
        if (valid) {
            v = x[i];
            id = shortlist_ids[i];
            if (!isfinite(v)) nonfinite = 1;
            else take = (v > reg_cut) || (v == reg_cut && id < reg_id_cut);
        }
        if (__syncthreads_or(take)) {
            if (take) {
                const int pos = atomicAdd(&bn, 1);
                if (pos < 512) { bv[pos] = v; bi[pos] = id; }
            }
            __syncthreads();
            if (bn >= 256) {
                compact();
                reg_cut = sm_cut;
                reg_id_cut = sm_id_cut;
            }
        }
    }
    compact();

    const size_t dst_off = static_cast<size_t>(r_out) * k_want;
    if (nonfinite) {
        if (t < k_want) {
            vals[dst_off + t] = -CUDART_INF_F;
            ids[dst_off + t] = 0xffffffffu;
        }
    } else if (t < k_want) {
        const float inv_cap = (softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
        const float sc = (softcap > 0.0f) ? (softcap * tanhf(bv[t] * inv_cap)) : (bv[t] * out_mult);
        vals[dst_off + t] = sc;
        ids[dst_off + t] = bi[t];
    }
}

// =================================================================================================
// Load-Time DFlash-2 Conv Projection Quantizers (BF16 -> raw NVFP4 or FP8 E4M3 for modelopt Packer)
// =================================================================================================

// Quantize BF16 [N, K] -> raw NVFP4 codes [N, K/2] + blk16 FP8 scales [N, K/16] using inv_global = 1.0f / global.
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_bf16_to_nvfp4_raw(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales,
    float inv_global,
    int N,
    int K
) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int tid = threadIdx.x;
    const int blks = K >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * K);
    uint2* c2 = reinterpret_cast<uint2*>(dst_codes + static_cast<size_t>(r) * (K >> 1));
    uint8_t* sc = dst_scales + static_cast<size_t>(r) * blks;
    for (int b = tid; b < blks; b += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(s4[2 * b], f0);
        unpack_bf16_8(s4[2 * b + 1], f1);
        float amax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { amax = fmaxf(amax, fabsf(f0[e])); amax = fmaxf(amax, fabsf(f1[e])); }
        const nvfp4q::Scale s = nvfp4q::block_scale(amax, inv_global);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
        }
        c2[b] = make_uint2(lo, hi);
        sc[b] = static_cast<uint8_t>(s.sf8);
    }
}

// Quantize BF16 [N, K] -> raw FP8 E4M3 codes [N, K] using inv_scale = 448.0f / amax.
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_bf16_to_fp8_raw(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    float inv_scale,
    int N,
    int K
) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int tid = threadIdx.x;
    const int vn = K >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * K);
    uint2* d2 = reinterpret_cast<uint2*>(dst_codes + static_cast<size_t>(r) * K);
    for (int i = tid; i < vn; i += 256) {
        float f[8];
        unpack_bf16_8(s4[i], f);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= static_cast<uint32_t>(df2_f32_to_fp8(fminf(fmaxf(f[e] * inv_scale, -448.0f), 448.0f))) << (8 * e);
            hi |= static_cast<uint32_t>(df2_f32_to_fp8(fminf(fmaxf(f[4 + e] * inv_scale, -448.0f), 448.0f))) << (8 * e);
        }
        d2[i] = make_uint2(lo, hi);
    }
}

// =================================================================================================
// Dynamic Per-Row W4A4 NVFP4 Prefill Attention Linears (gated by TF_MG_PREFILL_ATTN_FP4)
// =================================================================================================

namespace {

__device__ __forceinline__ float block_max256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float m = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    return sm[0];
}

}  // namespace

// RMSNorm + dynamic per-row NVFP4 quant4 (writes row_act[r] = row_amax / (6*448)).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_rmsnorm_quant4_dyn(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    float* __restrict__ row_act,
    int hidden,
    float eps
) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int blks = hidden >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * hidden);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (hidden >> 1));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * blks;

    float sq = 0.0f;
    for (int i = tid; i < (hidden >> 3); i += 256) {
        float f[8]; unpack_bf16_8(src4[i], f);
#pragma unroll
        for (int e = 0; e < 8; ++e) sq += f[e] * f[e];
    }
    const float inv = rsqrtf(block_sum256(sq) / static_cast<float>(hidden) + eps);

    float rmax = 0.0f;
    for (int i = tid; i < (hidden >> 3); i += 256) {
        float f[8]; unpack_bf16_8(src4[i], f);
        const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) rmax = fmaxf(rmax, fabsf(f[e] * inv * ww[e]));
    }
    rmax = block_max256(rmax);
    const float act = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) / rmax) : 1.0f;
    if (tid == 0) row_act[r] = act;

    for (int b = tid; b < blks; b += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(src4[2 * b], f0);
        unpack_bf16_8(src4[2 * b + 1], f1);
        const float4 w0 = w4[4 * b], w1 = w4[4 * b + 1], w2 = w4[4 * b + 2], w3 = w4[4 * b + 3];
        const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            f0[e] = __bfloat162float(__float2bfloat16_rn(f0[e] * inv * ww0[e]));
            f1[e] = __bfloat162float(__float2bfloat16_rn(f1[e] * inv * ww1[e]));
            bmax = fmaxf(bmax, fabsf(f0[e]));
            bmax = fmaxf(bmax, fabsf(f1[e]));
        }
        const nvfp4q::Scale s = nvfp4q::block_scale(bmax, inv_act);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
        }
        dst_c[b] = make_uint2(lo, hi);
        dst_s[b] = static_cast<uint8_t>(s.sf8);
    }
}

// Fused post-FFN norm + residual add into h + next pre-attn RMSNorm + dynamic per-row NVFP4 quant4!
// Register-resident 1-read implementation (hidden <= 8192 -> blks <= 512 -> 2 blocks/thread, zero hd4 re-read!).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_postnorm_add_rmsnorm_quant4_dyn(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    float* __restrict__ row_act,
    int hidden,
    float eps_post,
    float eps_next
) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int blks = hidden >> 4;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (hidden >> 1));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * blks;

    uint4 s0[2], s1[2], h0[2], h1[2];
    float sq_sub = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            mg_ld_evict_32(&sd4[2 * b], s0[k], s1[k]);
#else
            s0[k] = sd4[2 * b];
            s1[k] = sd4[2 * b + 1];
#endif
            float f0[8], f1[8];
            unpack_bf16_8(s0[k], f0);
            unpack_bf16_8(s1[k], f1);
#pragma unroll
            for (int e = 0; e < 8; ++e) sq_sub += f0[e] * f0[e] + f1[e] * f1[e];
        }
    }
    const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

    float sq_h = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
            const int i0 = 2 * b, i1 = 2 * b + 1;
            uint4 hu0, hu1;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            mg_ld_evict_32(&hd4[i0], hu0, hu1);
#else
            hu0 = hd4[i0];
            hu1 = hd4[i1];
#endif
            float sf0[8], hf0[8], sf1[8], hf1[8];
            unpack_bf16_8(s0[k], sf0); unpack_bf16_8(hu0, hf0);
            unpack_bf16_8(s1[k], sf1); unpack_bf16_8(hu1, hf1);
            const float4 wa0 = wp4[2 * i0], wb0 = wp4[2 * i0 + 1];
            const float4 wa1 = wp4[2 * i1], wb1 = wp4[2 * i1 + 1];
            const float ww0[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w};
            const float ww1[8] = {wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                hf0[e] += __bfloat162float(__float2bfloat16_rn(sf0[e] * inv_post * ww0[e]));
                hf1[e] += __bfloat162float(__float2bfloat16_rn(sf1[e] * inv_post * ww1[e]));
            }
            h0[k] = pack_bf16_8(hf0);
            h1[k] = pack_bf16_8(hf1);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            mg_st_evict_32(&hd4[i0], h0[k], h1[k]);
#else
            hd4[i0] = h0[k];
            hd4[i1] = h1[k];
#endif
            float hq0[8], hq1[8];
            unpack_bf16_8(h0[k], hq0); unpack_bf16_8(h1[k], hq1);
#pragma unroll
            for (int e = 0; e < 8; ++e) sq_h += hq0[e] * hq0[e] + hq1[e] * hq1[e];
        }
    }
    const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

    // Normalize in registers, compute per-block amax & global row amax (zero hd4/wn4 re-read!).
    uint4 n0[2], n1[2];
    float bmax_r[2] = {0.0f, 0.0f};
    float rmax = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
            float f0[8], f1[8];
            unpack_bf16_8(h0[k], f0);
            unpack_bf16_8(h1[k], f1);
            const float4 w0 = wn4[4 * b], w1 = wn4[4 * b + 1], w2 = wn4[4 * b + 2], w3 = wn4[4 * b + 3];
            const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
            float bm = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                f0[e] = __bfloat162float(__float2bfloat16_rn(f0[e] * inv_next * ww0[e]));
                f1[e] = __bfloat162float(__float2bfloat16_rn(f1[e] * inv_next * ww1[e]));
                bm = fmaxf(bm, fabsf(f0[e]));
                bm = fmaxf(bm, fabsf(f1[e]));
            }
            n0[k] = pack_bf16_8(f0);
            n1[k] = pack_bf16_8(f1);
            bmax_r[k] = bm;
            rmax = fmaxf(rmax, bm);
        }
    }
    rmax = block_max256(rmax);
    const float act = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) / rmax) : 1.0f;
    if (tid == 0) row_act[r] = act;

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
            float f0[8], f1[8];
            unpack_bf16_8(n0[k], f0);
            unpack_bf16_8(n1[k], f1);
            const nvfp4q::Scale s = nvfp4q::block_scale(bmax_r[k], inv_act);
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
                hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
            }
            dst_c[b] = make_uint2(lo, hi);
            dst_s[b] = static_cast<uint8_t>(s.sf8);
        }
    }
}

// Dynamic per-row NVFP4 quant4 of BF16 [rows, K] (for gated attention output -> o_proj W4A4 prefill!).
// Register-resident 1-read + hardware e2m1x2/e4m3x2 on sm_121a for K <= 4096 (blks <= 256).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_quant4_dyn_bf16(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    float* __restrict__ row_act,
    int K
) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int blks = K >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(r) * K);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (K >> 1));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * blks;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if (blks <= 256) {
        float f0[8], f1[8], bmax = 0.0f;
        if (tid < blks) {
            unpack_bf16_8(src4[2 * tid], f0);
            unpack_bf16_8(src4[2 * tid + 1], f1);
#pragma unroll
            for (int e = 0; e < 8; ++e) bmax = fmaxf(bmax, fmaxf(fabsf(f0[e]), fabsf(f1[e])));
        }
        const float rmax = block_max256(bmax);
        const float act = (rmax > 0.0f) ? (rmax * (1.0f / (6.0f * 448.0f))) : 1.0f;
        const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) * __frcp_rn(rmax)) : 1.0f;
        if (tid == 0) row_act[r] = act;
        if (tid < blks) {
            uint16_t p8;
            const float v = inv_act * (bmax * (1.0f / 6.0f));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(p8) : "f"(v));
            const uint8_t sf8 = static_cast<uint8_t>(p8 & 0xFFu);
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p8));
            const float sf = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
            const float mul = (sf != 0.0f) ? (inv_act * __frcp_rn(sf)) : 0.0f;
            dst_c[tid] = make_uint2(
                mg_pack_e2m1x8(f0[0]*mul, f0[1]*mul, f0[2]*mul, f0[3]*mul, f0[4]*mul, f0[5]*mul, f0[6]*mul, f0[7]*mul),
                mg_pack_e2m1x8(f1[0]*mul, f1[1]*mul, f1[2]*mul, f1[3]*mul, f1[4]*mul, f1[5]*mul, f1[6]*mul, f1[7]*mul));
            dst_s[tid] = sf8;
        }
        return;
    }
#endif

    float rmax = 0.0f;
    for (int i = tid; i < (K >> 3); i += 256) {
        float f[8]; unpack_bf16_8(src4[i], f);
#pragma unroll
        for (int e = 0; e < 8; ++e) rmax = fmaxf(rmax, fabsf(f[e]));
    }
    rmax = block_max256(rmax);
    const float act = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) / rmax) : 1.0f;
    if (tid == 0) row_act[r] = act;

    for (int b = tid; b < blks; b += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(src4[2 * b], f0);
        unpack_bf16_8(src4[2 * b + 1], f1);
        float bmax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { bmax = fmaxf(bmax, fabsf(f0[e])); bmax = fmaxf(bmax, fabsf(f1[e])); }
        const nvfp4q::Scale s = nvfp4q::block_scale(bmax, inv_act);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
        }
        dst_c[b] = make_uint2(lo, hi);
        dst_s[b] = static_cast<uint8_t>(s.sf8);
    }
}

// Multi-part dynamic per-row W4A4 NVFP4xNVFP4 GEMM -> BF16 (249 TFLOPS on GB10 for Q|K|V|Gate & O_proj!).
// Grid: (total_tiles, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_gemm_many_bf16_dyn(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ row_act,
    W4A16PrefillParts parts,
    int M,
    int K,
    int group
) {
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[2][BM][2];
        uint32_t sa[BM][2];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int total_N = parts.total_ct * BN;
    const int tiles_m = (M + BM - 1) / BM;
    const int total_tiles = tiles_m * parts.total_ct;

    const int arow = tid >> 1, ahalf = tid & 1;
    const int btile = tid >> 7, bidx = tid & 127;
    const int st_t = tid >> 4, st_q = tid & 15;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int2 at = qmm_frag::tile_of(tile, M, total_N, BM, BN, group);
        const int m0 = at.x;
        const int gct = at.y / BN;
        int pi = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < parts.count && gct < parts.p[p].first_ct + parts.p[p].col_tiles) { pi = p; break; }
        }
        const W4A16PrefillPart& pt = parts.p[pi];
        const int n0 = (gct - pt.first_ct) * BN;
        const int nt0 = n0 / 64;
        const bool ain = m0 + arow < M;
        const uint8_t* a_ptr = a_codes + static_cast<size_t>(ain ? m0 + arow : 0) * (K / 2) + ahalf * 16;
        const bool sin_m = m0 + tid < M;
        const uint8_t* sa_ptr = a_scales + static_cast<size_t>(sin_m ? m0 + tid : 0) * (K / 16);
        const bool bin = (n0 + btile * 64) < pt.npad;
        const size_t bbase0 = static_cast<size_t>(nt0 + (bin ? btile : 0)) * KG;
        const bool sbin = (n0 + st_t * 64) < pt.npad;
        const size_t sbbase0 = static_cast<size_t>(nt0 + (sbin ? st_t : 0)) * KG;

        auto load = [&](int s, int kg2) {
            Stage& dst = st[s];
            if (tid < BM) cp8z(&dst.sa[tid][0], sa_ptr + kg2 * 8, sin_m);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kg = kg2 * 2 + u;
                qmm_frag::cp16z(&dst.a[u][arow][mma4::chunk<mma4::A4>(arow, ahalf)], a_ptr + kg * 32, ain);
                qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.b[u][btile]) + bidx,
                                reinterpret_cast<const uint4*>(pt.w) + (bbase0 + kg) * 128 + bidx, bin);
                if (tid < 32) {
                    qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.sb[u][st_t]) + st_q,
                                    reinterpret_cast<const uint4*>(pt.bs) + (sbbase0 + kg) * 16 + st_q, sbin);
                }
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        if (0 < KG2) load(0, 0);
        qmm_frag::commit();
        for (int kg2 = 0; kg2 < KG2; ++kg2) {
            qmm_frag::wait<0>();
            __syncthreads();
            if (kg2 + 1 < KG2) load((kg2 + 1) & 1, kg2 + 1);
            qmm_frag::commit();
            const Stage& p = st[kg2 & 1];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[u][wn >> 1][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[u][wn >> 1][nt * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[u][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    sa[i] = p.sa[r0 + g + (t & 1) * 8][u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma4::mma_fp4(acc[i][j], a[i], b0[j], b1[j], sa[i], sb[j]);
            }
        }
        qmm_frag::wait<0>();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = m0 + wm * 64 + i * 16;
            const int row0 = r0 + g, row1 = r0 + g + 8;
            const float alpha0 = (row0 < M) ? ((row_act ? row_act[row0] : 1.0f) * pt.scale) : 0.0f;
            const float alpha1 = (row1 < M) ? ((row_act ? row_act[row1] : 1.0f) * pt.scale) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wn * 32 + j * 8 + t * 2;
                if (col >= pt.N) continue;
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row0) * pt.N + col) =
                        __floats2bfloat162_rn(acc[i][j][0] * alpha0, acc[i][j][1] * alpha0);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row1) * pt.N + col) =
                        __floats2bfloat162_rn(acc[i][j][2] * alpha1, acc[i][j][3] * alpha1);
                }
            }
        }
    }
}

// =================================================================================================
// Pure-TMA Blackwell sm_121a NVFP4xNVFP4 Prefill Kernels (323 TFLOPS SwiGLU, 278 TFLOPS GEMM!)
// Replaces per-thread cp.async with 2D TMA (SWIZZLE_64B for A, ping-pong 16B/row for sa) + 1D TMA
// for B & sb (K must be a multiple of 256). 2 CTAs/SM (38928 B static SMEM), 0 spills, 100% bit-exact!
// =================================================================================================

extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_swiglu_quant4_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const uint32_t* __restrict__ wg_words,
    const uint8_t* __restrict__ wg_scales,
    float alpha_g,
    const uint32_t* __restrict__ wu_words,
    const uint8_t* __restrict__ wu_scales,
    float alpha_u,
    float inv_down_act,
    uint8_t* __restrict__ y_codes,
    uint8_t* __restrict__ y_scales,
    int M,
    int N,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 128, BN = 64, WN = 4, STAGES = 2, WARPS = 8;
    struct Stage {
        uint4 a[BM][4];
        uint2 bg[2][256];
        uint2 bu[2][256];
        uint32_t sbg[2][64];
        uint32_t sbu[2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ __align__(128) uint4 sa_buf[3][BM];
    __shared__ __align__(8) uint64_t mbar[STAGES];
    __shared__ __align__(8) uint64_t empty_mb[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    if (tid == 0) {
        mg_mbar_init(&mbar[0], 1);
        mg_mbar_init(&mbar[1], 1);
        mg_mbar_init(&empty_mb[0], WARPS);
        mg_mbar_init(&empty_mb[1], WARPS);
    }
    __syncthreads();
    uint32_t ph = 0u, eph = 0u;

    const int tile = blockIdx.x;
    if (tile >= total_tiles) return;
    {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y, nt = n0 / 64;
        const size_t bbase0 = static_cast<size_t>(nt) * KG;

        auto issue_one = [&](int s, int kg2, int sa_slot) {
            Stage& dst = st[s];
            const bool load_sa = (kg2 & 1) == 0;
            mg_mbar_arrive_tx(&mbar[s], 8192u + 4096u + 4096u + 512u + 512u + (load_sa ? 2048u : 0u));
            mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
            if (load_sa) mg_tma_load_2d(&sa_buf[sa_slot][0], &tmap_sa, kg2 * 8, m0, &mbar[s]);
            const size_t off = bbase0 + kg2 * 2;
            mg_tma_load_1d(dst.bg, reinterpret_cast<const uint8_t*>(wg_words) + off * 2048, 4096u, &mbar[s]);
            mg_tma_load_1d(dst.bu, reinterpret_cast<const uint8_t*>(wu_words) + off * 2048, 4096u, &mbar[s]);
            mg_tma_load_1d(dst.sbg, wg_scales + off * 256, 512u, &mbar[s]);
            mg_tma_load_1d(dst.sbu, wu_scales + off * 256, 512u, &mbar[s]);
        };

        float ag[4][2][4], au[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) ag[i][j][c] = au[i][j][c] = 0.0f;

        auto comp = [&](int cur, int sa_slot) {
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(&sa_buf[sa_slot][0]);
            const int sa_off = cur * 2;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t bg0[2], bg1[2], sbg[2], bu0[2], bu1[2], sbu[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int nj = wn * 2 + j;
                    const uint2 rg = p.bg[u][nj * 32 + lane];
                    bg0[j] = rg.x; bg1[j] = rg.y; sbg[j] = p.sbg[u][nj * 8 + g];
                    const uint2 ru = p.bu[u][nj * 32 + lane];
                    bu0[j] = ru.x; bu1[j] = ru.y; sbu[j] = p.sbu[u][nj * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[i] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        mg_mma_fp4_nv(ag[i][j], a[i], bg0[j], bg1[j], sa[i], sbg[j]);
                        mg_mma_fp4_nv(au[i][j], a[i], bu0[j], bu1[j], sa[i], sbu[j]);
                    }
                }
            }
        };

        if (tid == 0) {
            if (0 < KG2) issue_one(0, 0, 0);
            if (1 < KG2) issue_one(1, 1, 0);
        }
        auto pair_step = [&](int kg2, int s0, int s1) {
            mg_mbar_wait_sleep(&mbar[0], (ph >> 0) & 1u);
            ph ^= 1u;
            comp(0, s0);
            if (mg_elect_one()) mg_mbar_arrive(&empty_mb[0]);
            if (kg2 + 2 < KG2 && warp == 0) {
                if (mg_elect_one()) {
                    mg_mbar_wait_sleep(&empty_mb[0], (eph >> 0) & 1u);
                    eph ^= 1u;
                    issue_one(0, kg2 + 2, s1);
                }
                __syncwarp();
            }
            if (kg2 + 1 < KG2) {
                mg_mbar_wait_sleep(&mbar[1], (ph >> 1) & 1u);
                ph ^= 2u;
                comp(1, s0);
                if (mg_elect_one()) mg_mbar_arrive(&empty_mb[1]);
                if (kg2 + 3 < KG2 && warp == 0) {
                    if (mg_elect_one()) {
                        mg_mbar_wait_sleep(&empty_mb[1], (eph >> 1) & 1u);
                        eph ^= 2u;
                        issue_one(1, kg2 + 3, s1);
                    }
                    __syncwarp();
                }
            }
        };
        int kg2 = 0;
        for (; kg2 + 6 <= KG2; kg2 += 6) {
            pair_step(kg2 + 0, 0, 1);
            pair_step(kg2 + 2, 1, 2);
            pair_step(kg2 + 4, 2, 0);
        }
        if (kg2 < KG2) { pair_step(kg2, 0, 1); kg2 += 2; }
        if (kg2 < KG2) { pair_step(kg2, 1, 2); }
        __syncthreads();
        // SMEM-staged FP32-SiLU + 256-bit STG.256 epilogue reusing st[0]: 128x32B y_codes + 128x4B y_scales (126 regs, 0 spills, ~354 TFLOPS!)
        uint2* sm_yc = reinterpret_cast<uint2*>(&st[0]);
        uint8_t* sm_ys = reinterpret_cast<uint8_t*>(&st[0]) + 4096;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = wm * 64 + i * 16 + g + h * 8;
                float f[4], amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gv = ag[i][j][2 * h + e] * alpha_g;
                        const float uv = au[i][j][2 * h + e] * alpha_u;
                        const float act = (gv * __frcp_rn(1.0f + mg_fast_exp2(-1.4426950408889634f * gv))) * uv;
                        f[2 * j + e] = act;
                        amax = fmaxf(amax, fabsf(act));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                uint16_t p8;
                const float v = inv_down_act * (amax * (1.0f / 6.0f));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(p8) : "f"(v));
                const uint32_t sf8 = p8 & 0xFFu;
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p8));
                const float sf = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
                const float mul = (sf != 0.0f) ? (inv_down_act * __frcp_rn(sf)) : 0.0f;
                uint32_t lo = static_cast<uint32_t>(mg_pack_e2m1x2(f[0] * mul, f[1] * mul)) << (8 * t);
                uint32_t hi = static_cast<uint32_t>(mg_pack_e2m1x2(f[2] * mul, f[3] * mul)) << (8 * t);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
                if (t == 0) {
                    sm_yc[lr * 4 + wn] = make_uint2(lo, hi);
                    sm_ys[lr * 4 + wn] = static_cast<uint8_t>(sf8);
                }
            }
        }
        __syncthreads();
        if (tid < BM && m0 + tid < M) {
            const uint4* row4 = reinterpret_cast<const uint4*>(sm_yc + tid * 4);
            asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
                         :: "l"(y_codes + static_cast<size_t>(m0 + tid) * (N / 2) + (n0 / 2)),
                            "r"(row4[0].x), "r"(row4[0].y), "r"(row4[0].z), "r"(row4[0].w),
                            "r"(row4[1].x), "r"(row4[1].y), "r"(row4[1].z), "r"(row4[1].w));
            *reinterpret_cast<uint32_t*>(y_scales + static_cast<size_t>(m0 + tid) * (N / 16) + (n0 / 16)) =
                reinterpret_cast<const uint32_t*>(sm_ys)[tid];
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)wg_words; (void)wg_scales; (void)alpha_g;
    (void)wu_words; (void)wu_scales; (void)alpha_u; (void)inv_down_act;
    (void)y_codes; (void)y_scales; (void)M; (void)N; (void)K; (void)group;
    __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_gemm_bf16_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const uint32_t* __restrict__ b_words,
    const uint8_t* __restrict__ b_scales,
    float alpha,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[BM][4];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ __align__(128) uint4 sa_buf[2][BM];
    __shared__ __align__(8) uint64_t mbar[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    if (tid == 0) {
        mg_mbar_init(&mbar[0], 1);
        mg_mbar_init(&mbar[1], 1);
    }
    __syncthreads();
    uint32_t ph[2] = {0u, 0u};

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y, nt0 = n0 / 64;
        const bool b0_in = n0 < N, b1_in = (n0 + 64) < N;
        const uint32_t base_tx = 8192u + (b0_in ? 4608u : 0u) + (b1_in ? 4608u : 0u);

        auto issue = [&](int s, int kg2) {
            if (tid == 0) {
                Stage& dst = st[s];
                const bool load_sa = (kg2 & 1) == 0;
                mg_mbar_arrive_tx(&mbar[s], base_tx + (load_sa ? 2048u : 0u));
                mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
                if (load_sa) mg_tma_load_2d(&sa_buf[(kg2 >> 1) & 1][0], &tmap_sa, kg2 * 8, m0, &mbar[s]);
                const int kg = kg2 * 2;
                if (b0_in) {
                    const size_t off0 = static_cast<size_t>(nt0) * KG + kg;
                    mg_tma_load_1d_evict(dst.b[0], reinterpret_cast<const uint8_t*>(b_words) + off0 * 2048, 4096u, &mbar[s]);
                    mg_tma_load_1d_evict(dst.sb[0], b_scales + off0 * 256, 512u, &mbar[s]);
                }
                if (b1_in) {
                    const size_t off1 = static_cast<size_t>(nt0 + 1) * KG + kg;
                    mg_tma_load_1d_evict(dst.b[1], reinterpret_cast<const uint8_t*>(b_words) + off1 * 2048, 4096u, &mbar[s]);
                    mg_tma_load_1d_evict(dst.sb[1], b_scales + off1 * 256, 512u, &mbar[s]);
                }
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        auto comp = [&](int cur, int kg2) {
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(&sa_buf[(kg2 >> 1) & 1][0]);
            const int sa_off = cur * 2;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[wn >> 1][u][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[wn >> 1][u][nt * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[i] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mg_mma_fp4_nv(acc[i][j], a[i], b0[j], b1[j], sa[i], sb[j]);
            }
        };

        if (0 < KG2) issue(0, 0);
        if (1 < KG2) issue(1, 1);
        for (int kg2 = 0; kg2 < KG2; kg2 += 2) {
            mg_mbar_wait(&mbar[0], ph[0]);
            ph[0] ^= 1u;
            comp(0, kg2);
            __syncthreads();
            if (kg2 + 2 < KG2) issue(0, kg2 + 2);
            if (kg2 + 1 < KG2) {
                mg_mbar_wait(&mbar[1], ph[1]);
                ph[1] ^= 1u;
                comp(1, kg2 + 1);
                __syncthreads();
                if (kg2 + 3 < KG2) issue(1, kg2 + 3);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = m0 + wm * 64 + i * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wn * 32 + j * 8 + t * 2;
                if (col >= N) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = r0 + g + h * 8;
                    if (row >= M) continue;
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * alpha, acc[i][j][2 * h + 1] * alpha);
                }
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)b_words; (void)b_scales; (void)alpha;
    (void)out; (void)M; (void)N; (void)K; (void)group;
    __trap();
#endif
}


extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_gemm_many_bf16_dyn_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const float* __restrict__ row_act,
    W4A16PrefillParts parts,
    int M,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2, WARPS = 8;
    struct Stage {
        uint4 a[BM][4];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ __align__(128) uint4 sa_buf[3][BM];
    __shared__ __align__(8) uint64_t mbar[STAGES];
    __shared__ __align__(8) uint64_t empty_mb[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int total_N = parts.total_ct * BN;
    const int tiles_m = (M + BM - 1) / BM;
    const int total_tiles = tiles_m * parts.total_ct;

    if (tid == 0) {
        mg_mbar_init(&mbar[0], 1);
        mg_mbar_init(&mbar[1], 1);
        mg_mbar_init(&empty_mb[0], WARPS);
        mg_mbar_init(&empty_mb[1], WARPS);
    }
    __syncthreads();
    uint32_t ph = 0u, eph = 0u;

    const int tile = blockIdx.x;
    if (tile >= total_tiles) return;
    {
        const int2 at = qmm_frag::tile_of(tile, M, total_N, BM, BN, group);
        const int m0 = at.x;
        const int gct = at.y / BN;
        int pi = 0;
        if (parts.count > 1 && gct >= parts.p[0].first_ct + parts.p[0].col_tiles) {
            pi = 1;
            if (parts.count > 2 && gct >= parts.p[1].first_ct + parts.p[1].col_tiles) {
                pi = 2;
                if (parts.count > 3 && gct >= parts.p[2].first_ct + parts.p[2].col_tiles) pi = 3;
            }
        }
        const W4A16PrefillPart pt = parts.p[pi];
        const int n0 = (gct - pt.first_ct) * BN;
        const int nt0 = n0 / 64;
        const bool b0_in = n0 < pt.npad, b1_in = (n0 + 64) < pt.npad;
        const uint32_t base_tx = 8192u + (b0_in ? 4608u : 0u) + (b1_in ? 4608u : 0u);

        auto issue_one = [&](int s, int kg2, int sa_slot) {
            Stage& dst = st[s];
            const bool load_sa = (kg2 & 1) == 0;
            mg_mbar_arrive_tx(&mbar[s], base_tx + (load_sa ? 2048u : 0u));
            mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
            if (load_sa) mg_tma_load_2d(&sa_buf[sa_slot][0], &tmap_sa, kg2 * 8, m0, &mbar[s]);
            const int kg = kg2 * 2;
            if (b0_in) {
                const size_t off0 = static_cast<size_t>(nt0) * KG + kg;
                mg_tma_load_1d(dst.b[0], pt.w + off0 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d(dst.sb[0], pt.bs + off0 * 256, 512u, &mbar[s]);
            }
            if (b1_in) {
                const size_t off1 = static_cast<size_t>(nt0 + 1) * KG + kg;
                mg_tma_load_1d(dst.b[1], pt.w + off1 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d(dst.sb[1], pt.bs + off1 * 256, 512u, &mbar[s]);
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        auto comp = [&](int cur, int sa_slot) {
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(&sa_buf[sa_slot][0]);
            const int sa_off = cur * 2;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[wn >> 1][u][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[wn >> 1][u][nt * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[i] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mg_mma_fp4_nv(acc[i][j], a[i], b0[j], b1[j], sa[i], sb[j]);
            }
        };

        if (tid == 0) {
            if (0 < KG2) issue_one(0, 0, 0);
            if (1 < KG2) issue_one(1, 1, 0);
        }
        auto pair_step = [&](int kg2, int s0, int s1) {
            mg_mbar_wait_sleep(&mbar[0], (ph >> 0) & 1u);
            ph ^= 1u;
            comp(0, s0);
            if (mg_elect_one()) mg_mbar_arrive(&empty_mb[0]);
            if (kg2 + 2 < KG2 && warp == 0) {
                if (mg_elect_one()) {
                    mg_mbar_wait_sleep(&empty_mb[0], (eph >> 0) & 1u);
                    eph ^= 1u;
                    issue_one(0, kg2 + 2, s1);
                }
                __syncwarp();
            }
            if (kg2 + 1 < KG2) {
                mg_mbar_wait_sleep(&mbar[1], (ph >> 1) & 1u);
                ph ^= 2u;
                comp(1, s0);
                if (mg_elect_one()) mg_mbar_arrive(&empty_mb[1]);
                if (kg2 + 3 < KG2 && warp == 0) {
                    if (mg_elect_one()) {
                        mg_mbar_wait_sleep(&empty_mb[1], (eph >> 1) & 1u);
                        eph ^= 2u;
                        issue_one(1, kg2 + 3, s1);
                    }
                    __syncwarp();
                }
            }
        };
        int kg2 = 0;
        for (; kg2 + 6 <= KG2; kg2 += 6) {
            pair_step(kg2 + 0, 0, 1);
            pair_step(kg2 + 2, 1, 2);
            pair_step(kg2 + 4, 2, 0);
        }
        if (kg2 < KG2) { pair_step(kg2, 0, 1); kg2 += 2; }
        if (kg2 < KG2) { pair_step(kg2, 1, 2); }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = m0 + wm * 64 + i * 16;
            const int row0 = r0 + g, row1 = r0 + g + 8;
            const float alpha0 = (row0 < M) ? ((row_act ? row_act[row0] : 1.0f) * pt.scale) : 0.0f;
            const float alpha1 = (row1 < M) ? ((row_act ? row_act[row1] : 1.0f) * pt.scale) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wn * 32 + j * 8 + t * 2;
                if (col >= pt.N) continue;
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row0) * pt.N + col) =
                        __floats2bfloat162_rn(acc[i][j][0] * alpha0, acc[i][j][1] * alpha0);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row1) * pt.N + col) =
                        __floats2bfloat162_rn(acc[i][j][2] * alpha1, acc[i][j][3] * alpha1);
                }
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)row_act; (void)parts; (void)M; (void)K; (void)group;
    __trap();
#endif
}

// Big-tile BM=256 BN=128 STAGES=3 OCC=1 NOBAR UNR6 EVICT_B NVFP4xNVFP4 GEMM -> BF16 (~341 TFLOPS cold-weight mlp_down!).
// Dynamic SMEM: 89152 B (3 * 25600 + 3 * 4096 + 64), 0 inner __syncthreads(), 0 spills, 1x cold weight read at M=2048 (band=8)!
extern "C" __global__ void __launch_bounds__(256, 1) tf_mg_nvfp4_gemm_bf16_tma_256(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const uint32_t* __restrict__ b_words,
    const uint8_t* __restrict__ b_scales,
    float alpha,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 256, BN = 128, WN = 4, STAGES = 3, WARPS = 8;
    struct Stage {
        uint4 a[BM][4];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    extern __shared__ __align__(128) unsigned char raw_smem[];
    Stage* st = reinterpret_cast<Stage*>(raw_smem);
    uint4* sa_buf = reinterpret_cast<uint4*>(raw_smem + STAGES * sizeof(Stage));
    uint64_t* mbar = reinterpret_cast<uint64_t*>(raw_smem + STAGES * sizeof(Stage) + 3 * BM * sizeof(uint4));
    uint64_t* empty_mb = mbar + STAGES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mg_mbar_init(&mbar[s], 1);
            mg_mbar_init(&empty_mb[s], WARPS);
        }
    }
    __syncthreads();
    uint32_t ph = 0u, eph = 0u;

    const int tile = blockIdx.x;
    if (tile >= total_tiles) return;
    {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y, nt0 = n0 / 64;
        const bool b0_in = n0 < N, b1_in = (n0 + 64) < N;
        const uint32_t base_tx = 16384u + (b0_in ? 4608u : 0u) + (b1_in ? 4608u : 0u);

        auto issue_one = [&](int s, int kg2, int sa_slot) {
            Stage& dst = st[s];
            const bool load_sa = (kg2 & 1) == 0;
            mg_mbar_arrive_tx(&mbar[s], base_tx + (load_sa ? 4096u : 0u));
            mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
            mg_tma_load_2d(&dst.a[128][0], &tmap_a, kg2 * 64, m0 + 128, &mbar[s]);
            if (load_sa) {
                mg_tma_load_2d(sa_buf + sa_slot * BM, &tmap_sa, kg2 * 8, m0, &mbar[s]);
                mg_tma_load_2d(sa_buf + sa_slot * BM + 128, &tmap_sa, kg2 * 8, m0 + 128, &mbar[s]);
            }
            const int kg = kg2 * 2;
            if (b0_in) {
                const size_t off0 = static_cast<size_t>(nt0) * KG + kg;
                mg_tma_load_1d_evict(dst.b[0], reinterpret_cast<const uint8_t*>(b_words) + off0 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d_evict(dst.sb[0], b_scales + off0 * 256, 512u, &mbar[s]);
            }
            if (b1_in) {
                const size_t off1 = static_cast<size_t>(nt0 + 1) * KG + kg;
                mg_tma_load_1d_evict(dst.b[1], reinterpret_cast<const uint8_t*>(b_words) + off1 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d_evict(dst.sb[1], b_scales + off1 * 256, 512u, &mbar[s]);
            }
        };

        float acc[8][4][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        if (tid == 0) {
            if (0 < KG2) issue_one(0, 0, 0);
            if (1 < KG2) issue_one(1, 1, 0);
            if (2 < KG2) issue_one(2, 2, 1);
        }
        auto step = [&](int cur, int kg2, int sa_slot, int sa_off, int nxt_sa_slot) {
            mg_mbar_wait_sleep(&mbar[cur], (ph >> cur) & 1u);
            ph ^= (1u << cur);
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(sa_buf + sa_slot * BM);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[wn >> 1][u][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[wn >> 1][u][nt * 8 + g];
                }
                uint32_t a[2][4], sa[2];
                {
                    const int r0 = wm * 128, r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[0], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[0] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i + 1 < 8) {
                        const int r0 = wm * 128 + (i + 1) * 16, r = r0 + lrow;
                        qmm_frag::ldmatrix4(a[(i + 1) & 1], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                        sa[(i + 1) & 1] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) mg_mma_fp4_nv(acc[i][j], a[i & 1], b0[j], b1[j], sa[i & 1], sb[j]);
                }
            }
            if (mg_elect_one()) mg_mbar_arrive(&empty_mb[cur]);
            if (kg2 + STAGES < KG2 && warp == 0) {
                if (mg_elect_one()) {
                    mg_mbar_wait_sleep(&empty_mb[cur], (eph >> cur) & 1u);
                    eph ^= (1u << cur);
                    issue_one(cur, kg2 + STAGES, nxt_sa_slot);
                }
                __syncwarp();
            }
        };
        int kg2 = 0;
        for (; kg2 + 6 <= KG2; kg2 += 6) {
            step(0, kg2 + 0, 0, 0, 1);
            step(1, kg2 + 1, 0, 2, 2);
            step(2, kg2 + 2, 1, 0, 2);
            step(0, kg2 + 3, 1, 2, 0);
            step(1, kg2 + 4, 2, 0, 0);
            step(2, kg2 + 5, 2, 2, 1);
        }
        if (kg2 < KG2) { step(0, kg2++, 0, 0, 1); }
        if (kg2 < KG2) { step(1, kg2++, 0, 2, 2); }
        if (kg2 < KG2) { step(2, kg2++, 1, 0, 2); }
        if (kg2 < KG2) { step(0, kg2++, 1, 2, 0); }
        if (kg2 < KG2) { step(1, kg2++, 2, 0, 0); }
        __syncthreads();
        // SMEM-staged Blackwell 256-bit STG.256 (.L1::no_allocate.L2::evict_first) epilogue reusing raw_smem (65536 B < 76800 B)!
        __nv_bfloat162* sm_o = reinterpret_cast<__nv_bfloat162*>(raw_smem);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr0 = wm * 128 + i * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lc = (wn * 32 + j * 8 + t * 2) >> 1;
                sm_o[(lr0 + g) * 64 + lc]     = __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                sm_o[(lr0 + g + 8) * 64 + lc] = __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
            }
        }
        __syncthreads();
        const uint4* sm4 = reinterpret_cast<const uint4*>(raw_smem);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 256 + tid;
            const int r = idx >> 3;
            const int c = idx & 7;
            if (m0 + r < M && n0 + c * 16 < N) {
                const uint4 a = sm4[idx * 2], b = sm4[idx * 2 + 1];
                mg_st_evict_32(out + static_cast<size_t>(m0 + r) * N + n0 + c * 16, a, b);
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)b_words; (void)b_scales; (void)alpha;
    (void)out; (void)M; (void)N; (void)K; (void)group;
    __trap();
#endif
}

// ============================================================================
// Muse Glimmer 1.5 Native Vision Tower & Projector Kernels (exact parity with mg_vision.metal)
// ============================================================================

__device__ __forceinline__ float mg_vis_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

__device__ __forceinline__ float mg_vis_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Patch projection (f32[N, K] @ bf16[D, K]^T) + bilinearly interpolated 2D pos embedding -> bf16[N, D].
// Grid: ((D + 3) / 4, N, 1), Block: (128, 1, 1) [4 warps x 32 lanes].
extern "C" __global__ __launch_bounds__(128) void tf_mg_vis_patch_embed(
    const float* __restrict__ pixels,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ pos_emb,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K,
    int D,
    int gh,
    int gw,
    int pos_h,
    int pos_w,
    int use_ij
) {
    const int r = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (r >= N || d >= D) return;

    const int k4 = K >> 2;
    const float4* xr = reinterpret_cast<const float4*>(pixels + static_cast<size_t>(r) * K);
    const __nv_bfloat162* wr = reinterpret_cast<const __nv_bfloat162*>(W + static_cast<size_t>(d) * K);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = xr[i];
        const float2 w01 = __bfloat1622float2(wr[2 * i]);
        const float2 w23 = __bfloat1622float2(wr[2 * i + 1]);
        acc += xv.x * w01.x + xv.y * w01.y + xv.z * w23.x + xv.w * w23.y;
    }
    acc = mg_vis_warp_sum(acc);

    if (lane == 0) {
        const int gh_eff = (use_ij != 0) ? gh : gw;
        const int gw_eff = (use_ij != 0) ? gw : gh;
        const int py = r / gw_eff;
        const int px = r % gw_eff;
        const float h_pos = (static_cast<float>(py) + 0.5f) * (static_cast<float>(pos_h) / static_cast<float>(gh_eff)) - 0.5f;
        const float w_pos = (static_cast<float>(px) + 0.5f) * (static_cast<float>(pos_w) / static_cast<float>(gw_eff)) - 0.5f;
        const int hf = static_cast<int>(floorf(h_pos));
        const int wf = static_cast<int>(floorf(w_pos));
        const int hc = hf + 1;
        const int wc = wf + 1;
        const float h_frac = h_pos - static_cast<float>(hf);
        const float w_frac = w_pos - static_cast<float>(wf);

        const bool hf_ok = (hf >= 0 && hf < pos_h);
        const bool hc_ok = (hc >= 0 && hc < pos_h);
        const bool wf_ok = (wf >= 0 && wf < pos_w);
        const bool wc_ok = (wc >= 0 && wc < pos_w);

        const int hf_c = max(0, min(hf, pos_h - 1));
        const int hc_c = max(0, min(hc, pos_h - 1));
        const int wf_c = max(0, min(wf, pos_w - 1));
        const int wc_c = max(0, min(wc, pos_w - 1));

        const float w00 = (hf_ok && wf_ok) ? ((1.0f - h_frac) * (1.0f - w_frac)) : 0.0f;
        const float w01 = (hf_ok && wc_ok) ? ((1.0f - h_frac) * w_frac) : 0.0f;
        const float w10 = (hc_ok && wf_ok) ? (h_frac * (1.0f - w_frac)) : 0.0f;
        const float w11 = (hc_ok && wc_ok) ? (h_frac * w_frac) : 0.0f;

        const size_t i00 = static_cast<size_t>(hf_c * pos_w + wf_c) * D + d;
        const size_t i01 = static_cast<size_t>(hf_c * pos_w + wc_c) * D + d;
        const size_t i10 = static_cast<size_t>(hc_c * pos_w + wf_c) * D + d;
        const size_t i11 = static_cast<size_t>(hc_c * pos_w + wc_c) * D + d;

        const float pval =
            w00 * __bfloat162float(pos_emb[i00]) +
            w01 * __bfloat162float(pos_emb[i01]) +
            w10 * __bfloat162float(pos_emb[i10]) +
            w11 * __bfloat162float(pos_emb[i11]);
        out[static_cast<size_t>(r) * D + d] = __float2bfloat16_rn(acc + pval);
    }
}

// Standard FP32 LayerNorm: y = ((x - mean) * rsqrt(var + eps)) * w + b. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_layer_norm(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ Y,
    int rows,
    int D,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = X + static_cast<size_t>(r) * D;
    __nv_bfloat16* yr = Y + static_cast<size_t>(r) * D;

    __shared__ float sm[10];

    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += __bfloat162float(xr[d]);
    sum = mg_vis_warp_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = mg_vis_warp_sum(v);
        if (lane == 0) sm[8] = v / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sm[8];

    float vsum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float diff = __bfloat162float(xr[d]) - mean;
        vsum += diff * diff;
    }
    vsum = mg_vis_warp_sum(vsum);
    if (lane == 0) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = mg_vis_warp_sum(v);
        if (lane == 0) sm[9] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[9];

    for (int d = tid; d < D; d += 256) {
        const float n = (__bfloat162float(xr[d]) - mean) * inv;
        yr[d] = __float2bfloat16_rn(n * __bfloat162float(W[d]) + __bfloat162float(B[d]));
    }
}

// Weightless FP32 RMSNorm (perception_emb_norm): y = x * rsqrt(mean(x^2) + eps). Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_rms_norm_weightless(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int rows,
    int D,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = X + static_cast<size_t>(r) * D;
    __nv_bfloat16* yr = Y + static_cast<size_t>(r) * D;

    __shared__ float sm[8];
    float ssq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __bfloat162float(xr[d]);
        ssq += v * v;
    }
    ssq = mg_vis_warp_sum(ssq);
    if (lane == 0) sm[warp] = ssq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = mg_vis_warp_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    for (int d = tid; d < D; d += 256) {
        yr[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv);
    }
}

// In-place y[r, d] += b[d]. Grid: ((D + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_add_bias(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ B,
    int rows,
    int D
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= D || r >= rows) return;
    const size_t i = static_cast<size_t>(r) * D + d;
    Y[i] = __float2bfloat16_rn(__bfloat162float(Y[i]) + __bfloat162float(B[d]));
}

// In-place y[r, d] = gelu_erf(y[r, d] + b[d]). Grid: ((D + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_bias_gelu(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ B,
    int rows,
    int D
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= D || r >= rows) return;
    const size_t i = static_cast<size_t>(r) * D + d;
    Y[i] = __float2bfloat16_rn(mg_vis_gelu_erf(__bfloat162float(Y[i]) + __bfloat162float(B[d])));
}

// In-place y[r, d] = gelu_erf(y[r, d]) (vision_adapter). Grid: ((D + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_gelu(
    __nv_bfloat16* __restrict__ Y,
    int rows,
    int D
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= D || r >= rows) return;
    const size_t i = static_cast<size_t>(r) * D + d;
    Y[i] = __float2bfloat16_rn(mg_vis_gelu_erf(__bfloat162float(Y[i])));
}

// Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d]. Grid: ((D + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_bias_res_add(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ upd,
    const __nv_bfloat16* __restrict__ B,
    int rows,
    int D
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= D || r >= rows) return;
    const size_t i = static_cast<size_t>(r) * D + d;
    res[i] = __float2bfloat16_rn(__bfloat162float(res[i]) + __bfloat162float(upd[i]) + __bfloat162float(B[d]));
}

// Row permutation: out[r, d] = in[perm[r], d] (D multiple of 4). Grid: (((D/4) + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_permute(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const uint32_t* __restrict__ perm,
    int rows,
    int D
) {
    const int d4 = D >> 2;
    const int x = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (x >= d4 || r >= rows) return;
    const uint32_t sr = perm[r];
    const uint2* s2 = reinterpret_cast<const uint2*>(src + static_cast<size_t>(sr) * D);
    uint2* o2 = reinterpret_cast<uint2*>(dst + static_cast<size_t>(r) * D);
    o2[x] = s2[x];
}

// In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]).
// Grid: (((n_heads * half_dim) + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_rope2d(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int rows,
    int n_heads,
    int head_dim,
    int half_dim
) {
    const int total = n_heads * half_dim;
    const int x = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (x >= total || r >= rows) return;
    const int h = x / half_dim;
    const int d = x % half_dim;
    const size_t row_base = static_cast<size_t>(r) * (n_heads * head_dim) + static_cast<size_t>(h) * head_dim;
    const size_t cs_idx = static_cast<size_t>(r) * half_dim + d;
    const float c = cos_tbl[cs_idx];
    const float s = sin_tbl[cs_idx];

    const float q0 = __bfloat162float(Q[row_base + d]);
    const float q1 = __bfloat162float(Q[row_base + d + half_dim]);
    Q[row_base + d] = __float2bfloat16_rn(q0 * c - q1 * s);
    Q[row_base + d + half_dim] = __float2bfloat16_rn(q1 * c + q0 * s);

    const float k0 = __bfloat162float(K[row_base + d]);
    const float k1 = __bfloat162float(K[row_base + d + half_dim]);
    K[row_base + d] = __float2bfloat16_rn(k0 * c - k1 * s);
    K[row_base + d + half_dim] = __float2bfloat16_rn(k1 * c + k0 * s);
}

// Bidirectional tiled FlashAttention for ViT (head_dim = 96, 16 heads).
// Grid: (n_heads, (rows + 3) / 4, 1), Block: (128, 1, 1) [4 warps x 32 lanes].
extern "C" __global__ __launch_bounds__(128) void tf_mg_vis_attn(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    const uint2* __restrict__ seg_bounds,
    int rows,
    int n_heads,
    int full_attn,
    float sm_scale
) {
    const int h = blockIdx.x;
    const int row0 = blockIdx.y * 4;
    if (h >= n_heads || row0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = row0 + warp;
    const bool valid = (r < rows);
    const int H = n_heads * 96;
    const int h_off = h * 96;

    int my_start = 0;
    int my_end = rows;
    if (full_attn == 0 && valid) {
        const uint2 sb = seg_bounds[r];
        my_start = static_cast<int>(sb.x);
        my_end = static_cast<int>(sb.y);
    }

    int k_start = 0;
    int k_end = rows;
    if (full_attn == 0) {
        k_start = rows;
        k_end = 0;
        for (int q = 0; q < 4; ++q) {
            if (row0 + q < rows) {
                const uint2 sb = seg_bounds[row0 + q];
                k_start = min(k_start, static_cast<int>(sb.x));
                k_end = max(k_end, static_cast<int>(sb.y));
            }
        }
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (valid) {
        const __nv_bfloat16* qp = Q + static_cast<size_t>(r) * H + h_off;
        q0 = __bfloat162float(qp[lane]) * sm_scale;
        q1 = __bfloat162float(qp[lane + 32]) * sm_scale;
        q2 = __bfloat162float(qp[lane + 64]) * sm_scale;
    }

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    __shared__ __nv_bfloat16 tk[16][96];
    __shared__ __nv_bfloat16 tv[16][96];

    for (int kb = k_start; kb < k_end; kb += 16) {
        const int tile_len = min(16, k_end - kb);
        const int total_elems = tile_len * 96;
        for (int idx = tid; idx < total_elems; idx += 128) {
            const int kk = idx / 96;
            const int dd = idx % 96;
            const size_t off = static_cast<size_t>(kb + kk) * H + h_off + dd;
            tk[kk][dd] = K[off];
            tv[kk][dd] = V[off];
        }
        __syncthreads();

        if (valid) {
            for (int kk = 0; kk < tile_len; ++kk) {
                const int k_idx = kb + kk;
                if (k_idx < my_start || k_idx >= my_end) continue;
                const float partial =
                    q0 * __bfloat162float(tk[kk][lane]) +
                    q1 * __bfloat162float(tk[kk][lane + 32]) +
                    q2 * __bfloat162float(tk[kk][lane + 64]);
                const float score = mg_vis_warp_sum(partial);
                const float m_new = fmaxf(m, score);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float p = expf(score - m_new);
                l = l * alpha + p;
                a0 = a0 * alpha + p * __bfloat162float(tv[kk][lane]);
                a1 = a1 * alpha + p * __bfloat162float(tv[kk][lane + 32]);
                a2 = a2 * alpha + p * __bfloat162float(tv[kk][lane + 64]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16* op = O + static_cast<size_t>(r) * H + h_off;
        op[lane] = __float2bfloat16_rn(a0 * inv_l);
        op[lane + 32] = __float2bfloat16_rn(a1 * inv_l);
        op[lane + 64] = __float2bfloat16_rn(a2 * inv_l);
    }
}

// Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
// Grid: ((D + 255) / 256, (gh/2) * (gw/2), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_video_pool(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int gh,
    int gw,
    int D
) {
    const int oh = gh >> 1;
    const int ow = gw >> 1;
    const int n_out = oh * ow;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int y = blockIdx.y;
    if (c >= D || y >= n_out) return;
    const int ry = y / ow;
    const int rx = y % ow;
    const size_t r00 = static_cast<size_t>((ry * 2) * gw + (rx * 2)) * D + c;
    const size_t r01 = static_cast<size_t>((ry * 2) * gw + (rx * 2 + 1)) * D + c;
    const size_t r10 = static_cast<size_t>((ry * 2 + 1) * gw + (rx * 2)) * D + c;
    const size_t r11 = static_cast<size_t>((ry * 2 + 1) * gw + (rx * 2 + 1)) * D + c;
    const float avg = 0.25f * (
        __bfloat162float(src[r00]) +
        __bfloat162float(src[r01]) +
        __bfloat162float(src[r10]) +
        __bfloat162float(src[r11]));
    dst[static_cast<size_t>(y) * D + c] = __float2bfloat16_rn(avg);
}

// 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
// Grid: ((D + 255) / 256, (gh/2) * (gw/2), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tf_mg_vis_pixel_shuffle(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int gh,
    int gw,
    int D
) {
    const int oh = gh >> 1;
    const int ow = gw >> 1;
    const int n_out = oh * ow;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int y = blockIdx.y;
    if (c >= D || y >= n_out) return;
    const int ty = y / ow;
    const int tx = y % ow;
    const __nv_bfloat16 v0 = src[static_cast<size_t>((ty * 2) * gw + (tx * 2)) * D + c];
    const __nv_bfloat16 v1 = src[static_cast<size_t>((ty * 2) * gw + (tx * 2 + 1)) * D + c];
    const __nv_bfloat16 v2 = src[static_cast<size_t>((ty * 2 + 1) * gw + (tx * 2)) * D + c];
    const __nv_bfloat16 v3 = src[static_cast<size_t>((ty * 2 + 1) * gw + (tx * 2 + 1)) * D + c];
    __nv_bfloat16* op = dst + static_cast<size_t>(y) * (D * 4) + static_cast<size_t>(c) * 4;
    op[0] = v0;
    op[1] = v1;
    op[2] = v2;
    op[3] = v3;
}
