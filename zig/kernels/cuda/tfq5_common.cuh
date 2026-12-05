// TensorFold TFQ5 (1.5..5.0 bpw Gaussian Trellis) shared CUDA device helpers and uniform/mixed templates.
#pragma once
#include "common/qmm_frag.cuh"
#include "common/tfq5_mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

struct Tfq5DecSmem {
    alignas(16) uint16_t lut[2048];
    alignas(16) float xrot[128];
    alignas(16) float yrot[128];
};

struct Tfq5Pf16Smem {
    alignas(16) uint16_t lut[2048];
    alignas(16) union {
        __half a[64 * 136];
        float out[64 * 128];
    } u;
};

struct Tfq5Pf8Smem {
    alignas(16) uint8_t lut[2048];
    alignas(16) float xscale[64];
    alignas(16) union {
        uint8_t a8[64 * 144];
        float out[64 * 128];
    } u;
};

__device__ __forceinline__ void tfq5_fwht128_simd4(float4& v, uint32_t lane) {
    #pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

__device__ __forceinline__ float4 tfq5_load4_x(const void* x, uint64_t off, uint32_t in_f32) {
    if (in_f32) {
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + off);
    }
    uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + off);
    __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    float2 fa = __bfloat1622float2(a);
    float2 fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

__device__ __forceinline__ float4 tfq5_mul_half4(float4 v, const uint16_t* vec, uint32_t off) {
    if (!vec) return v;
    uint2 raw = *reinterpret_cast<const uint2*>(vec + off);
    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(v.x * fa.x, v.y * fa.y, v.z * fb.x, v.w * fb.y);
}

__device__ __forceinline__ void tfq5_store4_y(void* out, uint64_t off, float4 v, uint32_t out_f32) {
    if (out_f32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + off) = v;
        return;
    }
    __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
    __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + off) = raw;
}

template <uint32_t RATE_X2>
__device__ __forceinline__ uint32_t tfq5_vw(const uint32_t* __restrict__ tw, uint32_t idx) {
    constexpr uint32_t nwords = 4u * RATE_X2;
    if (idx == 0u) return 0x5A5Au;
    return (idx <= nwords) ? __ldg(tw + (idx - 1u)) : 0u;
}

template <uint32_t RATE_X2>
__device__ __forceinline__ uint64_t tfq5_lane_bits(const uint32_t* __restrict__ tw, uint32_t lane) {
    constexpr uint32_t k_even = RATE_X2 >> 1;
    uint32_t b0 = 16u + 4u * lane * RATE_X2 + k_even;
    uint32_t widx = b0 >> 5;
    uint32_t off = b0 & 31u;
    uint64_t t0 = static_cast<uint64_t>(tfq5_vw<RATE_X2>(tw, widx));
    uint64_t t1 = static_cast<uint64_t>(tfq5_vw<RATE_X2>(tw, widx + 1u));
    uint64_t hi = (t0 << 32) | t1;
    if (!off) return hi;
    uint64_t t2 = static_cast<uint64_t>(tfq5_vw<RATE_X2>(tw, widx + 2u));
    return (hi << off) | (t2 >> (32u - off));
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq5_decode_f16(
    const uint32_t* __restrict__ tw, uint32_t lane, const uint16_t* __restrict__ s_lut, uint16_t (&w)[8]
) {
    constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
    uint64_t bits = tfq5_lane_bits<RATE_X2>(tw, lane);
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        uint32_t s_e = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2)) & 0xFFFFu);
        uint32_t s_o = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFu);
        w[2u * pair] = s_lut[(s_e * 0x61C88647u) >> 21];
        w[2u * pair + 1u] = s_lut[(s_o * 0x61C88647u) >> 21];
    }
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq5_decode_e4m3(
    const uint32_t* __restrict__ tw, uint32_t lane, const uint8_t* __restrict__ s_lut, uint8_t (&w)[8]
) {
    constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
    uint64_t bits = tfq5_lane_bits<RATE_X2>(tw, lane);
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        uint32_t s_e = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2)) & 0xFFFFu);
        uint32_t s_o = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFu);
        w[2u * pair] = s_lut[(s_e * 0x61C88647u) >> 21];
        w[2u * pair + 1u] = s_lut[(s_o * 0x61C88647u) >> 21];
    }
}

// Warp-level Split-K decode parameterized by row_word_base and caller-owned shared memory.
template <uint32_t RATE_X2>
__device__ void tfq5_decode_impl(
    Tfq5DecSmem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su, const uint16_t* __restrict__ sv,
    const void* __restrict__ x, void* __restrict__ out, float* __restrict__ partials,
    uint32_t N, uint32_t C, uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32,
    uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, split_id = blockIdx.y, row = blockIdx.z;
    uint32_t nbr = N >> 7, nbc = C >> 7;
    uint32_t bc_per = (nbc + split_k - 1u) / split_k;
    uint32_t bc0 = split_id * bc_per;
    uint32_t bc1 = bc0 + bc_per;
    if (bc0 > nbc) bc0 = nbc;
    if (bc1 > nbc) bc1 = nbc;

    uint32_t g = lane >> 2, t = lane & 3u;
    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row) * ldx + col, in_f32);
            vx = tfq5_mul_half4(vx, su, col);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.xrot + lane * 4u) = vx;
        }
        __syncthreads();

        uint64_t blk_idx = static_cast<uint64_t>(br) * nbc + bc;
        const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
        float fsc = __half2float(*reinterpret_cast<const __half*>(&scales[blk_idx]));
        float blo = 0.0f, bhi = 0.0f;
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint16_t w[8];
            tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, sm.lut, w);
            float2 x01 = *reinterpret_cast<const float2*>(sm.xrot + tc8 * 16u + 2u * t);
            float2 x89 = *reinterpret_cast<const float2*>(sm.xrot + tc8 * 16u + 2u * t + 8u);
            float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w[0]));
            float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w[2]));
            float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&w[4]));
            float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&w[6]));
            blo = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x89.x, fmaf(w23.y, x89.y, blo))));
            bhi = fmaf(w45.x, x01.x, fmaf(w45.y, x01.y, fmaf(w67.x, x89.x, fmaf(w67.y, x89.y, bhi))));
        }
        acc_lo = fmaf(blo, fsc, acc_lo);
        acc_hi = fmaf(bhi, fsc, acc_hi);
        __syncthreads();
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

    if (split_k > 1u) {
        if (t == 0u) {
            uint64_t pbase = ((static_cast<uint64_t>(row) * nbr + br) * split_k + split_id) * 128ull;
            partials[pbase + warp * 16u + g] = acc_lo;
            partials[pbase + warp * 16u + g + 8u] = acc_hi;
        }
        return;
    }
    if (t == 0u) {
        sm.yrot[warp * 16u + g] = acc_lo;
        sm.yrot[warp * 16u + g + 8u] = acc_hi;
    }
    __syncthreads();
    if (warp == 0u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.yrot + lane * 4u);
        tfq5_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq5_mul_half4(vy, sv, col);
        tfq5_store4_y(out, static_cast<uint64_t>(row) * ldo + col, vy, out_f32);
    }
}

// BM=64, BN=128 direct mma.sync.aligned.m16n8k16 FP16 Tensor Core prefill using caller-owned SMEM.
template <uint32_t RATE_X2>
__device__ void tfq5_prefill_f16_impl(
    Tfq5Pf16Smem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv, const __half* __restrict__ x_rot, void* __restrict__ out,
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32, uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, m0 = blockIdx.y * 64u;
    uint32_t nbc = C >> 7;
    uint32_t g = lane >> 2, t2 = (lane & 3u) << 1;

    float acc[4][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[ms][i] = 0.0f;
    }

    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t chunk = tid + i * 256u;
            uint32_t r = chunk >> 4, c8 = (chunk & 15u) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < M) {
                v = __ldg(reinterpret_cast<const uint4*>(x_rot + static_cast<uint64_t>(m0 + r) * C + bc * 128u + c8));
            }
            *reinterpret_cast<uint4*>(sm.u.a + r * 136u + c8) = v;
        }
        __syncthreads();

        uint64_t blk_idx = static_cast<uint64_t>(br) * nbc + bc;
        const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
        float fsc = __half2float(*reinterpret_cast<const __half*>(&scales[blk_idx]));
        float blk_acc[4][8];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) blk_acc[ms][i] = 0.0f;
        }

        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint16_t w[8];
            tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, sm.lut, w);
            uint32_t b_lo[2] = {
                static_cast<uint32_t>(w[0]) | (static_cast<uint32_t>(w[1]) << 16),
                static_cast<uint32_t>(w[2]) | (static_cast<uint32_t>(w[3]) << 16),
            };
            uint32_t b_hi[2] = {
                static_cast<uint32_t>(w[4]) | (static_cast<uint32_t>(w[5]) << 16),
                static_cast<uint32_t>(w[6]) | (static_cast<uint32_t>(w[7]) << 16),
            };
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                const __half* a0p = sm.u.a + (ms * 16u + g) * 136u + tc8 * 16u + t2;
                const __half* a1p = a0p + 8u * 136u;
                uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(a0p),
                    *reinterpret_cast<const uint32_t*>(a1p),
                    *reinterpret_cast<const uint32_t*>(a0p + 8u),
                    *reinterpret_cast<const uint32_t*>(a1p + 8u),
                };
                float d0[4] = {blk_acc[ms][0], blk_acc[ms][1], blk_acc[ms][2], blk_acc[ms][3]};
                float d1[4] = {blk_acc[ms][4], blk_acc[ms][5], blk_acc[ms][6], blk_acc[ms][7]};
                qmm_frag::mma_f16_v(d0, a, b_lo);
                qmm_frag::mma_f16_v(d1, a, b_hi);
                blk_acc[ms][0] = d0[0]; blk_acc[ms][1] = d0[1]; blk_acc[ms][2] = d0[2]; blk_acc[ms][3] = d0[3];
                blk_acc[ms][4] = d1[0]; blk_acc[ms][5] = d1[1]; blk_acc[ms][6] = d1[2]; blk_acc[ms][7] = d1[3];
            }
        }
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) acc[ms][i] = fmaf(blk_acc[ms][i], fsc, acc[ms][i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        uint32_t r0 = ms * 16u + g;
        uint32_t c0 = warp * 16u + t2;
        sm.u.out[r0 * 128u + c0] = acc[ms][0];
        sm.u.out[r0 * 128u + c0 + 1u] = acc[ms][1];
        sm.u.out[(r0 + 8u) * 128u + c0] = acc[ms][2];
        sm.u.out[(r0 + 8u) * 128u + c0 + 1u] = acc[ms][3];
        sm.u.out[r0 * 128u + c0 + 8u] = acc[ms][4];
        sm.u.out[r0 * 128u + c0 + 9u] = acc[ms][5];
        sm.u.out[(r0 + 8u) * 128u + c0 + 8u] = acc[ms][6];
        sm.u.out[(r0 + 8u) * 128u + c0 + 9u] = acc[ms][7];
    }
    __syncthreads();

    uint32_t out_col = br * 128u + lane * 4u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t r = warp + k * 8u;
        if (m0 + r < M) {
            float4 vy = *reinterpret_cast<const float4*>(sm.u.out + r * 128u + lane * 4u);
            tfq5_fwht128_simd4(vy, lane);
            vy = tfq5_mul_half4(vy, sv, out_col);
            tfq5_store4_y(out, static_cast<uint64_t>(m0 + r) * ldo + out_col, vy, out_f32);
        }
    }
}

#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ void tfq5_mma_e4m3_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    tf_tfq5_mma::mma_e4m3_v(d, a, b);
}

__device__ __forceinline__ uint32_t tfq5_pack_e4m3_quad(uint32_t p, uint32_t lane, uint32_t src0, uint32_t src1) {
    uint32_t v0 = __shfl_sync(0xFFFFFFFFu, p, src0);
    uint32_t v1 = __shfl_sync(0xFFFFFFFFu, p, src1);
    return ((lane & 3u) < 2u) ? ((v0 & 0xFFFFu) | ((v1 & 0xFFFFu) << 16)) : ((v0 >> 16) | (v1 & 0xFFFF0000u));
}

// BM=64, BN=128 FP8 m16n8k32 (e4m3 x e4m3) Tensor Core prefill using caller-owned SMEM.
template <uint32_t RATE_X2>
__device__ void tfq5_prefill_fp8_impl(
    Tfq5Pf8Smem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv, const __half* __restrict__ x_rot, void* __restrict__ out,
    uint32_t M, uint32_t N, uint32_t C, uint32_t ldo, uint32_t out_f32, uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, m0 = blockIdx.y * 64u;
    uint32_t nbc = C >> 7;
    uint32_t g = lane >> 2, t = lane & 3u;
    uint32_t src0 = (lane & ~3u) | ((t & 1u) << 1), src1 = src0 | 1u;

    float acc[4][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[ms][i] = 0.0f;
    }

    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t r = warp + k * 8u;
            float4 vx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + r < M) {
                uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                    x_rot + static_cast<uint64_t>(m0 + r) * C + bc * 128u + lane * 4u
                ));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                vx = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
            float amax = fmaxf(fmaxf(fabsf(vx.x), fabsf(vx.y)), fmaxf(fabsf(vx.z), fabsf(vx.w)));
            #pragma unroll
            for (uint32_t d = 16u; d >= 1u; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            float xsc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            if (lane == 0u) sm.xscale[r] = xsc;
            float inv = 1.0f / xsc;
            uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(vx.x * inv, vx.y * inv), __NV_SATFINITE, __NV_E4M3);
            uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(vx.z * inv, vx.w * inv), __NV_SATFINITE, __NV_E4M3);
            uint32_t packed = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            *reinterpret_cast<uint32_t*>(sm.u.a8 + r * 144u + lane * 4u) = packed;
        }
        __syncthreads();

        uint64_t blk_idx = static_cast<uint64_t>(br) * nbc + bc;
        const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
        float fsc = __half2float(*reinterpret_cast<const __half*>(&scales[blk_idx]));
        float blk_acc[4][8];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) blk_acc[ms][i] = 0.0f;
        }

        #pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint8_t w0[8], w1[8];
            tfq5_decode_e4m3<RATE_X2>(blk_w + (8u * (2u * tk) + warp) * tw, lane, sm.lut, w0);
            tfq5_decode_e4m3<RATE_X2>(blk_w + (8u * (2u * tk + 1u) + warp) * tw, lane, sm.lut, w1);
            uint32_t p0_lo = static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 8)
                | (static_cast<uint32_t>(w0[2]) << 16) | (static_cast<uint32_t>(w0[3]) << 24);
            uint32_t p0_hi = static_cast<uint32_t>(w0[4]) | (static_cast<uint32_t>(w0[5]) << 8)
                | (static_cast<uint32_t>(w0[6]) << 16) | (static_cast<uint32_t>(w0[7]) << 24);
            uint32_t p1_lo = static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 8)
                | (static_cast<uint32_t>(w1[2]) << 16) | (static_cast<uint32_t>(w1[3]) << 24);
            uint32_t p1_hi = static_cast<uint32_t>(w1[4]) | (static_cast<uint32_t>(w1[5]) << 8)
                | (static_cast<uint32_t>(w1[6]) << 16) | (static_cast<uint32_t>(w1[7]) << 24);

            uint32_t b_lo[2] = {
                tfq5_pack_e4m3_quad(p0_lo, lane, src0, src1),
                tfq5_pack_e4m3_quad(p1_lo, lane, src0, src1),
            };
            uint32_t b_hi[2] = {
                tfq5_pack_e4m3_quad(p0_hi, lane, src0, src1),
                tfq5_pack_e4m3_quad(p1_hi, lane, src0, src1),
            };

            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                const uint8_t* a0p = sm.u.a8 + (ms * 16u + g) * 144u + tk * 32u + t * 4u;
                const uint8_t* a1p = a0p + 8u * 144u;
                uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(a0p),
                    *reinterpret_cast<const uint32_t*>(a1p),
                    *reinterpret_cast<const uint32_t*>(a0p + 16u),
                    *reinterpret_cast<const uint32_t*>(a1p + 16u),
                };
                float d0[4] = {blk_acc[ms][0], blk_acc[ms][1], blk_acc[ms][2], blk_acc[ms][3]};
                float d1[4] = {blk_acc[ms][4], blk_acc[ms][5], blk_acc[ms][6], blk_acc[ms][7]};
                tfq5_mma_e4m3_v(d0, a, b_lo);
                tfq5_mma_e4m3_v(d1, a, b_hi);
                blk_acc[ms][0] = d0[0]; blk_acc[ms][1] = d0[1]; blk_acc[ms][2] = d0[2]; blk_acc[ms][3] = d0[3];
                blk_acc[ms][4] = d1[0]; blk_acc[ms][5] = d1[1]; blk_acc[ms][6] = d1[2]; blk_acc[ms][7] = d1[3];
            }
        }
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            float sc0 = fsc * sm.xscale[ms * 16u + g];
            float sc1 = fsc * sm.xscale[ms * 16u + g + 8u];
            acc[ms][0] = fmaf(blk_acc[ms][0], sc0, acc[ms][0]);
            acc[ms][1] = fmaf(blk_acc[ms][1], sc0, acc[ms][1]);
            acc[ms][2] = fmaf(blk_acc[ms][2], sc1, acc[ms][2]);
            acc[ms][3] = fmaf(blk_acc[ms][3], sc1, acc[ms][3]);
            acc[ms][4] = fmaf(blk_acc[ms][4], sc0, acc[ms][4]);
            acc[ms][5] = fmaf(blk_acc[ms][5], sc0, acc[ms][5]);
            acc[ms][6] = fmaf(blk_acc[ms][6], sc1, acc[ms][6]);
            acc[ms][7] = fmaf(blk_acc[ms][7], sc1, acc[ms][7]);
        }
        __syncthreads();
    }

    uint32_t t2 = t << 1;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        uint32_t r0 = ms * 16u + g;
        uint32_t c0 = warp * 16u + t2;
        sm.u.out[r0 * 128u + c0] = acc[ms][0];
        sm.u.out[r0 * 128u + c0 + 1u] = acc[ms][1];
        sm.u.out[(r0 + 8u) * 128u + c0] = acc[ms][2];
        sm.u.out[(r0 + 8u) * 128u + c0 + 1u] = acc[ms][3];
        sm.u.out[r0 * 128u + c0 + 8u] = acc[ms][4];
        sm.u.out[r0 * 128u + c0 + 9u] = acc[ms][5];
        sm.u.out[(r0 + 8u) * 128u + c0 + 8u] = acc[ms][6];
        sm.u.out[(r0 + 8u) * 128u + c0 + 9u] = acc[ms][7];
    }
    __syncthreads();

    uint32_t out_col = br * 128u + lane * 4u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t r = warp + k * 8u;
        if (m0 + r < M) {
            float4 vy = *reinterpret_cast<const float4*>(sm.u.out + r * 128u + lane * 4u);
            tfq5_fwht128_simd4(vy, lane);
            vy = tfq5_mul_half4(vy, sv, out_col);
            tfq5_store4_y(out, static_cast<uint64_t>(m0 + r) * ldo + out_col, vy, out_f32);
        }
    }
}
#endif
