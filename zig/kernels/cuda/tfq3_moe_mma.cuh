#pragma once
// Grouped FP16 MMA CUDA TFQ3 (3/4/5-bit HeatAlloc) routed MoE kernels, included by tfq3_moe.cu.
#include "common/qmm_frag.cuh"
#include "tfq3_common.cuh"

__device__ __forceinline__ void tfq3_moe_stage_b24(__half* dst, __half2 q0a, __half2 q0b, __half2 q1a, __half2 q1b, int2 home) {
    __half2* p0 = reinterpret_cast<__half2*>(dst + home.y * 24 + home.x);
    __half2* p1 = reinterpret_cast<__half2*>(dst + (home.y + 8) * 24 + home.x);
    p0[0] = q0a; p0[1] = q0b; p1[0] = q1a; p1[1] = q1b;
}

__device__ __forceinline__ void tfq3_moe_load_b_16x16(uint32_t (&b_lo)[2], uint32_t (&b_hi)[2], const __half* __restrict__ tg_b, uint32_t lane) {
    uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* b0p = tg_b + g * 24u + t;
    const __half* b1p = b0p + 8u * 24u;
    b_lo[0] = *reinterpret_cast<const uint32_t*>(b0p);
    b_lo[1] = *reinterpret_cast<const uint32_t*>(b0p + 8u);
    b_hi[0] = *reinterpret_cast<const uint32_t*>(b1p);
    b_hi[1] = *reinterpret_cast<const uint32_t*>(b1p + 8u);
}

__device__ __forceinline__ void tfq3_moe_mma_f16_16x16x16_b(
    float (&b0)[8], const __half* __restrict__ tg_a, int kb, const uint32_t (&b_lo)[2], const uint32_t (&b_hi)[2], uint32_t lane
) {
    uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = tg_a + g * 136u + kb * 16 + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a[4] = {
        *reinterpret_cast<const uint32_t*>(a0p), *reinterpret_cast<const uint32_t*>(a1p),
        *reinterpret_cast<const uint32_t*>(a0p + 8u), *reinterpret_cast<const uint32_t*>(a1p + 8u),
    };
    float d0[4] = {b0[0], b0[1], b0[2], b0[3]};
    float d1[4] = {b0[4], b0[5], b0[6], b0[7]};
    qmm_frag::mma_f16_v(d0, a, b_lo);
    qmm_frag::mma_f16_v(d1, a, b_hi);
    b0[0] = d0[0]; b0[1] = d0[1]; b0[2] = d0[2]; b0[3] = d0[3];
    b0[4] = d1[0]; b0[5] = d1[1]; b0[6] = d1[2]; b0[7] = d1[3];
}

template <uint32_t BITS, uint32_t MS>
__device__ __forceinline__ void tfq3_moe_bc_mma(
    const uint32_t* __restrict__ w_s, const __half* __restrict__ sc0, uint32_t bc, const Tfq3Tables* __restrict__ T,
    uint32_t& st, uint32_t lane, int2 home, uint32_t nb, const __half* __restrict__ sm_a, __half* __restrict__ sm_b_warp,
    float (&acc)[MS][8]
) {
    float b0[MS][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
    }
    __half2 q0a, q0b, q1a, q1b;
    if constexpr (BITS == 4u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(bc) * 8ull * 32ull);
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint4 v = __ldg(&p[h * 32u + lane]);
            uint32_t uv[4] = {v.x, v.y, v.z, v.w};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_4b(st, uv[j], T, q0a, q0b, q1a, q1b);
                tfq3_moe_stage_b24(sm_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                uint32_t b_lo[2], b_hi[2];
                tfq3_moe_load_b_16x16(b_lo, b_hi, sm_b_warp, lane);
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS; ++ms)
                    if (ms * 16u < nb) tfq3_moe_mma_f16_16x16x16_b(b0[ms], sm_a + ms * 16u * 136u, kb + j, b_lo, b_hi, lane);
            }
        }
    } else if constexpr (BITS == 3u) {
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(bc) * 6ull + h * 3ull) * 32ull + lane;
            uint32_t a0 = __ldg(&p[0]), a1 = __ldg(&p[32]), a2 = __ldg(&p[64]);
            uint32_t mv[4] = {a0 >> 8, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu, a2 & 0xFFFFFFu};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_3b(st, mv[j], T, q0a, q0b, q1a, q1b);
                tfq3_moe_stage_b24(sm_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                uint32_t b_lo[2], b_hi[2];
                tfq3_moe_load_b_16x16(b_lo, b_hi, sm_b_warp, lane);
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS; ++ms)
                    if (ms * 16u < nb) tfq3_moe_mma_f16_16x16x16_b(b0[ms], sm_a + ms * 16u * 136u, kb + j, b_lo, b_hi, lane);
            }
        }
    } else {
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(bc) * 10ull + h * 5ull) * 32ull + lane;
            uint32_t w0 = __ldg(&p[0]), w1 = __ldg(&p[32]), w2 = __ldg(&p[64]), w3 = __ldg(&p[96]), w4 = __ldg(&p[128]);
            uint32_t hv[4] = {w0 >> 24, (w1 >> 16) & 255u, (w2 >> 8) & 255u, w3 & 255u};
            uint32_t lv[4] = {(w0 << 8) | (w1 >> 24), (w1 << 16) | (w2 >> 16), (w2 << 24) | (w3 >> 8), w4};
            int kb = static_cast<int>(h * 4u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3_q8_5b(st, hv[j], lv[j], T, q0a, q0b, q1a, q1b);
                tfq3_moe_stage_b24(sm_b_warp, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                uint32_t b_lo[2], b_hi[2];
                tfq3_moe_load_b_16x16(b_lo, b_hi, sm_b_warp, lane);
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS; ++ms)
                    if (ms * 16u < nb) tfq3_moe_mma_f16_16x16x16_b(b0[ms], sm_a + ms * 16u * 136u, kb + j, b_lo, b_hi, lane);
            }
        }
    }
    float fsv = __half2float(__ldg(&sc0[bc]));
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsv, acc[ms][i]);
    }
}

template <uint32_t MS>
__device__ __forceinline__ void tfq3_moe_store_acc_smem(
    float* __restrict__ sm_f, const float (&acc)[MS][8], uint32_t sg, uint32_t lane, uint32_t ms_off, uint32_t ms_cnt
) {
    uint32_t g = lane >> 2, t = (lane & 3u) << 1, col = sg * 16u + t;
    #pragma unroll
    for (uint32_t i = 0u; i < ms_cnt; ++i) {
        uint32_t rm = i * 16u, ms = ms_off + i;
        *reinterpret_cast<float2*>(sm_f + (rm + g) * 128u + col) = make_float2(acc[ms][0], acc[ms][1]);
        *reinterpret_cast<float2*>(sm_f + (rm + g) * 128u + col + 8u) = make_float2(acc[ms][4], acc[ms][5]);
        *reinterpret_cast<float2*>(sm_f + (rm + g + 8u) * 128u + col) = make_float2(acc[ms][2], acc[ms][3]);
        *reinterpret_cast<float2*>(sm_f + (rm + g + 8u) * 128u + col + 8u) = make_float2(acc[ms][6], acc[ms][7]);
    }
}

// Single-pass fused Gate+Up MMA (BM=16 or BM=32): loads X_rot once per bc, computes gate & up into acc_g/acc_u.
template <uint32_t BITS, uint32_t BM>
__device__ __noinline__ void tfq3_moe_gu_mma_1pass_bits(
    const uint32_t* __restrict__ wg, const uint32_t* __restrict__ wu, const __half* __restrict__ sg_p, const __half* __restrict__ su_p,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, __half* __restrict__ act_rot,
    const int32_t* __restrict__ sm_pairs, const uint32_t* __restrict__ sm_rows, uint32_t nb, uint32_t dims, uint32_t inter,
    uint32_t r0, float lim, uint32_t act_mode, __half* __restrict__ sm_a, __half* __restrict__ sm_b_warp,
    float* __restrict__ sm_fg, float* __restrict__ sm_fu
) {
    constexpr uint32_t MS = BM / 16u;
    constexpr uint32_t LOADS = (BM * 16u) / 256u;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, n_bc = dims >> 7;
    uint32_t st_g = tfq3_init_st<BITS>(wg, 0u, lane), st_u = tfq3_init_st<BITS>(wu, 0u, lane);
    int2 home = tfq3_frag_home(lane);
    float acc_g[MS][8], acc_u[MS][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc_g[ms][i] = 0.0f; acc_u[ms][i] = 0.0f; }
    }
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        #pragma unroll
        for (uint32_t u = 0u; u < LOADS; ++u) {
            uint32_t idx = tid + u * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 v = (rl < nb)
                ? *reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(sm_rows[rl]) * dims + (bc << 7) + cl)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sm_a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_moe_bc_mma<BITS, MS>(wg, sg_p, bc, T, st_g, lane, home, nb, sm_a, sm_b_warp, acc_g);
        tfq3_moe_bc_mma<BITS, MS>(wu, su_p, bc, T, st_u, lane, home, nb, sm_a, sm_b_warp, acc_u);
        __syncthreads();
    }
    tfq3_moe_store_acc_smem<MS>(sm_fg, acc_g, sg, lane, 0u, MS);
    tfq3_moe_store_acc_smem<MS>(sm_fu, acc_u, sg, lane, 0u, MS);
    __syncthreads();
    for (uint32_t m = sg; m < nb; m += 8u) {
        const float* yg = sm_fg + m * 128u;
        const float* yu = sm_fu + m * 128u;
        float4 gv = make_float4(yg[lane], yg[lane + 32u], yg[lane + 64u], yg[lane + 96u]);
        float4 uv = make_float4(yu[lane], yu[lane + 32u], yu[lane + 64u], yu[lane + 96u]);
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        float4 z;
        z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane +  0u);
        z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
        z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
        z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
        tfq3_fwht128_simd4(z, lane);
        __half* dst = act_rot + static_cast<uint64_t>(static_cast<uint32_t>(sm_pairs[m])) * inter + r0;
        dst[lane +  0u] = __float2half(z.x); dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z); dst[lane + 96u] = __float2half(z.w);
    }
}

// BM=64 two-pass Gate+Up MMA: Pass 1 stashes BF16 gate (exact for tfq3_glu), Pass 2 computes Up + SwiGLU + fwd-FWHT.
template <uint32_t BITS>
__device__ __noinline__ void tfq3_moe_gu_mma64_bits(
    const uint32_t* __restrict__ wg, const uint32_t* __restrict__ wu, const __half* __restrict__ sg_p, const __half* __restrict__ su_p,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, __half* __restrict__ act_rot,
    const int32_t* __restrict__ sm_pairs, const uint32_t* __restrict__ sm_rows, uint32_t nb, uint32_t dims, uint32_t inter,
    uint32_t r0, float lim, uint32_t act_mode, __nv_bfloat16* __restrict__ sm_g_bf16,
    __half* __restrict__ sm_a, __half* __restrict__ sm_b_warp, float* __restrict__ sm_f32
) {
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, n_bc = dims >> 7;
    int2 home = tfq3_frag_home(lane);
    float acc[4][8];
    {
        uint32_t st = tfq3_init_st<BITS>(wg, 0u, lane);
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
        }
        for (uint32_t bc = 0u; bc < n_bc; ++bc) {
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t idx = tid + u * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
                uint4 v = (rl < nb)
                    ? *reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(sm_rows[rl]) * dims + (bc << 7) + cl)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sm_a + rl * 136u + cl) = v;
            }
            __syncthreads();
            tfq3_moe_bc_mma<BITS, 4u>(wg, sg_p, bc, T, st, lane, home, nb, sm_a, sm_b_warp, acc);
            __syncthreads();
        }
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t row0 = half * 32u;
            if (row0 >= nb) break;
            uint32_t hnb = min(32u, nb - row0);
            tfq3_moe_store_acc_smem<4u>(sm_f32, acc, sg, lane, half * 2u, 2u);
            __syncthreads();
            for (uint32_t m = sg; m < hnb; m += 8u) {
                const float* yg = sm_f32 + m * 128u;
                float4 gv = make_float4(yg[lane], yg[lane + 32u], yg[lane + 64u], yg[lane + 96u]);
                tfq3_fwht128_simd4(gv, lane);
                __nv_bfloat16* dst = sm_g_bf16 + (row0 + m) * 128u;
                dst[lane +  0u] = __float2bfloat16(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u));
                dst[lane + 32u] = __float2bfloat16(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u));
                dst[lane + 64u] = __float2bfloat16(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u));
                dst[lane + 96u] = __float2bfloat16(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u));
            }
            __syncthreads();
        }
    }
    {
        uint32_t st = tfq3_init_st<BITS>(wu, 0u, lane);
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
        }
        for (uint32_t bc = 0u; bc < n_bc; ++bc) {
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t idx = tid + u * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
                uint4 v = (rl < nb)
                    ? *reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(sm_rows[rl]) * dims + (bc << 7) + cl)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sm_a + rl * 136u + cl) = v;
            }
            __syncthreads();
            tfq3_moe_bc_mma<BITS, 4u>(wu, su_p, bc, T, st, lane, home, nb, sm_a, sm_b_warp, acc);
            __syncthreads();
        }
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t row0 = half * 32u;
            if (row0 >= nb) break;
            uint32_t hnb = min(32u, nb - row0);
            tfq3_moe_store_acc_smem<4u>(sm_f32, acc, sg, lane, half * 2u, 2u);
            __syncthreads();
            for (uint32_t m = sg; m < hnb; m += 8u) {
                const float* yu = sm_f32 + m * 128u;
                float4 uv = make_float4(yu[lane], yu[lane + 32u], yu[lane + 64u], yu[lane + 96u]);
                tfq3_fwht128_simd4(uv, lane);
                const __nv_bfloat16* gb = sm_g_bf16 + (row0 + m) * 128u;
                float4 z;
                z.x = tfq3_glu(__bfloat162float(gb[lane +  0u]), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane +  0u);
                z.y = tfq3_glu(__bfloat162float(gb[lane + 32u]), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
                z.z = tfq3_glu(__bfloat162float(gb[lane + 64u]), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
                z.w = tfq3_glu(__bfloat162float(gb[lane + 96u]), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
                tfq3_fwht128_simd4(z, lane);
                __half* dst = act_rot + static_cast<uint64_t>(static_cast<uint32_t>(sm_pairs[row0 + m])) * inter + r0;
                dst[lane +  0u] = __float2half(z.x); dst[lane + 32u] = __float2half(z.y);
                dst[lane + 64u] = __float2half(z.z); dst[lane + 96u] = __float2half(z.w);
            }
            __syncthreads();
        }
    }
}

template <uint32_t BITS, uint32_t BM>
__device__ __noinline__ void tfq3_moe_down_mma_bits(
    const uint32_t* __restrict__ wd, const __half* __restrict__ sd_p, const Tfq3Tables* __restrict__ T,
    const __half* __restrict__ act_rot, void* __restrict__ ey, const int32_t* __restrict__ sm_pairs,
    uint32_t nb, uint32_t dims, uint32_t inter, uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32,
    uint32_t r0, __half* __restrict__ sm_a, __half* __restrict__ sm_b_warp, float* __restrict__ sm_f
) {
    constexpr uint32_t MS = BM / 16u;
    constexpr uint32_t LOADS = (BM * 16u) / 256u;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, n_bc = inter >> 7;
    uint32_t st = tfq3_init_st<BITS>(wd, 0u, lane);
    int2 home = tfq3_frag_home(lane);
    float acc[MS][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        #pragma unroll
        for (uint32_t u = 0u; u < LOADS; ++u) {
            uint32_t idx = tid + u * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 v = (rl < nb)
                ? *reinterpret_cast<const uint4*>(act_rot + static_cast<uint64_t>(static_cast<uint32_t>(sm_pairs[rl])) * inter + (bc << 7) + cl)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sm_a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_moe_bc_mma<BITS, MS>(wd, sd_p, bc, T, st, lane, home, nb, sm_a, sm_b_warp, acc);
        __syncthreads();
    }
    tfq3_moe_store_acc_smem<MS>(sm_f, acc, sg, lane, 0u, MS);
    __syncthreads();
    for (uint32_t m = sg; m < nb; m += 8u) {
        const float* ys = sm_f + m * 128u;
        float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint32_t pair = static_cast<uint32_t>(sm_pairs[m]);
        uint32_t row = pair / pick_stride, slot = pair - row * pick_stride;
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + slot) * dims + r0;
        tfq3_store(ey, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), out_f32);
        tfq3_store(ey, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
        tfq3_store(ey, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
        tfq3_store(ey, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
    }
}

template <uint32_t BM>
__device__ __forceinline__ void tfq3_moe_gu_mma_1pass_entry(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, int32_t skip, float lim, uint32_t act_mode
) {
    uint32_t it = blockIdx.y;
    if (static_cast<int32_t>(it) >= __ldg(counts)) return;
    int32_t eid = __ldg(items + 3u * it);
    if (eid == skip || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    uint32_t first = static_cast<uint32_t>(__ldg(items + 3u * it + 1u));
    uint32_t nb = static_cast<uint32_t>(__ldg(items + 3u * it + 2u));
    if (nb == 0u) return;

    __shared__ union {
        struct { __half a[BM * 136]; __half b[8][16 * 24]; } ab;
        struct { float g[BM * 128]; float u[BM * 128]; } f;
    } sm;
    __shared__ int32_t sm_pairs[BM];
    __shared__ uint32_t sm_rows[BM];

    uint32_t tid = threadIdx.x, sg = tid >> 5;
    if (tid < nb) {
        int32_t pair = __ldg(members + first + tid);
        sm_pairs[tid] = pair;
        sm_rows[tid] = static_cast<uint32_t>(pair) / pick_stride;
    }
    __syncthreads();

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = em.b_bits, wpb = bits * 2u, n_bc = dims >> 7;
    uint32_t br = blockIdx.x, strip = br * 8u + sg, r0 = br * 128u;
    const uint32_t* wg = W + em.gate_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const uint32_t* wu = W + em.up_word_off   + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sg_p = scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* su_p = scales + em.up_sc_off   + static_cast<uint64_t>(br) * n_bc;

    if (bits == 4u) tfq3_moe_gu_mma_1pass_bits<4u, BM>(wg, wu, sg_p, su_p, T, X_rot, act_rot, sm_pairs, sm_rows, nb, dims, inter, r0, lim, act_mode, sm.ab.a, sm.ab.b[sg], sm.f.g, sm.f.u);
    else if (bits == 3u) tfq3_moe_gu_mma_1pass_bits<3u, BM>(wg, wu, sg_p, su_p, T, X_rot, act_rot, sm_pairs, sm_rows, nb, dims, inter, r0, lim, act_mode, sm.ab.a, sm.ab.b[sg], sm.f.g, sm.f.u);
    else tfq3_moe_gu_mma_1pass_bits<5u, BM>(wg, wu, sg_p, su_p, T, X_rot, act_rot, sm_pairs, sm_rows, nb, dims, inter, r0, lim, act_mode, sm.ab.a, sm.ab.b[sg], sm.f.g, sm.f.u);
}

template <uint32_t BM>
__device__ __forceinline__ void tfq3_moe_down_mma_entry(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, uint32_t out_slot_stride, int32_t skip, uint32_t out_f32
) {
    uint32_t it = blockIdx.y;
    if (static_cast<int32_t>(it) >= __ldg(counts)) return;
    int32_t eid = __ldg(items + 3u * it);
    if (eid == skip || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    uint32_t first = static_cast<uint32_t>(__ldg(items + 3u * it + 1u));
    uint32_t nb = static_cast<uint32_t>(__ldg(items + 3u * it + 2u));
    if (nb == 0u) return;

    __shared__ union {
        struct { __half a[BM * 136]; __half b[8][16 * 24]; } ab;
        float f[BM * 128];
    } sm;
    __shared__ int32_t sm_pairs[BM];

    uint32_t tid = threadIdx.x, sg = tid >> 5;
    if (tid < nb) sm_pairs[tid] = __ldg(members + first + tid);
    __syncthreads();

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = em.b_bits, wpb = bits * 2u, n_bc = inter >> 7;
    uint32_t br = blockIdx.x, strip = br * 8u + sg, r0 = br * 128u;
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sd_p = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;

    if (bits == 4u) tfq3_moe_down_mma_bits<4u, BM>(wd, sd_p, T, act_rot, ey, sm_pairs, nb, dims, inter, pick_stride, out_slot_stride, out_f32, r0, sm.ab.a, sm.ab.b[sg], sm.f);
    else if (bits == 3u) tfq3_moe_down_mma_bits<3u, BM>(wd, sd_p, T, act_rot, ey, sm_pairs, nb, dims, inter, pick_stride, out_slot_stride, out_f32, r0, sm.ab.a, sm.ab.b[sg], sm.f);
    else tfq3_moe_down_mma_bits<5u, BM>(wd, sd_p, T, act_rot, ey, sm_pairs, nb, dims, inter, pick_stride, out_slot_stride, out_f32, r0, sm.ab.a, sm.ab.b[sg], sm.f);
}

extern "C" {

// Grouped FP16 MMA MoE gate+up (BM=16, 1-pass): grid=(inter/128, max_items), block=256.
__global__ void tf_tfq3_moe_gu_swiglu_mma16(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, int32_t skip, float lim, uint32_t act_mode
) {
    tfq3_moe_gu_mma_1pass_entry<16u>(W, scales, metas, T, X_rot, items, counts, members, act_rot, dims, inter, experts, pick_stride, skip, lim, act_mode);
}

// Grouped FP16 MMA MoE gate+up (BM=32, 1-pass): grid=(inter/128, max_items), block=256.
__global__ void tf_tfq3_moe_gu_swiglu_mma32(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, int32_t skip, float lim, uint32_t act_mode
) {
    tfq3_moe_gu_mma_1pass_entry<32u>(W, scales, metas, T, X_rot, items, counts, members, act_rot, dims, inter, experts, pick_stride, skip, lim, act_mode);
}

// Grouped FP16 MMA MoE gate+up (BM=64, 2-pass BF16-stash): grid=(inter/128, max_items), block=256.
__global__ void __launch_bounds__(256, 2) tf_tfq3_moe_gu_swiglu_mma64(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, int32_t skip, float lim, uint32_t act_mode
) {
    uint32_t it = blockIdx.y;
    if (static_cast<int32_t>(it) >= __ldg(counts)) return;
    int32_t eid = __ldg(items + 3u * it);
    if (eid == skip || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    uint32_t first = static_cast<uint32_t>(__ldg(items + 3u * it + 1u));
    uint32_t nb = static_cast<uint32_t>(__ldg(items + 3u * it + 2u));
    if (nb == 0u) return;

    __shared__ struct {
        __nv_bfloat16 g_bf16[64 * 128];
        union {
            struct { __half a[64 * 136]; __half b[8][16 * 24]; } ab;
            float f[32 * 128];
        } u;
        int32_t pairs[64];
        uint32_t rows[64];
    } sm;

    uint32_t tid = threadIdx.x, sg = tid >> 5;
    if (tid < nb) {
        int32_t pair = __ldg(members + first + tid);
        sm.pairs[tid] = pair;
        sm.rows[tid] = static_cast<uint32_t>(pair) / pick_stride;
    }
    __syncthreads();

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = em.b_bits, wpb = bits * 2u, n_bc = dims >> 7;
    uint32_t br = blockIdx.x, strip = br * 8u + sg, r0 = br * 128u;
    const uint32_t* wg = W + em.gate_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const uint32_t* wu = W + em.up_word_off   + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sg_p = scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* su_p = scales + em.up_sc_off   + static_cast<uint64_t>(br) * n_bc;

    if (bits == 4u) tfq3_moe_gu_mma64_bits<4u>(wg, wu, sg_p, su_p, T, X_rot, act_rot, sm.pairs, sm.rows, nb, dims, inter, r0, lim, act_mode, sm.g_bf16, sm.u.ab.a, sm.u.ab.b[sg], sm.u.f);
    else if (bits == 3u) tfq3_moe_gu_mma64_bits<3u>(wg, wu, sg_p, su_p, T, X_rot, act_rot, sm.pairs, sm.rows, nb, dims, inter, r0, lim, act_mode, sm.g_bf16, sm.u.ab.a, sm.u.ab.b[sg], sm.u.f);
    else tfq3_moe_gu_mma64_bits<5u>(wg, wu, sg_p, su_p, T, X_rot, act_rot, sm.pairs, sm.rows, nb, dims, inter, r0, lim, act_mode, sm.g_bf16, sm.u.ab.a, sm.u.ab.b[sg], sm.u.f);
}

// Grouped FP16 MMA MoE down (BM=16): grid=(dims/128, max_items), block=256.
__global__ void tf_tfq3_moe_down_mma16(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, uint32_t out_slot_stride, int32_t skip, uint32_t out_f32
) {
    tfq3_moe_down_mma_entry<16u>(W, scales, metas, T, act_rot, items, counts, members, ey, dims, inter, experts, pick_stride, out_slot_stride, skip, out_f32);
}

// Grouped FP16 MMA MoE down (BM=32): grid=(dims/128, max_items), block=256.
__global__ void tf_tfq3_moe_down_mma32(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, uint32_t out_slot_stride, int32_t skip, uint32_t out_f32
) {
    tfq3_moe_down_mma_entry<32u>(W, scales, metas, T, act_rot, items, counts, members, ey, dims, inter, experts, pick_stride, out_slot_stride, skip, out_f32);
}

// Grouped FP16 MMA MoE down (BM=64): grid=(dims/128, max_items), block=256.
__global__ void tf_tfq3_moe_down_mma64(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, uint32_t out_slot_stride, int32_t skip, uint32_t out_f32
) {
    tfq3_moe_down_mma_entry<64u>(W, scales, metas, T, act_rot, items, counts, members, ey, dims, inter, experts, pick_stride, out_slot_stride, skip, out_f32);
}

} // extern "C"
