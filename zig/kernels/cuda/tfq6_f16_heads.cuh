// A 6-bit TFQ v6 matrix a head on FP16 inputs: each head's columns of a row by its own blocks, as tfq6_f16_rows.cuh.
#pragma once
#include "tfq6_f16_rows.cuh"
#include "tfq6_moe_f16.cuh"

template <uint32_t BM>
struct Tfq6F16HeadSmem {
    alignas(16) union {
        uint8_t x[(kTfq6F16Ahead + 8u) * kTfq6F16Pitch];
        float y[BM * 128u];
    } u;
};

// Rows [blockIdx.x * BM, + BM) of head blockIdx.z by its block row blockIdx.y; su and sv step by su_head and sv_head.
template <uint32_t BM>
__device__ __forceinline__ void tfq6_f16_head(
    Tfq6F16HeadSmem<BM>& sm, uint32_t* src, const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su, const uint16_t* __restrict__ sv, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, uint32_t rows, uint32_t N, uint32_t C, uint32_t orig_C, uint32_t ldx, uint32_t x_head,
    uint32_t ldo, uint32_t out_head, uint32_t su_head, uint32_t sv_head
) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * BM, br = blockIdx.y, h = blockIdx.z, nbc = C >> 7, nb = min(BM, rows - row0);
    const uint64_t at = (static_cast<uint64_t>(h) * (N >> 7) + br) * nbc;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(12u, lane);
    float acc[BM / 16u][2][4] = {};
    if (tid < nb) src[tid] = row0 + tid;
    __syncthreads();
    tfq6_f16_turned<BM>(
        words + at * kTfq6F16Block, reinterpret_cast<const __half*>(scales) + at, su + static_cast<uint64_t>(h) * su_head, d,
        x + static_cast<uint64_t>(h) * x_head, ldx, C, orig_C, 0u, src, nb, sm.u.x, warp, lane, acc);
    __syncthreads();
    #pragma unroll
    for (uint32_t m = 0u; m < BM / 16u; ++m) tfq6_f16_put(acc[m], sm.u.y + m * 16u * 128u, warp, lane);
    __syncthreads();
    const uint32_t col = br * 128u + lane * 4u;
    #pragma unroll
    for (uint32_t r = warp; r < BM; r += 8u) {
        if (r >= nb) break;
        float4 v = *reinterpret_cast<const float4*>(sm.u.y + r * 128u + lane * 4u);
        tfq6_fwht128_simd4(v, lane);
        v = tfq6_mul_half4(v, sv + static_cast<uint64_t>(h) * sv_head, col);
        tfq6_store4_y(out, static_cast<uint64_t>(row0 + r) * ldo + static_cast<uint64_t>(h) * out_head, col, N, v, 0u);
    }
}

// Up to 16 rows a block, then a prompt's 64; grid=(rows / BM, N / 128, heads).
#define TFQ6_F16_HEADS(NAME, BM) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* su, const uint16_t* sv, const __nv_bfloat16* x, \
    __nv_bfloat16* out, uint32_t rows, uint32_t N, uint32_t C, uint32_t orig_C, uint32_t ldx, uint32_t x_head, \
    uint32_t ldo, uint32_t out_head, uint32_t su_head, uint32_t sv_head \
) { \
    __shared__ uint32_t src[BM]; \
    __shared__ Tfq6F16HeadSmem<BM> sm; \
    tfq6_f16_head<BM>(sm, src, words, scales, su, sv, x, out, rows, N, C, orig_C, ldx, x_head, ldo, out_head, su_head, sv_head); \
}
TFQ6_F16_HEADS(tf_tfq6_f16_heads_16, 16)
TFQ6_F16_HEADS(tf_tfq6_f16_heads_64, 64)
#undef TFQ6_F16_HEADS
