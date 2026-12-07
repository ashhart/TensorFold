// TFQ5 Split-K decode for 2-8 rows: one weight decode per block feeds every row, each row in tfq5_decode_impl's order.
#pragma once
#include "tfq5_common.cuh"

constexpr uint32_t kTfq5RowsMax = 8u;

struct Tfq5RowsSmem {
    alignas(16) uint16_t lut[2048];
    alignas(16) float xrot[kTfq5RowsMax][128];
    alignas(16) float yrot[kTfq5RowsMax][128];
};

// Rows [blockIdx.z * per_block, + per_block) of `rows`; a row's sums, shuffles and epilogue match its one-row launch.
template <uint32_t RATE_X2>
__device__ void tfq5_decode_rows_impl(
    Tfq5RowsSmem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su, const uint16_t* __restrict__ sv,
    const void* __restrict__ x, void* __restrict__ out, float* __restrict__ partials,
    uint32_t N, uint32_t C, uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32,
    uint32_t rows, uint32_t per_block, uint64_t row_word_base
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, split_id = blockIdx.y;
    uint32_t row0 = blockIdx.z * per_block;
    uint32_t nr = rows - row0 < per_block ? rows - row0 : per_block;
    uint32_t nbr = N >> 7, nbc = C >> 7;
    uint32_t bc_per = (nbc + split_k - 1u) / split_k;
    uint32_t bc0 = split_id * bc_per;
    uint32_t bc1 = bc0 + bc_per;
    if (bc0 > nbc) bc0 = nbc;
    if (bc1 > nbc) bc1 = nbc;

    uint32_t g = lane >> 2, t = lane & 3u;
    float acc_lo[kTfq5RowsMax], acc_hi[kTfq5RowsMax];
    #pragma unroll
    for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) { acc_lo[r] = 0.0f; acc_hi[r] = 0.0f; }
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        if (warp < nr) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row0 + warp) * ldx + col, in_f32);
            vx = tfq5_mul_half4(vx, su, col);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(&sm.xrot[warp][lane * 4u]) = vx;
        }
        __syncthreads();

        uint64_t blk_idx = static_cast<uint64_t>(br) * nbc + bc;
        const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
        float fsc = __half2float(*reinterpret_cast<const __half*>(&scales[blk_idx]));
        float blo[kTfq5RowsMax], bhi[kTfq5RowsMax];
        #pragma unroll
        for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) { blo[r] = 0.0f; bhi[r] = 0.0f; }
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint16_t w[8];
            tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, sm.lut, w);
            float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w[0]));
            float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w[2]));
            float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&w[4]));
            float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&w[6]));
            #pragma unroll
            for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) {
                if (r < nr) {
                    float2 x01 = *reinterpret_cast<const float2*>(&sm.xrot[r][tc8 * 16u + 2u * t]);
                    float2 x89 = *reinterpret_cast<const float2*>(&sm.xrot[r][tc8 * 16u + 2u * t + 8u]);
                    blo[r] = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x89.x, fmaf(w23.y, x89.y, blo[r]))));
                    bhi[r] = fmaf(w45.x, x01.x, fmaf(w45.y, x01.y, fmaf(w67.x, x89.x, fmaf(w67.y, x89.y, bhi[r]))));
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) {
            acc_lo[r] = fmaf(blo[r], fsc, acc_lo[r]);
            acc_hi[r] = fmaf(bhi[r], fsc, acc_hi[r]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) {
        acc_lo[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[r], 1);
        acc_lo[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[r], 2);
        acc_hi[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[r], 1);
        acc_hi[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[r], 2);
    }

    if (split_k > 1u) {
        if (t == 0u) {
            #pragma unroll
            for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) {
                if (r < nr) {
                    uint64_t pbase = ((static_cast<uint64_t>(row0 + r) * nbr + br) * split_k + split_id) * 128ull;
                    partials[pbase + warp * 16u + g] = acc_lo[r];
                    partials[pbase + warp * 16u + g + 8u] = acc_hi[r];
                }
            }
        }
        return;
    }
    if (t == 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < kTfq5RowsMax; ++r) {
            sm.yrot[r][warp * 16u + g] = acc_lo[r];
            sm.yrot[r][warp * 16u + g + 8u] = acc_hi[r];
        }
    }
    __syncthreads();
    if (warp < nr) {
        float4 vy = *reinterpret_cast<const float4*>(&sm.yrot[warp][lane * 4u]);
        tfq5_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq5_mul_half4(vy, sv, col);
        tfq5_store4_y(out, static_cast<uint64_t>(row0 + warp) * ldo + col, vy, out_f32);
    }
}
