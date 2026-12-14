// TFQ6 A16 Split-K decode for 2-8 rows: one weight decode a block feeds every row, each in the one-row order.
#pragma once
#include "tfq6_common.cuh"

constexpr uint32_t kTfq6RowsMax = 8u;

// Rotated input blocks a stage holds, as (row, block) slots: 8 blocks a row up to 4 rows, 4 blocks past that.
constexpr uint32_t kTfq6RowsSlots = 32u;

struct Tfq6RowsSmem {
    alignas(16) float xrot[kTfq6RowsSlots][128];
    alignas(16) float yrot[kTfq6RowsMax][128];
};

// NR rows from row0; a row's sums, shuffles and epilogue match its one-row launch.
template <uint32_t RATE_X2, uint32_t NR>
__device__ __forceinline__ void tfq6_decode_a16_rows_nr(
    Tfq6RowsSmem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su, const uint16_t* __restrict__ sv,
    const void* __restrict__ x, void* __restrict__ out, float* __restrict__ partials,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, uint32_t ldx, uint32_t ldo,
    uint32_t split_k, uint32_t in_f32, uint32_t out_f32, uint32_t row0, uint64_t row_word_base
) {
    constexpr uint32_t nr = NR;
    constexpr uint32_t tw = 4u * RATE_X2;
    constexpr uint32_t bw = 64u * tw;
    const float unit = __uint_as_float(Tfq6RateTraits<RATE_X2>::unit_u32);
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x, split_id = blockIdx.y;
    uint32_t nbr = N >> 7, nbc = C >> 7;
    uint32_t eff_n = orig_N ? orig_N : N, eff_c = orig_C ? orig_C : C;
    uint32_t bc_per = (nbc + split_k - 1u) / split_k;
    uint32_t bc0 = min(split_id * bc_per, nbc), bc1 = min(bc0 + bc_per, nbc);
    uint32_t g = lane >> 2, t = lane & 3u;

    float acc_lo[NR], acc_hi[NR];
    #pragma unroll
    for (uint32_t r = 0u; r < NR; ++r) { acc_lo[r] = 0.0f; acc_hi[r] = 0.0f; }
    // A stage rotates kc blocks of every row at once (one sync), so the weight reads of its blocks run back to back.
    constexpr uint32_t kc = 8u < kTfq6RowsSlots / NR ? 8u : kTfq6RowsSlots / NR;
    for (uint32_t bc_base = bc0; bc_base < bc1; bc_base += kc) {
        uint32_t clen = min(kc, bc1 - bc_base);
        for (uint32_t s = warp; s < nr * clen; s += 8u) {
            uint32_t r = s / clen, k = s - r * clen;
            uint32_t col = (bc_base + k) * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x, static_cast<uint64_t>(row0 + r) * ldx, col, eff_c, in_f32);
            vx = tfq6_mul_half4(vx, su, col);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.xrot[r * kc + k] + lane * 4u) = vx;
        }
        __syncthreads();
        for (uint32_t k = 0u; k < clen; ++k) {
            uint32_t bc = bc_base + k;
            const uint32_t* blk_w = words + row_word_base + static_cast<uint64_t>(bc) * bw;
            const __half* sc = reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(br) * nbc + bc]);
            float fsc = __half2float(*sc) * unit;
            float blo[NR], bhi[NR];
            #pragma unroll
            for (uint32_t r = 0u; r < NR; ++r) { blo[r] = 0.0f; bhi[r] = 0.0f; }
            uint32_t w0[8], w1[8];  // the block's weight words in flight before any sums, as the one-row kernel has
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8)
                tfq6_load_steps<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, w0[tc8], w1[tc8]);
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_words_i8<RATE_X2>(w0[tc8], w1[tc8], lane, pk_lo, pk_hi);
                float4 w_lo = tfq6_unpack_i8_f4(pk_lo);
                float4 w_hi = tfq6_unpack_i8_f4(pk_hi);
                #pragma unroll
                for (uint32_t r = 0u; r < NR; ++r) {
                    float4 vx = *reinterpret_cast<const float4*>(sm.xrot[r * kc + k] + tc8 * 16u + t * 4u);
                    blo[r] = fmaf(w_lo.x, vx.x, fmaf(w_lo.y, vx.y, fmaf(w_lo.z, vx.z, fmaf(w_lo.w, vx.w, blo[r]))));
                    bhi[r] = fmaf(w_hi.x, vx.x, fmaf(w_hi.y, vx.y, fmaf(w_hi.z, vx.z, fmaf(w_hi.w, vx.w, bhi[r]))));
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < NR; ++r) {
                acc_lo[r] = fmaf(blo[r], fsc, acc_lo[r]);
                acc_hi[r] = fmaf(bhi[r], fsc, acc_hi[r]);
            }
        }
        if (bc_base + kc < bc1) __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < NR; ++r) {
        acc_lo[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[r], 1);
        acc_lo[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[r], 2);
        acc_hi[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[r], 1);
        acc_hi[r] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[r], 2);
    }

    if (split_k > 1u) {
        if (t == 0u) {
            #pragma unroll
            for (uint32_t r = 0u; r < NR; ++r) {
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
        for (uint32_t r = 0u; r < NR; ++r) {
            sm.yrot[r][warp * 16u + g] = acc_lo[r];
            sm.yrot[r][warp * 16u + g + 8u] = acc_hi[r];
        }
    }
    __syncthreads();
    if (warp < nr) {
        float4 vy = *reinterpret_cast<const float4*>(sm.yrot[warp] + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq6_mul_half4(vy, sv, col);
        tfq6_store4_y(out, static_cast<uint64_t>(row0 + warp) * ldo, col, eff_n, vy, out_f32);
    }
}

// Rows [blockIdx.z * per_block, + per_block) of `rows`, each row count its own unrolled body.
template <uint32_t RATE_X2>
__device__ void tfq6_decode_a16_rows_impl(
    Tfq6RowsSmem& sm,
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su, const uint16_t* __restrict__ sv,
    const void* __restrict__ x, void* __restrict__ out, float* __restrict__ partials,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, uint32_t ldx, uint32_t ldo,
    uint32_t split_k, uint32_t in_f32, uint32_t out_f32, uint32_t rows, uint32_t per_block, uint64_t row_word_base
) {
    uint32_t row0 = blockIdx.z * per_block;
    #define TFQ6_ROWS_NR(n) tfq6_decode_a16_rows_nr<RATE_X2, n>(sm, words, scales, su, sv, x, out, partials, N, C, \
        orig_N, orig_C, ldx, ldo, split_k, in_f32, out_f32, row0, row_word_base)
    switch (min(rows - row0, per_block)) {
        case 1u: TFQ6_ROWS_NR(1u); break; case 2u: TFQ6_ROWS_NR(2u); break;
        case 3u: TFQ6_ROWS_NR(3u); break; case 4u: TFQ6_ROWS_NR(4u); break;
        case 5u: TFQ6_ROWS_NR(5u); break; case 6u: TFQ6_ROWS_NR(6u); break;
        case 7u: TFQ6_ROWS_NR(7u); break; case 8u: TFQ6_ROWS_NR(8u); break;
        default: break;
    }
    #undef TFQ6_ROWS_NR
}

// A16 Split-K decode of 2-8 rows a block (grid=(N>>7, split_k, row groups)): every row as tf_tfq6_decode_a16 leaves it.
#define DEFINE_TFQ6_ROWS_KERNEL(R) \
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_decode_a16_rows_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* su, const uint16_t* sv, \
    const void* x, void* out, float* partials, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, \
    uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32, uint32_t rows, uint32_t per_block \
) { \
    __shared__ Tfq6RowsSmem sm; \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq6_decode_a16_rows_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, orig_N, orig_C, ldx, ldo, split_k, \
        in_f32, out_f32, rows, per_block, base); \
}
DEFINE_TFQ6_ROWS_KERNEL(3)
DEFINE_TFQ6_ROWS_KERNEL(4)
DEFINE_TFQ6_ROWS_KERNEL(5)
DEFINE_TFQ6_ROWS_KERNEL(6)
DEFINE_TFQ6_ROWS_KERNEL(7)
DEFINE_TFQ6_ROWS_KERNEL(8)
DEFINE_TFQ6_ROWS_KERNEL(9)
DEFINE_TFQ6_ROWS_KERNEL(10)
DEFINE_TFQ6_ROWS_KERNEL(11)
DEFINE_TFQ6_ROWS_KERNEL(12)
#undef DEFINE_TFQ6_ROWS_KERNEL

// Mixed-rate (FLAG_PER_ROWBLK_RATE) form of tf_tfq6_decode_a16_rows_r*.
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_decode_a16_rows_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su, const uint16_t* sv,
    const void* x, void* out, float* partials, const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, uint32_t ldx, uint32_t ldo,
    uint32_t split_k, uint32_t in_f32, uint32_t out_f32, uint32_t rows, uint32_t per_block
) {
    __shared__ Tfq6RowsSmem sm;
    uint32_t br = blockIdx.x;
    uint64_t base = rowblk_word_offs[br];
    #define DO_DA16R(R) tfq6_decode_a16_rows_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, orig_N, orig_C, \
        ldx, ldo, split_k, in_f32, out_f32, rows, per_block, base)
    TFQ6_MIXED_SWITCH(rowblk_rates[br], DO_DA16R)
    #undef DO_DA16R
}
