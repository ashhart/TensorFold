#pragma once
#include "tfq3_common.cuh"

namespace tfq3_prompt {

constexpr uint32_t ROWS = 4u;
constexpr uint32_t PLAN_TILE = 16u;
static_assert(PLAN_TILE % ROWS == 0u);

// A decoded fragment is shared; each row retains tfq3_dot1_acc's original FP32 operation order.
template <uint32_t R>
__device__ __forceinline__ void dot_rows(
    __half2 q0a, __half2 q0b, __half2 q1a, __half2 q1b,
    const __half* const (&x)[R], uint32_t cb, uint32_t count, float (&b0)[R], float (&b1)[R]
) {
    float2 g0a = __half22float2(q0a), g0b = __half22float2(q0b);
    float2 g1a = __half22float2(q1a), g1b = __half22float2(q1b);
    #pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        if (r < count) {
            uint2 raw = *reinterpret_cast<const uint2*>(x[r] + cb);
            float2 fa = __half22float2(tfq3_u32_to_h2(raw.x));
            float2 fb = __half22float2(tfq3_u32_to_h2(raw.y));
            b0[r] = fmaf(g0a.x, fa.x, fmaf(g0a.y, fa.y, fmaf(g0b.x, fb.x, fmaf(g0b.y, fb.y, b0[r]))));
            b1[r] = fmaf(g1a.x, fa.x, fmaf(g1a.y, fa.y, fmaf(g1b.x, fb.x, fmaf(g1b.y, fb.y, b1[r]))));
        }
    }
}

// Stream state, block-scale FMAs and warp reductions match tfq3_mv_range1 for every member.
template <uint32_t BITS, uint32_t R>
__device__ __forceinline__ void mv_rows(
    const uint32_t* __restrict__ w, const __half* __restrict__ scales, uint32_t n_bc,
    const Tfq3Tables* __restrict__ tables, const __half* const (&x)[R], uint32_t count,
    uint32_t lane, int2 home, float (&acc0)[R], float (&acc1)[R]
) {
    uint32_t st = tfq3_init_st<BITS>(w, 0u, lane);
    #pragma unroll
    for (uint32_t r = 0; r < R; ++r) acc0[r] = acc1[r] = 0.0f;
    for (uint32_t bc = 0; bc < n_bc; ++bc) {
        float b0[R] = {}, b1[R] = {};
        __half2 q0a, q0b, q1a, q1b;
        if constexpr (BITS == 4u) {
            const uint4* words = reinterpret_cast<const uint4*>(w);
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                uint4 v = __ldg(&words[(bc * 2u + h) * 32u + lane]);
                uint32_t packed[4] = {v.x, v.y, v.z, v.w};
                uint32_t cb = (bc << 7) + (h << 6) + static_cast<uint32_t>(home.x);
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    tfq3_q8_4b(st, packed[j], tables, q0a, q0b, q1a, q1b);
                    dot_rows(q0a, q0b, q1a, q1b, x, cb + j * 16u, count, b0, b1);
                }
            }
        } else if constexpr (BITS == 3u) {
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t* p = w + (static_cast<uint64_t>(bc) * 6ull + h * 3ull) * 32ull + lane;
                uint32_t a = __ldg(p), b = __ldg(p + 32), c = __ldg(p + 64);
                uint32_t packed[4] = {a >> 8, ((a << 16) | (b >> 16)) & 0xFFFFFFu,
                                      ((b << 8) | (c >> 24)) & 0xFFFFFFu, c & 0xFFFFFFu};
                uint32_t cb = (bc << 7) + (h << 6) + static_cast<uint32_t>(home.x);
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    tfq3_q8_3b(st, packed[j], tables, q0a, q0b, q1a, q1b);
                    dot_rows(q0a, q0b, q1a, q1b, x, cb + j * 16u, count, b0, b1);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t* p = w + (static_cast<uint64_t>(bc) * 10ull + h * 5ull) * 32ull + lane;
                uint32_t a = __ldg(p), b = __ldg(p + 32), c = __ldg(p + 64);
                uint32_t d = __ldg(p + 96), e = __ldg(p + 128);
                uint32_t hi[4] = {a >> 24, (b >> 16) & 255u, (c >> 8) & 255u, d & 255u};
                uint32_t lo[4] = {(a << 8) | (b >> 24), (b << 16) | (c >> 16), (c << 24) | (d >> 8), e};
                uint32_t cb = (bc << 7) + (h << 6) + static_cast<uint32_t>(home.x);
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    tfq3_q8_5b(st, hi[j], lo[j], tables, q0a, q0b, q1a, q1b);
                    dot_rows(q0a, q0b, q1a, q1b, x, cb + j * 16u, count, b0, b1);
                }
            }
        }
        float scale = __half2float(__ldg(scales + bc));
        #pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            if (r < count) {
                acc0[r] = fmaf(b0[r], scale, acc0[r]);
                acc1[r] = fmaf(b1[r], scale, acc1[r]);
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        if (r < count) {
            acc0[r] += __shfl_xor_sync(0xFFFFFFFFu, acc0[r], 1);
            acc0[r] += __shfl_xor_sync(0xFFFFFFFFu, acc0[r], 8);
            acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], 1);
            acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], 8);
        }
    }
}

template <uint32_t FIX_BITS = 0u, uint32_t R>
__device__ __forceinline__ void dispatch(
    uint32_t bits, const uint32_t* w, const __half* scales, uint32_t n_bc,
    const Tfq3Tables* tables, const __half* const (&x)[R], uint32_t count,
    uint32_t lane, int2 home, float (&a0)[R], float (&a1)[R]
) {
    if constexpr (FIX_BITS != 0u) bits = FIX_BITS;
    if (bits == 4u) mv_rows<4u>(w, scales, n_bc, tables, x, count, lane, home, a0, a1);
    else if (bits == 3u) mv_rows<3u>(w, scales, n_bc, tables, x, count, lane, home, a0, a1);
    else mv_rows<5u>(w, scales, n_bc, tables, x, count, lane, home, a0, a1);
}

struct Group {
    uint32_t expert, count, output_block, pairs[ROWS];
};

// Consecutive blocks visit row subgroups of the same 128-output tile.
__host__ __device__ constexpr uint2 weight_tile(uint32_t width, uint32_t bx, uint32_t by) {
    constexpr uint32_t subgroups = PLAN_TILE / ROWS;
    const uint32_t linear = by * width + bx;
    return {linear / subgroups, (linear % subgroups) * ROWS};
}
__device__ __forceinline__ bool group(
    const int32_t* items, const int32_t* counts, const int32_t* members, uint32_t experts, Group& g
) {
    if (blockIdx.z >= static_cast<uint32_t>(counts[0])) return false;
    const int32_t* item = items + blockIdx.z * 3u;
    const uint2 tile = weight_tile(gridDim.x, blockIdx.x, blockIdx.y);
    const uint32_t first = tile.y, count = static_cast<uint32_t>(item[2]);
    g.output_block = tile.x;
    g.expert = static_cast<uint32_t>(item[0]);
    if (g.expert >= experts || first >= count) return false;
    g.count = min(ROWS, count - first);
    #pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        g.pairs[r] = r < g.count ? static_cast<uint32_t>(members[item[1] + first + r]) : 0u;
    }
    return true;
}

} // namespace tfq3_prompt
