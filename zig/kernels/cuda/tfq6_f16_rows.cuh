// Dense TFQ v6 at 6 bits on FP16 inputs: su * x through FWHT-128, rounded once; tensor-core dots, summed in FP32.
#pragma once
#include "tfq6_f16.cuh"

constexpr uint32_t kTfq6F16Block = 64u * 48u; // a 128x128 block's words

// The rows turned by su and FWHT-128 into FP16 (grid=(nbc / 8, rows)).
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_f16_rotate(
    const void* __restrict__ x, const uint16_t* __restrict__ su, uint2* __restrict__ xr,
    uint32_t C, uint32_t orig_C, uint32_t ldx, uint32_t in_f32
) {
    const uint32_t bc = blockIdx.x * 8u + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31u;
    if (bc >= C >> 7) return;
    const uint32_t col = bc * 128u + lane * 4u;
    float4 v = tfq6_load4_x(x, static_cast<uint64_t>(row) * ldx, col, orig_C ? orig_C : C, in_f32);
    v = tfq6_mul_half4(v, su, col);
    tfq6_fwht128_simd4(v, lane);
    xr[(static_cast<uint64_t>(row) * C + col) >> 2] = tfq6_f16_pack(v);
}

// A lane's words of a warp's 16 outputs by 128 inputs, asked for a column block ahead of their use.
struct Tfq6F16Words {
    uint32_t lo[8], hi[8];
    __device__ __forceinline__ void request(const uint32_t* __restrict__ w, uint32_t lane) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) tfq6_load_steps<12>(w + i * 8u * 48u, lane, lo[i], hi[i]);
    }
};

template <uint32_t BM>
__device__ __forceinline__ void tfq6_f16_stage(
    uint8_t* to, const uint32_t* __restrict__ xr, uint32_t row0, uint32_t rows, uint32_t nbc, uint32_t bc, uint32_t tid
) {
    #pragma unroll
    for (uint32_t c = tid; c < BM * 16u; c += 256u) {
        const uint32_t r = c >> 4, at = (c & 15u) * 16u;
        const bool ok = row0 + r < rows;
        const uint32_t* from = ok ? xr + (static_cast<uint64_t>(row0 + r) * nbc + bc) * 64u + at / 4u : xr;
        tf_common::cp16z(to + r * kTfq6F16Pitch + at, from, ok);
    }
    tf_common::cp_commit();
}

// Rows [blockIdx.x * BM, + BM) by block row blockIdx.y's 128 outputs: K in `slices`, one a 16-row block, else in order.
template <uint32_t BM>
__device__ __forceinline__ void tfq6_f16_tile(
    Tfq6F16Smem<BM>& sm, const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv, const uint32_t* __restrict__ xr, void* __restrict__ out, float* __restrict__ partials,
    uint32_t rows, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t slices, uint32_t out_f32
) {
    constexpr uint32_t MT = BM / 16u;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * BM, br = blockIdx.y, nbc = C >> 7, per = (nbc + slices - 1u) / slices;
    const bool apart = BM == 16u && slices > 1u;
    const uint32_t first = apart ? min(blockIdx.z * per, nbc) : 0u, last = apart ? min(first + per, nbc) : nbc;
    const uint32_t* w = words + static_cast<uint64_t>(br) * nbc * kTfq6F16Block + warp * 48u;
    const __half* sc = reinterpret_cast<const __half*>(scales) + static_cast<uint64_t>(br) * nbc;
    const float unit = __uint_as_float(Tfq6RateTraits<12>::unit_u32);
    float acc[MT][2][4] = {}, sum[MT][2][4] = {};
    Tfq6F16Words now;
    if (first < last) {
        now.request(w + static_cast<uint64_t>(first) * kTfq6F16Block, lane);
        tfq6_f16_stage<BM>(sm.u.x[0], xr, row0, rows, nbc, first, tid);
    }
    uint32_t left = per;
    #pragma unroll 1
    for (uint32_t bc = first; bc < last; ++bc) {
        const uint32_t at = (bc - first) & 1u;
        tf_common::cp_wait<0>();
        __syncthreads();
        if (bc + 1u < last) tfq6_f16_stage<BM>(sm.u.x[at ^ 1u], xr, row0, rows, nbc, bc + 1u, tid);
        uint32_t b[8][4];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t lo, hi;
            tfq6_decode_words_i8<12>(now.lo[i], now.hi[i], lane, lo, hi);
            tfq6_f16_weights(lo, hi, b[i]);
        }
        if (bc + 1u < last) now.request(w + static_cast<uint64_t>(bc + 1u) * kTfq6F16Block, lane);
        tfq6_f16_dots<MT>(b, __half2float(sc[bc]) * unit, sm.u.x[at], rows - row0, lane, acc);
        if (!apart && (--left == 0u || bc + 1u == last)) {
            left = per;
            #pragma unroll
            for (uint32_t i = 0u; i < MT * 8u; ++i) {
                sum[i >> 3][(i >> 2) & 1u][i & 3u] += acc[i >> 3][(i >> 2) & 1u][i & 3u];
                acc[i >> 3][(i >> 2) & 1u][i & 3u] = 0.0f;
            }
        }
    }
    if (apart) {
        const uint32_t g = lane >> 2, t = lane & 3u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t row = row0 + g + (i >> 1) * 8u;
            if (row >= rows) continue;
            float* p = partials + ((static_cast<uint64_t>(row) * (N >> 7) + br) * slices + blockIdx.z) * 128u + warp * 16u + t * 2u + (i & 1u);
            p[0] = acc[0][0][i];
            p[8] = acc[0][1][i];
        }
        return;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t m = 0u; m < MT; ++m) tfq6_f16_put(sum[m], sm.u.y + m * 16u * 128u, warp, lane);
    __syncthreads();
    const uint32_t col = br * 128u + lane * 4u;
    #pragma unroll
    for (uint32_t r = warp; r < BM; r += 8u) {
        if (row0 + r >= rows) break;
        float4 v = *reinterpret_cast<const float4*>(sm.u.y + r * 128u + lane * 4u);
        tfq6_fwht128_simd4(v, lane);
        v = tfq6_mul_half4(v, sv, col);
        tfq6_store4_y(out, static_cast<uint64_t>(row0 + r) * ldo, col, orig_N ? orig_N : N, v, out_f32);
    }
}

// 16 rows a block, then a prompt's 64; grid=(rows / BM, N / 128[, slices]), so blocks on the same weights run together.
#define TFQ6_F16(NAME, BM) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* sv, const uint32_t* xr, void* out, float* partials, \
    uint32_t rows, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t slices, uint32_t out_f32 \
) { \
    __shared__ Tfq6F16Smem<BM> sm; \
    tfq6_f16_tile<BM>(sm, words, scales, sv, xr, out, partials, rows, N, C, orig_N, ldo, slices, out_f32); \
}
TFQ6_F16(tf_tfq6_f16_rows, 16)
TFQ6_F16(tf_tfq6_f16_prompt, 64)
#undef TFQ6_F16
