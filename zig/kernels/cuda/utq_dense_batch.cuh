// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "utq_decode_fast.cuh"

namespace utq {
template<int B, uint32_t R>
__device__ __forceinline__ void dense_batch_kloop(
    const uint32_t* __restrict__ words, const UtqLutSmem<2>& table,
    const uint16_t (&sx)[B][2048], uint32_t warp, uint32_t lane,
    uint32_t cb_count, int active, float (&even)[B], float (&odd)[B]) {
    constexpr uint32_t nwords = 4u * R;
    const UtqTileLoader<R> loader(lane);
    auto raw = loader.prefetch(words);
    for (uint32_t cb = 0; cb < cb_count; ++cb) {
        auto next = UtqTileLoader<R>::zero_raw();
        if (cb + 1 < cb_count) next = loader.prefetch(words + (cb + 1) * nwords);
        uint32_t st[8];
        loader.unpack(raw, st);
        float w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = table.lookup_i8_f32(st[i]);
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (b < active) {
                const uint4 v = reinterpret_cast<const uint4*>(sx[b])[warp * cb_count + cb];
                const uint32_t a[] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    even[b] = fmaf(w[2*j], __uint_as_float(a[j] << 16), even[b]);
                    odd[b] = fmaf(w[2*j+1], __uint_as_float(a[j] & 0xffff0000u), odd[b]);
                }
            }
        }
        raw = next;
    }
}

// Dense CB2 (R=8..12) uses one CTA per 32-row tile and up to B tokens with the original reduction and FMA chains.
template<int B, int W>
__device__ __forceinline__ void dense_batch_dispatch(
    UtqFusedDenseDesc desc, const uint16_t* __restrict__ x, const uint32_t* signs,
    float* __restrict__ partial, uint16_t* __restrict__ y, const int8_t* lut, int split, int rows, int bpw_x2) {
    static_assert((W == 4 && (B == 2 || B == 4)) || (W == 8 && (B == 4 || B == 8)));
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t rt = blockIdx.x, first = blockIdx.y * B, sk = blockIdx.z;
    const uint32_t total_rows = static_cast<uint32_t>(rows);
    if (first >= total_rows) return;
    const int active = (first + B <= total_rows) ? B : static_cast<int>(total_rows - first);
    const uint32_t K = desc.K, blocks = (K / 128) / split;
    const uint32_t cb_count = blocks * 16 / W;
    const uint32_t base = sk * blocks * 16 + warp * cb_count;
    const uint32_t* words;
    uint32_t local_rt;
    utq_resolve_fused_words(desc, rt, words, local_rt);
    words += (size_t(local_rt) * (K / 8) + base) * (4u * static_cast<uint32_t>(bpw_x2));
    __shared__ UtqLutSmem<2> table;
    alignas(16) __shared__ uint16_t sx[B][2048];
    alignas(16) __shared__ float sums[W][B][32];
    table.load(lut, tid);
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        if (b < active)
            utq_rot_slice_to_smem(x + size_t(first + b) * K, signs, sx[b],
                                  sk * blocks, blocks, warp, W, lane);
    }
    __syncthreads();

    float even[B] = {}, odd[B] = {};
    switch (bpw_x2) {
        case 8:  dense_batch_kloop<B, 8>(words, table, sx, warp, lane, cb_count, active, even, odd); break;
        case 9:  dense_batch_kloop<B, 9>(words, table, sx, warp, lane, cb_count, active, even, odd); break;
        case 10: dense_batch_kloop<B, 10>(words, table, sx, warp, lane, cb_count, active, even, odd); break;
        case 11: dense_batch_kloop<B, 11>(words, table, sx, warp, lane, cb_count, active, even, odd); break;
        case 12: dense_batch_kloop<B, 12>(words, table, sx, warp, lane, cb_count, active, even, odd); break;
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        if (b < active) sums[warp][b][lane] = even[b] + odd[b];
    }
    __syncthreads();
    for (int b = warp; b < active; b += W) {
        float sum = (sums[0][b][lane] + sums[1][b][lane]) +
                    (sums[2][b][lane] + sums[3][b][lane]);
        if constexpr (W == 8)
            sum += (sums[4][b][lane] + sums[5][b][lane]) +
                   (sums[6][b][lane] + sums[7][b][lane]);
        if (split == 1) {
            const float* scales;
            uint32_t col, n, local;
            utq_resolve_fused_epilogue(desc, rt, scales, col, n, local);
            const uint32_t row = local * 32 + lane;
            if (row < n) {
                const float value = (sum * LUT_UNIT_SCALE) * __ldg(scales + row);
                y[size_t(first + b) * desc.out_stride + col + row] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
            }
        } else {
            const size_t plane_row = size_t(sk) * total_rows + first + b;
            partial[plane_row * desc.total_n_rt * 32 + rt * 32 + lane] = sum;
        }
    }
}
} // namespace utq
