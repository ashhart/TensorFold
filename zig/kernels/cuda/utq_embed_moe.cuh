// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "utq_common.cuh"

namespace utq {

// Device-side expert grouping and 64-row tile builder (uses atomicAdd for slot scatter).
__device__ __forceinline__ void utq_build_expert_tiles_impl(
    const uint32_t* __restrict__ d_eids,
    uint32_t slots,
    uint32_t topk,
    uint32_t E,
    uint32_t max_tiles,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_tile_offsets,
    uint32_t* __restrict__ d_write_pos,
    UtqExpertTile* __restrict__ d_tiles,
    uint32_t* __restrict__ d_src_tok,
    uint32_t* __restrict__ d_grp_eid,
    uint32_t* __restrict__ d_slot_map) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_row_w[8];
    __shared__ uint32_t s_tile_w[8];

    for (uint32_t e = tid; e < E; e += 256u) d_counts[e] = 0u;
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const uint32_t e = d_eids[s];
        if (e < E) atomicAdd(&d_counts[e], 1u);
    }
    __syncthreads();

    uint32_t row_carry = 0u;
    uint32_t tile_carry = 0u;
    for (uint32_t base = 0u; base < E; base += 256u) {
        const uint32_t e = base + tid;
        const uint32_t c = (e < E) ? d_counts[e] : 0u;
        const uint32_t nt = (c + 127u) >> 7;

        uint32_t ir = c;
        uint32_t it = nt;
        #pragma unroll
        for (uint32_t d = 1u; d <= 16u; d <<= 1) {
            const uint32_t pr = __shfl_up_sync(0xFFFFFFFFu, ir, d);
            const uint32_t pt = __shfl_up_sync(0xFFFFFFFFu, it, d);
            if (lane >= d) {
                ir += pr;
                it += pt;
            }
        }
        if (lane == 31u) {
            s_row_w[warp] = ir;
            s_tile_w[warp] = it;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t wr = (lane < 8u) ? s_row_w[lane] : 0u;
            uint32_t wt = (lane < 8u) ? s_tile_w[lane] : 0u;
            #pragma unroll
            for (uint32_t d = 1u; d <= 4u; d <<= 1) {
                const uint32_t pwr = __shfl_up_sync(0xFFFFFFFFu, wr, d);
                const uint32_t pwt = __shfl_up_sync(0xFFFFFFFFu, wt, d);
                if (lane >= d) {
                    wr += pwr;
                    wt += pwt;
                }
            }
            if (lane < 8u) {
                s_row_w[lane] = wr;
                s_tile_w[lane] = wt;
            }
        }
        __syncthreads();

        const uint32_t wb_r = (warp > 0u) ? s_row_w[warp - 1u] : 0u;
        const uint32_t wb_t = (warp > 0u) ? s_tile_w[warp - 1u] : 0u;
        if (e < E) {
            const uint32_t off_r = row_carry + wb_r + ir - c;
            const uint32_t off_t = tile_carry + wb_t + it - nt;
            d_offsets[e] = off_r;
            d_tile_offsets[e] = off_t;
            d_write_pos[e] = off_r;
        }
        row_carry += s_row_w[7];
        tile_carry += s_tile_w[7];
        __syncthreads();
    }

    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t cnt = d_counts[e];
        if (cnt == 0u) continue;
        const uint32_t base_row = d_offsets[e];
        const uint32_t base_tile = d_tile_offsets[e];
        const uint32_t nt = (cnt + 127u) >> 7;
        for (uint32_t t = 0u; t < nt; ++t) {
            if (base_tile + t >= max_tiles) break;
            const uint32_t m_off = t * 128u;
            const uint32_t m_cnt = (cnt - m_off < 128u) ? (cnt - m_off) : 128u;
            d_tiles[base_tile + t] = UtqExpertTile{ e, base_row + m_off, m_cnt, 0u };
        }
    }
    for (uint32_t t = tile_carry + tid; t < max_tiles; t += 256u) {
        d_tiles[t] = UtqExpertTile{ 0u, 0u, 0u, 0u };
    }
    for (uint32_t r = row_carry + tid; r < slots; r += 256u) {
        d_src_tok[r] = 0u;
        d_grp_eid[r] = 0u;
    }
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const uint32_t e = d_eids[s];
        if (e < E) {
            const uint32_t dst = atomicAdd(&d_write_pos[e], 1u);
            d_src_tok[dst] = s / topk;
            d_grp_eid[dst] = e;
            d_slot_map[s] = dst;
        } else {
            d_slot_map[s] = 0xFFFFFFFFu;
        }
    }
}

}
