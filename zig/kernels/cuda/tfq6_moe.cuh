// TensorFold TFQ v6 zero-LUT CUDA MoE kernels: solo M=1, bit-exact A16 mid-M/prefill, A8 mma.sync.s8, and Ergo.
#pragma once
#include "tfq6_common.cuh"

template <uint32_t TILE_BM, uint32_t COL_STRIDE>
union Tfq6MoeBatchSm {
    float row_x[8][128];
    float col_x[128][COL_STRIDE];
    float y[TILE_BM][128];
};

struct Tfq6MoeA8Sm {
    alignas(16) uint8_t a8[16 * 144];
    alignas(16) float xsc[16];
    alignas(16) float y[16][128];
};

static_assert(sizeof(Tfq6MoeA8Sm) <= 49152, "Tfq6MoeA8Sm exceeds 48 KiB");

// Exact ascending FMA order shared between solo M=1 and batched A16 MoE (guarantees 0 bit diffs).
__device__ __forceinline__ void tfq6m_fma4_asc(float4 w, float4 vx, float& acc) {
    acc = fmaf(w.x, vx.x, acc);
    acc = fmaf(w.y, vx.y, acc);
    acc = fmaf(w.z, vx.z, acc);
    acc = fmaf(w.w, vx.w, acc);
}

// GROUP_LOADS: low rates load a block's eight steps before decoding. nbc: prefetch TFQ6M_AHEAD blocks on. Same sums.
template <uint32_t M_FIXED, bool HIGH_RATE, uint32_t TC8_UNROLL = 4u, bool GROUP_LOADS = false>
__device__ __forceinline__ void tfq6m_small_chunk_step(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    uint32_t bc_base, uint32_t clen, const Tfq6LaneDesc& d,
    const float (*row_x)[128], uint32_t warp, uint32_t lane,
    float (&acc_lo)[M_FIXED], float (&acc_hi)[M_FIXED], uint32_t nbc = 0u
) {
    uint32_t t = lane & 3u;
    uint32_t blk_words = d.tw() << 6;
    for (uint32_t k = 0u; k < clen; ++k) {
        uint32_t bc = bc_base + k;
        const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * blk_words;
        if (bc + TFQ6M_AHEAD < nbc) tfq6m_prefetch_block(blk_w + TFQ6M_AHEAD * blk_words, blk_words, warp * 32u + lane);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        float blo[M_FIXED], bhi[M_FIXED];
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) { blo[m] = 0.0f; bhi[m] = 0.0f; }
        if constexpr (GROUP_LOADS && TC8_UNROLL >= 4u && !HIGH_RATE) { // high rates' words would spill
            uint32_t w0[8], w1[8];
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                tfq6_load_steps_dyn<HIGH_RATE>(blk_w + (8u * i + warp) * d.tw(), d, lane, w0[i], w1[i]);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_words_i8_dyn<HIGH_RATE>(w0[i], w1[i], d, lane, pk_lo, pk_hi);
                float4 w_lo = tfq6_unpack_i8_f4(pk_lo);
                float4 w_hi = tfq6_unpack_i8_f4(pk_hi);
                #pragma unroll
                for (uint32_t m = 0u; m < M_FIXED; ++m) {
                    float4 vx = *reinterpret_cast<const float4*>(row_x[k * M_FIXED + m] + i * 16u + t * 4u);
                    tfq6m_fma4_asc(w_lo, vx, blo[m]);
                    tfq6m_fma4_asc(w_hi, vx, bhi[m]);
                }
            }
        } else {
            #pragma unroll TC8_UNROLL
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_steps_i8_dyn<HIGH_RATE>(blk_w + (8u * tc8 + warp) * d.tw(), d, lane, pk_lo, pk_hi);
                float4 w_lo = tfq6_unpack_i8_f4(pk_lo);
                float4 w_hi = tfq6_unpack_i8_f4(pk_hi);
                #pragma unroll
                for (uint32_t m = 0u; m < M_FIXED; ++m) {
                    float4 vx = *reinterpret_cast<const float4*>(row_x[k * M_FIXED + m] + tc8 * 16u + t * 4u);
                    tfq6m_fma4_asc(w_lo, vx, blo[m]);
                    tfq6m_fma4_asc(w_hi, vx, bhi[m]);
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            acc_lo[m] = fmaf(blo[m], fsc, acc_lo[m]);
            acc_hi[m] = fmaf(bhi[m], fsc, acc_hi[m]);
        }
    }
}

template <uint32_t M_FIXED, uint32_t BC_CHUNK, uint32_t TILE_BM, uint32_t COL_STRIDE, uint32_t TC8_UNROLL>
__device__ __forceinline__ void tfq6m_proj_small(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, const Tfq6LaneDesc& d,
    Tfq6MoeBatchSm<TILE_BM, COL_STRIDE>& sm, float (*y_out_sm)[128], uint32_t warp, uint32_t lane
) {
    uint32_t g = lane >> 2, t = lane & 3u;
    float acc_lo[M_FIXED], acc_hi[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += BC_CHUNK) {
        uint32_t bc_w = bc_base + ((M_FIXED == 1u) ? warp : (warp >> 1));
        uint32_t m_w = (M_FIXED == 1u) ? 0u : (warp & 1u);
        if (bc_w < nbc) {
            uint32_t src_row = s_src[m_w];
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x_in, static_cast<uint64_t>(src_row) * x_stride, col, dims_c, in_f32);
            vx = tfq6_mul_su(vx, su_sv, su_off, col, has_su);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.row_x[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(BC_CHUNK, nbc - bc_base);
        if (d.tw() <= 32u) tfq6m_small_chunk_step<M_FIXED, false, TC8_UNROLL>(row_w, row_sc, bc_base, clen, d, sm.row_x, warp, lane, acc_lo, acc_hi);
        else tfq6m_small_chunk_step<M_FIXED, true, TC8_UNROLL>(row_w, row_sc, bc_base, clen, d, sm.row_x, warp, lane, acc_lo, acc_hi);
        if (bc_base + BC_CHUNK < nbc) __syncthreads();
    }
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        acc_lo[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[m], 1); acc_lo[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[m], 2);
        acc_hi[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[m], 1); acc_hi[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[m], 2);
    }
    __syncthreads();
    if (t == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            y_out_sm[m][warp * 16u + g] = acc_lo[m];
            y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m];
        }
    }
}

template <uint32_t VEC_M, uint32_t TILE_BM, uint32_t COL_STRIDE, bool HIGH_RATE>
__device__ __forceinline__ void tfq6m_proj_vec(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, uint32_t nb, const Tfq6LaneDesc& d,
    Tfq6MoeBatchSm<TILE_BM, COL_STRIDE>& sm, float (*y_out_sm)[128], uint32_t warp, uint32_t lane
) {
    uint32_t g = lane >> 2, t = lane & 3u;
    float4 acc_lo[VEC_M], acc_hi[VEC_M];
    #pragma unroll
    for (uint32_t v = 0u; v < VEC_M; ++v) {
        acc_lo[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc_hi[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        for (uint32_t rl = warp; rl < nb; rl += 8u) {
            uint32_t src_row = s_src[rl];
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x_in, static_cast<uint64_t>(src_row) * x_stride, col, dims_c, in_f32);
            vx = tfq6_mul_su(vx, su_sv, su_off, col, has_su);
            tfq6_fwht128_simd4(vx, lane);
            sm.col_x[lane * 4u + 0u][rl] = vx.x;
            sm.col_x[lane * 4u + 1u][rl] = vx.y;
            sm.col_x[lane * 4u + 2u][rl] = vx.z;
            sm.col_x[lane * 4u + 3u][rl] = vx.w;
        }
        __syncthreads();
        const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (d.tw() << 6);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        float4 blo[VEC_M], bhi[VEC_M];
        #pragma unroll
        for (uint32_t v = 0u; v < VEC_M; ++v) {
            blo[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            bhi[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll 1
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t pk_lo, pk_hi;
            tfq6_decode_steps_i8_dyn<HIGH_RATE>(blk_w + (8u * tc8 + warp) * d.tw(), d, lane, pk_lo, pk_hi);
            uint32_t c0 = tc8 * 16u + t * 4u;
            int32_t pl = static_cast<int32_t>(pk_lo), ph = static_cast<int32_t>(pk_hi);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                float wl = static_cast<float>((pl << (24u - 8u * j)) >> 24);
                float wh = static_cast<float>((ph << (24u - 8u * j)) >> 24);
                #pragma unroll
                for (uint32_t v = 0u; v < VEC_M; ++v) {
                    float4 xv = *reinterpret_cast<const float4*>(&sm.col_x[c0 + j][4u * v]);
                    blo[v].x = fmaf(wl, xv.x, blo[v].x); blo[v].y = fmaf(wl, xv.y, blo[v].y);
                    blo[v].z = fmaf(wl, xv.z, blo[v].z); blo[v].w = fmaf(wl, xv.w, blo[v].w);
                    bhi[v].x = fmaf(wh, xv.x, bhi[v].x); bhi[v].y = fmaf(wh, xv.y, bhi[v].y);
                    bhi[v].z = fmaf(wh, xv.z, bhi[v].z); bhi[v].w = fmaf(wh, xv.w, bhi[v].w);
                }
            }
        }
        #pragma unroll
        for (uint32_t v = 0u; v < VEC_M; ++v) {
            acc_lo[v].x = fmaf(blo[v].x, fsc, acc_lo[v].x); acc_lo[v].y = fmaf(blo[v].y, fsc, acc_lo[v].y);
            acc_lo[v].z = fmaf(blo[v].z, fsc, acc_lo[v].z); acc_lo[v].w = fmaf(blo[v].w, fsc, acc_lo[v].w);
            acc_hi[v].x = fmaf(bhi[v].x, fsc, acc_hi[v].x); acc_hi[v].y = fmaf(bhi[v].y, fsc, acc_hi[v].y);
            acc_hi[v].z = fmaf(bhi[v].z, fsc, acc_hi[v].z); acc_hi[v].w = fmaf(bhi[v].w, fsc, acc_hi[v].w);
        }
        if (bc + 1u < nbc) __syncthreads();
    }
    #pragma unroll
    for (uint32_t v = 0u; v < VEC_M; ++v) {
        acc_lo[v].x += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].x, 1); acc_lo[v].x += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].x, 2);
        acc_lo[v].y += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].y, 1); acc_lo[v].y += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].y, 2);
        acc_lo[v].z += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].z, 1); acc_lo[v].z += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].z, 2);
        acc_lo[v].w += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].w, 1); acc_lo[v].w += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[v].w, 2);
        acc_hi[v].x += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].x, 1); acc_hi[v].x += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].x, 2);
        acc_hi[v].y += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].y, 1); acc_hi[v].y += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].y, 2);
        acc_hi[v].z += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].z, 1); acc_hi[v].z += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].z, 2);
        acc_hi[v].w += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].w, 1); acc_hi[v].w += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[v].w, 2);
    }
    __syncthreads();
    if (t == 0u) {
        #pragma unroll
        for (uint32_t v = 0u; v < VEC_M; ++v) {
            uint32_t m0 = 4u * v;
            if (m0 + 0u < nb) { y_out_sm[m0 + 0u][warp * 16u + g] = acc_lo[v].x; y_out_sm[m0 + 0u][warp * 16u + g + 8u] = acc_hi[v].x; }
            if (m0 + 1u < nb) { y_out_sm[m0 + 1u][warp * 16u + g] = acc_lo[v].y; y_out_sm[m0 + 1u][warp * 16u + g + 8u] = acc_hi[v].y; }
            if (m0 + 2u < nb) { y_out_sm[m0 + 2u][warp * 16u + g] = acc_lo[v].z; y_out_sm[m0 + 2u][warp * 16u + g + 8u] = acc_hi[v].z; }
            if (m0 + 3u < nb) { y_out_sm[m0 + 3u][warp * 16u + g] = acc_lo[v].w; y_out_sm[m0 + 3u][warp * 16u + g + 8u] = acc_hi[v].w; }
        }
    }
}

template <uint32_t MAX_VEC_M, uint32_t TILE_BM, uint32_t COL_STRIDE>
__device__ __forceinline__ void tfq6m_exact_proj(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6MoeBatchSm<TILE_BM, COL_STRIDE>& sm, float (*y_out_sm)[128], uint32_t warp, uint32_t lane
) {
    if (rate_x2 < 3u || rate_x2 > 12u) return;
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    constexpr uint32_t TU = (MAX_VEC_M >= 4u) ? 1u : 4u;
    if (nb == 1u) {
        tfq6m_proj_small<1u, 8u, TILE_BM, COL_STRIDE, TU>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, d, sm, y_out_sm, warp, lane);
    } else if (nb == 2u) {
        tfq6m_proj_small<2u, 4u, TILE_BM, COL_STRIDE, TU>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, d, sm, y_out_sm, warp, lane);
    } else if (nb <= 4u) {
        if (rate_x2 <= 8u) tfq6m_proj_vec<1u, TILE_BM, COL_STRIDE, false>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, nb, d, sm, y_out_sm, warp, lane);
        else tfq6m_proj_vec<1u, TILE_BM, COL_STRIDE, true>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, nb, d, sm, y_out_sm, warp, lane);
    } else if (nb <= 8u || MAX_VEC_M == 2u) {
        if (rate_x2 <= 8u) tfq6m_proj_vec<2u, TILE_BM, COL_STRIDE, false>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, nb, d, sm, y_out_sm, warp, lane);
        else tfq6m_proj_vec<2u, TILE_BM, COL_STRIDE, true>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, nb, d, sm, y_out_sm, warp, lane);
    } else {
        if (rate_x2 <= 8u) tfq6m_proj_vec<MAX_VEC_M, TILE_BM, COL_STRIDE, false>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, nb, d, sm, y_out_sm, warp, lane);
        else tfq6m_proj_vec<MAX_VEC_M, TILE_BM, COL_STRIDE, true>(row_w, row_sc, su_sv, su_off, has_su, x_in, x_stride, dims_c, in_f32, s_src, nbc, nb, d, sm, y_out_sm, warp, lane);
    }
}

// The A8 helpers' sums into y's rows (m16n8k32's two n8 halves of this warp's 16 columns).
__device__ __forceinline__ void tfq6m_put_a8(const float (&acc)[8], float (*y)[128], uint32_t nb, uint32_t warp, uint32_t lane) {
    uint32_t g = lane >> 2, c0 = warp * 16u + ((lane & 3u) << 1);
    if (g < nb) {
        y[g][c0] = acc[0]; y[g][c0 + 1u] = acc[1];
        y[g][c0 + 8u] = acc[4]; y[g][c0 + 9u] = acc[5];
    }
    if (g + 8u < nb) {
        y[g + 8u][c0] = acc[2]; y[g + 8u][c0 + 1u] = acc[3];
        y[g + 8u][c0 + 8u] = acc[6]; y[g + 8u][c0 + 9u] = acc[7];
    }
}

// Normative A8 mma.sync.aligned.m16n8k32.s8 single-projection MoE helper (TILE_BM=16, 18.5 KiB SMEM).
template <bool IS_INPUT_ROW>
__device__ __forceinline__ void tfq6m_proj_a8_mma(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_slots, uint32_t top_k, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6MoeA8Sm& sm, float (*y_out_sm)[128], uint32_t warp, uint32_t lane
) {
    if (rate_x2 < 3u || rate_x2 > 12u) return;
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t g = lane >> 2, t = lane & 3u;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        for (uint32_t rl = warp; rl < 16u; rl += 8u) {
            uint32_t pk = 0u;
            float sc = 0.0f;
            if (rl < nb) {
                uint32_t sl = s_slots[rl];
                uint32_t src_row = IS_INPUT_ROW ? (sl / top_k) : sl;
                uint32_t col = bc * 128u + lane * 4u;
                float4 vx = tfq6_load4_x(x_in, static_cast<uint64_t>(src_row) * x_stride, col, dims_c, in_f32);
                vx = tfq6_mul_su(vx, su_sv, su_off, col, has_su);
                tfq6_fwht128_simd4(vx, lane);
                tfq6_quant_a8_warp(vx, pk, sc);
            }
            *reinterpret_cast<uint32_t*>(sm.a8 + rl * 144u + lane * 4u) = pk;
            if (lane == 0u) sm.xsc[rl] = sc;
        }
        __syncthreads();
        const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (d.tw() << 6);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        int32_t d0[4] = { 0, 0, 0, 0 }, d1[4] = { 0, 0, 0, 0 };
        #pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint32_t b_lo[2], b_hi[2];
            if (rate_x2 <= 8u) {
                tfq6_decode_steps_i8_dyn<false>(blk_w + (8u * (2u * tk) + warp) * d.tw(), d, lane, b_lo[0], b_hi[0]);
                tfq6_decode_steps_i8_dyn<false>(blk_w + (8u * (2u * tk + 1u) + warp) * d.tw(), d, lane, b_lo[1], b_hi[1]);
            } else {
                tfq6_decode_steps_i8_dyn<true>(blk_w + (8u * (2u * tk) + warp) * d.tw(), d, lane, b_lo[0], b_hi[0]);
                tfq6_decode_steps_i8_dyn<true>(blk_w + (8u * (2u * tk + 1u) + warp) * d.tw(), d, lane, b_lo[1], b_hi[1]);
            }
            const uint8_t* a0p = sm.a8 + g * 144u + tk * 32u + t * 4u;
            const uint8_t* a1p = a0p + 8u * 144u;
            uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(a0p),
                *reinterpret_cast<const uint32_t*>(a1p),
                *reinterpret_cast<const uint32_t*>(a0p + 16u),
                *reinterpret_cast<const uint32_t*>(a1p + 16u),
            };
            tfq6_mma_s8(d0, a, b_lo);
            tfq6_mma_s8(d1, a, b_hi);
        }
        float sc0 = fsc * sm.xsc[g], sc1 = fsc * sm.xsc[g + 8u];
        acc[0] = fmaf(static_cast<float>(d0[0]), sc0, acc[0]); acc[1] = fmaf(static_cast<float>(d0[1]), sc0, acc[1]);
        acc[2] = fmaf(static_cast<float>(d0[2]), sc1, acc[2]); acc[3] = fmaf(static_cast<float>(d0[3]), sc1, acc[3]);
        acc[4] = fmaf(static_cast<float>(d1[0]), sc0, acc[4]); acc[5] = fmaf(static_cast<float>(d1[1]), sc0, acc[5]);
        acc[6] = fmaf(static_cast<float>(d1[2]), sc1, acc[6]); acc[7] = fmaf(static_cast<float>(d1[3]), sc1, acc[7]);
        if (bc + 1u < nbc) __syncthreads();
    }
    tfq6m_put_a8(acc, y_out_sm, nb, warp, lane);
}

// Solo M=1 fused gate+up+SwiGLU (2 KiB SMEM, 0 LUT, ping-pong 8-block parallel rotation, 0 bit diffs vs batched).
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_gu_swiglu(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks, void* __restrict__ act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) union { float x[8][128]; struct { float yg[128]; float yu[128]; } y; } sm;
    __shared__ Tfq6ExpertMeta s_em;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();

    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool g_su = (s_em.flags & 1u) != 0u, u_su = (s_em.flags & 4u) != 0u;
    bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    uint64_t x_base = static_cast<uint64_t>(row) * x_stride;
    float glo[1] = { 0.0f }, ghi[1] = { 0.0f }, ulo[1] = { 0.0f }, uhi[1] = { 0.0f };
    if (same_su) {
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
            uint32_t bc_w = bc_base + warp;
            if (bc_w < nbc) {
                uint32_t col = bc_w * 128u + lane * 4u;
                float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                vx = tfq6_mul_su(vx, su_sv, s_em.gate_su_off, col, g_su);
                tfq6_fwht128_simd4(vx, lane);
                *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
            }
            __syncthreads();
            uint32_t clen = min(8u, nbc - bc_base);
            #pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                uint32_t r2 = (pass == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
                uint64_t woff = (pass == 0u) ? s_em.gate_word_off : s_em.up_word_off;
                uint64_t scoff = (pass == 0u) ? s_em.gate_sc_off : s_em.up_sc_off;
                Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
                const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
                const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
                float lo[1] = { (pass == 0u) ? glo[0] : ulo[0] }, hi[1] = { (pass == 0u) ? ghi[0] : uhi[0] };
                if (r2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                else tfq6m_small_chunk_step<1u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                if (pass == 0u) { glo[0] = lo[0]; ghi[0] = hi[0]; } else { ulo[0] = lo[0]; uhi[0] = hi[0]; }
            }
            if (bc_base + 8u < nbc) __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            bool hsu = (pass == 0u) ? g_su : u_su;
            uint32_t soff = (pass == 0u) ? s_em.gate_su_off : s_em.up_su_off;
            uint32_t r2 = (pass == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
            uint64_t woff = (pass == 0u) ? s_em.gate_word_off : s_em.up_word_off;
            uint64_t scoff = (pass == 0u) ? s_em.gate_sc_off : s_em.up_sc_off;
            Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
            const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
            const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
            float lo[1] = { 0.0f }, hi[1] = { 0.0f };
            for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
                uint32_t bc_w = bc_base + warp;
                if (bc_w < nbc) {
                    uint32_t col = bc_w * 128u + lane * 4u;
                    float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                    vx = tfq6_mul_su(vx, su_sv, soff, col, hsu);
                    tfq6_fwht128_simd4(vx, lane);
                    *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
                }
                __syncthreads();
                uint32_t clen = min(8u, nbc - bc_base);
                if (r2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                else tfq6m_small_chunk_step<1u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                __syncthreads();
            }
            if (pass == 0u) { glo[0] = lo[0]; ghi[0] = hi[0]; } else { ulo[0] = lo[0]; uhi[0] = hi[0]; }
        }
    }
    glo[0] += __shfl_xor_sync(0xFFFFFFFFu, glo[0], 1); glo[0] += __shfl_xor_sync(0xFFFFFFFFu, glo[0], 2);
    ghi[0] += __shfl_xor_sync(0xFFFFFFFFu, ghi[0], 1); ghi[0] += __shfl_xor_sync(0xFFFFFFFFu, ghi[0], 2);
    ulo[0] += __shfl_xor_sync(0xFFFFFFFFu, ulo[0], 1); ulo[0] += __shfl_xor_sync(0xFFFFFFFFu, ulo[0], 2);
    uhi[0] += __shfl_xor_sync(0xFFFFFFFFu, uhi[0], 1); uhi[0] += __shfl_xor_sync(0xFFFFFFFFu, uhi[0], 2);
    __syncthreads();
    if (t == 0u) {
        sm.y.yg[warp * 16u + g] = glo[0]; sm.y.yg[warp * 16u + g + 8u] = ghi[0];
        sm.y.yu[warp * 16u + g] = ulo[0]; sm.y.yu[warp * 16u + g + 8u] = uhi[0];
    }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vg = *reinterpret_cast<const float4*>(sm.y.yg + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(sm.y.yu + lane * 4u);
        tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
        vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, (s_em.flags & 2u) != 0u);
        vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, (s_em.flags & 8u) != 0u);
        float4 va = make_float4(
            tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter, col, inter, va, act_f32);
    }
}

// Solo M=1 MoE down_proj (4 KiB SMEM, 0 LUT, writes zero on EP-in-TP eid=-1 sentinel, 0 bit diffs vs batched).
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_down(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ act_in, const int32_t* __restrict__ picks, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (warp == 0u) {
            uint32_t col = br * 128u + lane * 4u;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, make_float4(0.0f, 0.0f, 0.0f, 0.0f), out_f32);
        }
        return;
    }
    __shared__ alignas(16) union { float x[8][128]; float y[128]; } sm;
    Tfq6ExpertMeta em = metas[eid];
    uint32_t nbc = inter >> 7;
    bool d_su = (em.flags & 16u) != 0u, d_sv = (em.flags & 32u) != 0u;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    Tfq6LaneDesc dd = tfq6_make_lane_desc(em.down_rate_x2, lane);
    uint64_t act_base = static_cast<uint64_t>(slot_flat) * inter;

    float lo[1] = { 0.0f }, hi[1] = { 0.0f };
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(act_in, act_base, col, inter, act_f32);
            vx = tfq6_mul_su(vx, su_sv, em.down_su_off, col, d_su);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (em.down_rate_x2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(d_rw, d_sc, bc_base, clen, dd, sm.x, warp, lane, lo, hi, nbc);
        else tfq6m_small_chunk_step<1u, true>(d_rw, d_sc, bc_base, clen, dd, sm.x, warp, lane, lo, hi, nbc);
        if (bc_base + 8u < nbc) __syncthreads();
    }
    lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 1); lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 2);
    hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 1); hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 2);
    __syncthreads();
    if (t == 0u) { sm.y[warp * 16u + g] = lo[0]; sm.y[warp * 16u + g + 8u] = hi[0]; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vy = *reinterpret_cast<const float4*>(sm.y + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, d_sv);
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}

// Solo M=1 2-projection Ergo up_proj + bf16(relu(f32(u))^2) (4 KiB SMEM, 0 LUT, 0 bit diffs vs batched).
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_ergo_up_relu2(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks, void* __restrict__ act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) union { float x[8][128]; float y[128]; } sm;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    Tfq6ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool u_su = (em.flags & 4u) != 0u, u_sv = (em.flags & 8u) != 0u;
    const uint32_t* u_rw = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* u_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    Tfq6LaneDesc du = tfq6_make_lane_desc(em.up_rate_x2, lane);
    uint64_t x_base = static_cast<uint64_t>(row) * x_stride;

    float lo[1] = { 0.0f }, hi[1] = { 0.0f };
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
            vx = tfq6_mul_su(vx, su_sv, em.up_su_off, col, u_su);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (em.up_rate_x2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(u_rw, u_sc, bc_base, clen, du, sm.x, warp, lane, lo, hi, nbc);
        else tfq6m_small_chunk_step<1u, true>(u_rw, u_sc, bc_base, clen, du, sm.x, warp, lane, lo, hi, nbc);
        if (bc_base + 8u < nbc) __syncthreads();
    }
    lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 1); lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 2);
    hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 1); hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 2);
    __syncthreads();
    if (t == 0u) { sm.y[warp * 16u + g] = lo[0]; sm.y[warp * 16u + g + 8u] = hi[0]; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vu = *reinterpret_cast<const float4*>(sm.y + lane * 4u);
        tfq6_fwht128_simd4(vu, lane);
        vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, u_sv);
        float4 va = make_float4(
            tfq6_relu2_bf16_f32(vu.x), tfq6_relu2_bf16_f32(vu.y),
            tfq6_relu2_bf16_f32(vu.z), tfq6_relu2_bf16_f32(vu.w)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter, col, inter, va, act_f32);
    }
}

// Bit-exact Ergo per-expert output RMSNorm + FP32 weighted top-k sum over parallel down_proj ey_f32.
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_ergo_finalize(
    const float* __restrict__ ey_f32, const void* __restrict__ expert_norm_w,
    const int32_t* __restrict__ picks, const float* __restrict__ weights, void* __restrict__ out,
    uint32_t dims, uint32_t experts, uint32_t top_k, uint32_t pick_stride,
    uint32_t weight_stride, uint32_t out_stride, float eps, uint32_t flags
) {
    if (dims == 0u || (dims & 127u) != 0u || dims > 8192u) return;
    const uint32_t row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t half = tid >> 7, local_col = tid & 127u, nbr = dims >> 7;
    const uint32_t n_owned = (half == 0u) ? ((nbr + 1u) >> 1) : (nbr >> 1);
    const bool out_f32 = ((flags >> 1) & 1u) != 0u, norm_bf16 = ((flags >> 3) & 1u) != 0u;
    __shared__ float s_red[8];
    float reg_acc[32];
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) reg_acc[k] = 0.0f;
    for (uint32_t s = 0u; s < top_k; ++s) {
        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
        if (eid < 0 || static_cast<uint32_t>(eid) >= experts) continue;
        float w_s = weights[static_cast<uint64_t>(row) * weight_stride + s];
        const float* src = ey_f32 + (static_cast<uint64_t>(row) * top_k + s) * dims;
        float sum_sq = 0.0f;
        for (uint32_t k = 0u; k < n_owned; ++k) {
            float val = src[((k << 1) | half) * 128u + local_col];
            sum_sq = fmaf(val, val, sum_sq);
        }
        float tot_sq = tfq6_block_sum_256(sum_sq, s_red, warp, lane);
        float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(tot_sq, static_cast<float>(dims)) + eps));
        #pragma unroll
        for (uint32_t k = 0u; k < 32u; ++k) {
            if (k < n_owned) {
                uint32_t col = ((k << 1) | half) * 128u + local_col;
                float nw = tfq6_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + col, norm_bf16);
                float yn = __bfloat162float(__float2bfloat16_rn(src[col] * inv_rms * nw));
                reg_acc[k] = fmaf(w_s, yn, reg_acc[k]);
            }
        }
    }
    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (k < n_owned) {
            uint32_t col = ((k << 1) | half) * 128u + local_col;
            if (out_f32) reinterpret_cast<float*>(out)[out_base + col] = reg_acc[k];
            else {
                __nv_bfloat16 b = __float2bfloat16_rn(reg_acc[k]);
                reinterpret_cast<uint16_t*>(out)[out_base + col] = *reinterpret_cast<const uint16_t*>(&b);
            }
        }
    }
}
