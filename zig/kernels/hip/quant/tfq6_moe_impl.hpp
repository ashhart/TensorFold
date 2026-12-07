#pragma once

// TensorFold TFQ v6 wave32 HIP MoE bodies for both A16 (full FP32/BF16 input) and A8 (INT8 activation) groups.

#include "quant/tfq6_common.hpp"

namespace tf {
namespace rocm {

static constexpr uint32_t TFQ6_MOE_BM4 = 4u;

struct Tfq6MoeA8Sm {
    alignas(16) uint32_t a8[TFQ6_MOE_BM][32];
    alignas(16) float xsc[TFQ6_MOE_BM];
    alignas(16) float y[TFQ6_MOE_BM4][128];
};

union Tfq6MoeA16DownSm {
    alignas(16) float x[TFQ6_MOE_BM][128];
    alignas(16) float y[TFQ6_MOE_BM4][128];
};

struct Tfq6MoeA16GuSm {
    alignas(16) float x[TFQ6_MOE_BM][128];
    alignas(16) float y[TFQ6_MOE_BM4][128];
};

template <bool Cond, typename T, typename F> struct Tfq6Cond { using type = T; };
template <typename T, typename F> struct Tfq6Cond<false, T, F> { using type = F; };

// Decode 4 preloaded tiles into int32 dot accumulators using preloaded activation words x[0..3].
template <int RATE_KIND>
__device__ __forceinline__ void tfq6_a8_dot4_tiles(const uint32_t (&w0)[4], const uint32_t (&w1)[4],
                                                   const Tfq6LaneDesc& d, const uint32_t (&xpk)[4], uint32_t lane,
                                                   int32_t& dl, int32_t& dh) {
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_loaded_i8<RATE_KIND>(w0[j], w1[j], d, lane, pk_lo, pk_hi);
        dl = tfq6_sdot4(pk_lo, xpk[j], dl);
        dh = tfq6_sdot4(pk_hi, xpk[j], dh);
    }
}

// Scalar m=1 A8 step with full 8-tile burst preload (8x MLP, zero v_movrel, exact ascending FMA order).
template <int RATE_KIND>
__device__ __forceinline__ void tfq6_a8_block_step_m1(const uint32_t* __restrict__ row_w,
                                                      const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                      const Tfq6LaneDesc& d, const uint32_t (*a8)[32],
                                                      const float* xsc, uint32_t a8_slot, uint32_t warp, uint32_t lane,
                                                      float& acc_lo, float& acc_hi) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint64_t tw_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * tw_n;
    const uint32_t* tile_p =
        row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(tw_n) << 6) + static_cast<uint64_t>(warp) * tw_n;
    const float sc = tfq6_half_to_f32(row_sc[bc]) * d.unit * xsc[a8_slot];
    uint32_t w0_a[4], w1_a[4], w0_b[4], w1_b[4], xa[4], xb[4];
    tfq6_load_tile4<RATE_KIND>(tile_p, tw_step, tw_n, lane, w0_a, w1_a);
    tfq6_load_tile4<RATE_KIND>(tile_p + tw_step * 4ull, tw_step, tw_n, lane, w0_b, w1_b);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        xa[j] = a8[a8_slot][j * 4u + t];
        xb[j] = a8[a8_slot][(4u + j) * 4u + t];
    }
    int32_t dl = 0, dh = 0;
    tfq6_a8_dot4_tiles<RATE_KIND>(w0_a, w1_a, d, xa, lane, dl, dh);
    tfq6_a8_dot4_tiles<RATE_KIND>(w0_b, w1_b, d, xb, lane, dl, dh);
    dl += __shfl_xor(dl, 1, 32); dl += __shfl_xor(dl, 2, 32);
    dh += __shfl_xor(dh, 1, 32); dh += __shfl_xor(dh, 2, 32);
    acc_lo = fmaf(static_cast<float>(dl), sc, acc_lo);
    acc_hi = fmaf(static_cast<float>(dh), sc, acc_hi);
}

__device__ __forceinline__ void tfq6_a8_step_m1(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                                uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                                const uint32_t (*a8)[32], const float* xsc, uint32_t a8_slot,
                                                uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi) {
    if (rate_x2 == 9u) tfq6_a8_block_step_m1<1>(row_w, row_sc, bc, d, a8, xsc, a8_slot, warp, lane, acc_lo, acc_hi);
    else if (rate_x2 <= 8u)
        tfq6_a8_block_step_m1<0>(row_w, row_sc, bc, d, a8, xsc, a8_slot, warp, lane, acc_lo, acc_hi);
    else tfq6_a8_block_step_m1<2>(row_w, row_sc, bc, d, a8, xsc, a8_slot, warp, lane, acc_lo, acc_hi);
}

// Fused scalar m=1 A8 gate+up step: 8 tiles (4 gate + 4 up) burst-loaded per half, shared LDS xpk reuse.
template <int RATE_KIND>
__device__ __forceinline__ void tfq6_a8_gu_block_step_m1(
    const uint32_t* __restrict__ g_rw, const uint16_t* __restrict__ g_sc, const Tfq6LaneDesc& gd,
    const uint32_t* __restrict__ u_rw, const uint16_t* __restrict__ u_sc, const Tfq6LaneDesc& ud, uint32_t bc,
    const uint32_t (*a8)[32], const float* xsc, uint32_t a8_slot, uint32_t warp, uint32_t lane, float& g_lo,
    float& g_hi, float& u_lo, float& u_hi) {
    const uint32_t t = lane & 3u;
    const uint32_t g_tw = (RATE_KIND == 1) ? 36u : gd.tw(), u_tw = (RATE_KIND == 1) ? 36u : ud.tw();
    const uint64_t g_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * g_tw;
    const uint64_t u_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * u_tw;
    const uint32_t* g_tp =
        g_rw + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(g_tw) << 6) + static_cast<uint64_t>(warp) * g_tw;
    const uint32_t* u_tp =
        u_rw + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(u_tw) << 6) + static_cast<uint64_t>(warp) * u_tw;
    const float xscale = xsc[a8_slot];
    const float gsc = tfq6_half_to_f32(g_sc[bc]) * gd.unit * xscale;
    const float usc = tfq6_half_to_f32(u_sc[bc]) * ud.unit * xscale;
    int32_t gdl = 0, gdh = 0, udl = 0, udh = 0;
#pragma unroll 1
    for (uint32_t b4 = 0u; b4 < 2u; ++b4) {
        uint32_t gw0[4], gw1[4], uw0[4], uw1[4], xpk[4];
        tfq6_load_tile4<RATE_KIND>(g_tp + static_cast<uint64_t>(b4 * 4u) * g_step, g_step, g_tw, lane, gw0, gw1);
        tfq6_load_tile4<RATE_KIND>(u_tp + static_cast<uint64_t>(b4 * 4u) * u_step, u_step, u_tw, lane, uw0, uw1);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) xpk[j] = a8[a8_slot][(b4 * 4u + j) * 4u + t];
        tfq6_a8_dot4_tiles<RATE_KIND>(gw0, gw1, gd, xpk, lane, gdl, gdh);
        tfq6_a8_dot4_tiles<RATE_KIND>(uw0, uw1, ud, xpk, lane, udl, udh);
    }
    gdl += __shfl_xor(gdl, 1, 32); gdl += __shfl_xor(gdl, 2, 32);
    gdh += __shfl_xor(gdh, 1, 32); gdh += __shfl_xor(gdh, 2, 32);
    udl += __shfl_xor(udl, 1, 32); udl += __shfl_xor(udl, 2, 32);
    udh += __shfl_xor(udh, 1, 32); udh += __shfl_xor(udh, 2, 32);
    g_lo = fmaf(static_cast<float>(gdl), gsc, g_lo); g_hi = fmaf(static_cast<float>(gdh), gsc, g_hi);
    u_lo = fmaf(static_cast<float>(udl), usc, u_lo); u_hi = fmaf(static_cast<float>(udh), usc, u_hi);
}

// Accumulate one 128-col block `bc` for `nb` rows (`2..BM`), 4-tile burst preload, zero v_movrel.
template <int RATE_KIND, uint32_t BM>
__device__ __forceinline__ void tfq6_a8_block_step(const uint32_t* __restrict__ row_w,
                                                   const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                   const Tfq6LaneDesc& d, const uint32_t (*a8)[32],
                                                   const float* xsc, uint32_t a8_base, uint32_t nb, uint32_t warp,
                                                   uint32_t lane, float (&acc_lo)[BM], float (&acc_hi)[BM]) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint64_t tw_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * tw_n;
    const uint32_t* tile_p =
        row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(tw_n) << 6) + static_cast<uint64_t>(warp) * tw_n;
    const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    int32_t d_lo[BM], d_hi[BM];
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) { d_lo[m] = 0; d_hi[m] = 0; }
#pragma unroll 1
    for (uint32_t b4 = 0u; b4 < 2u; ++b4) {
        uint32_t w0[4], w1[4];
        tfq6_load_tile4<RATE_KIND>(tile_p + static_cast<uint64_t>(b4 * 4u) * tw_step, tw_step, tw_n, lane, w0, w1);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t pk_lo, pk_hi;
            tfq6_decode_loaded_i8<RATE_KIND>(w0[j], w1[j], d, lane, pk_lo, pk_hi);
            const uint32_t xidx = (b4 * 4u + j) * 4u + t;
#pragma unroll
            for (uint32_t m = 0u; m < BM; ++m) {
                if (m < nb) {
                    const uint32_t xpk = a8[a8_base + m][xidx];
                    d_lo[m] = tfq6_sdot4(pk_lo, xpk, d_lo[m]);
                    d_hi[m] = tfq6_sdot4(pk_hi, xpk, d_hi[m]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) {
        if (m < nb) {
            int32_t dl = d_lo[m], dh = d_hi[m];
            dl += __shfl_xor(dl, 1, 32); dl += __shfl_xor(dl, 2, 32);
            dh += __shfl_xor(dh, 1, 32); dh += __shfl_xor(dh, 2, 32);
            const float sc = fsc * xsc[a8_base + m];
            acc_lo[m] = fmaf(static_cast<float>(dl), sc, acc_lo[m]);
            acc_hi[m] = fmaf(static_cast<float>(dh), sc, acc_hi[m]);
        }
    }
}

template <uint32_t BM>
__device__ __forceinline__ void tfq6_a8_step(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                             uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                             const uint32_t (*a8)[32], const float* xsc, uint32_t a8_base, uint32_t nb,
                                             uint32_t warp, uint32_t lane, float (&acc_lo)[BM], float (&acc_hi)[BM]) {
    if (rate_x2 == 9u) tfq6_a8_block_step<1, BM>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
    else if (rate_x2 <= 8u) tfq6_a8_block_step<0, BM>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
    else tfq6_a8_block_step<2, BM>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
}

__device__ __forceinline__ void tfq6_a8_stage(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                              uint32_t in_f32, const uint16_t* __restrict__ su_sv, uint32_t su_off,
                                              bool use_su, Tfq6MoeA8Sm& sm, uint32_t slot, uint32_t lane) {
    float4 vx = tfq6_load4_x(x_in, x_base, col, in_f32);
    vx = tfq6_mul_su(vx, su_sv, su_off, col, use_su);
    tfq6_fwht128_simd4(vx, lane);
    uint32_t pk;
    float sc;
    tfq6_quant_a8_wave(vx, pk, sc);
    sm.a8[slot][lane] = pk;
    if (lane == 0u) sm.xsc[slot] = sc;
}

// Scalar m=1 A16 step with 4-tile burst preload (exact ascending FP32 FMA order).
template <int RATE_KIND>
__device__ __forceinline__ void tfq6_a16_block_step_m1(const uint32_t* __restrict__ row_w,
                                                       const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                       const Tfq6LaneDesc& d, const float (*x_sm)[128], uint32_t x_slot,
                                                       uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint64_t tw_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * tw_n;
    const uint32_t* tile_p =
        row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(tw_n) << 6) + static_cast<uint64_t>(warp) * tw_n;
    const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    float bl = 0.0f, bh = 0.0f;
#pragma unroll 1
    for (uint32_t b4 = 0u; b4 < 2u; ++b4) {
        uint32_t w0[4], w1[4];
        tfq6_load_tile4<RATE_KIND>(tile_p + static_cast<uint64_t>(b4 * 4u) * tw_step, tw_step, tw_n, lane, w0, w1);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t pk_lo, pk_hi;
            tfq6_decode_loaded_i8<RATE_KIND>(w0[j], w1[j], d, lane, pk_lo, pk_hi);
            const float4 vx = *reinterpret_cast<const float4*>(x_sm[x_slot] + (b4 * 4u + j) * 16u + t * 4u);
            bl = tfq6_fma4_asc(tfq6_unpack_i8_f4(pk_lo), vx, bl);
            bh = tfq6_fma4_asc(tfq6_unpack_i8_f4(pk_hi), vx, bh);
        }
    }
    bl += __shfl_xor(bl, 1, 32); bl += __shfl_xor(bl, 2, 32);
    bh += __shfl_xor(bh, 1, 32); bh += __shfl_xor(bh, 2, 32);
    acc_lo = fmaf(bl, fsc, acc_lo); acc_hi = fmaf(bh, fsc, acc_hi);
}

__device__ __forceinline__ void tfq6_a16_step_m1(const uint32_t* __restrict__ row_w,
                                                 const uint16_t* __restrict__ row_sc, uint32_t bc, uint32_t rate_x2,
                                                 const Tfq6LaneDesc& d, const float (*x_sm)[128], uint32_t x_slot,
                                                 uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi) {
    if (rate_x2 == 9u) tfq6_a16_block_step_m1<1>(row_w, row_sc, bc, d, x_sm, x_slot, warp, lane, acc_lo, acc_hi);
    else if (rate_x2 <= 8u) tfq6_a16_block_step_m1<0>(row_w, row_sc, bc, d, x_sm, x_slot, warp, lane, acc_lo, acc_hi);
    else tfq6_a16_block_step_m1<2>(row_w, row_sc, bc, d, x_sm, x_slot, warp, lane, acc_lo, acc_hi);
}

// Accumulate one 128-col block `bc` for `nb` rows without INT8 input quantization (4-tile burst, zero v_movrel).
template <int RATE_KIND, uint32_t BM>
__device__ __forceinline__ void tfq6_a16_block_step(const uint32_t* __restrict__ row_w,
                                                    const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                    const Tfq6LaneDesc& d, const float (*x_sm)[128], uint32_t x_base,
                                                    uint32_t nb, uint32_t warp, uint32_t lane,
                                                    float (&acc_lo)[BM], float (&acc_hi)[BM]) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint64_t tw_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * tw_n;
    const uint32_t* tile_p =
        row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(tw_n) << 6) + static_cast<uint64_t>(warp) * tw_n;
    const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    float b_lo[BM], b_hi[BM];
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) { b_lo[m] = 0.0f; b_hi[m] = 0.0f; }
#pragma unroll 1
    for (uint32_t b4 = 0u; b4 < 2u; ++b4) {
        uint32_t w0[4], w1[4];
        tfq6_load_tile4<RATE_KIND>(tile_p + static_cast<uint64_t>(b4 * 4u) * tw_step, tw_step, tw_n, lane, w0, w1);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t pk_lo, pk_hi;
            tfq6_decode_loaded_i8<RATE_KIND>(w0[j], w1[j], d, lane, pk_lo, pk_hi);
            const float4 w_lo = tfq6_unpack_i8_f4(pk_lo), w_hi = tfq6_unpack_i8_f4(pk_hi);
            const uint32_t xoff = (b4 * 4u + j) * 16u + t * 4u;
#pragma unroll
            for (uint32_t m = 0u; m < BM; ++m) {
                if (m < nb) {
                    const float4 vx = *reinterpret_cast<const float4*>(x_sm[x_base + m] + xoff);
                    b_lo[m] = tfq6_fma4_asc(w_lo, vx, b_lo[m]);
                    b_hi[m] = tfq6_fma4_asc(w_hi, vx, b_hi[m]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) {
        if (m < nb) {
            float bl = b_lo[m], bh = b_hi[m];
            bl += __shfl_xor(bl, 1, 32); bl += __shfl_xor(bl, 2, 32);
            bh += __shfl_xor(bh, 1, 32); bh += __shfl_xor(bh, 2, 32);
            acc_lo[m] = fmaf(bl, fsc, acc_lo[m]); acc_hi[m] = fmaf(bh, fsc, acc_hi[m]);
        }
    }
}

template <uint32_t BM>
__device__ __forceinline__ void tfq6_a16_step(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                              uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                              const float (*x_sm)[128], uint32_t x_base, uint32_t nb, uint32_t warp,
                                              uint32_t lane, float (&acc_lo)[BM], float (&acc_hi)[BM]) {
    if (rate_x2 == 9u) tfq6_a16_block_step<1, BM>(row_w, row_sc, bc, d, x_sm, x_base, nb, warp, lane, acc_lo, acc_hi);
    else if (rate_x2 <= 8u) tfq6_a16_block_step<0, BM>(row_w, row_sc, bc, d, x_sm, x_base, nb, warp, lane, acc_lo, acc_hi);
    else tfq6_a16_block_step<2, BM>(row_w, row_sc, bc, d, x_sm, x_base, nb, warp, lane, acc_lo, acc_hi);
}

__device__ __forceinline__ void tfq6_a16_stage(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                               uint32_t in_f32, const uint16_t* __restrict__ su_sv, uint32_t su_off,
                                               bool use_su, float (*x_sm)[128], uint32_t slot, uint32_t lane) {
    float4 vx = tfq6_load4_x(x_in, x_base, col, in_f32);
    vx = tfq6_mul_su(vx, su_sv, su_off, col, use_su);
    tfq6_fwht128_simd4(vx, lane);
    *reinterpret_cast<float4*>(x_sm[slot] + lane * 4u) = vx;
}

template <bool A8, typename StageBuf>
__device__ __forceinline__ void tfq6_stage_row(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                               uint32_t in_f32, const uint16_t* __restrict__ su_sv, uint32_t su_off,
                                               bool use_su, StageBuf& sm, uint32_t slot, uint32_t lane) {
    if constexpr (A8) tfq6_a8_stage(x_in, x_base, col, in_f32, su_sv, su_off, use_su, sm, slot, lane);
    else tfq6_a16_stage(x_in, x_base, col, in_f32, su_sv, su_off, use_su, sm.x, slot, lane);
}

// Single-projection strip over `nb` rows (`1..BM`), writing pre-FWHT accumulators to `y_out_sm`.
template <bool A8, bool SKIP_SU, typename StageBuf>
__device__ __forceinline__ void tfq6_proj_strip(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, const uint16_t* __restrict__ su_sv,
    uint32_t su_off, bool has_su, const void* __restrict__ x_in, uint32_t x_stride, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, uint32_t rate_x2, uint32_t nb, StageBuf& sm,
    float (*y_out_sm)[128], uint32_t warp, uint32_t lane) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    const bool use_su = SKIP_SU ? false : has_su;

    if (nb == 1u) {
        float acc_lo = 0.0f, acc_hi = 0.0f;
        const uint64_t x_base = static_cast<uint64_t>(s_src[0]) * x_stride;
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += TFQ6_MOE_BM) {
            if (bc_base + warp < nbc)
                tfq6_stage_row<A8>(x_in, x_base, (bc_base + warp) * 128u + lane * 4u, in_f32, su_sv, su_off, use_su, sm,
                                   warp, lane);
            __syncthreads();
            const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
            for (uint32_t k = 0u; k < clen; ++k) {
                if constexpr (A8)
                    tfq6_a8_step_m1(row_w, row_sc, bc_base + k, rate_x2, d, sm.a8, sm.xsc, k, warp, lane, acc_lo,
                                    acc_hi);
                else tfq6_a16_step_m1(row_w, row_sc, bc_base + k, rate_x2, d, sm.x, k, warp, lane, acc_lo, acc_hi);
            }
            if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
        }
        __syncthreads();
        if (t == 0u) { y_out_sm[0][warp * 16u + g] = acc_lo; y_out_sm[0][warp * 16u + g + 8u] = acc_hi; }
        __syncthreads();
    } else {
        float acc_lo[TFQ6_MOE_BM4], acc_hi[TFQ6_MOE_BM4];
#pragma unroll
        for (uint32_t m = 0u; m < TFQ6_MOE_BM4; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }
        const uint32_t w_bc = warp >> 2, w_m = warp & 3u;
        for (uint32_t bc = 0u; bc < nbc; bc += 2u) {
            if (w_m < nb && bc + w_bc < nbc)
                tfq6_stage_row<A8>(x_in, static_cast<uint64_t>(s_src[w_m]) * x_stride, (bc + w_bc) * 128u + lane * 4u,
                                   in_f32, su_sv, su_off, use_su, sm, warp, lane);
            __syncthreads();
            const uint32_t clen = (nbc - bc < 2u) ? (nbc - bc) : 2u;
#pragma unroll 1
            for (uint32_t k = 0u; k < clen; ++k) {
                if constexpr (A8)
                    tfq6_a8_step<TFQ6_MOE_BM4>(row_w, row_sc, bc + k, rate_x2, d, sm.a8, sm.xsc, k * 4u, nb, warp, lane,
                                               acc_lo, acc_hi);
                else
                    tfq6_a16_step<TFQ6_MOE_BM4>(row_w, row_sc, bc + k, rate_x2, d, sm.x, k * 4u, nb, warp, lane, acc_lo,
                                                acc_hi);
            }
            if (bc + 2u < nbc) __syncthreads();
        }
        __syncthreads();
        if (t == 0u) {
#pragma unroll
            for (uint32_t m = 0u; m < TFQ6_MOE_BM4; ++m) {
                if (m < nb) { y_out_sm[m][warp * 16u + g] = acc_lo[m]; y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m]; }
            }
        }
        __syncthreads();
    }
}

// Fused gate + up + activation MoE body (256 threads = 8 wave32s, fused 8-tile burst on same_su m=1).
template <bool A8, bool SKIP_SU>
__device__ __forceinline__ void tfq6_moe_gu_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u || x_div == 0u || act_mode > 2u ||
        (act_mode == 2u && (!(param0 > 0.0f) || !(param1 > 0.0f)))) {
        __builtin_trap();
    }
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    using StageSm = typename Tfq6Cond<A8, Tfq6MoeA8Sm, Tfq6MoeA16GuSm>::type;
    __shared__ StageSm sm;
    __shared__ alignas(16) float y_up[TFQ6_MOE_BM4][128];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_src[TFQ6_MOE_BM4], s_dst[TFQ6_MOE_BM4];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);
    if (tid == 0u) s_em = metas[eid];
    if (tid < (nrows < TFQ6_MOE_BM4 ? nrows : TFQ6_MOE_BM4)) {
        const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(tid)]);
        s_dst[tid] = pair;
        s_src[tid] = pair / x_div;
    }
    __syncthreads();
    if (s_em.gate_rate_x2 < 3u || s_em.gate_rate_x2 > 12u || s_em.up_rate_x2 < 3u || s_em.up_rate_x2 > 12u)
        __builtin_trap();

    const uint32_t nbc = dims >> 7, in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u;
    const bool g_su = (s_em.flags & 1u) != 0u, g_sv = (s_em.flags & 2u) != 0u;
    const bool u_su = (s_em.flags & 4u) != 0u, u_sv = (s_em.flags & 8u) != 0u;
    const bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    const uint32_t* g_rw = words + s_em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.gate_rate_x2);
    const uint16_t* g_sc = scales + s_em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t* u_rw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
    const uint16_t* u_sc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_MOE_BM4) {
        const uint32_t nb = (nrows - m0 < TFQ6_MOE_BM4) ? (nrows - m0) : TFQ6_MOE_BM4;
        if (m0 > 0u) {
            if (tid < nb) {
                const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
                s_dst[tid] = pair;
                s_src[tid] = pair / x_div;
            }
            __syncthreads();
        }

        if (same_su) {
            const uint32_t g = lane >> 2, t = lane & 3u;
            const Tfq6LaneDesc gd = tfq6_make_lane_desc(s_em.gate_rate_x2, lane);
            const Tfq6LaneDesc ud = tfq6_make_lane_desc(s_em.up_rate_x2, lane);
            const bool use_su = SKIP_SU ? false : g_su;
            if (nb == 1u) {
                float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
                const uint64_t x_base = static_cast<uint64_t>(s_src[0]) * x_stride;
                for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += TFQ6_MOE_BM) {
                    if (bc_base + warp < nbc)
                        tfq6_stage_row<A8>(x, x_base, (bc_base + warp) * 128u + lane * 4u, in_f32, su_sv,
                                           s_em.gate_su_off, use_su, sm, warp, lane);
                    __syncthreads();
                    const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
                    for (uint32_t k = 0u; k < clen; ++k) {
                        const uint32_t bc_k = bc_base + k;
                        if constexpr (A8) {
                            if (s_em.gate_rate_x2 == 9u && s_em.up_rate_x2 == 9u) {
                                // Both rates equal 9, so gd and ud are identical pure descriptors of (9, lane).
                                tfq6_a8_gu_block_step_m1<1>(g_rw, g_sc, gd, u_rw, u_sc, gd, bc_k, sm.a8, sm.xsc, k,
                                                            warp, lane, g_lo, g_hi, u_lo, u_hi);
                            } else if (s_em.gate_rate_x2 <= 8u && s_em.up_rate_x2 <= 8u) {
                                tfq6_a8_gu_block_step_m1<0>(g_rw, g_sc, gd, u_rw, u_sc, ud, bc_k, sm.a8, sm.xsc, k,
                                                            warp, lane, g_lo, g_hi, u_lo, u_hi);
                            } else if (s_em.gate_rate_x2 >= 10u && s_em.up_rate_x2 >= 10u) {
                                tfq6_a8_gu_block_step_m1<2>(g_rw, g_sc, gd, u_rw, u_sc, ud, bc_k, sm.a8, sm.xsc, k,
                                                            warp, lane, g_lo, g_hi, u_lo, u_hi);
                            } else {
#pragma unroll 1
                                for (uint32_t p = 0u; p < 2u; ++p) {
                                    tfq6_a8_step_m1(p == 0u ? g_rw : u_rw, p == 0u ? g_sc : u_sc, bc_k,
                                                    p == 0u ? s_em.gate_rate_x2 : s_em.up_rate_x2, p == 0u ? gd : ud,
                                                    sm.a8, sm.xsc, k, warp, lane, p == 0u ? g_lo : u_lo,
                                                    p == 0u ? g_hi : u_hi);
                                }
                            }
                        } else {
                            tfq6_a16_step_m1(g_rw, g_sc, bc_k, s_em.gate_rate_x2, gd, sm.x, k, warp, lane, g_lo, g_hi);
                            tfq6_a16_step_m1(u_rw, u_sc, bc_k, s_em.up_rate_x2, ud, sm.x, k, warp, lane, u_lo, u_hi);
                        }
                    }
                    if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
                }
                __syncthreads();
                if (t == 0u) {
                    sm.y[0][warp * 16u + g] = g_lo; sm.y[0][warp * 16u + g + 8u] = g_hi;
                    y_up[0][warp * 16u + g] = u_lo; y_up[0][warp * 16u + g + 8u] = u_hi;
                }
                __syncthreads();
            } else {
                float g_lo[TFQ6_MOE_BM4], g_hi[TFQ6_MOE_BM4], u_lo[TFQ6_MOE_BM4], u_hi[TFQ6_MOE_BM4];
#pragma unroll
                for (uint32_t m = 0u; m < TFQ6_MOE_BM4; ++m) { g_lo[m] = 0.0f; g_hi[m] = 0.0f; u_lo[m] = 0.0f; u_hi[m] = 0.0f; }
                const uint32_t w_bc = warp >> 2, w_m = warp & 3u;
                for (uint32_t bc = 0u; bc < nbc; bc += 2u) {
                    if (w_m < nb && bc + w_bc < nbc)
                        tfq6_stage_row<A8>(x, static_cast<uint64_t>(s_src[w_m]) * x_stride,
                                           (bc + w_bc) * 128u + lane * 4u, in_f32, su_sv, s_em.gate_su_off, use_su, sm,
                                           warp, lane);
                    __syncthreads();
                    const uint32_t clen = (nbc - bc < 2u) ? (nbc - bc) : 2u;
#pragma unroll 1
                    for (uint32_t k = 0u; k < clen; ++k) {
                        const uint32_t bc_k = bc + k, slot = k * 4u;
                        if constexpr (A8) {
                            tfq6_a8_step<TFQ6_MOE_BM4>(g_rw, g_sc, bc_k, s_em.gate_rate_x2, gd, sm.a8, sm.xsc, slot, nb,
                                                       warp, lane, g_lo, g_hi);
                            tfq6_a8_step<TFQ6_MOE_BM4>(u_rw, u_sc, bc_k, s_em.up_rate_x2, ud, sm.a8, sm.xsc, slot, nb,
                                                       warp, lane, u_lo, u_hi);
                        } else {
                            tfq6_a16_step<TFQ6_MOE_BM4>(g_rw, g_sc, bc_k, s_em.gate_rate_x2, gd, sm.x, slot, nb, warp,
                                                        lane, g_lo, g_hi);
                            tfq6_a16_step<TFQ6_MOE_BM4>(u_rw, u_sc, bc_k, s_em.up_rate_x2, ud, sm.x, slot, nb, warp,
                                                        lane, u_lo, u_hi);
                        }
                    }
                    if (bc + 2u < nbc) __syncthreads();
                }
                __syncthreads();
                if (t == 0u) {
#pragma unroll
                    for (uint32_t m = 0u; m < TFQ6_MOE_BM4; ++m) {
                        if (m < nb) {
                            sm.y[m][warp * 16u + g] = g_lo[m]; sm.y[m][warp * 16u + g + 8u] = g_hi[m];
                            y_up[m][warp * 16u + g] = u_lo[m]; y_up[m][warp * 16u + g + 8u] = u_hi[m];
                        }
                    }
                }
                __syncthreads();
            }
        } else {
#pragma unroll 1
            for (uint32_t p = 0u; p < 2u; ++p) {
                tfq6_proj_strip<A8, SKIP_SU>(p == 0u ? g_rw : u_rw, p == 0u ? g_sc : u_sc, su_sv,
                                             p == 0u ? s_em.gate_su_off : s_em.up_su_off, p == 0u ? g_su : u_su, x,
                                             x_stride, in_f32, s_src, nbc,
                                             p == 0u ? s_em.gate_rate_x2 : s_em.up_rate_x2, nb, sm,
                                             p == 0u ? sm.y : y_up, warp, lane);
            }
        }

        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vg = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            float4 vu = *reinterpret_cast<const float4*>(y_up[warp] + lane * 4u);
            tfq6_fwht128_simd4(vg, lane);
            tfq6_fwht128_simd4(vu, lane);
            vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, g_sv);
            vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, u_sv);
            const float4 va = tfq6_activate4(vg, vu, act_mode, param0, param1);
            tfq6_store4_y(act_out, static_cast<uint64_t>(s_dst[warp]) * inter, col, va, out_f32);
        }
        if (m0 + TFQ6_MOE_BM4 < nrows) __syncthreads();
    }
}

// Down-projection MoE over HIP's (expert, first, nrows) plan; zeroes invalid-expert rows.
template <bool A8, bool SKIP_SV>
__device__ __forceinline__ void tfq6_moe_down_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u) __builtin_trap();
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u, nrows = static_cast<uint32_t>(nrows_i);
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        const uint32_t col = br * 128u + lane * 4u;
        for (uint32_t m = warp; m < nrows; m += 8u) {
            const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m)]);
            tfq6_store4_y(y_out, static_cast<uint64_t>(pair) * dims, col, make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                          out_f32);
        }
        return;
    }

    using DownSm = typename Tfq6Cond<A8, Tfq6MoeA8Sm, Tfq6MoeA16DownSm>::type;
    __shared__ DownSm sm;
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_pair[TFQ6_MOE_BM4];
    if (tid == 0u) s_em = metas[eid];
    if (tid < (nrows < TFQ6_MOE_BM4 ? nrows : TFQ6_MOE_BM4))
        s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(tid)]);
    __syncthreads();
    if (s_em.down_rate_x2 < 3u || s_em.down_rate_x2 > 12u) __builtin_trap();

    const uint32_t nbc = inter >> 7;
    const bool d_su = (s_em.flags & 16u) != 0u, d_sv = SKIP_SV ? false : ((s_em.flags & 32u) != 0u);
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_MOE_BM4) {
        const uint32_t nb = (nrows - m0 < TFQ6_MOE_BM4) ? (nrows - m0) : TFQ6_MOE_BM4;
        if (m0 > 0u) {
            if (tid < nb) s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
            __syncthreads();
        }

        tfq6_proj_strip<A8, false>(d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, in_f32, s_pair, nbc,
                                   s_em.down_rate_x2, nb, sm, sm.y, warp, lane);
        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vy = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            tfq6_fwht128_simd4(vy, lane);
            vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, d_sv);
            tfq6_store4_y(y_out, static_cast<uint64_t>(s_pair[warp]) * dims, col, vy, out_f32);
        }
        if (m0 + TFQ6_MOE_BM4 < nrows) __syncthreads();
    }
}

}  // namespace rocm
}  // namespace tf
