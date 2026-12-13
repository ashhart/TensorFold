#pragma once

// TensorFold TFQ v6 wave32 HIP MoE bodies for both A16 (full FP32/BF16 input) and A8 (INT8 activation) groups.

#include "quant/tfq6_common.hpp"

namespace tf {
namespace rocm {

static constexpr uint32_t TFQ6_MOE_BM4 = 4u;

template <uint32_t BM, uint32_t MAX_SLOTS> struct Tfq6MoeA8Sm {
    union {
        alignas(16) uint32_t w[3072u];
        alignas(16) float y[BM][128];
    };
    alignas(16) uint32_t a8[MAX_SLOTS][32];
    alignas(16) float xsc[MAX_SLOTS];
    alignas(16) float s_sc[MAX_SLOTS];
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

// LDS-only workgroup barrier (avoids global L0 invalidation when synchronizing strictly shared-memory state).
__device__ __forceinline__ void tfq6_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <bool A8> __device__ __forceinline__ void tfq6_moe_sync() {
    if constexpr (A8) tfq6_lds_sync();
    else __syncthreads();
}

// A native vector keeps the three prefetched values in registers on Clang 23 as well.
using Tfq6U4 = uint32_t __attribute__((ext_vector_type(4)));

// Coalesced 16-byte global load of one 128x128 TFQ6 weight block (at most 768 vectors).
__device__ __forceinline__ void tfq6_load_bc_u4(const uint32_t* __restrict__ bc_ptr, uint32_t n4, uint32_t tid,
                                                Tfq6U4& r0, Tfq6U4& r1, Tfq6U4& r2) {
    const Tfq6U4* src = reinterpret_cast<const Tfq6U4*>(bc_ptr);
    if (tid < n4) r0 = src[tid];
    if (tid + 256u < n4) r1 = src[tid + 256u];
    if (tid + 512u < n4) r2 = src[tid + 512u];
}

__device__ __forceinline__ void tfq6_store_bc_u4(uint32_t* dst_u32, uint32_t n4, uint32_t tid,
                                                 const Tfq6U4& r0, const Tfq6U4& r1, const Tfq6U4& r2) {
    Tfq6U4* dst = reinterpret_cast<Tfq6U4*>(dst_u32);
    if (tid < n4) dst[tid] = r0;
    if (tid + 256u < n4) dst[tid + 256u] = r1;
    if (tid + 512u < n4) dst[tid + 512u] = r2;
}

// Visit high IDs first on gfx1151 so a shared expert at the end of a sorted plan starts early.
template <bool A8> __device__ __forceinline__ uint64_t tfq6_item_offset() {
#if defined(__gfx1151__)
    if constexpr (A8) return static_cast<uint64_t>(gridDim.y - 1u - blockIdx.y) * 3ull;
#endif
    return static_cast<uint64_t>(blockIdx.y) * 3ull;
}

__device__ __forceinline__ void tfq6_fold4_fma(int32_t dl, int32_t dh, float sc, float& acc_lo, float& acc_hi) {
    // Quad permutations [1,0,3,2] and [2,3,0,1] preserve the XOR 1, XOR 2 fold.
    dl += __builtin_amdgcn_mov_dpp(dl, 0xb1, 15, 15, false);
    dl += __builtin_amdgcn_mov_dpp(dl, 0x4e, 15, 15, false);
    dh += __builtin_amdgcn_mov_dpp(dh, 0xb1, 15, 15, false);
    dh += __builtin_amdgcn_mov_dpp(dh, 0x4e, 15, 15, false);
    acc_lo = fmaf(static_cast<float>(dl), sc, acc_lo);
    acc_hi = fmaf(static_cast<float>(dh), sc, acc_hi);
}

// Decode one LDS-staged 128x128 block for m=1 (exact ascending tile order and int32 dot accumulation).
template <int RATE_KIND, int UF>
__device__ __forceinline__ void tfq6_a8_dec_m1(const uint32_t* w_sm, float fsc, const Tfq6LaneDesc& d,
                                               const uint32_t (*a8)[32], const float* xsc, uint32_t a8_slot,
                                               uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint32_t tw_step = (RATE_KIND == 1) ? 288u : (8u * tw_n);
    const uint32_t* tile_p = w_sm + warp * tw_n;
    int32_t dl = 0, dh = 0;
#pragma unroll UF
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_lds_i8<RATE_KIND>(tile_p + j * tw_step, d, lane, pk_lo, pk_hi);
        const uint32_t xpk = a8[a8_slot][j * 4u + t];
        dl = tfq6_sdot4(pk_lo, xpk, dl);
        dh = tfq6_sdot4(pk_hi, xpk, dh);
    }
    tfq6_fold4_fma(dl, dh, fsc * xsc[a8_slot], acc_lo, acc_hi);
}

// Decode one LDS-staged 128x128 block for m=2 (eliminates per-row dynamic branches, keeps 4 VGPR accumulators).
template <int RATE_KIND, int UF>
__device__ __forceinline__ void tfq6_a8_dec_m2(const uint32_t* w_sm, float fsc, const Tfq6LaneDesc& d,
                                               const uint32_t (*a8)[32], const float* xsc, uint32_t a8_base,
                                               uint32_t warp, uint32_t lane,
                                               float& al0, float& ah0, float& al1, float& ah1) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint32_t tw_step = (RATE_KIND == 1) ? 288u : (8u * tw_n);
    const uint32_t* tile_p = w_sm + warp * tw_n;
    int32_t dl0 = 0, dh0 = 0, dl1 = 0, dh1 = 0;
#pragma unroll UF
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_lds_i8<RATE_KIND>(tile_p + j * tw_step, d, lane, pk_lo, pk_hi);
        const uint32_t x0 = a8[a8_base][j * 4u + t], x1 = a8[a8_base + 1u][j * 4u + t];
        dl0 = tfq6_sdot4(pk_lo, x0, dl0); dh0 = tfq6_sdot4(pk_hi, x0, dh0);
        dl1 = tfq6_sdot4(pk_lo, x1, dl1); dh1 = tfq6_sdot4(pk_hi, x1, dh1);
    }
    tfq6_fold4_fma(dl0, dh0, fsc * xsc[a8_base], al0, ah0);
    tfq6_fold4_fma(dl1, dh1, fsc * xsc[a8_base + 1u], al1, ah1);
}

// Decode one LDS-staged 128x128 block for `nb` rows (`1..BM`).
template <int RATE_KIND, uint32_t BM>
__device__ __forceinline__ void tfq6_a8_dec_multi(const uint32_t* w_sm, float fsc, const Tfq6LaneDesc& d,
                                                  const uint32_t (*a8)[32], const float* xsc, uint32_t a8_base,
                                                  uint32_t nb, uint32_t warp, uint32_t lane,
                                                  float (&acc_lo)[BM], float (&acc_hi)[BM]) {
    const uint32_t t = lane & 3u, tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint32_t tw_step = (RATE_KIND == 1) ? 288u : (8u * tw_n);
    const uint32_t* tile_p = w_sm + warp * tw_n;
    int32_t d_lo[BM], d_hi[BM];
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) { d_lo[m] = 0; d_hi[m] = 0; }
#pragma unroll 1
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_lds_i8<RATE_KIND>(tile_p + j * tw_step, d, lane, pk_lo, pk_hi);
        const uint32_t xidx = j * 4u + t;
#pragma unroll
        for (uint32_t m = 0u; m < BM; ++m) {
            if (m < nb) {
                const uint32_t xpk = a8[a8_base + m][xidx];
                d_lo[m] = tfq6_sdot4(pk_lo, xpk, d_lo[m]);
                d_hi[m] = tfq6_sdot4(pk_hi, xpk, d_hi[m]);
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) {
        if (m < nb) tfq6_fold4_fma(d_lo[m], d_hi[m], fsc * xsc[a8_base + m], acc_lo[m], acc_hi[m]);
    }
}

__device__ __forceinline__ void tfq6_a8_stage_slot(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                                   uint32_t in_f32, const uint16_t* __restrict__ su_sv, uint32_t su_off,
                                                   bool use_su, uint32_t (*a8)[32], float* xsc, uint32_t slot,
                                                   uint32_t lane) {
    float4 vx = tfq6_load4_x(x_in, x_base, col, in_f32);
    vx = tfq6_mul_su(vx, su_sv, su_off, col, use_su);
    tfq6_fwht128_simd4(vx, lane);
    uint32_t pk;
    float sc;
    tfq6_quant_a8_wave(vx, pk, sc);
    a8[slot][lane] = pk;
    if (lane == 0u) xsc[slot] = sc;
}

// Coalesced vector-to-LDS pipelined A8 strip: pre-stages activations and scales once across all 8 warps when they fit
// in `MAX_SLOTS` and `row_w` is 16-byte aligned, overlapping DRAM prefetch of block `bc + 1` with LDS decode of `bc`.
template <bool SKIP_SU, uint32_t BM, uint32_t MAX_SLOTS, int UF>
__device__ __forceinline__ void tfq6_proj_strip_a8(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, const uint16_t* __restrict__ su_sv,
    uint32_t su_off, bool has_su, const void* __restrict__ x_in, uint32_t x_stride, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6MoeA8Sm<BM, MAX_SLOTS>& sm, float (*y_out_sm)[128], uint32_t tid, uint32_t warp, uint32_t lane) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    const bool use_su = SKIP_SU ? false : has_su;
    const uint32_t words_bc = 256u * rate_x2, n4 = 64u * rate_x2;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_w) & 15u) == 0u;

    if (aligned16 && nbc <= MAX_SLOTS / nb) {
        Tfq6U4 r0, r1, r2;
        tfq6_load_bc_u4(row_w, n4, tid, r0, r1, r2);
        if (tid < nbc) sm.s_sc[tid] = tfq6_half_to_f32(row_sc[tid]) * d.unit;
        const uint32_t total = nb * nbc;
        for (uint32_t idx = warp; idx < total; idx += 8u) {
            const uint32_t bc = idx / nb, m = idx - bc * nb;
            tfq6_a8_stage_slot(x_in, static_cast<uint64_t>(s_src[m]) * x_stride, bc * 128u + lane * 4u, in_f32, su_sv,
                               su_off, use_su, sm.a8, sm.xsc, idx, lane);
        }
        tfq6_store_bc_u4(sm.w, n4, tid, r0, r1, r2);
        tfq6_lds_sync();

        auto run_loop = [&](auto decode_fn) {
            for (uint32_t bc = 0u; bc < nbc; ++bc) {
                if (bc + 1u < nbc)
                    tfq6_load_bc_u4(row_w + static_cast<uint64_t>(bc + 1u) * words_bc, n4, tid, r0, r1, r2);
                decode_fn(sm.s_sc[bc], bc);
                if (bc + 1u < nbc) {
                    tfq6_lds_sync();
                    tfq6_store_bc_u4(sm.w, n4, tid, r0, r1, r2);
                    tfq6_lds_sync();
                }
            }
        };

        if (nb == 1u) {
            float acc_lo = 0.0f, acc_hi = 0.0f;
            run_loop([&](float fsc, uint32_t bc) {
                if (rate_x2 == 9u) tfq6_a8_dec_m1<1, UF>(sm.w, fsc, d, sm.a8, sm.xsc, bc, warp, lane, acc_lo, acc_hi);
                else if (rate_x2 <= 8u) tfq6_a8_dec_m1<0, 2>(sm.w, fsc, d, sm.a8, sm.xsc, bc, warp, lane, acc_lo, acc_hi);
                else tfq6_a8_dec_m1<2, 2>(sm.w, fsc, d, sm.a8, sm.xsc, bc, warp, lane, acc_lo, acc_hi);
            });
            tfq6_lds_sync();
            if (t == 0u) { y_out_sm[0][warp * 16u + g] = acc_lo; y_out_sm[0][warp * 16u + g + 8u] = acc_hi; }
            tfq6_lds_sync();
        } else if (nb == 2u) {
            float al0 = 0.0f, ah0 = 0.0f, al1 = 0.0f, ah1 = 0.0f;
            run_loop([&](float fsc, uint32_t bc) {
                if (rate_x2 == 9u)
                    tfq6_a8_dec_m2<1, UF>(sm.w, fsc, d, sm.a8, sm.xsc, bc * 2u, warp, lane, al0, ah0, al1, ah1);
                else if (rate_x2 <= 8u)
                    tfq6_a8_dec_m2<0, 2>(sm.w, fsc, d, sm.a8, sm.xsc, bc * 2u, warp, lane, al0, ah0, al1, ah1);
                else tfq6_a8_dec_m2<2, 2>(sm.w, fsc, d, sm.a8, sm.xsc, bc * 2u, warp, lane, al0, ah0, al1, ah1);
            });
            tfq6_lds_sync();
            if (t == 0u) {
                y_out_sm[0][warp * 16u + g] = al0; y_out_sm[0][warp * 16u + g + 8u] = ah0;
                y_out_sm[1][warp * 16u + g] = al1; y_out_sm[1][warp * 16u + g + 8u] = ah1;
            }
            tfq6_lds_sync();
        } else {
            float acc_lo[BM], acc_hi[BM];
#pragma unroll
            for (uint32_t m = 0u; m < BM; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }
            run_loop([&](float fsc, uint32_t bc) {
                if (rate_x2 == 9u)
                    tfq6_a8_dec_multi<1, BM>(sm.w, fsc, d, sm.a8, sm.xsc, bc * nb, nb, warp, lane, acc_lo, acc_hi);
                else if (rate_x2 <= 8u)
                    tfq6_a8_dec_multi<0, BM>(sm.w, fsc, d, sm.a8, sm.xsc, bc * nb, nb, warp, lane, acc_lo, acc_hi);
                else tfq6_a8_dec_multi<2, BM>(sm.w, fsc, d, sm.a8, sm.xsc, bc * nb, nb, warp, lane, acc_lo, acc_hi);
            });
            tfq6_lds_sync();
            if (t == 0u) {
#pragma unroll
                for (uint32_t m = 0u; m < BM; ++m)
                    if (m < nb) { y_out_sm[m][warp * 16u + g] = acc_lo[m]; y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m]; }
            }
            tfq6_lds_sync();
        }
        return;
    }

    // Stage one activation block at a time. Overlap aligned weight loads with its transform.
    float acc_lo[BM], acc_hi[BM];
#pragma unroll
    for (uint32_t m = 0u; m < BM; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        const uint32_t* bc_ptr = row_w + static_cast<uint64_t>(bc) * words_bc;
        Tfq6U4 r0, r1, r2;
        if (aligned16) tfq6_load_bc_u4(bc_ptr, n4, tid, r0, r1, r2);
        if (warp < nb)
            tfq6_a8_stage_slot(x_in, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u, in_f32,
                               su_sv, su_off, use_su, sm.a8, sm.xsc, warp, lane);
        if (aligned16) tfq6_store_bc_u4(sm.w, n4, tid, r0, r1, r2);
        else {
            for (uint32_t i = tid; i < words_bc; i += 256u) sm.w[i] = bc_ptr[i];
        }
        tfq6_lds_sync();
        const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
        if (rate_x2 == 9u) tfq6_a8_dec_multi<1, BM>(sm.w, fsc, d, sm.a8, sm.xsc, 0u, nb, warp, lane, acc_lo, acc_hi);
        else if (rate_x2 <= 8u) tfq6_a8_dec_multi<0, BM>(sm.w, fsc, d, sm.a8, sm.xsc, 0u, nb, warp, lane, acc_lo, acc_hi);
        else tfq6_a8_dec_multi<2, BM>(sm.w, fsc, d, sm.a8, sm.xsc, 0u, nb, warp, lane, acc_lo, acc_hi);
        tfq6_lds_sync();
    }
    if (t == 0u) {
#pragma unroll
        for (uint32_t m = 0u; m < BM; ++m)
            if (m < nb) { y_out_sm[m][warp * 16u + g] = acc_lo[m]; y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m]; }
    }
    tfq6_lds_sync();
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

// Single-projection A16 strip over `nb` rows (`1..BM`), writing pre-FWHT accumulators to `y_out_sm`.
template <bool SKIP_SU, uint32_t BM = TFQ6_MOE_BM4, typename StageBuf>
__device__ __forceinline__ void tfq6_proj_strip_a16(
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
                tfq6_a16_stage(x_in, x_base, (bc_base + warp) * 128u + lane * 4u, in_f32, su_sv, su_off, use_su, sm.x,
                               warp, lane);
            __syncthreads();
            const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
            for (uint32_t k = 0u; k < clen; ++k)
                tfq6_a16_step_m1(row_w, row_sc, bc_base + k, rate_x2, d, sm.x, k, warp, lane, acc_lo, acc_hi);
            if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
        }
        __syncthreads();
        if (t == 0u) { y_out_sm[0][warp * 16u + g] = acc_lo; y_out_sm[0][warp * 16u + g + 8u] = acc_hi; }
        __syncthreads();
    } else {
        float acc_lo[BM], acc_hi[BM];
#pragma unroll
        for (uint32_t m = 0u; m < BM; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }
        constexpr uint32_t BC_STEP = 8u / BM;
        const uint32_t w_bc = (BM == 4u) ? (warp >> 2) : 0u, w_m = (BM == 4u) ? (warp & 3u) : warp;
        for (uint32_t bc = 0u; bc < nbc; bc += BC_STEP) {
            if (w_m < nb && bc + w_bc < nbc)
                tfq6_a16_stage(x_in, static_cast<uint64_t>(s_src[w_m]) * x_stride, (bc + w_bc) * 128u + lane * 4u,
                               in_f32, su_sv, su_off, use_su, sm.x, warp, lane);
            __syncthreads();
            const uint32_t clen = (nbc - bc < BC_STEP) ? (nbc - bc) : BC_STEP;
#pragma unroll 1
            for (uint32_t k = 0u; k < clen; ++k)
                tfq6_a16_step<BM>(row_w, row_sc, bc + k, rate_x2, d, sm.x, k * BM, nb, warp, lane, acc_lo, acc_hi);
            if (bc + BC_STEP < nbc) __syncthreads();
        }
        __syncthreads();
        if (t == 0u) {
#pragma unroll
            for (uint32_t m = 0u; m < BM; ++m)
                if (m < nb) { y_out_sm[m][warp * 16u + g] = acc_lo[m]; y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m]; }
        }
        __syncthreads();
    }
}

// Fused gate + up + activation MoE body (256 threads = 8 wave32s, single unified projection loop for low VGPR/I-cache).
template <bool A8, bool SKIP_SU, uint32_t BM = TFQ6_MOE_BM4>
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
    const uint64_t item3 = tfq6_item_offset<A8>();
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    using StageSm = typename Tfq6Cond<A8, Tfq6MoeA8Sm<BM, 64u>, Tfq6MoeA16GuSm>::type;
    __shared__ StageSm sm;
    __shared__ alignas(16) float y_aux[BM][128];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_src[BM], s_dst[BM];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);
    if (tid == 0u) s_em = metas[eid];
    if (tid < (nrows < BM ? nrows : BM)) {
        const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(tid)]);
        s_dst[tid] = pair;
        s_src[tid] = pair / x_div;
    }
    tfq6_moe_sync<A8>();
    if (s_em.gate_rate_x2 < 3u || s_em.gate_rate_x2 > 12u || s_em.up_rate_x2 < 3u || s_em.up_rate_x2 > 12u)
        __builtin_trap();

    const uint32_t nbc = dims >> 7, in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u;
    const bool g_su = (s_em.flags & 1u) != 0u, g_sv = (s_em.flags & 2u) != 0u;
    const bool u_su = (s_em.flags & 4u) != 0u, u_sv = (s_em.flags & 8u) != 0u;
    const uint32_t* g_rw = words + s_em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.gate_rate_x2);
    const uint16_t* g_sc = scales + s_em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t* u_rw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
    const uint16_t* u_sc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += BM) {
        const uint32_t nb = (nrows - m0 < BM) ? (nrows - m0) : BM;
        if (m0 > 0u) {
            if (tid < nb) {
                const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
                s_dst[tid] = pair;
                s_src[tid] = pair / x_div;
            }
            tfq6_moe_sync<A8>();
        }

#pragma unroll 1
        for (uint32_t p = 0u; p < 2u; ++p) {
            if constexpr (A8) {
                constexpr int UF = (BM == 8u) ? 4 : 2;
                tfq6_proj_strip_a8<SKIP_SU, BM, 64u, UF>(
                    p == 0u ? g_rw : u_rw, p == 0u ? g_sc : u_sc, su_sv,
                    p == 0u ? s_em.gate_su_off : s_em.up_su_off, p == 0u ? g_su : u_su, x, x_stride, in_f32, s_src,
                    nbc, p == 0u ? s_em.gate_rate_x2 : s_em.up_rate_x2, nb, sm, p == 0u ? y_aux : sm.y, tid, warp,
                    lane);
            } else {
                tfq6_proj_strip_a16<SKIP_SU, BM>(
                    p == 0u ? g_rw : u_rw, p == 0u ? g_sc : u_sc, su_sv,
                    p == 0u ? s_em.gate_su_off : s_em.up_su_off, p == 0u ? g_su : u_su, x, x_stride, in_f32, s_src,
                    nbc, p == 0u ? s_em.gate_rate_x2 : s_em.up_rate_x2, nb, sm, p == 0u ? sm.y : y_aux, warp, lane);
            }
        }

        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vg = *reinterpret_cast<const float4*>((A8 ? y_aux[warp] : sm.y[warp]) + lane * 4u);
            float4 vu = *reinterpret_cast<const float4*>((A8 ? sm.y[warp] : y_aux[warp]) + lane * 4u);
            tfq6_fwht128_simd4(vg, lane);
            tfq6_fwht128_simd4(vu, lane);
            vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, g_sv);
            vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, u_sv);
            const float4 va = tfq6_activate4(vg, vu, act_mode, param0, param1);
            tfq6_store4_y(act_out, static_cast<uint64_t>(s_dst[warp]) * inter, col, va, out_f32);
        }
        if (m0 + BM < nrows) tfq6_moe_sync<A8>();
    }
}

// Down-projection MoE over HIP's (expert, first, nrows) plan; zeroes invalid-expert rows.
template <bool A8, bool SKIP_SV, uint32_t BM = TFQ6_MOE_BM4>
__device__ __forceinline__ void tfq6_moe_down_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u) __builtin_trap();
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = tfq6_item_offset<A8>();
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

    using DownSm = typename Tfq6Cond<A8, Tfq6MoeA8Sm<BM, 32u>, Tfq6MoeA16DownSm>::type;
    __shared__ DownSm sm;
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_pair[BM];
    if (tid == 0u) s_em = metas[eid];
    if (tid < (nrows < BM ? nrows : BM))
        s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(tid)]);
    tfq6_moe_sync<A8>();
    if (s_em.down_rate_x2 < 3u || s_em.down_rate_x2 > 12u) __builtin_trap();

    const uint32_t nbc = inter >> 7;
    const bool d_su = (s_em.flags & 16u) != 0u, d_sv = SKIP_SV ? false : ((s_em.flags & 32u) != 0u);
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += BM) {
        const uint32_t nb = (nrows - m0 < BM) ? (nrows - m0) : BM;
        if (m0 > 0u) {
            if (tid < nb) s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
            tfq6_moe_sync<A8>();
        }

        if constexpr (A8) {
            tfq6_proj_strip_a8<false, BM, 32u, 2>(d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, in_f32,
                                                  s_pair, nbc, s_em.down_rate_x2, nb, sm, sm.y, tid, warp, lane);
        } else {
            tfq6_proj_strip_a16<false, BM>(d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, in_f32, s_pair,
                                           nbc, s_em.down_rate_x2, nb, sm, sm.y, warp, lane);
        }
        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vy = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            tfq6_fwht128_simd4(vy, lane);
            vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, d_sv);
            tfq6_store4_y(y_out, static_cast<uint64_t>(s_pair[warp]) * dims, col, vy, out_f32);
        }
        if (m0 + BM < nrows) tfq6_moe_sync<A8>();
    }
}

}  // namespace rocm
}  // namespace tf
