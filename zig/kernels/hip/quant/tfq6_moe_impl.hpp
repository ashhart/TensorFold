#pragma once

// TensorFold TFQ v6 wave32 HIP MoE bodies for both A16 (full FP32/BF16 input) and A8 (INT8 activation) groups.

#include "quant/tfq6_common.hpp"

namespace tf {
namespace rocm {

struct Tfq6MoeA8Sm {
    alignas(16) uint32_t a8[TFQ6_MOE_BM][32];
    alignas(16) float xsc[TFQ6_MOE_BM];
    alignas(16) float y[TFQ6_MOE_BM][128];
};

union Tfq6MoeA16DownSm {
    alignas(16) float x[TFQ6_MOE_BM][128];
    alignas(16) float y[TFQ6_MOE_BM][128];
};

// Accumulate one 128-col block `bc` for `nb` rows (`1..TFQ6_MOE_BM`) in exact integer dot + ascending FP32 FMA order.
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_a8_block_step(const uint32_t* __restrict__ row_w,
                                                   const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                   const Tfq6LaneDesc& d, const uint32_t (*a8)[32],
                                                   const float* xsc, uint32_t a8_base, uint32_t nb, uint32_t warp,
                                                   uint32_t lane, float (&acc_lo)[TFQ6_MOE_BM],
                                                   float (&acc_hi)[TFQ6_MOE_BM]) {
    const uint32_t t = lane & 3u;
    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(d.tw()) << 6);
    const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    int32_t d_lo[TFQ6_MOE_BM];
    int32_t d_hi[TFQ6_MOE_BM];
#pragma unroll
    for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
        d_lo[m] = 0;
        d_hi[m] = 0;
    }
#pragma unroll 1
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_steps_i8_dyn<HIGH_RATE>(blk_w + static_cast<uint64_t>(8u * tc8 + warp) * d.tw(), d, lane, pk_lo,
                                            pk_hi);
        const uint32_t xidx = tc8 * 4u + t;
        for (uint32_t m = 0u; m < nb; ++m) {
            const uint32_t xpk = a8[a8_base + m][xidx];
            d_lo[m] = tfq6_sdot4(pk_lo, xpk, d_lo[m]);
            d_hi[m] = tfq6_sdot4(pk_hi, xpk, d_hi[m]);
        }
    }
    for (uint32_t m = 0u; m < nb; ++m) {
        int32_t dl = d_lo[m];
        int32_t dh = d_hi[m];
        dl += __shfl_xor(dl, 1, 32);
        dl += __shfl_xor(dl, 2, 32);
        dh += __shfl_xor(dh, 1, 32);
        dh += __shfl_xor(dh, 2, 32);
        const float sc = fsc * xsc[a8_base + m];
        acc_lo[m] = fmaf(static_cast<float>(dl), sc, acc_lo[m]);
        acc_hi[m] = fmaf(static_cast<float>(dh), sc, acc_hi[m]);
    }
}

__device__ __forceinline__ void tfq6_a8_step(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                             uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                             const uint32_t (*a8)[32], const float* xsc, uint32_t a8_base, uint32_t nb,
                                             uint32_t warp, uint32_t lane, float (&acc_lo)[TFQ6_MOE_BM],
                                             float (&acc_hi)[TFQ6_MOE_BM]) {
    if (rate_x2 <= 8u) {
        tfq6_a8_block_step<false>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
    } else {
        tfq6_a8_block_step<true>(row_w, row_sc, bc, d, a8, xsc, a8_base, nb, warp, lane, acc_lo, acc_hi);
    }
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

// Accumulate one 128-col block `bc` for `nb` rows without INT8 input quantization (exact ascending FP32 FMA order).
template <bool HIGH_RATE>
__device__ __forceinline__ void tfq6_a16_block_step(const uint32_t* __restrict__ row_w,
                                                    const uint16_t* __restrict__ row_sc, uint32_t bc,
                                                    const Tfq6LaneDesc& d, const float (*x_sm)[128], uint32_t x_base,
                                                    uint32_t nb, uint32_t warp, uint32_t lane,
                                                    float (&acc_lo)[TFQ6_MOE_BM], float (&acc_hi)[TFQ6_MOE_BM]) {
    const uint32_t t = lane & 3u;
    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(d.tw()) << 6);
    const float fsc = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    float b_lo[TFQ6_MOE_BM];
    float b_hi[TFQ6_MOE_BM];
#pragma unroll
    for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
        b_lo[m] = 0.0f;
        b_hi[m] = 0.0f;
    }
#pragma unroll 1
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_steps_i8_dyn<HIGH_RATE>(blk_w + static_cast<uint64_t>(8u * tc8 + warp) * d.tw(), d, lane, pk_lo,
                                            pk_hi);
        const float4 w_lo = tfq6_unpack_i8_f4(pk_lo);
        const float4 w_hi = tfq6_unpack_i8_f4(pk_hi);
        const uint32_t xoff = tc8 * 16u + t * 4u;
        for (uint32_t m = 0u; m < nb; ++m) {
            const float4 vx = *reinterpret_cast<const float4*>(x_sm[x_base + m] + xoff);
            b_lo[m] = tfq6_fma4_asc(w_lo, vx, b_lo[m]);
            b_hi[m] = tfq6_fma4_asc(w_hi, vx, b_hi[m]);
        }
    }
    for (uint32_t m = 0u; m < nb; ++m) {
        float bl = b_lo[m];
        float bh = b_hi[m];
        bl += __shfl_xor(bl, 1, 32);
        bl += __shfl_xor(bl, 2, 32);
        bh += __shfl_xor(bh, 1, 32);
        bh += __shfl_xor(bh, 2, 32);
        acc_lo[m] = fmaf(bl, fsc, acc_lo[m]);
        acc_hi[m] = fmaf(bh, fsc, acc_hi[m]);
    }
}

__device__ __forceinline__ void tfq6_a16_step(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                              uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                              const float (*x_sm)[128], uint32_t x_base, uint32_t nb, uint32_t warp,
                                              uint32_t lane, float (&acc_lo)[TFQ6_MOE_BM],
                                              float (&acc_hi)[TFQ6_MOE_BM]) {
    if (rate_x2 <= 8u) {
        tfq6_a16_block_step<false>(row_w, row_sc, bc, d, x_sm, x_base, nb, warp, lane, acc_lo, acc_hi);
    } else {
        tfq6_a16_block_step<true>(row_w, row_sc, bc, d, x_sm, x_base, nb, warp, lane, acc_lo, acc_hi);
    }
}

__device__ __forceinline__ void tfq6_a16_stage(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                               uint32_t in_f32, const uint16_t* __restrict__ su_sv, uint32_t su_off,
                                               bool use_su, float (*x_sm)[128], uint32_t slot, uint32_t lane) {
    float4 vx = tfq6_load4_x(x_in, x_base, col, in_f32);
    vx = tfq6_mul_su(vx, su_sv, su_off, col, use_su);
    tfq6_fwht128_simd4(vx, lane);
    *reinterpret_cast<float4*>(x_sm[slot] + lane * 4u) = vx;
}

// Single-projection strip over `nb` rows (`1..8`), writing pre-FWHT accumulators to `y_out_sm`.
template <bool A8, bool SKIP_SU, typename StageBuf>
__device__ __forceinline__ void tfq6_proj_strip(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, const uint16_t* __restrict__ su_sv,
    uint32_t su_off, bool has_su, const void* __restrict__ x_in, uint32_t x_stride, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc, uint32_t rate_x2, uint32_t nb, StageBuf& sm,
    float (*y_out_sm)[128], uint32_t warp, uint32_t lane) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    const bool use_su = SKIP_SU ? false : has_su;
    float acc_lo[TFQ6_MOE_BM], acc_hi[TFQ6_MOE_BM];
#pragma unroll
    for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    if (nb == 1u) {
        const uint64_t x_base = static_cast<uint64_t>(s_src[0]) * x_stride;
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += TFQ6_MOE_BM) {
            const uint32_t bc_w = bc_base + warp;
            if (bc_w < nbc) {
                if constexpr (A8) {
                    tfq6_a8_stage(x_in, x_base, bc_w * 128u + lane * 4u, in_f32, su_sv, su_off, use_su, sm, warp, lane);
                } else {
                    tfq6_a16_stage(x_in, x_base, bc_w * 128u + lane * 4u, in_f32, su_sv, su_off, use_su, sm.x, warp,
                                   lane);
                }
            }
            __syncthreads();
            const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
            for (uint32_t k = 0u; k < clen; ++k) {
                if constexpr (A8) {
                    tfq6_a8_step(row_w, row_sc, bc_base + k, rate_x2, d, sm.a8, sm.xsc, k, 1u, warp, lane, acc_lo,
                                 acc_hi);
                } else {
                    tfq6_a16_step(row_w, row_sc, bc_base + k, rate_x2, d, sm.x, k, 1u, warp, lane, acc_lo, acc_hi);
                }
            }
            if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
        }
    } else {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            if (warp < nb) {
                if constexpr (A8) {
                    tfq6_a8_stage(x_in, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u, in_f32,
                                  su_sv, su_off, use_su, sm, warp, lane);
                } else {
                    tfq6_a16_stage(x_in, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u, in_f32,
                                   su_sv, su_off, use_su, sm.x, warp, lane);
                }
            }
            __syncthreads();
            if constexpr (A8) {
                tfq6_a8_step(row_w, row_sc, bc, rate_x2, d, sm.a8, sm.xsc, 0u, nb, warp, lane, acc_lo, acc_hi);
            } else {
                tfq6_a16_step(row_w, row_sc, bc, rate_x2, d, sm.x, 0u, nb, warp, lane, acc_lo, acc_hi);
            }
            if (bc + 1u < nbc) __syncthreads();
        }
    }

    __syncthreads();
    if (t == 0u) {
        for (uint32_t m = 0u; m < nb; ++m) {
            y_out_sm[m][warp * 16u + g] = acc_lo[m];
            y_out_sm[m][warp * 16u + g + 8u] = acc_hi[m];
        }
    }
    __syncthreads();
}

struct Tfq6MoeA16GuSm {
    alignas(16) float x[TFQ6_MOE_BM][128];
    alignas(16) float y[TFQ6_MOE_BM][128];
};

template <bool Cond, typename T, typename F>
struct Tfq6Cond {
    using type = T;
};
template <typename T, typename F>
struct Tfq6Cond<false, T, F> {
    using type = F;
};

// Fused gate + up + activation MoE body over HIP's (expert, first, nrows) items plan (`A8` selects INT8 vs FP32/BF16).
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
    const int32_t eid = items[item3];
    const int32_t first = items[item3 + 1ull];
    const int32_t nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    using StageSm = typename Tfq6Cond<A8, Tfq6MoeA8Sm, Tfq6MoeA16GuSm>::type;
    __shared__ StageSm sm;
    __shared__ alignas(16) float y_up[TFQ6_MOE_BM][128];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_src[TFQ6_MOE_BM];
    __shared__ uint32_t s_dst[TFQ6_MOE_BM];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();
    if (s_em.gate_rate_x2 < 3u || s_em.gate_rate_x2 > 12u || s_em.up_rate_x2 < 3u || s_em.up_rate_x2 > 12u) {
        __builtin_trap();
    }

    const uint32_t nbc = dims >> 7;
    const uint32_t in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u;
    const bool g_su = (s_em.flags & 1u) != 0u, g_sv = (s_em.flags & 2u) != 0u;
    const bool u_su = (s_em.flags & 4u) != 0u, u_sv = (s_em.flags & 8u) != 0u;
    const bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    const uint32_t* g_rw = words + s_em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.gate_rate_x2);
    const uint16_t* g_sc = scales + s_em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t* u_rw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
    const uint16_t* u_sc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_MOE_BM) {
        const uint32_t nb = (nrows - m0 < TFQ6_MOE_BM) ? (nrows - m0) : TFQ6_MOE_BM;
        if (tid < nb) {
            const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
            s_dst[tid] = pair;
            s_src[tid] = pair / x_div;
        }
        __syncthreads();

        if (same_su) {
            const uint32_t g = lane >> 2, t = lane & 3u;
            const Tfq6LaneDesc dg = tfq6_make_lane_desc(s_em.gate_rate_x2, lane);
            const Tfq6LaneDesc du = tfq6_make_lane_desc(s_em.up_rate_x2, lane);
            const bool use_su = SKIP_SU ? false : g_su;
            float glo[TFQ6_MOE_BM], ghi[TFQ6_MOE_BM], ulo[TFQ6_MOE_BM], uhi[TFQ6_MOE_BM];
#pragma unroll
            for (uint32_t m = 0u; m < TFQ6_MOE_BM; ++m) {
                glo[m] = 0.0f;
                ghi[m] = 0.0f;
                ulo[m] = 0.0f;
                uhi[m] = 0.0f;
            }
            if (nb == 1u) {
                const uint64_t x_base = static_cast<uint64_t>(s_src[0]) * x_stride;
                for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += TFQ6_MOE_BM) {
                    const uint32_t bc_w = bc_base + warp;
                    if (bc_w < nbc) {
                        if constexpr (A8) {
                            tfq6_a8_stage(x, x_base, bc_w * 128u + lane * 4u, in_f32, su_sv, s_em.gate_su_off, use_su,
                                          sm, warp, lane);
                        } else {
                            tfq6_a16_stage(x, x_base, bc_w * 128u + lane * 4u, in_f32, su_sv, s_em.gate_su_off, use_su,
                                           sm.x, warp, lane);
                        }
                    }
                    __syncthreads();
                    const uint32_t clen = (nbc - bc_base < TFQ6_MOE_BM) ? (nbc - bc_base) : TFQ6_MOE_BM;
                    for (uint32_t k = 0u; k < clen; ++k) {
                        if constexpr (A8) {
                            tfq6_a8_step(g_rw, g_sc, bc_base + k, s_em.gate_rate_x2, dg, sm.a8, sm.xsc, k, 1u, warp,
                                         lane, glo, ghi);
                            tfq6_a8_step(u_rw, u_sc, bc_base + k, s_em.up_rate_x2, du, sm.a8, sm.xsc, k, 1u, warp, lane,
                                         ulo, uhi);
                        } else {
                            tfq6_a16_step(g_rw, g_sc, bc_base + k, s_em.gate_rate_x2, dg, sm.x, k, 1u, warp, lane, glo,
                                          ghi);
                            tfq6_a16_step(u_rw, u_sc, bc_base + k, s_em.up_rate_x2, du, sm.x, k, 1u, warp, lane, ulo,
                                          uhi);
                        }
                    }
                    if (bc_base + TFQ6_MOE_BM < nbc) __syncthreads();
                }
            } else {
                for (uint32_t bc = 0u; bc < nbc; ++bc) {
                    if (warp < nb) {
                        if constexpr (A8) {
                            tfq6_a8_stage(x, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u,
                                          in_f32, su_sv, s_em.gate_su_off, use_su, sm, warp, lane);
                        } else {
                            tfq6_a16_stage(x, static_cast<uint64_t>(s_src[warp]) * x_stride, bc * 128u + lane * 4u,
                                           in_f32, su_sv, s_em.gate_su_off, use_su, sm.x, warp, lane);
                        }
                    }
                    __syncthreads();
                    if constexpr (A8) {
                        tfq6_a8_step(g_rw, g_sc, bc, s_em.gate_rate_x2, dg, sm.a8, sm.xsc, 0u, nb, warp, lane, glo,
                                     ghi);
                        tfq6_a8_step(u_rw, u_sc, bc, s_em.up_rate_x2, du, sm.a8, sm.xsc, 0u, nb, warp, lane, ulo, uhi);
                    } else {
                        tfq6_a16_step(g_rw, g_sc, bc, s_em.gate_rate_x2, dg, sm.x, 0u, nb, warp, lane, glo, ghi);
                        tfq6_a16_step(u_rw, u_sc, bc, s_em.up_rate_x2, du, sm.x, 0u, nb, warp, lane, ulo, uhi);
                    }
                    if (bc + 1u < nbc) __syncthreads();
                }
            }
            __syncthreads();
            if (t == 0u) {
                for (uint32_t m = 0u; m < nb; ++m) {
                    sm.y[m][warp * 16u + g] = glo[m];
                    sm.y[m][warp * 16u + g + 8u] = ghi[m];
                    y_up[m][warp * 16u + g] = ulo[m];
                    y_up[m][warp * 16u + g + 8u] = uhi[m];
                }
            }
            __syncthreads();
        } else {
            tfq6_proj_strip<A8, SKIP_SU>(g_rw, g_sc, su_sv, s_em.gate_su_off, g_su, x, x_stride, in_f32, s_src, nbc,
                                         s_em.gate_rate_x2, nb, sm, sm.y, warp, lane);
            tfq6_proj_strip<A8, SKIP_SU>(u_rw, u_sc, su_sv, s_em.up_su_off, u_su, x, x_stride, in_f32, s_src, nbc,
                                         s_em.up_rate_x2, nb, sm, y_up, warp, lane);
        }

        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vg = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            float4 vu = *reinterpret_cast<const float4*>(y_up[warp] + lane * 4u);
            tfq6_fwht128_simd4(vg, lane);
            tfq6_fwht128_simd4(vu, lane);
            vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, g_sv);
            vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, u_sv);
            const float4 va = make_float4(tfq6_activate(vg.x, vu.x, act_mode, param0, param1),
                                          tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
                                          tfq6_activate(vg.z, vu.z, act_mode, param0, param1),
                                          tfq6_activate(vg.w, vu.w, act_mode, param0, param1));
            tfq6_store4_y(act_out, static_cast<uint64_t>(s_dst[warp]) * inter, col, va, out_f32);
        }
        if (m0 + TFQ6_MOE_BM < nrows) __syncthreads();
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
    const int32_t eid = items[item3];
    const int32_t first = items[item3 + 1ull];
    const int32_t nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t in_f32 = flags & 1u, out_f32 = (flags >> 1) & 1u;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);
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
    __shared__ uint32_t s_pair[TFQ6_MOE_BM];
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();
    if (s_em.down_rate_x2 < 3u || s_em.down_rate_x2 > 12u) __builtin_trap();

    const uint32_t nbc = inter >> 7;
    const bool d_su = (s_em.flags & 16u) != 0u;
    const bool d_sv = SKIP_SV ? false : ((s_em.flags & 32u) != 0u);
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_MOE_BM) {
        const uint32_t nb = (nrows - m0 < TFQ6_MOE_BM) ? (nrows - m0) : TFQ6_MOE_BM;
        if (tid < nb) s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
        __syncthreads();

        tfq6_proj_strip<A8, false>(d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, in_f32, s_pair, nbc,
                                   s_em.down_rate_x2, nb, sm, sm.y, warp, lane);
        if (warp < nb) {
            const uint32_t col = br * 128u + lane * 4u;
            float4 vy = *reinterpret_cast<const float4*>(sm.y[warp] + lane * 4u);
            tfq6_fwht128_simd4(vy, lane);
            vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, d_sv);
            tfq6_store4_y(y_out, static_cast<uint64_t>(s_pair[warp]) * dims, col, vy, out_f32);
        }
        if (m0 + TFQ6_MOE_BM < nrows) __syncthreads();
    }
}

}  // namespace rocm
}  // namespace tf
